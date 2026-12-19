"""From a detection box and a depth image to a position in metres, and from one frame to another.

Frames, all right-handed, metres:
    camera (optical)   x right, y down, z forward along the lens axis: what the depth image and the intrinsics use
    body               x forward, y left, z up, at the middle of the dog's body: what the walk's velocity command uses
    arm                the SO-101's base frame: what the arm's inverse kinematics uses

Nothing here knows which camera or which detector made its inputs: the real OAK-D Lite and the simulated one both give
an intrinsic matrix K (3x3, pixels) and a depth image in metres along the lens axis (z, not range), aligned to the
colour image.

    python perception/locate.py --self-test
"""
import sys

import numpy as np

CAM_TO_FORWARD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])    # optical axes as forward, left, up


def intrinsics(width, height, hfov_deg):
    """K for an ideal lens with the given horizontal field of view and square pixels, the lens axis at the image's middle."""
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def deproject(u, v, z, K):
    """The point, in the camera's frame, that pixel (u, v) at depth z along the lens axis looks at."""
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def box_depth(depth, box, shrink=0.5, near_band=0.06, least=12):
    """The depth of the object in a detection box, or None if the depth image has too little there.

    A box holds the object and, round it and through its gaps, whatever is behind it. The middle half of the box is
    taken (`shrink`), invalid pixels (zero, not a number, infinite) are dropped, and the answer is the median of the
    pixels within `near_band` metres of the nearest tenth of them: the nearest surface in the box that is more than a
    few stray pixels. Returns (z in metres, share of the inner box with valid depth)."""
    x0, y0, x1, y1 = [float(k) for k in box[:4]]
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * shrink, (y1 - y0) * shrink
    H, W = depth.shape[:2]
    a, b = int(max(0, np.floor(cx - w / 2))), int(min(W, np.ceil(cx + w / 2) + 1))
    c, d = int(max(0, np.floor(cy - h / 2))), int(min(H, np.ceil(cy + h / 2) + 1))
    patch = np.asarray(depth[c:d, a:b], float).ravel()
    if patch.size == 0:
        return None
    good = patch[np.isfinite(patch) & (patch > 0.0)]
    if good.size < min(least, max(1, patch.size // 4)):
        return None
    near = np.percentile(good, 10)
    return float(np.median(good[good <= near + near_band])), good.size / patch.size


def locate(depth, box, K, thick_m=0.0):
    """The object's position in the camera's frame from its detection box: the pixel at the box's middle, at the
    object's depth, moved half the object's thickness further along the line of sight (the depth image sees its near
    surface). Returns (xyz, share of valid depth) or None."""
    got = box_depth(depth, box)
    if got is None:
        return None
    z, share = got
    u, v = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    p = deproject(u, v, z, K)
    if thick_m:
        p = p * (1.0 + 0.5 * thick_m / np.linalg.norm(p))
    return p, share


def box_size_m(box, z, K):
    """Width and height in metres that a box of pixels spans at depth z: to throw out a 'bottle' the size of a door."""
    return (box[2] - box[0]) * z / K[0, 0], (box[3] - box[1]) * z / K[1, 1]


# ---- frames
def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def apply(T, p):
    p = np.asarray(p, float)
    return p @ T[:3, :3].T + T[:3, 3]


def fit_rigid(src, dst):
    """The rotation and translation that best carry the points `src` onto `dst` (least squares, no scaling; Kabsch).
    Returns (T as 4x4, the distance left at each point). Needs three or more points not on one line; six or more spread
    over the working volume, not all in one plane, for a calibration worth trusting."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("fit_rigid needs the same three or more points in both frames")
    cs, cd = src.mean(0), dst.mean(0)
    U, S, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = transform(R, cd - R @ cs)
    if S[1] < 1e-6 * max(S[0], 1e-12):
        raise ValueError("the points lie on one line: the rotation about it is not fixed")
    return T, np.linalg.norm(apply(T, src) - dst, axis=1)


def camera_on_body(pos, pitch_down_deg=0.0):
    """T (body <- camera optical) for a camera at `pos` on the body, looking forward, tipped down by the given angle."""
    a = np.radians(pitch_down_deg)
    tip = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])      # about the body's y axis, nose down
    return transform(tip @ CAM_TO_FORWARD, pos)


def self_test():
    rng = np.random.default_rng(0)
    K = intrinsics(640, 480, 69.0)
    # a 60 mm wide object 0.8 m away in front of a wall at 2 m, with holes in the depth
    depth = np.full((480, 640), 2.0)
    p_true = np.array([0.12, -0.05, 0.80])
    u, v = K[0, 0] * p_true[0] / p_true[2] + K[0, 2], K[1, 1] * p_true[1] / p_true[2] + K[1, 2]
    hw, hh = 0.03 * K[0, 0] / 0.8, 0.10 * K[1, 1] / 0.8
    depth[int(v - hh):int(v + hh), int(u - hw):int(u + hw)] = 0.80
    depth[rng.random(depth.shape) < 0.15] = 0.0
    box = (u - hw - 6, v - hh - 6, u + hw + 6, v + hh + 6)                 # a detector's box is a little loose
    p, share = locate(depth, box, K)
    e1 = np.linalg.norm(p - p_true)
    print(f"deprojection: {np.round(p, 3)} for {p_true}, {1000 * e1:.1f} mm off, valid depth {100 * share:.0f} %")
    # a known transform recovered from eight noisy point pairs
    A = rng.uniform(-0.3, 0.3, (8, 3))
    w = rng.normal(size=3)
    w *= 0.9 / np.linalg.norm(w)
    th = np.linalg.norm(w)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    T_true = transform(R, [0.4, -0.1, 0.3])
    T, left = fit_rigid(A, apply(T_true, A) + rng.normal(0, 0.002, A.shape))
    e2 = np.linalg.norm(T[:3, 3] - T_true[:3, 3])
    print(f"rigid fit: translation {1000 * e2:.1f} mm off with 2 mm noise, residual {1000 * left.mean():.1f} mm mean")
    # a point straight ahead of a level camera on the nose is straight ahead of the body
    q = apply(camera_on_body([0.55, 0.0, 0.06]), [0.0, 0.0, 1.0])
    e3 = np.linalg.norm(q - [1.55, 0.0, 0.06])
    print(f"camera on body: 1 m ahead of the lens is {np.round(q, 3)} in the body's frame")
    ok = e1 < 0.01 and e2 < 0.01 and e3 < 1e-9
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(self_test() if "--self-test" in sys.argv else 0)
