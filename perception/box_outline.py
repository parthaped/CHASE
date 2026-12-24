"""The box found from the colour picture alone, for a desk the depth camera cannot read (plain white, glossy, lit by a lamp).

A stereo camera needs something to match between its two pictures. A plain desk gives it nothing, and a glossy one gives
it the lamp's reflection, which it places below the desk. The box, though, stands out against such a desk in the colour
picture, its sides are known, and the calibration says where the desk is. So: take the box's outline in the picture,
and look for where a box with those sides must stand on the desk to give that outline. No depth is used.

    fit = find(rgb, K, T, desk_z, arm_points, known)      # dict like desk_panel.find_box's, or None
"""
import numpy as np


def corners(x, y, yaw, dims, desk_z):
    """The eight corners of a box standing on the desk. dims: along its heading, across it, up."""
    l, w, h = dims
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[x + sx * l / 2 * c - sy * w / 2 * s, y + sx * l / 2 * s + sy * w / 2 * c, desk_z + z]
                     for z in (0.0, h) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def project(P, K, T):
    """Points in the arm's frame -> pixels. T: arm <- camera."""
    C = (P - T[:3, 3]) @ T[:3, :3]
    return np.stack([K[0, 0] * C[:, 0] / C[:, 2] + K[0, 2], K[1, 1] * C[:, 1] / C[:, 2] + K[1, 2]], 1)


def reach_mask(shape, K, T, desk_z, r=(0.09, 0.36), half=0.30, up=0.06):
    """The pixels in which a thing standing on the desk inside the arm's reach can show."""
    import cv2
    ang = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ring = [[r[1] * np.cos(a), np.clip(r[1] * np.sin(a), -half, half), z] for z in (desk_z, desk_z + up) for a in ang]
    ring += [[r[0], y, z] for z in (desk_z, desk_z + up) for y in (-half, half)]
    hull = cv2.convexHull(project(np.array(ring), K, T).astype(np.int32))
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    return m


def arm_mask(shape, K, T, arm_points, thick=0.05):
    """The pixels the arm covers (its links drawn as thick lines)."""
    import cv2
    m = np.zeros(shape, np.uint8)
    px = project(np.array(arm_points), K, T)
    depth = np.linalg.norm(np.array(arm_points) - T[:3, 3], axis=1)
    for (a, b, da, db) in zip(px[:-1], px[1:], depth[:-1], depth[1:]):
        cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, max(3, int(thick * K[0, 0] / max(0.2, (da + db) / 2))))
    return m


def outline(rgb, K, T, desk_z, arm_points, near=None):
    """The box's patch in the picture: the thing that differs most from the desk inside the reach, not the arm.
    Returns (mask of that patch, how sure: its contrast with the desk in grey levels) or (None, 0)."""
    import cv2
    grey = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    reach = reach_mask(grey.shape, K, T, desk_z) & ~arm_mask(grey.shape, K, T, arm_points)
    inside = grey[reach > 0]
    if len(inside) < 2000:
        return None, 0.0
    desk = float(np.median(inside))                                   # the desk is most of what is seen there
    spread = float(np.percentile(np.abs(inside.astype(float) - desk), 60)) + 1.0
    off = np.abs(cv2.GaussianBlur(grey, (5, 5), 0).astype(float) - desk)
    patch = ((off > max(45.0, 4 * spread)) & (reach > 0)).astype(np.uint8) * 255
    patch = cv2.morphologyEx(cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, cent = cv2.connectedComponentsWithStats(patch, connectivity=8)
    best, score = None, 0.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 250:
            continue
        s = float(area)
        if near is not None:
            s /= 1.0 + (np.linalg.norm(cent[i] - near) / 60.0) ** 2
        if s > score:
            best, score = i, s
    if best is None:
        return None, 0.0
    m = (labels == best).astype(np.uint8)
    hull = np.zeros_like(m)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(m)), 1)   # a box's outline has no dents: print and glare on it are filled in
    return hull, float(np.mean(off[m > 0]))


def find(rgb, K, T, desk_z, arm_points, known, near_xy=None):
    """Where a box with the known sides stands so that its outline is the one seen. Tries each side up."""
    import cv2
    from scipy.optimize import minimize
    near = project(np.array([[near_xy[0], near_xy[1], desk_z + 0.02]]), K, T)[0] if near_xy is not None else None
    m, sure = outline(rgb, K, T, desk_z, arm_points, near)
    if m is None:
        return None
    x0, y0, bw, bh = cv2.boundingRect(cv2.findNonZero(m))
    pad = 30
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    crop = m[y0:y0 + bh + 2 * pad, x0:x0 + bw + 2 * pad]
    seen = float(crop.sum())
    cam = T[:3, 3]
    M = cv2.moments(crop)
    cu, cv_ = M["m10"] / M["m00"] + x0, M["m01"] / M["m00"] + y0
    ray = T[:3, :3] @ np.array([(cu - K[0, 2]) / K[0, 0], (cv_ - K[1, 2]) / K[1, 1], 1.0])

    def overlap(p, dims):
        px = project(corners(p[0], p[1], p[2], dims, desk_z), K, T) - (x0, y0)
        g = np.zeros_like(crop)
        cv2.fillConvexPoly(g, cv2.convexHull(px.astype(np.int32)), 1)
        both = float((g & crop).sum())
        return both / (seen + float(g.sum()) - both + 1e-9)

    k = sorted(known, reverse=True)
    best = None
    for up in range(3):
        rest = [v for i, v in enumerate(k) if i != up]
        dims = (rest[0], rest[1], k[up])
        t = (desk_z + k[up] / 2 - cam[2]) / ray[2]                    # the patch's middle is about the box's middle
        start = cam + ray * t
        for yaw0 in np.radians([-75, -45, -15, 15, 45, 75]):
            r = minimize(lambda p: -overlap(p, dims), [start[0], start[1], yaw0], method="Nelder-Mead",
                         options=dict(initial_simplex=[[start[0], start[1], yaw0], [start[0] + 0.02, start[1], yaw0], [start[0], start[1] + 0.02, yaw0], [start[0], start[1], yaw0 + 0.3]],
                                      xatol=5e-4, fatol=1e-4, maxiter=120))
            if best is None or -r.fun > best[0]:
                best = (-r.fun, r.x, dims, up)
    iou, p, dims, up = best
    if iou < 0.80:
        return None
    yaw = (p[2] + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(yaw), np.sin(yaw)
    top = desk_z + dims[2]
    cs = [[p[0] + sx * dims[0] / 2 * c - sy * dims[1] / 2 * s, p[1] + sx * dims[0] / 2 * s + sy * dims[1] / 2 * c, top] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return dict(pos=np.array([p[0], p[1], desk_z + dims[2] / 2]), yaw=float(yaw), dims=np.array(dims), points=int(seen), corners=np.array(cs),
                known=True, hidden=False, fit=float(iou), contrast=sure, by="outline")
