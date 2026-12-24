"""Measure where the SO-101's hand really is, with a printed ArUco marker on the gripper and the OAK-D Lite, and fit why it is not where the arm model puts it.

The camera sees the marker's four corners; the servos say what the joints read. Over a spread of hand poses in the
pick-up band the program finds, together, by least squares on the corners' places in the picture:

    the camera's pose in the arm's frame                              6 numbers
    the zero errors of shoulder lift, elbow, wrist flex and roll      4 numbers
    where the marker really sits on the hand (tape, print)            6 numbers, held near the drawing by a few mm and degrees

Two things no set of poses can tell apart, by geometry, and the program says so each time:
    the shoulder pan's zero and the camera's turn about the pan axis  (kept in the camera's pose; harmless, both move together)
    the wrist roll's zero and the marker's own turn on the hand       (split by how square the mount sits: its cheeks hold it to a degree or two)
Others cannot be told apart by a POOR set of poses (one wrist roll, or the hand always straight down): that is worked
out from the poses that were measured, and named. A second marker lying on the desk (same sheet) ties the camera to the
desk top, which the arm's base stands on.

    PY = ~/perception-env/Scripts/python                       # .venv works for everything but the camera
    PY perception/hand_marker.py sheet                         # perception/print/hand_marker_sheet.pdf, print at 100 %
    PY perception/hand_marker.py mount                         # perception/print/hand_marker_mount.stl (needs manifold3d; the STL is in the repository)
    PY perception/hand_marker.py self-test                     # made-up data with known errors; no camera, no arm
    PY perception/hand_marker.py measure --stand-in            # the whole routine on a simulated arm and camera
    PY perception/hand_marker.py look                          # real camera, no arm: which markers are seen, and how large
    PY perception/hand_marker.py measure --by-hand             # real, torque off: you pose the arm, ENTER measures
    PY perception/hand_marker.py measure --powered             # real, THE ARM MOVES: asks for "go", then ENTER before every move
    PY perception/hand_marker.py fit                           # fit the kept measurements again
    PY perception/hand_marker.py touch                         # torque off: jaw tip on the sheet's crosses, a check that does not use the hand's marker
    PY perception/hand_marker.py install                       # put a usable result where desk_panel.py loads it (the old file is kept beside it)

Step by step, with the arm's rules: docs/perception/hand_marker.md. No picture from the camera is ever written.
"""
import argparse
import json
import os
import shutil
import sys
import time
import time as _time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import desk_calibrate  # noqa: E402
import locate  # noqa: E402
from arm_model import ASSETS, JOINTS, ArmModel  # noqa: E402
from desk_calibrate import PRIOR_RAD, rodrigues, rotvec  # noqa: E402

PRINT = os.path.join(HERE, "print")
OUT = os.path.join(HERE, "out")
DATA, RESULT = os.path.join(OUT, "hand_marker_data.json"), os.path.join(OUT, "hand_marker_calibration.json")
DESK_Z = -0.0024                                    # the desk top in the arm's frame: the underside of the arm's base (desk_sim.py)

# ---- the markers (m)
HAND_ID, DESK_ID = 7, 8                             # in OpenCV's DICT_4X4_50
HAND_SIDE, DESK_SIDE = 0.042, 0.080                 # the black square's side
CARD = 0.056                                        # the hand marker with its white border: cut to this, glued to the mount's plate
CROSSES = np.array([[-0.075, 0.045], [0.075, 0.045], [0.075, -0.045], [-0.075, -0.045]])     # on the desk sheet, from the desk marker's middle

# ---- the mount, in the gripper body's frame (mm): the hand points along -z, the moving jaw swings out along +x, and the
# outer face of the fixed jaw's block is flat at x = -35.2 (y -13 to 13, z -42 to -6; measured on its mesh)
FACE_X, TAPE, WALL, PLATE_TOP = -35.2, 0.5, 3.0, -7.0
FOOT_X = FACE_X - TAPE                              # the mount's face that is taped to the hand
PLATE_X = (FOOT_X - WALL - 1.0 - 1000 * CARD, FOOT_X)
HAND_MARKER_AT = np.array([FOOT_X - WALL - 1.0 - 500 * CARD, 0.0, PLATE_TOP + 0.1]) / 1000.0        # the marker's middle, 0.1 mm of paper on the plate
HAND_MARKER_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])                       # its x along the hand's y, its top edge away from the hand, facing back along the hand
MOUNT_BOXES = [((PLATE_X[0], PLATE_X[1]), (-28.0, 28.0), (PLATE_TOP - WALL, PLATE_TOP)),             # for the planner: the plate, and the foot with its ribs
               ((FOOT_X - WALL, -25.0), (-19.1, 19.1), (-40.0, PLATE_TOP)), ((FOOT_X - 25.0, FOOT_X), (-14.3, 14.3), (-28.0, PLATE_TOP))]

# ---- what is assumed before any measurement (one standard deviation), and the noise
SIG_ZERO = PRIOR_RAD                                # 6 deg, as desk_calibrate.py
SIG_MARK_R = np.radians([2.0, 2.0, 2.0])            # the marker's tilt and turn on the hand: the mount's cheeks, the card glued by eye
SIG_MARK_T = np.array([0.0010, 0.0010, 0.0025])     # the marker's place on the hand; along the hand the mount is set by eye
SIG_EDGE = 0.25                                     # px: the squares' edges seen outside (or inside) their true place, the same for all
SIG_DESK_Z = 0.001                                  # the paper, the desk's flatness, the feet of the arm
PX = 0.25                                           # px: a corner's error that averaging frames does not remove
JOINT_RAD = np.radians(0.2)                         # the joints' play: what the hand does that the servos' readings do not say
FRAMES = 12                                         # pictures averaged at each pose

# ---- when a result is fit to be used
GOOD_HELD_MM, GOOD_TIP_MM, LEAST_POSES = 4.0, 4.0, 12
WEAK_ZERO, WEAK_MARK_T, WEAK_MARK_R = np.radians(0.6), 0.0025, np.radians(1.5)       # an unknown found no better than this from the poses alone is called "not told apart"

BAND = dict(r=(0.15, 0.27), ang=np.radians(35.0), z=(0.03, 0.17), tilt=np.radians(40.0), roll=1.7)   # the grip point, and the hand's lean from straight down
PAN, LIFT, ELBOW, FLEX, ROLL = range(5)


def T_of(R, t):
    return locate.transform(np.asarray(R, float), np.asarray(t, float))


def square(side):
    """A marker's corners in its own frame (x right, y to its top, z out of the paper), in the order OpenCV reports them."""
    s = side / 2.0
    return np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]])


# =====================================================================================================================
# The printed things

def marker_bits(marker_id):
    """6 x 6 cells, True where white (the outer ring is the black border)."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.generateImageMarker(d, marker_id, 6, borderBits=1) > 127


def write_sheet(path, paper="letter"):
    """A one-page PDF drawn in millimetres: two hand markers to cut out, the desk marker with its four crosses, two rulers."""
    W, H = dict(letter=(215.9, 279.4), a4=(210.0, 297.0))[paper]
    ops = []

    def pt(v):
        return f"{v * 72.0 / 25.4:.4f}"

    def rect(x, y, w, h, grey):
        ops.append(f"{grey} g {pt(x)} {pt(y)} {pt(w)} {pt(h)} re f")

    def line(x0, y0, x1, y1, w=0.2, dash=""):
        ops.append(f"q 0 G {pt(w)} w [{dash}] 0 d {pt(x0)} {pt(y0)} m {pt(x1)} {pt(y1)} l S Q")

    def text(x, y, s, size=9):
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT 0 g /F1 {size} Tf {pt(x)} {pt(y)} Td ({s}) Tj ET")

    def marker(cx, cy, side, mid):
        bits, c = marker_bits(mid), side / 6.0
        x0, y0 = cx - side / 2, cy - side / 2
        rect(x0, y0, side, side, 0)
        for r in range(6):                                              # white cells, joined into runs both ways so that no hairline shows between them
            for k in range(6):
                if bits[r, k]:
                    w = 2 if k < 5 and bits[r, k + 1] else 1
                    h = 2 if r < 5 and bits[r + 1, k] else 1
                    rect(x0 + k * c, y0 + (5 - r) * c, w * c, c, 1)
                    rect(x0 + k * c, y0 + (6 - r - h) * c, c, h * c, 1)

    cx, top = W / 2, H - 15.0
    text(cx - 92, top, "CHASE hand marker sheet. Print at 100 % (no \"fit to page\"), then measure both rulers: each must be 150.0 mm long.", 9)
    s, c = 1000 * HAND_SIDE, 1000 * CARD
    for k, x in enumerate((cx - 60, cx + 15)):
        y = top - 12 - c / 2
        marker(x, y, s, HAND_ID)
        for sx in (-1, 1):                                              # the cut lines, drawn outside the card
            for sy in (-1, 1):
                line(x + sx * c / 2, y + sy * (c / 2 + 1), x + sx * c / 2, y + sy * (c / 2 + 5))
                line(x + sx * (c / 2 + 1), y + sy * c / 2, x + sx * (c / 2 + 5), y + sy * c / 2)
        text(x - 24, y - c / 2 - 4.5, "this edge towards the hand" + (" (spare)" if k else ""), 8)
    text(cx + 50, top - 25, "Hand marker:", 8)
    text(cx + 50, top - 29, f"cut to {c:.0f} x {c:.0f} mm", 8)
    text(cx + 50, top - 33, f"black square {s:.0f} mm", 8)
    ry = top - 12 - c - 14
    line(cx - 92, ry + 1, cx + 92, ry + 1, 0.15, "3 3")
    text(cx - 88, ry - 4, "Below this line: keep in one piece and tape flat on the desk, in the camera's view, for the desk marker and the four crosses.", 8)
    dy = ry - 76.0
    marker(cx, dy, 1000 * DESK_SIDE, DESK_ID)
    for i, (x, y) in enumerate(1000 * CROSSES):
        line(cx + x - 6, dy + y, cx + x + 6, dy + y, 0.25)
        line(cx + x, dy + y - 6, cx + x, dy + y + 6, 0.25)
        text(cx + x + 2, dy + y + 2, str(i + 1), 10)
    for x0, y0, x1, y1 in ((cx - 75, dy - 62, cx + 75, dy - 62), (cx - 92, dy - 75, cx - 92, dy + 75)):
        line(x0, y0, x1, y1, 0.25)
        for e in ((x0, y0), (x1, y1)):
            line(e[0] - (0 if x0 != x1 else 2), e[1] - (2 if x0 != x1 else 0), e[0] + (0 if x0 != x1 else 2), e[1] + (2 if x0 != x1 else 0), 0.25)
    text(cx - 20, dy - 60.5, "150.0 mm between the end marks", 8)
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pt(W)} {pt(H)}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, at = b"%PDF-1.4\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)


def mount_solid():
    """The mount in the gripper body's frame, mm: a plate for the marker, a foot for the tape, two cheeks that square it on the block, two ribs."""
    from manifold3d import CrossSection, Manifold

    def box(x, y, z):
        return Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])

    foot = (FOOT_X - WALL, FOOT_X)
    m = box(PLATE_X, (-28, 28), (PLATE_TOP - WALL, PLATE_TOP)) + box(foot, (-19.1, 19.1), (-40, PLATE_TOP))
    for s in (-1, 1):
        m += box((foot[0], -25.0), tuple(sorted((s * 16.6, s * 19.1))), (-36, PLATE_TOP))
        rib = CrossSection([[[foot[0], PLATE_TOP - WALL], [foot[0], -38.0], [foot[0] - 40.0, PLATE_TOP - WALL]]]).extrude(2.5)
        m += rib.rotate([90, 0, 0]).translate([0, s * 13 + 1.25, 0])
    return m


def write_mount(path):
    """The STL, turned as it is printed: the marker's face on the bed, the foot standing up, no supports."""
    import trimesh
    t = mount_solid().rotate([180, 0, 0]).translate([-(PLATE_X[0] - 25.0) / 2, 0, PLATE_TOP]).to_mesh()
    mesh = trimesh.Trimesh(t.vert_properties[:, :3], t.tri_verts)
    if not mesh.is_watertight or mesh.body_count != 1:
        raise RuntimeError("the mount is not one closed solid")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mesh.export(path)
    return mesh


# =====================================================================================================================
# Seeing the markers

_detector = None


def whole(rgb, uv):
    """Is the white border in view all the way round? OpenCV reads a marker with one corner behind the hand and puts that corner
    3 or 4 px off (seen in the stand-in: 14 mm of false hand error). The border half a cell outside the square must be one even white."""
    import cv2
    k = 7.0 / 6.0                                                        # half a cell outside a square of six cells
    ring = np.array([[-k, a] for a in np.linspace(-k, k, 15)] + [[k, a] for a in np.linspace(-k, k, 15)] + [[a, -k] for a in np.linspace(-k, k, 15)] + [[a, k] for a in np.linspace(-k, k, 15)])
    H = cv2.getPerspectiveTransform(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32), uv.astype(np.float32))
    at = cv2.perspectiveTransform(ring[None].astype(np.float32), H)[0]
    if at.min() < 1 or at[:, 0].max() > rgb.shape[1] - 2 or at[:, 1].max() > rgb.shape[0] - 2:
        return False
    got = cv2.remap(cv2.GaussianBlur(rgb, (0, 0), 0.8), at[None, :, 0], at[None, :, 1], cv2.INTER_LINEAR)[0].astype(float)
    mid = np.median(got, 0)
    return bool((np.abs(got - mid).max(1) < 0.22 * mid.max()).all())


def detect(rgb):
    """{marker id: its four corners in the picture (4 x 2, px; a pixel's middle is a whole number, OpenCV's way)}. Partly covered markers are left out."""
    import cv2
    global _detector
    if _detector is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize, p.relativeCornerRefinmentWinSize = 4, 0.4
        p.cornerRefinementMaxIterations, p.cornerRefinementMinAccuracy = 60, 0.005
        _detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    corners, ids, _ = _detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}
    ids = [int(i) for i in np.ravel(ids)]
    got = {i: np.asarray(c, float).reshape(4, 2) for i, c in zip(ids, corners) if ids.count(i) == 1}      # the same marker twice (the spare left in view): neither is trusted
    return {i: uv for i, uv in got.items() if whole(rgb, uv)}


def observe(cam, frames=FRAMES):
    """Several pictures of a still scene: {id: dict(uv: mean corners, wander: px, seen: share of pictures, depth_m)}. The pictures are dropped here."""
    for _ in range(3):                                                   # pictures taken before the arm stopped are still in the camera's queue
        cam.frame()
    got, depth_at = {}, {}
    for _ in range(frames):
        rgb, depth = cam.frame()
        for i, uv in detect(rgb).items():
            got.setdefault(i, []).append(uv)
            if depth is not None:
                u, v = np.round(uv.mean(0)).astype(int)
                patch = depth[max(0, v - 6):v + 7, max(0, u - 6):u + 7]
                if (patch > 0).mean() > 0.5:
                    depth_at.setdefault(i, []).append(float(np.median(patch[patch > 0])))
    out = {}
    for i, u in got.items():
        u = np.array(u)
        if len(u) < 0.6 * frames:
            continue
        mid = np.median(u, axis=0)
        near = np.abs(u - mid).max((1, 2)) < 1.5                         # one misread picture must not pull the mean
        if near.sum() < 0.5 * frames:
            continue
        out[i] = dict(uv=u[near].mean(0), wander=float(u[near].std(0).max()), seen=len(u) / frames, depth_m=float(np.median(depth_at[i])) if i in depth_at else None)
    return out


# =====================================================================================================================
# The model: from the unknowns to the corners' places in the picture

class Rig:
    """theta, 22 numbers: camera turn (3) and place (3), joint zeros (5), marker turn (3) and place (3) on the hand, desk marker x, y, yaw, dz (4),
    and how far (px) the black squares' edges are seen outside their true place (light spreading, ink, the corner finder): it makes every marker look nearer or further."""
    N = 22
    CAM, ZERO, MARK_R, MARK_T, DESK, EDGE = slice(0, 6), slice(6, 11), slice(11, 14), slice(14, 17), slice(17, 21), 21
    NAMES = ["camera turn x", "camera turn y", "camera turn z", "camera x", "camera y", "camera z"] + [j.replace("_", " ") + " zero" for j in JOINTS[:5]] + \
            ["marker tilt x", "marker tilt y", "marker turn", "marker x", "marker y", "marker z (along the hand)", "desk marker x", "desk marker y", "desk marker yaw", "desk height", "edge spread"]
    SCALE = np.concatenate([np.full(3, 0.2), np.full(3, 0.2), np.full(5, SIG_ZERO), SIG_MARK_R, SIG_MARK_T, [0.2, 0.2, 1.0, SIG_DESK_Z, SIG_EDGE]])
    HELD = np.r_[7:17, 20, 21]                                       # the unknowns with an expectation of their own (a prior)

    def __init__(self, K, T0, limits=None, hand_side=HAND_SIDE, desk_side=DESK_SIDE):
        self.K, self.T0, self.arm = np.asarray(K, float), np.asarray(T0, float), ArmModel(limits=limits)
        self.hand_sq, self.desk_sq = square(hand_side), square(desk_side)

    def camera(self, th):
        return T_of(rodrigues(th[0:3]) @ self.T0[:3, :3], self.T0[:3, 3] + th[3:6])

    def hand(self, q):
        """The gripper body's pose in the arm's frame for five joint angles."""
        self.arm._set(q[:5])
        return self.arm.d.xmat[self.arm.body].reshape(3, 3).copy(), self.arm.d.xpos[self.arm.body].copy()

    def on_hand(self, th, pts):
        """Points of the marker's frame, in the gripper body's frame."""
        return pts @ (HAND_MARKER_R @ rodrigues(th[self.MARK_R])).T + HAND_MARKER_AT + th[self.MARK_T]

    def see(self, T, p):
        c = (p - T[:3, 3]) @ T[:3, :3]
        return np.stack([self.K[0, 0] * c[:, 0] / c[:, 2] + self.K[0, 2], self.K[1, 1] * c[:, 1] / c[:, 2] + self.K[1, 2]], 1)

    @staticmethod
    def edges(uv, b):
        """The corners with each side of the square moved b pixels outwards."""
        a, c = uv - np.roll(uv, 1, 0), uv - np.roll(uv, -1, 0)
        return uv + b * (a / np.linalg.norm(a, axis=1, keepdims=True) + c / np.linalg.norm(c, axis=1, keepdims=True))

    def hand_uv(self, th, q, shift=0.0):
        R, p = self.hand(q[:5] + th[self.ZERO])
        return self.edges(self.see(self.camera(th), self.on_hand(th, self.hand_sq) @ R.T + p + shift), th[self.EDGE])

    def desk_pts(self, th, pts):
        x, y, yaw, dz = th[self.DESK]
        c, s = np.cos(yaw), np.sin(yaw)
        return pts @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T + [x, y, DESK_Z + 0.0001 + dz]

    def desk_uv(self, th):
        return self.edges(self.see(self.camera(th), self.desk_pts(th, self.desk_sq)), th[self.EDGE])

    def jac(self, f, th, cols):
        """d f / d (theta / SCALE), for the named columns."""
        out, base = np.zeros((np.size(f(th)), self.N)), np.asarray(th, float)
        for k in cols:
            h = 1e-4 * self.SCALE[k]
            a, b = base.copy(), base.copy()
            a[k] += h
            b[k] -= h
            out[:, k] = (np.ravel(f(a)) - np.ravel(f(b))) / 2e-4
        return out

    def whitener(self, th, q):
        """8 x 8: turns a pose's corner errors into numbers of size one, given the corners' noise and the joints' play."""
        J = self.jac(lambda t: self.hand_uv(t, q), th, range(6, 11))[:, 6:11] * (JOINT_RAD / SIG_ZERO)
        return np.linalg.inv(np.linalg.cholesky(PX ** 2 * np.eye(8) + J @ J.T))

    def tip(self, th, q):
        return self.arm.point(np.asarray(q)[:5] + th[self.ZERO], "tip")


def first_look(poses, K, limits, hand_side=HAND_SIDE):
    """A first camera pose and first zeros, from each picture alone: the marker's pose (OpenCV), then the jaw tip it implies,
    then desk_calibrate.solve() on those tips as if each had been clicked."""
    import cv2
    arm, rig = ArmModel(limits=limits), Rig(K, np.eye(4), limits, hand_side)
    seen, middles, model_R = [], [], []
    for p in poses:
        _, rv, tv, _ = cv2.solvePnPGeneric(rig.hand_sq.astype(np.float32), np.asarray(p["uv"], np.float32), rig.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        seen.append([(rodrigues(np.ravel(r)), np.ravel(t).astype(float)) for r, t in zip(rv, tv)])
        R, t = rig.hand(arm.to_rad(p["counts"]))
        middles.append(R @ HAND_MARKER_AT + t)
        model_R.append(R @ HAND_MARKER_R)
    T0, _ = locate.fit_rigid(np.array([s[0][1] for s in seen]), np.array(middles))
    tips = []
    for s, Rm in zip(seen, model_R):                                     # a flat square seen small has two likely tilts: the one the arm agrees with
        R, t = max(s, key=lambda c: np.trace((T0[:3, :3] @ c[0]).T @ Rm))
        tips.append(t + R @ HAND_MARKER_R.T @ (arm.tip_local - HAND_MARKER_AT))
    got = desk_calibrate.solve(np.array(tips), [p["counts"] for p in poses], limits, fit_offsets=len(poses) >= 6)
    return got["T_arm_cam"], got["offsets"][:5]


def fit(poses, K, limits=None, desk=None, zeros=True, sides=(HAND_SIDE, DESK_SIDE), start=None, drop=True):
    """poses: [dict(counts {joint: counts}, uv 4 x 2)]. desk: the desk marker's corners, or None. zeros=False: the camera and the marker only.
    Returns dict(rig, th, cov (of theta / SCALE), used (bool per pose), misfit (per pose, 1 = as expected), rms_px)."""
    from scipy.optimize import least_squares
    T0, z0 = start if start is not None else first_look(poses, K, limits, sides[0])
    rig = Rig(K, T0, limits, *sides)
    Q = [rig.arm.to_rad(p["counts"]) for p in poses]
    UV = [np.asarray(p["uv"], float) for p in poses]
    th0 = np.zeros(rig.N)
    free = list(range(6)) + ([7, 8, 9, 10] if zeros else []) + list(range(11, 17)) + [21]
    if zeros:
        th0[7:11] = z0[1:5]
    if desk is not None:
        th0[17:19] = _on_desk(rig, T0, np.asarray(desk).mean(0))[:2]
        a, b = _on_desk(rig, T0, desk[0]), _on_desk(rig, T0, desk[1])
        th0[19] = np.arctan2(b[1] - a[1], b[0] - a[0])
        free += [17, 18, 19, 20]
    free = np.array(free)
    held = np.array([k for k in rig.HELD if k in free])
    L = [rig.whitener(th0, q) for q in Q]
    used = np.ones(len(poses), bool)

    def full(z):
        th = th0.copy()
        th[free] = z * rig.SCALE[free]
        return th

    def res(z, robust=False):
        th = full(z)
        r = [L[i] @ np.ravel(rig.hand_uv(th, Q[i]) - UV[i]) for i in range(len(Q)) if used[i]]
        if desk is not None:
            r.append(np.ravel(rig.desk_uv(th) - desk) / PX)
        return np.concatenate(r + [th[held] / rig.SCALE[held]])

    z = least_squares(res, th0[free] / rig.SCALE[free], loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=60).x
    for _ in range(3):
        L = [rig.whitener(full(z), q) for q in Q]
        sol = least_squares(res, z, x_scale="jac", max_nfev=60)
        z = sol.x
        misfit = np.array([np.sqrt(np.mean((L[i] @ np.ravel(rig.hand_uv(full(z), Q[i]) - UV[i])) ** 2)) for i in range(len(Q))])
        bad = used & (misfit > max(2.5, 4.0 * np.median(misfit[used])))
        if not drop or not bad.any() or used.sum() - 1 < max(6, 0.75 * len(poses)):
            break
        used[int(np.argmax(np.where(bad, misfit, 0)))] = False           # the worst one only: a bad pose makes its neighbours look bad too
    data = 8 * int(used.sum()) + (8 if desk is not None else 0)
    worse = max(1.0, float(np.sum(sol.fun[:data] ** 2)) / max(1, data + len(held) - len(free)))
    cov = np.zeros((rig.N, rig.N))
    cov[np.ix_(free, free)] = np.linalg.inv(sol.jac.T @ sol.jac) * worse
    th = full(z)
    px = np.array([np.sqrt(np.mean(np.sum((rig.hand_uv(th, q) - uv) ** 2, 1))) for q, uv in zip(Q, UV)])
    return dict(rig=rig, th=th, cov=cov, used=used, misfit=misfit, px=px, noise_factor=np.sqrt(worse), Q=Q, UV=UV, desk=desk, free=free)


def _on_desk(rig, T, uv):
    """Where the line of sight through a pixel meets the desk."""
    d = T[:3, :3] @ np.array([(uv[0] - rig.K[0, 2]) / rig.K[0, 0], (uv[1] - rig.K[1, 2]) / rig.K[1, 1], 1.0])
    return T[:3, 3] + d * (DESK_Z - T[2, 3]) / d[2]


def hand_error(rig, th, q, uv):
    """How far (m, arm frame) the marker is seen from where the model puts it: the shift that lays the model's square on the corners."""
    s = np.zeros(3)
    for _ in range(4):
        base = rig.hand_uv(th, q, s)
        J = np.stack([np.ravel(rig.hand_uv(th, q, s + 1e-5 * e) - base) / 1e-5 for e in np.eye(3)], 1)
        s = s + np.linalg.lstsq(J, np.ravel(uv - base), rcond=None)[0]
    return s


def out_side_up(p, v):
    """A vector at place p of the arm's frame as (away from the base, to its left, up)."""
    r = np.hypot(p[0], p[1])
    e = np.array([p[0], p[1]]) / r
    return np.array([v[0] * e[0] + v[1] * e[1], -v[0] * e[1] + v[1] * e[0], v[2]])


def held_out(poses, K, limits, desk, sides, start, zeros=True, folds=4):
    """Each pose's hand error (N x 3, m) by a fit that never saw it."""
    N, e = len(poses), np.full((len(poses), 3), np.nan)
    for k in range(folds):
        test = np.arange(N) % folds == k
        if not test.any():
            continue
        f = fit([p for p, t in zip(poses, test) if not t], K, limits, desk, zeros, sides, start)
        for i in np.flatnonzero(test):
            e[i] = hand_error(f["rig"], f["th"], f["rig"].arm.to_rad(poses[i]["counts"]), np.asarray(poses[i]["uv"], float))
    return e


# =====================================================================================================================
# What the measured poses can and cannot tell apart

def information(f):
    """The poses' own information on all the unknowns (no expectations but the desk's height and the edges' spread), in units of SCALE."""
    rig, th = f["rig"], f["th"]
    H = np.zeros((rig.N, rig.N))
    for q, use in zip(f["Q"], f["used"]):
        if use:
            J = rig.whitener(th, q) @ rig.jac(lambda t, q=q: rig.hand_uv(t, q), th, list(range(17)) + [21])
            H += J.T @ J
    if f["desk"] is not None:
        J = rig.jac(rig.desk_uv, th, list(range(6)) + [17, 18, 19, 20, 21]) / PX
        H += J.T @ J
        H[20, 20] += 1.0
    H[21, 21] += 1.0
    return H


def spread(H, cols, k):
    """How well unknown k is found (one standard deviation, in its own unit) when the unknowns `cols` are all open."""
    cols = np.array(sorted(set(cols) | {k}))
    A = H[np.ix_(cols, cols)] + 1e-8 * np.eye(len(cols))                 # 1e-8: an unknown nothing fixes comes out as very large, not as an error
    return float(np.sqrt(np.linalg.inv(A)[list(cols).index(k), list(cols).index(k)]) * Rig.SCALE[k])


def told_apart(f):
    """[dict(unknown, alone, limit, with_, cannot (bool), exact (bool))] for the joint zeros and the marker's place."""
    H = information(f)
    desk = ([17, 18, 19, 20] if f["desk"] is not None else []) + [21]
    groups = dict(camera=list(range(6)), zeros=list(range(6, 11)), marker=list(range(11, 17)))
    say = dict(camera="the camera's pose", zeros="the other joints' zeros", marker="the marker's own place on the hand")
    # Pan with the camera, and roll with the marker's turn, never come apart: while the rest is judged, one of each pair is held.
    base = [k for g in groups.values() for k in g if k not in (6, 10)] + desk
    rows = []
    for k in range(6, 17):
        limit = WEAK_ZERO if k < 11 else WEAK_MARK_R[()] if k < 14 else WEAK_MARK_T
        cols = base + ([k] if k in (6, 10) else []) + ([10] if k == 13 else [])
        alone, partners = spread(H, cols, k), []
        if alone > limit:
            for g, members in groups.items():
                if spread(H, [c for c in cols if c not in members or c == k], k) < min(limit, alone / 2):
                    partners.append(say[g])
        rows.append(dict(k=k, unknown=Rig.NAMES[k], alone=alone, limit=float(limit), cannot=alone > limit, exact=k in (6, 10, 13), with_=partners))
    return rows


def pick_poses(rig, th, n=9):
    """The hand straight down at box height over the pick-up band: where an error of the hand costs a grasp."""
    arm = ArmModel(offsets=np.r_[th[Rig.ZERO], 0.0], limits=rig.arm.limits)
    out = []
    for r in (0.19, 0.2125, 0.235):
        for a in np.radians([-25.0, 0.0, 25.0]):
            q, e, er = arm.ik([r * np.cos(a), r * np.sin(a), 0.03], grasp="top", iters=150)
            if e < 0.004 and er < 0.1:
                out.append(q - th[Rig.ZERO])                             # as the servos read it
    return out[:n]


def tip_spread(f):
    """One standard deviation (m) of the jaw tip against what the camera sees, over the pick-up band: worst pose, by out / side / up."""
    rig, th, worst = f["rig"], f["th"], np.zeros(3)
    for q in pick_poses(rig, th):
        T, p = rig.camera(th), rig.tip(th, q)
        R = T[:3, :3]

        def seen(t):                                                      # the tip as the camera would see it, turned into the arm's axes
            Tt = rig.camera(t)
            return R @ (Tt[:3, :3].T @ (rig.tip(t, q) - Tt[:3, 3]))
        J = rig.jac(seen, th, f["free"])
        r = np.hypot(p[0], p[1])
        c, s = p[0] / r, p[1] / r
        J = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ J
        worst = np.maximum(worst, np.sqrt(np.diag(J @ f["cov"] @ J.T)))
    return worst


def misses(f, T_other, zeros_other):
    """Driven by another calibration, how far (m; out, side, up) does the jaw tip end from where the camera saw the target, over the pick-up band?"""
    rig, th, out = f["rig"], f["th"], []
    T = rig.camera(th)
    for q in pick_poses(rig, th):
        really = rig.tip(th, q)
        thought = rig.arm.point(np.asarray(q)[:5] + zeros_other[:5], "tip")
        target = locate.apply(T @ np.linalg.inv(T_other), thought)        # the thing it aimed at, where it really is
        out.append(out_side_up(target, really - target))
    return np.array(out)


# =====================================================================================================================
# The report

def analyse(data, compare=None, quiet=False):
    """Fit, held-out check, what cannot be told apart, verdict. data: what measure() keeps. Returns (summary, the fit)."""
    poses, K, sides = data["poses"], np.array(data["K"]), tuple(data["sides"])
    limits = {j: tuple(v) for j, v in data["limits"].items()} if data.get("limits") else None
    desk = np.array(data["desk"]) if data.get("desk") is not None else None
    if len(poses) < 8:
        raise SystemExit(f"{len(poses)} poses: eight at the very least, twenty or more for a result worth trusting.")
    f = fit(poses, K, limits, desk, True, sides)
    rig, th = f["rig"], f["th"]
    start = (rig.camera(th), th[Rig.ZERO])
    ok = f["used"]
    good = [p for p, u in zip(poses, ok) if u]                           # a pose thrown out as a mistake is not held out either; it is named in the report
    plain = fit(good, K, limits, desk, False, sides, start)
    e_fit = np.array([hand_error(rig, th, q, uv) for q, uv in zip(f["Q"], f["UV"])])
    held = np.full((len(poses), 3), np.nan)
    held0 = held.copy()
    held[ok] = held_out(good, K, limits, desk, sides, start)
    held0[ok] = held_out(good, K, limits, desk, sides, start, zeros=False)
    apart, tip = told_apart(f), tip_spread(f)
    size = lambda e: np.linalg.norm(e, axis=1)                           # noqa: E731
    h, h0 = 1000 * size(held[ok]), 1000 * size(held0[ok])
    rows = []
    for i, q in enumerate(f["Q"]):
        qt = q[:5] + th[Rig.ZERO]
        g, ax = rig.arm.point(qt), rig.arm.hand_axes(qt)
        rows.append(dict(pose=i + 1, reach_mm=round(1000 * float(np.hypot(g[0], g[1]))), angle_deg=round(float(np.degrees(np.arctan2(g[1], g[0])))), height_mm=round(1000 * float(g[2] - DESK_Z)),
                         lean_deg=round(float(np.degrees(np.arccos(np.clip(-ax[2, 0], -1, 1))))), roll_deg=round(float(np.degrees(qt[4]))), px=round(float(f["px"][i]), 2),
                         zeros_ignored_mm=[round(1000 * float(v), 1) for v in out_side_up(g, held0[i])] if ok[i] else None,
                         held_out_mm=[round(1000 * float(v), 1) for v in out_side_up(g, held[i])] if ok[i] else None,
                         fitted_mm=[round(1000 * float(v), 1) for v in out_side_up(g, e_fit[i])], thrown_out=not bool(ok[i])))
    sig = np.sqrt(np.diag(f["cov"])) * Rig.SCALE
    near = np.array([r["lean_deg"] < 18 for r in rows])[ok]
    like_grasp = dict(poses=int(near.sum()), rms=round(float(np.sqrt(np.mean(h[near] ** 2))), 2), without_zeros=round(float(np.sqrt(np.mean(h0[near] ** 2))), 2)) if near.any() else None
    cannot = [a for a in apart if a["cannot"] and not a["exact"]]
    why = []
    if ok.sum() < LEAST_POSES:
        why.append(f"only {int(ok.sum())} poses")
    if np.sqrt(np.mean(h ** 2)) > GOOD_HELD_MM:
        why.append(f"poses the fit never saw are {np.sqrt(np.mean(h ** 2)):.1f} mm off (rms; {GOOD_HELD_MM:.0f} allowed)")
    if np.sqrt(np.mean(h ** 2)) > 1.05 * np.sqrt(np.mean(h0 ** 2)):
        why.append("the fitted zeros make unseen poses worse, not better")
    if 1000 * tip.max() > GOOD_TIP_MM:
        why.append(f"the jaw tip over the pick-up band is known only to {1000 * tip.max():.1f} mm (one standard deviation; {GOOD_TIP_MM:.0f} allowed)")
    for name, k in (("lift", 7), ("elbow", 8), ("flex", 9)):
        if abs(th[k]) > 2 * SIG_ZERO:
            why.append(f"a {name} zero of {np.degrees(th[k]):.0f} deg is not believable: was the arm calibrated since?")
    moved = data.get("moved_px")
    if moved is not None and moved > 1.5:
        why.append(f"the desk marker moved {moved:.1f} px during the measurement: the camera or the sheet was bumped")
    again = data.get("again")
    if again is not None:                                               # the first pose measured once more at the end: has the mount crept, or the camera moved?
        e0, e1 = (hand_error(rig, th, rig.arm.to_rad(p["counts"]), np.asarray(p["uv"], float)) for p in (poses[again["pose"]], again))
        again_mm = 1000 * float(np.linalg.norm(e1 - e0))
        if again_mm > 4.0:
            why.append(f"the first pose, measured again at the end, had moved {again_mm:.1f} mm: the mount or the camera slipped")
    s = dict(poses=len(poses), thrown_out=[int(i) + 1 for i in np.flatnonzero(~ok)], usable=not why, why_not=why,
             zeros_deg={JOINTS[k - 6]: dict(found=round(float(np.degrees(th[k])), 2), give_or_take=round(float(np.degrees(sig[k])), 2)) for k in (7, 8, 9, 10)},
             marker_on_hand=dict(off_mm=[round(1000 * float(v), 1) for v in th[Rig.MARK_T]], give_or_take_mm=[round(1000 * float(v), 1) for v in sig[Rig.MARK_T]],
                                 turn_deg=[round(float(v), 1) for v in np.degrees(th[11:14])]),
             held_out_mm=dict(rms=round(float(np.sqrt(np.mean(h ** 2))), 2), median=round(float(np.median(h)), 2), worst=round(float(h.max()), 2)),
             held_out_like_a_grasp_mm=like_grasp,
             held_out_without_zeros_mm=dict(rms=round(float(np.sqrt(np.mean(h0 ** 2))), 2), median=round(float(np.median(h0)), 2), worst=round(float(h0.max()), 2)),
             jaw_tip_known_to_mm=dict(zip(("out", "side", "up"), [round(1000 * float(v), 2) for v in tip])), noise_factor=round(float(f["noise_factor"]), 2),
             edge_spread_px=round(float(th[Rig.EDGE]), 2),
             cannot_tell_apart=[dict(unknown=a["unknown"], from_=a["with_"] or ["several of the others together"], by_geometry=a["exact"]) for a in apart if a["cannot"]],
             desk_marker=desk is not None, first_pose_again_mm=round(again_mm, 1) if again is not None else None, each=rows)
    ratios = [p["depth_model"] / p["depth_m"] for p in _with_depth(f, poses) if p["used"]]
    if len(ratios) >= 5:
        s["depth_factor_at_the_marker"] = round(float(np.median(ratios)), 4)
    if compare is not None:
        T_old, arm_old, c_old = desk_calibrate.load(compare)
        m = misses(f, T_old, arm_old.offsets)
        d = 1000 * size(m)
        s["old_calibration"] = dict(file=os.path.basename(compare), made=c_old["made"], jaw_tip_misses_by_mm=dict(median=round(float(np.median(d)), 1), worst=round(float(d.max()), 1)),
                                    mean_out_side_up_mm=[round(1000 * float(v), 1) for v in m.mean(0)])
    if not quiet:
        report(s, apart, cannot)
    return s, f


def _with_depth(f, poses):
    T, th, rig = f["rig"].camera(f["th"]), f["th"], f["rig"]
    for p, q, u in zip(poses, f["Q"], f["used"]):
        if p.get("depth_m"):
            R, t = rig.hand(q[:5] + th[Rig.ZERO])
            mid = R @ rig.on_hand(th, np.zeros((1, 3)))[0] + t
            yield dict(depth_model=float(T[:3, 2] @ (mid - T[:3, 3])), depth_m=p["depth_m"], used=bool(u))


def report(s, apart, cannot):
    trio = lambda v: "    thrown out   " if v is None else f"{v[0]:5.1f} {v[1]:5.1f} {v[2]:5.1f}"          # noqa: E731
    print("\nWhere the marker is seen, less where the model puts it (mm: away from the base, to its left, up)")
    print("pose reach angle height lean roll |  one camera pose, zeros 0 |  zeros fitted, pose unseen |   px left")
    for r in s["each"]:
        print(f"{r['pose']:4d} {r['reach_mm']:5d} {r['angle_deg']:5d} {r['height_mm']:6d} {r['lean_deg']:4d} {r['roll_deg']:4d} |      {trio(r['zeros_ignored_mm'])}    |       {trio(r['held_out_mm'])}    |  {r['px']:6.2f}")
    a, b = s["held_out_without_zeros_mm"], s["held_out_mm"]
    print(f"\nOn poses the fit never saw: {a['rms']} mm rms ({a['worst']} worst) with the camera's pose alone, {b['rms']} mm rms ({b['worst']} worst) with the joint zeros too.")
    g = s["held_out_like_a_grasp_mm"]
    print(f"Of these, the {g['poses']} with the hand near straight down, as in a grasp: {g['without_zeros']} mm and {g['rms']} mm rms." if g else "None of the poses had the hand near straight down, as in a grasp.")
    print("Joint zeros: " + ", ".join(f"{j.replace('_', ' ')} {v['found']:+.2f} +/- {v['give_or_take']:.2f} deg" for j, v in s["zeros_deg"].items()))
    m = s["marker_on_hand"]
    print(f"The marker sits {m['off_mm']} mm (+/- {m['give_or_take_mm']}) from the drawing, in the hand's x, y, z.")
    if s["thrown_out"]:
        print(f"Thrown out as mistakes (the arm moved, or a misread marker): pose {', '.join(map(str, s['thrown_out']))}.")
    if s["first_pose_again_mm"] is not None:
        print(f"The first pose, measured again at the end: {s['first_pose_again_mm']} mm from the first time.")
    r = s["zeros_deg"]["wrist_roll"]
    print("\nCannot be told apart by any poses:")
    print("  the shoulder pan's zero and the camera's turn about the pan axis: kept in the camera's pose, nothing is lost by it;")
    print(f"  the wrist roll's zero and the marker's turn on the hand: split by trusting the mount's seat; a mount or card put on crooked goes straight into the {r['found']:+.2f} deg given for the roll (--no-roll saves 0 instead).")
    if cannot:
        print("Cannot be told apart by THESE poses:")
        for c in cannot:
            unit = f"{1000 * c['alone']:.1f} mm" if c["k"] >= 14 else f"{np.degrees(c['alone']):.1f} deg"
            print(f"  {c['unknown']} (found only to {unit if c['alone'] < 1 else 'nothing'} from the poses) from {' or '.join(c['with_']) or 'several of the others together'}")
        print("  What is given for these leans on the mount's drawing and on zeros being near 0. Poses with other wrist rolls, other leans of the hand and other reaches tell them apart"
              + ("." if s["desk_marker"] else "; so does the desk marker in view."))
    else:
        print("Everything else was told apart by these poses.")
    t = s["jaw_tip_known_to_mm"]
    print(f"\nOver the pick-up band the jaw tip is now known to {t['out']} / {t['side']} / {t['up']} mm (out / side / up, one standard deviation, jaws as drawn).")
    if "depth_factor_at_the_marker" in s:
        print(f"The camera's depth at the marker needs a factor of {s['depth_factor_at_the_marker']} to agree with the fit.")
    if "old_calibration" in s:
        o = s["old_calibration"]
        print(f"With the calibration of {o['made']} ({o['file']}) the jaw tip ends {o['jaw_tip_misses_by_mm']['median']} mm (median; {o['jaw_tip_misses_by_mm']['worst']} worst) from its target "
              f"over the band; mean out / side / up {o['mean_out_side_up_mm']} mm.")
    print("USABLE." if s["usable"] else "NOT USABLE: " + "; ".join(s["why_not"]) + ".")


def save(s, f, data, path, no_roll=False):
    """The result in desk_calibrate.py's own format, so desk_calibrate.load(), desk_panel.py and desk_reach.py read it as it is."""
    rig, th = f["rig"], f["th"]
    T, off = rig.camera(th), np.r_[th[Rig.ZERO], 0.0]
    if no_roll:
        off[ROLL] = 0.0
    mid = [(R @ rig.on_hand(th, np.zeros((1, 3)))[0] + t) for R, t in (rig.hand(q[:5] + th[Rig.ZERO]) for q in f["Q"])]
    use = f["used"]
    each = lambda key: np.array([np.linalg.norm(r[key]) / 1000 for r in s["each"] if not r["thrown_out"]])        # noqa: E731
    res = dict(T_arm_cam=T, offsets=off, left=each("held_out_mm"), left_rigid_only=each("zeros_ignored_mm"), tips_arm=np.array([[0.0, 0.0, DESK_Z]]))
    poses = [p for p, u in zip(data["poses"], use) if u]
    out = desk_calibrate.save(res, [p["counts"] for p in poses], [locate.apply(np.linalg.inv(T), m) for m, u in zip(mid, use) if u],
                              [[round(float(v), 2) for v in np.mean(p["uv"], 0)] for p in poses], np.array(data["K"]), data.get("limits"), path)
    out["what"] = "perception/hand_marker.py: the camera's pose in the arm's base frame and the arm's joint zero errors, from a marker on the hand"
    out["left_over_mm"]["measured"] = "each pose's marker by a fit that never saw that pose (held out), all three directions"
    out["left_over_mm"].pop("depth_at_each_click_off_by", None)
    out["stand_in"] = bool(data.get("stand_in"))
    out["hand_marker"] = dict({k: v for k, v in s.items()}, desk_marker_at=[float(v) for v in th[Rig.DESK]] if f["desk"] is not None else None, roll_zero_saved=not no_roll, printed_mm=round(150.0 * data["sides"][1] / DESK_SIDE, 2))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


# =====================================================================================================================
# Where to put the hand: poses that tell the unknowns apart, that the camera can see, and that touch nothing

class Scene:
    """The arm with the mount on its hand, the desk, and (for the stand-in) the printed markers and a camera."""

    def __init__(self, T_cam=None, paint=False, desk_at=(0.20, -0.20, 0.3)):
        import mujoco
        self.mj = mujoco
        A = mujoco.mjtGeom.mjGEOM_BOX
        spec = mujoco.MjSpec.from_file(os.path.join(ASSETS, "so101_new_calib.xml"))
        spec.meshdir = ASSETS
        off = dict(contype=0, conaffinity=0)
        hand, w = spec.body("gripper"), spec.worldbody
        for i, b in enumerate(MOUNT_BOXES):
            b = np.array(b) / 1000.0
            hand.add_geom(name=f"mount{i}", type=A, size=list((b[:, 1] - b[:, 0]) / 2), pos=list(b.mean(1)), rgba=[0.3, 0.3, 0.32, 1.0 if i < 1 or not paint else 0.0], **off)
        w.add_geom(name="desk", type=A, size=[0.6, 0.6, 0.01], pos=[0.2, 0, DESK_Z - 0.01], rgba=[0.75, 0.74, 0.72, 1], **off)
        self.paint = paint
        if paint:                                                         # the markers, cell by cell; where they REALLY sit is set with place_marker()
            g = spec.visual.global_
            g.offwidth, g.offheight = 2048, 1536
            spec.visual.quality.offsamples = 8
            spec.visual.map.znear = 0.01
            spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [0.45] * 3, [0.35] * 3, [0, 0, 0]
            w.add_light(pos=[0.6, -0.8, 1.6], dir=[-0.25, 0.4, -1.0], diffuse=[0.4] * 3, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False)
            card = w.add_body(name="card", mocap=True)
            sheet = w.add_body(name="sheet", mocap=True, pos=[desk_at[0], desk_at[1], DESK_Z + 0.0001], quat=[np.cos(desk_at[2] / 2), 0, 0, np.sin(desk_at[2] / 2)])
            for body, side, border, mid in ((card, HAND_SIDE, CARD, HAND_ID), (sheet, DESK_SIDE, DESK_SIDE + 0.03, DESK_ID)):
                body.add_geom(type=A, size=[border / 2, border / 2, 0.0001], pos=[0, 0, -0.0002], rgba=[0.97, 0.97, 0.97, 1], **off)
                bits, c = marker_bits(mid), side / 6
                for r in range(6):
                    for k in range(6):
                        if not bits[r, k]:
                            body.add_geom(type=A, size=[c / 2, c / 2, 0.0001], pos=[(k - 2.5) * c, (2.5 - r) * c, 0], rgba=[0.05, 0.05, 0.05, 1], **off)
            cam = w.add_body(name="cam", mocap=True)
            cam.add_camera(name="cam", fovy=54.0)
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        self.adr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        shown = [g for g in range(m.ngeom) if m.geom_group[g] != 3]
        where = lambda g: m.body(m.geom_bodyid[g]).name                    # noqa: E731
        self.mount = [m.geom(f"mount{i}").id for i in range(len(MOUNT_BOXES))]
        self.low = [g for g in shown if where(g) in ("gripper", "moving_jaw_so101_v1", "wrist", "lower_arm") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH] + self.mount
        fixed = [g for g in shown if where(g) in ("base", "shoulder", "upper_arm")]
        tool = [g for g in self.low if where(g) in ("gripper", "moving_jaw_so101_v1")]
        self.pairs = [(a, b) for a in tool for b in fixed] + [(a, b) for a in self.mount for b in shown if where(b) == "lower_arm"]
        self.desk = m.geom("desk").id
        self.see_from(T_cam)

    def see_from(self, T_cam):
        self.T = None if T_cam is None else np.asarray(T_cam, float)

    def set(self, q):
        self.d.qpos[self.adr[:len(q)]] = q
        self.mj.mj_kinematics(self.m, self.d)

    def room(self, q, over_desk):
        """None if the arm at these (believed) angles keeps `over_desk` metres above the desk and 8 mm from itself; else what is in the way."""
        self.set(q)
        gap = lambda a, b, far: self.mj.mj_geomDistance(self.m, self.d, a, b, far, None)         # noqa: E731
        for g in self.low:
            if gap(g, self.desk, over_desk + 0.01) < over_desk:
                return "the hand would come too near the desk"
        for a, b in self.pairs:
            if gap(a, b, 0.02) < 0.008:
                return "the hand or its marker would touch the arm"
        return None

    def way(self, q0, q1, over_desk, deg=3.0):
        """The same along the move from q0 to q1 as the arm program makes it: every joint at the one speed limit, each stopping when it is there."""
        q, q1, step = np.array(q0, float), np.asarray(q1, float), np.radians(deg)
        while True:
            q = q + np.clip(q1 - q, -step, step)
            bad = self.room(q, over_desk)
            if bad:
                return bad
            if np.abs(q1 - q).max() < 1e-6:
                return None

    def visible(self, K, size, margin=25, steep=np.radians(62.0)):
        """Can the camera read the hand's marker with the arm as it is set? All corners in the picture, not too slanted, nothing in between."""
        b = self.m.body("gripper").id
        R, p = self.d.xmat[b].reshape(3, 3), self.d.xpos[b]
        pts = np.vstack([square(CARD), np.zeros((1, 3))]) @ HAND_MARKER_R.T + HAND_MARKER_AT
        pts, n = pts @ R.T + p, R @ HAND_MARKER_R[:, 2]
        c = (pts - self.T[:3, 3]) @ self.T[:3, :3]
        if (c[:, 2] < 0.2).any():
            return False
        u, v = K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
        if u.min() < margin or v.min() < margin or u.max() > size[0] - margin or v.max() > size[1] - margin:
            return False
        back = self.T[:3, 3] - pts[4]
        if n @ back < np.cos(steep) * np.linalg.norm(back):
            return False
        hit = np.zeros(1, np.int32)
        for x in pts:
            d = x + 0.002 * n - self.T[:3, 3]
            far = np.linalg.norm(d)
            t = self.mj.mj_ray(self.m, self.d, self.T[:3, 3], d / far, None, 1, -1, hit, None)
            if 0 <= t < far - 0.001:
                return False
        return True


def candidates(model, scene, K, size, rng, over_desk, jaws, want=260):
    """Random hand poses over the pick-up band, as joint angles in the model's own reading of the servos (zeros included)."""
    lim = np.array([model.limits[j] for j in JOINTS[:5]], float)
    lo = np.maximum(model.to_rad(np.r_[lim[:, 0], model.limits["gripper"][0]])[:5], model.range[:5, 0]) + 0.07       # 4 deg inside every calibrated end
    hi = np.minimum(model.to_rad(np.r_[lim[:, 1], model.limits["gripper"][0]])[:5], model.range[:5, 1]) - 0.07
    out = []
    for _ in range(60000):
        lift, elbow = rng.uniform(lo[1], hi[1]), rng.uniform(lo[2], hi[2])
        lean = rng.uniform(-BAND["tilt"], BAND["tilt"])
        q = np.array([rng.uniform(-BAND["ang"], BAND["ang"]), lift, elbow, np.pi / 2 + lean - lift - elbow, rng.uniform(-BAND["roll"], BAND["roll"])])
        if (q < lo).any() or (q > hi).any():
            continue
        g = model.point(q)
        r = np.hypot(g[0], g[1])
        if not (BAND["r"][0] < r < BAND["r"][1] and abs(np.arctan2(g[1], g[0])) < BAND["ang"] and BAND["z"][0] < g[2] < BAND["z"][1] and g[0] > 0):
            continue
        q = np.r_[q, jaws]
        if scene.room(q, over_desk) is None and scene.visible(K, size):
            out.append(q)
            if len(out) >= want:
                break
    return out


def choose(cands, n, K, T_cam, model, sofar=(), near=None):
    """n poses: a third like a grasp, the rest those that together say most about all the unknowns (greedy, on the determinant of the information); in an order with short moves."""
    rig = Rig(K, T_cam, model.limits)
    th = np.zeros(rig.N)                                                 # the candidates' angles already hold the zeros
    keep = np.r_[0:6, 7:10, 11:17]                                       # pan and roll left out: nothing tells them apart
    prior = np.eye(17)
    prior[range(6), range(6)] = 1e-3

    def info(q):
        J = rig.whitener(th, q) @ rig.jac(lambda t: rig.hand_uv(t, q), th, range(17))
        return (J.T @ J)[:17, :17]

    H = prior + sum((info(q) for q in sofar), np.zeros((17, 17)))
    I, picked = np.array([info(q) for q in cands]), []
    leans = np.array([abs(q[1] + q[2] + q[3] - np.pi / 2) for q in cands])
    like, want = np.flatnonzero(leans < np.radians(15.0)), min(n, len(cands))
    F = np.array([[q[0] / 0.6, model.point(q)[2] / 0.07, np.hypot(*model.point(q)[:2]) / 0.06, q[4] / 1.5] for q in cands])
    for _ in range(min(want // 3, len(like))):                           # a third of them as a grasp has it, hand near straight down, spread out: what the held-out error is worth hangs on these
        far = np.min([np.linalg.norm(F[like] - F[k], axis=1) for k in picked], 0) if picked else -np.linalg.norm(F[like] - F[like].mean(0), axis=1)
        k = int(like[np.argmax(far)])
        if k not in picked:
            picked.append(k)
            H = H + I[k]
    while len(picked) < want:
        gain = np.linalg.slogdet((H + I)[:, keep][:, :, keep])[1]
        gain[picked] = -np.inf
        k = int(np.argmax(gain))
        picked.append(k)
        H = H + I[k]
    left, order, at = [cands[k] for k in picked], [], near
    while left:
        k = 0 if at is None else int(np.argmin([np.abs(q[:5] - at[:5]).max() for q in left]))
        at = left.pop(k)
        order.append(at)
    return order


def assumed_camera(pos, look=(0.21, 0.0, 0.05)):
    """arm <- optical frame of a camera at pos looking at a point of the pick-up band, the picture's top away from the arm's base."""
    pos, z = np.asarray(pos, float), np.asarray(look, float) - np.asarray(pos, float)
    z /= np.linalg.norm(z)
    up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.8 else np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return T_of(np.stack([x, np.cross(z, x), z], 1), pos)


# =====================================================================================================================
# Measuring

class Bench:
    """The arm and the camera, real or stand-in, and what has been measured so far."""

    def __init__(self, arm, cam, a):
        self.arm, self.cam, self.a = arm, cam, a
        self.K, self.size = np.asarray(cam.K, float), tuple(getattr(cam, "size", (1024, 768)))
        self.limits = {j: tuple(int(x) for x in v) for j, v in arm.limits.items()}
        self.poses, self.desk_seen, self.again = [], [], None

    def shoot(self):
        """One measurement of a still arm: (dict(counts, uv, ...), None) or (None, why not)."""
        s0 = self.arm.state()["pos"]
        time.sleep(0.3)
        s1 = self.arm.state()["pos"]
        if max(abs(s1[j] - s0[j]) for j in JOINTS) > 6:
            return None, "the arm is still moving"
        got = observe(self.cam, 3 if self.a.stand_in else FRAMES)
        s2 = self.arm.state()["pos"]
        if max(abs(s2[j] - s1[j]) for j in JOINTS) > 6:
            return None, "the arm moved while the camera looked"
        if DESK_ID in got:
            self.desk_seen.append(got[DESK_ID]["uv"])
        if HAND_ID not in got:
            return None, "the hand's marker is not seen"
        g = got[HAND_ID]
        if g["wander"] > 0.8:
            return None, f"the marker's corners wander by {g['wander']:.1f} px: something is shaking"
        return dict(counts={j: (s1[j] + s2[j]) / 2.0 for j in JOINTS}, uv=g["uv"].tolist(), wander=round(g["wander"], 3), depth_m=g["depth_m"]), None

    def data(self):
        desk = np.array(self.desk_seen) if self.desk_seen else None
        return dict(what="perception/hand_marker.py measure: servo counts and marker corners (px); no pictures", made=time.strftime("%Y-%m-%d %H:%M"), stand_in=bool(self.a.stand_in),
                    K=self.K.tolist(), size=list(self.size), limits={j: list(v) for j, v in self.limits.items()},
                    sides=[HAND_SIDE * self.a.printed / 150.0, DESK_SIDE * self.a.printed / 150.0], poses=self.poses, again=self.again,
                    desk=np.median(desk, axis=0).tolist() if desk is not None else None,
                    moved_px=float(np.abs(desk - np.median(desk, axis=0)).max()) if desk is not None and len(desk) > 1 else None)

    def keep(self):
        path = self.a.data
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data(), f, indent=1)


def by_hand(b):
    print("""
The arm stays unpowered. For each pose: move the arm by hand over the pick-up band (15 to 27 cm in front of the base,
35 degrees to either side, jaw tips 2 to 15 cm above the desk), let go so that it rests still, take your hands out of
the picture, press ENTER. Vary everything: turn the wrist roll a good quarter turn each way, lean the hand 30 degrees
forward and back, near and far, left and right, low and high. u ENTER takes the last one back, q ENTER ends.""")
    arm = ArmModel(limits=b.limits)
    while len(b.poses) < b.a.poses:
        k = input(f"{len(b.poses)} of {b.a.poses} > ").strip().lower()
        if k == "q":
            break
        if k == "u":
            if b.poses:
                b.poses.pop()
            continue
        got, why = b.shoot()
        if why:
            print("   not kept:", why)
            continue
        b.poses.append(got)
        b.keep()
        q = np.array([arm.to_rad(p["counts"]) for p in b.poses])
        lean = np.degrees(q[:, 1] + q[:, 2] + q[:, 3]) - 90
        print(f"   kept. So far: pan {np.degrees(np.ptp(q[:, 0])):.0f} deg of spread (50 wanted), roll {np.degrees(np.ptp(q[:, 4])):.0f} (120), "
              f"lean {np.ptp(lean):.0f} (50), elbow {np.degrees(np.ptp(q[:, 2])):.0f} (50){'' if b.desk_seen else '; the desk marker has not been seen yet'}")


def powered(b, ask):
    """The arm moves. ask(text) waits for the person; it returns what was typed."""
    a, arm, rng = b.a, b.arm, np.random.default_rng(b.a.seed)
    print("""
THE ARM WILL MOVE, by itself, one pose at a time, over the desk in front of it.
  12 V supply switched off and on since the last arm calibration?       arm_panel.py and desk_panel.py closed?
  Base clamped, box and everything else off the desk within 45 cm (the marker sheet taped flat may stay)?
  Arm resting where it can take up torque (wrist not folded past 60 degrees)?      A hand on the 12 V switch?
  To stop calmly, type q at a prompt. The 12 V switch and Ctrl-C both cut the torque: THE ARM DROPS.""")
    if ask("Type go to power the arm: ").strip().lower() != "go":
        print("Not moved.")
        return
    model = ArmModel(limits=b.limits)                                    # zeros unknown at first: up to about 6 deg, 3 cm at the hand
    scene = Scene(assumed_camera(a.camera))
    over, free_run = 0.045, False
    arm.speed(min(12.0, a.speed))
    arm.on()

    def now():
        return model.to_rad(arm.state()["pos"])

    def go(q, single=None):
        c = model.to_counts(q)
        arm.goto({j: c[j] for j in (JOINTS if single is None else [JOINTS[single]])}, close=80, timeout=25.0)      # 80 counts: 7 deg; servos stop short under the arm's weight, and where it stopped is what is read

    high = np.array([0.0, -1.0, 0.7, 0.9, 0.0, 0.8])                      # hand up, jaw tips 135 mm above the desk (desk_panel.py HIGH)

    def lift(first=False):
        """To the raised pose, one joint at a time, in an order that keeps the hand off the desk."""
        import itertools
        q0 = now()
        for order in itertools.permutations((1, 2, 3)):
            q, ways = q0.copy(), []
            for j in order + (0, 4, 5):
                q1 = q.copy()
                q1[j] = high[j]
                ways.append(scene.way(q, q1, 0.004 if first else over * 0.5))
                q = q1
            low = scene.room(q0, 0.004) is not None                       # resting on the desk already: only the end has to be clear, and the first joint must lift
            if all(w is None for w in ways) or (first and low and all(w is None for w in ways[1:])):
                for j in order + (0, 4, 5):
                    if not free_run:
                        ask(f"   ENTER moves {JOINTS[j].replace('_', ' ')} by {np.degrees(high[j] - q0[j]):+.0f} deg ")
                    q0[j] = high[j]
                    go(q0, single=j)
                return
        raise RuntimeError("no order of joints lifts the hand clear from here. Torque off, put the arm by hand with the hand raised in front of the base, and start again.")

    try:
        lift(first=True)
        arm.speed(a.speed)
        T_cam, sofar, first = scene.T, [], min(10, a.poses)
        for batch, n in enumerate((first, a.poses - first)):
            tries = 0
            while n > 0 and tries < 3:
                tries += 1
                cands = candidates(model, scene, b.K, b.size, rng, over, high[5])
                plan = choose(cands, n, b.K, T_cam, model, sofar, now())
                if not plan:
                    raise RuntimeError("no pose in the pick-up band is both clear and in the camera's view: is --camera (its place in the arm's frame, m) about right?")
                print(f"{'First' if not batch else 'Next'} {len(plan)} poses planned" + (f", camera taken to be at {np.round(T_cam[:3, 3], 2).tolist()} m" if not batch else ", with the camera and zeros as fitted so far") + ".")
                for q in plan:
                    if scene.way(now(), q, over * 0.6):                   # not straight there: over the raised pose
                        lift()
                        if scene.way(now(), q, over * 0.6):
                            continue
                    if not free_run:
                        g = model.point(q)
                        k = ask(f"{len(b.poses) + 1:3d}: ENTER moves the hand to {100 * np.hypot(g[0], g[1]):.0f} cm out, {np.degrees(np.arctan2(g[1], g[0])):+.0f} deg, {100 * (g[2] - DESK_Z):.0f} cm up "
                                "(a = this and all the rest without asking, q = end) ").strip().lower()
                        if k == "q":
                            n = 0
                            break
                        free_run = k == "a"
                    go(q)
                    got, why = b.shoot()
                    if why:
                        time.sleep(0.5)
                        got, why = b.shoot()
                    if why:
                        print("     not kept:", why)
                        continue
                    b.poses.append(got)
                    sofar.append(q)
                    b.keep()
                    n -= 1
            if batch == 0 and len(b.poses) >= 6:                          # now the camera's place and the zeros are known roughly: plan the rest with them, and nearer the desk
                d = b.data()
                f = fit(d["poses"], b.K, b.limits, np.array(d["desk"]) if d["desk"] else None, True, tuple(d["sides"]))
                T_cam = f["rig"].camera(f["th"])
                z = np.clip(f["th"][Rig.ZERO], -2 * SIG_ZERO, 2 * SIG_ZERO)
                model = ArmModel(offsets=np.r_[z, 0.0], limits=b.limits)
                scene.see_from(T_cam)
                over = 0.02
                sofar = [model.to_rad(p["counts"]) for p in d["poses"]]
            elif batch == 0:
                raise RuntimeError(f"the marker was read in only {len(b.poses)} of the first poses. Run `look`, and give --camera its measured place.")
        if b.poses:                                                       # the first pose once more
            q = model.to_rad(b.poses[0]["counts"])
            if scene.way(now(), q, over * 0.6):
                lift()
            if scene.way(now(), q, over * 0.6) is None:
                if not free_run:
                    ask("ENTER goes back to the first pose, to see whether anything slipped ")
                go(q)
                got, why = b.shoot()
                if got:
                    b.again = dict(got, pose=0)
        lift()
    except BaseException as e:
        b.keep()
        print(f"\nStopped ({type(e).__name__}: {e}).")
        try:
            arm.hold()
        except Exception:                                                 # Ctrl-C reaches arm_server.py too, which then switches the torque off
            print("The arm program has ended: the torque is off. If the arm still holds, support it and switch off the 12 V supply.")
            return
        print("The arm holds where it is.")
        ask("SUPPORT THE ARM with a hand, then ENTER switches the torque off ")
        arm.off()
        if not isinstance(e, (Exception, KeyboardInterrupt)):
            raise
        return
    b.keep()
    ask("Done. SUPPORT THE ARM with a hand, then ENTER switches the torque off ")
    arm.off()


# =====================================================================================================================
# The stand-in: a simulated arm whose zeros are off, a camera nobody has told the program about, pictures rendered and read

class Clock:
    """Time for the stand-in: waiting takes none, so the arm moves at its real speed limit and the run does not."""

    def __init__(self):
        self.t = time.time()

    def time(self):
        self.t += 0.002
        return self.t

    def sleep(self, s):
        self.t += s

    def __getattr__(self, name):
        return getattr(_time, name)


class StandIn:
    """What desk_sim.SimArm needs of a world, with the marker on the hand and no box. Also the camera (frame(), K, size)."""

    def __init__(self, seed=0, camera=(0.34, -0.12, 0.66)):
        import mujoco
        import oak
        self.size, self.rng = (1024, 768), np.random.default_rng(seed)
        self.zeros = np.radians([1.5, 2.5, -3.0, 3.5, 2.0, 0.0])          # what is to be found (pan and roll cannot be)
        self.mark_t, self.mark_r = np.array([0.0009, -0.0012, 0.0021]), np.radians([1.1, -0.8, 0.9])
        self.play = np.radians(0.12)                                      # the joints' play, which no reading shows
        from desk_sim import CAM_FIX, quat
        import arm_rl
        self.limits = {j: tuple(v) for j, v in arm_rl.ARM_LIMITS.items()}
        self.model = ArmModel(offsets=self.zeros, limits=self.limits)
        self.q, self.slack = np.array([0.0, -1.3, 1.45, 0.95, 0.0, 0.2]), np.zeros(6)
        self.desk_at = (0.20, -0.21, 0.3)
        self.scene = Scene(paint=True, desk_at=self.desk_at)
        m, d = self.scene.m, self.scene.d
        self.T = assumed_camera(camera, (0.20, -0.02, 0.03))
        Kr = oak.rgb_intrinsics(*self.size)
        m.cam_fovy[0] = np.degrees(2 * np.arctan(self.size[1] / 2 / Kr[1, 1]))
        self.K = Kr - np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]])     # OpenCV counts from the first pixel's middle, the renderer from its edge
        k = m.body("cam").mocapid[0]
        d.mocap_pos[k], d.mocap_quat[k] = self.T[:3, 3], quat(self.T[:3, :3] @ CAM_FIX)
        self.quat, self.card = quat, m.body("card").mocapid[0]
        self.r = mujoco.Renderer(m, 2 * self.size[1], 2 * self.size[0])

    def advance(self, q, dt):
        if np.abs(np.asarray(q, float)[:5] - self.q[:5]).max() > np.radians(0.5):
            self.slack = np.r_[self.rng.normal(0, self.play, 5), 0.0]     # it settles somewhere else in its play after each move
        self.q = np.asarray(q, float).copy()

    def true_hand(self):
        self.scene.set(self.q + self.slack)
        b = self.scene.m.body("gripper").id
        return self.scene.d.xmat[b].reshape(3, 3).copy(), self.scene.d.xpos[b].copy()

    def frame(self):
        """A picture as the camera would give it: soft by about a pixel, grainy. No depth."""
        import cv2
        R, p = self.true_hand()
        d = self.scene.d
        d.mocap_pos[self.card] = R @ (HAND_MARKER_AT + self.mark_t) + p
        d.mocap_quat[self.card] = self.quat(R @ HAND_MARKER_R @ rodrigues(self.mark_r))
        self.scene.mj.mj_forward(self.scene.m, d)
        self.r.update_scene(d, camera="cam")
        big = self.r.render().astype(np.float32)
        img = cv2.GaussianBlur(cv2.resize(big, self.size, interpolation=cv2.INTER_AREA), (0, 0), 0.6)
        return np.clip(img + self.rng.normal(0, 4.0, img.shape), 0, 255).astype(np.uint8), None


def score(f, world):
    """How far (mm) a fit's jaw tip is from the truth, as the camera would see it, over the pick-up band; and the zeros' errors (deg)."""
    rig, th, miss = f["rig"], f["th"], []
    for q in pick_poses(rig, th):
        thought = locate.apply(np.linalg.inv(rig.camera(th)), rig.tip(th, q))
        really = locate.apply(np.linalg.inv(world.T), rig.arm.point(np.asarray(q)[:5] + world.zeros[:5], "tip"))
        miss.append(1000 * np.linalg.norm(thought - really))
    return np.array(miss), np.degrees(th[7:10] - world.zeros[1:4])


# =====================================================================================================================
# The self-test: made-up measurements with known errors

class Truth:
    """A made-up desk: camera, zeros, marker on the hand, all known, and corners as a real picture would give them."""

    def __init__(self, seed, camera=(0.34, -0.12, 0.66)):
        import arm_rl
        import oak
        self.rng = r = np.random.default_rng(seed)
        self.limits = {j: tuple(v) for j, v in arm_rl.ARM_LIMITS.items()}
        self.K, self.size = oak.rgb_intrinsics(1024, 768), (1024, 768)
        self.T = assumed_camera(np.asarray(camera) + r.normal(0, 0.05, 3), (0.20, 0.0, 0.03))
        self.zeros = np.radians(np.r_[r.uniform(-3, 3), r.uniform(-4, 4, 3), r.uniform(-3, 3)])
        self.rig = Rig(self.K, self.T, self.limits)
        self.th = np.zeros(Rig.N)
        self.th[Rig.ZERO] = self.zeros
        self.th[Rig.MARK_R], self.th[Rig.MARK_T] = np.radians(r.normal(0, 1.2, 3)), r.normal(0, [0.001, 0.001, 0.002])
        self.th[Rig.DESK] = [0.2, -0.2, 0.3, r.normal(0, 0.0005)]
        self.th[Rig.EDGE] = r.normal(0, 0.15)
        self.scene = Scene(self.T)

    def measure(self, plan, joint_deg=0.15, frame_px=0.25, fixed_px=0.12):
        """Corners with each picture's noise (averaged over FRAMES) and an error that averaging leaves in, joints with play and the servos' whole counts."""
        out, r = [], self.rng
        blank = ArmModel(limits=self.limits)
        for q in plan:
            counts = blank.to_counts(q)
            real = blank.to_rad(counts)[:5] + r.normal(0, np.radians(joint_deg), 5)
            uv = self.rig.hand_uv(self.th, real) + r.normal(0, frame_px / np.sqrt(FRAMES), (4, 2)) + r.normal(0, fixed_px, (4, 2))
            out.append(dict(counts=counts, uv=uv.tolist()))
        return out

    def data(self, poses, desk=True):
        return dict(poses=poses, K=self.K.tolist(), limits={j: list(v) for j, v in self.limits.items()}, sides=[HAND_SIDE, DESK_SIDE],
                    desk=(self.rig.desk_uv(self.th) + self.rng.normal(0, 0.12, (4, 2))).tolist() if desk else None)


def _trial(seed):
    """One made-up desk, start to end: plan 24 poses, measure, fit, compare with the truth."""
    t = Truth(seed)
    model = ArmModel(limits=t.limits)
    plan = choose(candidates(model, t.scene, t.K, t.size, t.rng, 0.03, 0.8, 150), 24, t.K, t.T, model)
    poses = t.measure(plan)
    s, f = analyse(t.data(poses), quiet=True)
    miss, dz = score(f, t)
    plain = fit(poses, t.K, t.limits, np.array(t.data(poses)["desk"]), False)
    return dict(seed=seed, miss=float(np.median(miss)), worst=float(miss.max()), dz=dz.tolist(), said_deg=[s["zeros_deg"][JOINTS[k]]["give_or_take"] for k in (1, 2, 3)],
                said_mm=s["jaw_tip_known_to_mm"], held=s["held_out_mm"]["rms"], held0=s["held_out_without_zeros_mm"]["rms"], usable=s["usable"], why=s["why_not"],
                roll=s["zeros_deg"]["wrist_roll"]["found"], roll_true=float(np.degrees(t.zeros[4])), plain=float(np.median(score(plain, t)[0])),
                cannot=[c["unknown"] for c in s["cannot_tell_apart"] if not c["by_geometry"]], poses=s["poses"])


def self_test(n=12):
    from concurrent.futures import ProcessPoolExecutor
    checks = []

    def check(name, ok, text):
        checks.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}")

    # 1. the printed marker's cells are the ones the detector reads, right way up
    import cv2
    img = np.full((400, 400, 3), 255, np.uint8)
    img[80:320, 80:320] = np.where(np.kron(marker_bits(HAND_ID), np.ones((40, 40), bool)), 255, 0)[:, :, None]
    got = detect(cv2.GaussianBlur(img, (0, 0), 1.0)).get(HAND_ID)
    check("marker", got is not None and np.abs(got - (np.array([[80, 80], [320, 80], [320, 320], [80, 320]]) - 0.5)).max() < 0.3, "the drawn cells are read back, corners within 0.3 px")

    # 2. made-up desks: everything unknown, realistic noise
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        jobs = pool.map(_trial, range(n))
        degenerate = pool.submit(_poor_sets)
        rows = list(jobs)
        poor = degenerate.result()
    miss, plain = np.array([r["miss"] for r in rows]), np.array([r["plain"] for r in rows])
    dz, said = np.array([r["dz"] for r in rows]), np.array([r["said_deg"] for r in rows])
    print(f"\n{n} made-up desks, 24 poses each: zeros up to 4 deg off, marker about 1 to 2 mm and 1 deg off its place, corners 0.25 px a picture and 0.12 px that averaging leaves, edges seen 0.15 px out or in, joints' play 0.15 deg")
    check("jaw tip", np.median(miss) < 2.0 and max(r["worst"] for r in rows) < 5.0, f"{np.median(miss):.1f} mm from the truth over the pick-up band (median desk), {max(r['worst'] for r in rows):.1f} mm at worst")
    check("against no zeros", np.median(miss) < 0.5 * np.median(plain), f"{np.median(plain):.1f} mm when only the camera's pose is fitted")
    check("joint zeros", np.sqrt(np.mean(dz ** 2)) < 0.5, f"lift, elbow, flex found to {np.sqrt(np.mean(dz ** 2, 0)).round(2).tolist()} deg rms")
    ratio = np.sqrt(np.mean((dz / said) ** 2))
    check("honest spread", 0.4 < ratio < 1.6, f"the zeros' errors are {ratio:.2f} of what the fit says to expect (1 is right)")
    check("held-out poses", all(r["held"] < r["held0"] for r in rows), f"{np.median([r['held'] for r in rows]):.1f} mm rms with the zeros, {np.median([r['held0'] for r in rows]):.1f} mm without (median desk)")
    roll = np.array([r["roll"] - r["roll_true"] for r in rows])
    check("roll zero", np.sqrt(np.mean(roll ** 2)) < 1.5, f"{np.sqrt(np.mean(roll ** 2)):.1f} deg rms, from the mount's seat (made crooked by 1.2 deg and 1 mm here), not from the poses")
    check("verdict", all(r["usable"] for r in rows), f"{sum(r['usable'] for r in rows)} of {n} called usable" + "".join(f"; desk {r['seed']}: {r['why']}" for r in rows if not r["usable"]))
    print("\nPoor or spoiled sets of poses:")
    for name, ok, text in poor:
        check(name, ok, text)
    print("PASS" if all(checks) else "FAIL")
    return 0 if all(checks) else 1


def _poor_sets():
    """What the program has to notice."""
    out = []
    t = Truth(100)
    model = ArmModel(limits=t.limits)
    cands = candidates(model, t.scene, t.K, t.size, t.rng, 0.03, 0.8, 150)
    names = lambda s: [c["unknown"] for c in s["cannot_tell_apart"] if not c["by_geometry"]]          # noqa: E731
    s, _ = analyse(t.data(t.measure(choose(cands, 24, t.K, t.T, model))), quiet=True)
    out.append(("a good set", not names(s) and len(s["cannot_tell_apart"]) == 3, f"only pan, roll and the marker's turn are named as impossible: {[c['unknown'] for c in s['cannot_tell_apart']]}"))

    def constant(fix):
        c2, tries = [], 0
        while len(c2) < 24:
            if tries > 40000:
                raise RuntimeError("the self-test found no such poses in view")
            tries += 1
            q = cands[t.rng.integers(len(cands))].copy()
            q[:3] += t.rng.normal(0, 0.12, 3)
            fix(q)
            g = model.point(q)
            if 0.12 < g[0] < 0.30 and 0.02 < g[2] < 0.25 and abs(q[3]) < 1.5:
                t.scene.set(q)
                if t.scene.visible(t.K, t.size):
                    c2.append(q)
        return c2

    def one_roll(q):
        q[4] = 1.3

    s, f = analyse(t.data(t.measure(constant(one_roll)), desk=False), quiet=True)
    got = {c["unknown"]: c["from_"] for c in s["cannot_tell_apart"] if not c["by_geometry"]}
    ok = "wrist flex zero" in got and any("marker" in w for w in got["wrist flex zero"])
    out.append(("one wrist roll throughout", ok, f"the flex zero cannot be told from the marker's place: named {sorted(got)}"))

    def straight_down(q):
        q[3] = np.pi / 2 - q[1] - q[2]

    s, f = analyse(t.data(t.measure(constant(straight_down)), desk=False), quiet=True)
    got = {c["unknown"]: c["from_"] for c in s["cannot_tell_apart"] if not c["by_geometry"]}
    key = "marker z (along the hand)"
    out.append(("hand always straight down", key in got and any("zeros" in w for w in got[key]), f"the marker's height on the hand is mixed up with the joint zeros: named {sorted(got)}"))
    poses = t.measure(choose(cands, 24, t.K, t.T, model))
    poses[9]["counts"] = dict(poses[9]["counts"], elbow_flex=poses[9]["counts"]["elbow_flex"] + 60)
    s, f = analyse(t.data(poses), quiet=True)
    miss, _ = score(f, t)
    out.append(("one pose read wrong by 5 deg", s["thrown_out"] == [10] and miss.max() < 5, f"thrown out: {s['thrown_out']}, jaw tip still within {miss.max():.1f} mm"))
    poses = t.measure(choose(cands, 24, t.K, t.T, model), joint_deg=2.0)
    s, _ = analyse(t.data(poses), quiet=True)
    out.append(("an arm with 2 deg of play", not s["usable"], f"called not usable: {'; '.join(s['why_not'])}"))
    return out


# =====================================================================================================================
# The jaw tip on the crosses: a check of the whole chain, the jaw's own length included, without the hand's marker

def touch(a):
    T, arm, c = desk_calibrate.load(a.result)
    at = (c.get("hand_marker") or {}).get("desk_marker_at")
    if not at:
        raise SystemExit("That result was made without the desk marker in view: there are no crosses to touch.")
    rig = Rig(np.array(c["K"]), T, arm.limits)
    th = np.zeros(Rig.N)
    th[Rig.DESK] = at
    crosses = rig.desk_pts(th, np.c_[CROSSES * c["hand_marker"]["printed_mm"] / 150.0, np.zeros(4)])
    if a.stand_in:
        w = StandIn(a.seed)
        said = []
        for x in crosses:                                                  # the truth: a tip put on the cross where it really is, by an arm whose zeros are really off
            real = locate.apply(w.T @ np.linalg.inv(T), x)
            q, e, _ = w.model.ik(real, which="tip", grasp=None, q0=[np.arctan2(real[1], real[0]), 0.2, 0.6, 0.8, 0.0])
            said.append(w.model.to_counts(np.r_[q, 0.0]) if e < 0.002 else None)
        link, read = None, iter(said)
    else:
        from armlink import ArmLink
        link = ArmLink(a.port, a.id)
        print("Torque is off. The sheet must lie where it lay during the measurement. Put the tip of the FIXED jaw on each cross by hand, hold it still, press ENTER (s ENTER skips one).")
    rows = []
    try:
        for i, x in enumerate(crosses):
            if link is None:
                counts = next(read)
                if counts is None:
                    print(f"   cross {i + 1}: out of the arm's reach")
                    continue
            else:
                if input(f"cross {i + 1} > ").strip().lower() == "s":
                    continue
                counts = link.state()["pos"]
            q = arm.to_rad(counts)
            tip = arm.point(q, "tip")
            e = tip - x
            arm._set(q)
            R = arm.d.xmat[arm.body].reshape(3, 3)
            rows.append(np.r_[e, R.T @ e])
            print(f"   cross {i + 1}: the model puts the tip {1000 * np.linalg.norm(e):.1f} mm from it (x {1000 * e[0]:+.1f}, y {1000 * e[1]:+.1f}, up {1000 * e[2]:+.1f})")
    finally:
        if link is not None:
            link.close()
    if rows:
        rows = 1000 * np.array(rows)
        d = np.linalg.norm(rows[:, :3], axis=1)
        print(f"{len(rows)} crosses: {np.sqrt(np.mean(d ** 2)):.1f} mm rms, {d.max():.1f} worst. Mean in the hand's own frame (x to the moving jaw, y, z back along the hand): {rows[:, 3:].mean(0).round(1).tolist()} mm.")
        if len(rows) >= 3 and np.linalg.norm(rows[:, 3:].mean(0)) > 3.0 and np.linalg.norm(rows[:, 3:].std(0)) < 2.5:
            print("The same few millimetres every time in the hand's frame: that is the jaw itself (its printed length or its shape), not the camera or the zeros.")
    return 0


# =====================================================================================================================

def install(a):
    """The result to where desk_panel.py and desk_reach.py look for it. The file that was there is kept."""
    with open(a.result, encoding="utf-8") as f:
        c = json.load(f)
    if c.get("stand_in"):
        raise SystemExit("That result is from the stand-in, not from the real arm: not installed.")
    if not c["hand_marker"]["usable"]:
        raise SystemExit("That result is not usable (" + "; ".join(c["hand_marker"]["why_not"]) + "): not installed.")
    if os.path.exists(desk_calibrate.OUT):
        kept = desk_calibrate.OUT.replace(".json", time.strftime("_before_marker_%Y%m%d_%H%M%S.json"))
        shutil.copy2(desk_calibrate.OUT, kept)
        print("kept the old calibration as", kept)
    shutil.copy2(a.result, desk_calibrate.OUT)
    print("wrote", desk_calibrate.OUT, "\nStart desk_panel.py again, clear the desk, turn the arm aside, and redo its depth fit (docs/perception/hand_marker.md, step 7): the old depth factor is not carried over.")
    return 0


def look(a):
    from oak import OakCamera
    print("Which markers the camera reads. Ctrl-C ends. Nothing is kept.")
    with OakCamera() as cam:
        try:
            while True:
                got = observe(cam, 6)
                print("   ".join(f"{name}: " + (f"{np.linalg.norm(got[i]['uv'][0] - got[i]['uv'][2]) / np.sqrt(2):.0f} px a side, steady to {got[i]['wander']:.2f} px" if i in got else "not seen")
                                 for name, i in (("hand marker", HAND_ID), ("desk marker", DESK_ID))), flush=True)
        except KeyboardInterrupt:
            pass
    return 0


def finish(a, data, compare):
    s, f = analyse(data, compare)
    save(s, f, data, a.result, a.no_roll)
    print("wrote", a.result, "" if s["usable"] and not data.get("stand_in") else "(not for the panel)")
    return s, f


def measure(a):
    if a.stand_in:
        global time
        import armlink
        import desk_sim
        from desk_sim import SimArm
        time = armlink.time = desk_sim.time = Clock()
        w = StandIn(a.seed)
        a.data, a.result = a.data.replace(".json", "_stand_in.json"), a.result.replace(".json", "_stand_in.json")
        b = Bench(SimArm(w), w, a)
        powered(b, lambda text: "go" if "Type go" in text else "a")
        s, f = finish(a, b.data(), a.compare)
        miss, dz = score(f, w)
        ok = bool(s["usable"] and miss.max() < 5.0)
        print(f"\nThe stand-in's truth: jaw tip within {np.median(miss):.1f} mm (median) and {miss.max():.1f} mm (worst) over the pick-up band; zeros off by {dz.round(2).tolist()} deg.  {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    if not (a.by_hand or a.powered):
        raise SystemExit("Say how: --by-hand (torque off, you pose the arm), --powered (the arm moves) or --stand-in (nothing real).")
    from armlink import ArmLink
    from oak import OakCamera
    with OakCamera() as cam, ArmLink(a.port, a.id, torque=500, speed=12.0) as arm:
        b = Bench(arm, cam, a)
        by_hand(b) if a.by_hand else powered(b, input)
        data = b.data()
    if len(data["poses"]) < 8:
        print(f"{len(data['poses'])} poses kept in {a.data}: too few to fit.")
        return 1
    finish(a, data, a.compare)
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="Step by step: docs/perception/hand_marker.md")
    ap.add_argument("do", choices=("sheet", "mount", "self-test", "look", "measure", "fit", "touch", "install"))
    ap.add_argument("--paper", choices=("letter", "a4"), default="letter")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--by-hand", action="store_true", help="measure with the torque off, the arm posed by hand")
    how.add_argument("--powered", action="store_true", help="measure with the arm moving by itself; asks first")
    how.add_argument("--stand-in", action="store_true", help="a simulated arm and camera: nothing real")
    ap.add_argument("--poses", type=int, default=24)
    ap.add_argument("--camera", type=float, nargs=3, default=(0.30, 0.0, 0.70), metavar=("X", "Y", "Z"),
                    help="about where the camera is, m, from the arm's base (x forward, y left, z up): only to plan the first poses")
    ap.add_argument("--speed", type=float, default=20.0, help="deg/s for the powered measurement")
    ap.add_argument("--printed", type=float, default=150.0, help="what the sheet's 150 mm rulers really measure, mm")
    ap.add_argument("--compare", default=None, help="a calibration made with the camera where it is NOW: how far off was it?")
    ap.add_argument("--no-roll", action="store_true", help="leave the wrist roll's zero at 0 in the saved result: it rests on the mount sitting square")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--result", default=RESULT)
    a = ap.parse_args()
    a.speed = float(np.clip(a.speed, 5.0, 30.0))
    if a.do == "sheet":
        path = os.path.join(PRINT, "hand_marker_sheet.pdf" if a.paper == "letter" else "hand_marker_sheet_a4.pdf")
        write_sheet(path, a.paper)
        print("wrote", path)
        return 0
    if a.do == "mount":
        path = os.path.join(PRINT, "hand_marker_mount.stl")
        m = write_mount(path)
        print(f"wrote {path}: {np.ptp(m.bounds, axis=0).round(1).tolist()} mm, {m.volume / 1000:.1f} cm3")
        return 0
    if a.do == "fit":
        with open(a.data, encoding="utf-8") as fh:
            finish(a, json.load(fh), a.compare)
        return 0
    return dict(look=look, measure=measure, touch=touch, install=install)[a.do](a) if a.do != "self-test" else self_test()


if __name__ == "__main__":
    sys.exit(main())
