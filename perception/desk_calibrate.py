"""Find where the camera is relative to the arm, and how far the arm's joint zeros are off, from points both can measure.

On the desk: the OAK-D Lite stands still on a tripod or a stack of books, 0.5 to 0.9 m from the arm, looking down at
the arm and the patch of desk in front of it. The arm's base is clamped. NEITHER MAY MOVE after this is done: if one
does, do it again.

    ~/perception-env/Scripts/python perception/desk_calibrate.py

The arm is NOT powered by this program: its torque stays off and it is moved by hand. Close arm_panel.py first (only
one program can hold the arm's serial port). For each point:

    1. by hand, rest the tip of the fixed jaw (the jaw that does not move) on something: the desk, a book, a box, a
       cup turned over. Spread the points over the patch the arm will work in, left and right, near and far, and at
       least three of them well above the desk. Let go, so the arm is still and your hand is out of the picture.
    2. in the window, click the very tip of that jaw.
    3. press SPACE to keep the point (U takes the last one back, Q finishes; twelve points or more is a good set).

What is solved for, from N points (3N numbers) by least squares:
    the camera's pose in the arm's frame                          6 numbers
    the zero errors of shoulder lift, elbow and wrist flex        3 numbers, held near zero unless the points say otherwise
The shoulder pan's zero error cannot be told from the camera standing a little to one side, so it is part of the pose;
the wrist roll does not move the jaw tip enough to be found. The result is written to perception/out/desk_calibration.json
with what is left over at each point: a calibration whose leftovers are under about 8 mm is fit for a reach test.

    .venv/Scripts/python perception/desk_calibrate.py --self-test       # the solver on made-up points; no camera, no arm
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import locate  # noqa: E402
from arm_model import JOINTS, ArmModel  # noqa: E402

OUT = os.path.join(HERE, "out", "desk_calibration.json")
FITTED = (1, 2, 3)                     # shoulder_lift, elbow_flex, wrist_flex
PRIOR_RAD = np.radians(6.0)            # how far a zero is expected to be off before any point says so
ACROSS_M = 0.004                       # how well a click places the jaw's tip across the camera's line of sight
ALONG_M = 0.020                        # ... and along it: the depth at a thin jaw tip is the poor part (seen 2026-12-20: 20 to 40 mm off on the desk)


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rotvec(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def solve(points_cam, counts, limits=None, fit_offsets=True, desk_z=None):
    """points_cam: N x 3, the jaw tip as the camera saw it. counts: N dicts {joint: servo counts}.
    desk_z: the desk top's height in the arm's frame, if the arm stands on the desk. Points whose tip the arm's own
    angles put within 30 mm of it were taken with the tip resting on the desk, so the fitted zeros must put them on it.
    Returns dict(T_arm_cam 4x4, offsets (6, rad), left (N, m): what is left over at each point, ...)."""
    from scipy.optimize import least_squares
    P = np.asarray(points_cam, float)
    arm = ArmModel(limits=limits)
    Q = np.array([arm.to_rad(c) for c in counts])

    def tips(off3):
        o = np.zeros(6)
        o[list(FITTED)] = off3
        return np.array([arm.point(q[:5] + o[:5], "tip") for q in Q])

    T0, left0 = locate.fit_rigid(P, tips(np.zeros(3)))
    x0 = np.concatenate([rotvec(T0[:3, :3]), T0[:3, 3], np.zeros(3)])
    rays = P / np.linalg.norm(P, axis=1, keepdims=True)
    on_desk = np.abs(tips(np.zeros(3))[:, 2] - desk_z) < 0.030 if desk_z is not None else np.zeros(len(P), bool)

    def split(x, off):
        """Each point's error in the camera's frame: along its line of sight (the depth), and across it (the click)."""
        d = P - (tips(off) - x[3:6]) @ rodrigues(x[:3])
        along = (d * rays).sum(1)
        return along, d - along[:, None] * rays

    def res(x):
        off = x[6:] if fit_offsets else np.zeros(3)
        along, across = split(x, off)
        r = np.concatenate([along / ALONG_M, across.ravel() / ACROSS_M])
        if not fit_offsets:
            return r
        down = (tips(off)[on_desk, 2] - desk_z) / ACROSS_M if on_desk.any() else np.zeros(0)
        return np.concatenate([r, down, off / PRIOR_RAD])                               # a zero one prior-width off costs as much as 4 mm across at one point

    sol = least_squares(res, x0, loss="soft_l1", f_scale=1.5, x_scale=[0.1] * 3 + [0.05] * 3 + [0.05] * 3)
    x = sol.x
    off = np.zeros(6)
    if fit_offsets:
        off[list(FITTED)] = x[6:]
    T = locate.transform(rodrigues(x[:3]), x[3:6])
    along, across = split(x, off[list(FITTED)])
    return dict(T_arm_cam=T, offsets=off, left=np.linalg.norm(across, axis=1), depth_off=along, left_rigid_only=left0, tips_arm=tips(off[list(FITTED)]), on_desk=on_desk)


def save(result, counts, points_cam, pixels, K, limits, path=OUT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    T, left = result["T_arm_cam"], result["left"]
    cam_pos = T[:3, 3]
    out = dict(what="perception/desk_calibrate.py: the camera's pose in the arm's base frame and the arm's joint zero errors",
               made=time.strftime("%Y-%m-%d %H:%M"), valid="only while neither the camera nor the arm's base has moved",
               T_arm_cam=[[round(float(v), 6) for v in row] for row in T],
               joint_offsets_rad={j: round(float(o), 5) for j, o in zip(JOINTS, result["offsets"])},
               joint_offsets_deg={j: round(float(np.degrees(o)), 2) for j, o in zip(JOINTS, result["offsets"])},
               camera_position_in_arm_frame_m=[round(float(v), 3) for v in cam_pos],
               desk_z_m=round(float(np.percentile(result["tips_arm"][:, 2], 10)), 4),
               points=len(left), left_over_mm=dict(rms=round(1000 * float(np.sqrt(np.mean(left ** 2))), 1), worst=round(1000 * float(left.max()), 1),
                                                   each=[round(1000 * float(v), 1) for v in left],
                                                   measured="across the camera's line of sight (where the click is in the picture)",
                                                   depth_at_each_click_off_by=[round(1000 * float(v), 1) for v in result.get("depth_off", [])],
                                                   rms_without_fitting_the_zeros=round(1000 * float(np.sqrt(np.mean(result["left_rigid_only"] ** 2))), 1)),
               limits=limits, K=[[round(float(v), 3) for v in row] for row in K],
               raw=dict(counts=counts, points_cam=[[round(float(v), 5) for v in p] for p in points_cam], pixels=pixels))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def load(path=OUT):
    """(T_arm_cam, ArmModel with the fitted zeros and the calibrated ranges, the saved file as a dict)."""
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    limits = {j: tuple(v) for j, v in c["limits"].items()} if c.get("limits") else None
    arm = ArmModel(offsets=[c["joint_offsets_rad"][j] for j in JOINTS], limits=limits)
    return np.array(c["T_arm_cam"]), arm, c


def self_test():
    """Made-up truth: a camera 0.7 m away looking down, zeros off by a few degrees, 14 points with 3 mm of noise."""
    rng = np.random.default_rng(3)
    true_off = np.zeros(6)
    true_off[[1, 2, 3]] = np.radians([3.5, -4.0, 6.0])
    arm = ArmModel()
    T_true = locate.transform(rodrigues(np.array([2.1, 0.4, -0.3])), [0.55, 0.35, 0.45])       # arm <- camera
    T_inv = np.linalg.inv(T_true)
    counts, pts = [], []
    while len(pts) < 14:
        q = rng.uniform([-0.8, -1.0, -0.2, -0.3, -0.5, 0], [0.8, 0.6, 1.4, 1.4, 0.5, 0])
        tip = arm.point(q[:5] + true_off[:5], "tip")
        if not (0.10 < tip[0] < 0.42 and -0.01 < tip[2] < 0.25):
            continue
        counts.append(arm.to_counts(q))
        pts.append(locate.apply(T_inv, tip) + rng.normal(0, 0.003, 3))
    counts = [{j: c[j] for j in JOINTS} for c in counts]
    r = solve(pts, counts)
    e_t = np.linalg.norm(r["T_arm_cam"][:3, 3] - T_true[:3, 3])
    e_o = np.degrees(np.abs(r["offsets"] - true_off)[[1, 2, 3]])
    # What matters: the camera sees an object somewhere the arm can reach; the arm, driven through the calibration
    # (pose and zeros as found), puts its grip point there. How far from the object does it really end?
    fitted, miss, tried = ArmModel(offsets=r["offsets"]), [], 0
    while len(miss) < 30 and tried < 400:
        tried += 1
        q = rng.uniform([-0.8, -1.0, -0.2, -0.3, -0.5], [0.8, 0.6, 1.4, 1.4, 0.5])
        there = arm.point(q + true_off[:5])                                   # where an object really is, in the arm's true frame
        if not (0.12 < there[0] < 0.40 and 0.0 < there[2] < 0.22):
            continue
        seen = locate.apply(T_inv, there)                                     # where the camera sees it
        q_cmd, e, _ = fitted.ik(locate.apply(r["T_arm_cam"], seen), q0=q + rng.normal(0, 0.1, 5), grasp=None)
        if e > 0.002:
            continue
        miss.append(np.linalg.norm(arm.point(q_cmd - r["offsets"][:5] + true_off[:5]) - there))
    miss = np.array(miss)
    print(f"camera position found within {1000 * e_t:.1f} mm; joint zeros within {e_o.round(2)} deg of the true {np.degrees(true_off[[1, 2, 3]]).round(1)}")
    print(f"left over: {1000 * np.sqrt(np.mean(r['left'] ** 2)):.1f} mm rms with the zeros fitted, {1000 * np.sqrt(np.mean(r['left_rigid_only'] ** 2)):.1f} mm without")
    print(f"sent to {len(miss)} objects the camera sees, the arm's grip point ends {1000 * np.median(miss):.1f} mm from them (median), {1000 * miss.max():.1f} mm at worst")
    r0 = solve(pts, counts, fit_offsets=False)
    plain, miss0 = ArmModel(), []
    for _ in range(200):
        q = rng.uniform([-0.8, -1.0, -0.2, -0.3, -0.5], [0.8, 0.6, 1.4, 1.4, 0.5])
        there = arm.point(q + true_off[:5])
        if not (0.12 < there[0] < 0.40 and 0.0 < there[2] < 0.22):
            continue
        q_cmd, e, _ = plain.ik(locate.apply(r0["T_arm_cam"], locate.apply(T_inv, there)), q0=q, grasp=None)
        if e <= 0.002:
            miss0.append(np.linalg.norm(arm.point(q_cmd + true_off[:5]) - there))
    print(f"without fitting the zeros: {1000 * np.median(miss0):.1f} mm (median), {1000 * np.max(miss0):.1f} mm at worst")
    ok = np.median(miss) < 0.006 and miss.max() < 0.015
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm")
    ap.add_argument("--extended", action="store_true", help="extended disparity: for a camera nearer than 0.4 m to the arm")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    import cv2
    from armlink import ArmLink
    from oak import OakCamera
    click = {}

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["uv"] = (x, y)

    counts, pts, pixels = [], [], []
    with OakCamera(extended=a.extended) as cam, ArmLink(a.port, a.id) as arm:
        print(__doc__.split("For each point:")[1].split("What is solved for")[0])
        cv2.namedWindow("calibrate")
        cv2.setMouseCallback("calibrate", mouse)
        depths = []
        while True:
            rgb, depth = cam.frame()
            depths = (depths + [depth])[-5:]
            img = np.ascontiguousarray(rgb[:, :, ::-1])
            p_cam = None
            if "uv" in click:
                u, v = click["uv"]
                stack = np.stack([d[max(0, v - 4):v + 5, max(0, u - 4):u + 5] for d in depths]).ravel()
                good = stack[stack > 0]
                cv2.drawMarker(img, (u, v), (40, 40, 230), cv2.MARKER_CROSS, 18, 1)
                if good.size >= 20:
                    z = float(np.median(good[good <= np.percentile(good, 10) + 0.02]))      # the jaw, not what is behind it
                    p_cam = locate.deproject(u + 0.5, v + 0.5, z, cam.K)
                    cv2.putText(img, f"{z:.3f} m", (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 1, cv2.LINE_AA)
                else:
                    cv2.putText(img, "no depth here", (u + 12, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 1, cv2.LINE_AA)
            cv2.putText(img, f"{len(pts)} points   click the fixed jaw's tip, SPACE keeps, U undoes, Q finishes", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(img, f"{len(pts)} points   click the fixed jaw's tip, SPACE keeps, U undoes, Q finishes", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("calibrate", img)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("u") and pts:
                counts.pop(), pts.pop(), pixels.pop()
            if key == ord(" ") and p_cam is not None:
                a0 = arm.state()["pos"]
                time.sleep(0.3)
                a1 = arm.state()["pos"]
                if max(abs(a1[j] - a0[j]) for j in a0) > 6:
                    print("   the arm is moving: let it rest, then press SPACE again")
                    continue
                counts.append({j: int(a1[j]) for j in JOINTS})
                pts.append([float(x) for x in p_cam])
                pixels.append(list(click["uv"]))
                click.pop("uv")
                print(f"   point {len(pts)}: camera sees the tip at {np.round(p_cam, 3)} m; joints {[a1[j] for j in JOINTS[:5]]}")
        cv2.destroyAllWindows()
        limits = {j: list(v) for j, v in arm.limits.items()}
        K = cam.K
    if len(pts) < 6:
        print(f"{len(pts)} points are too few (six at the very least, twelve or more for a calibration worth trusting). Nothing written.")
        return 1
    r = solve(pts, counts, limits={j: tuple(v) for j, v in limits.items()})
    out = save(r, counts, pts, pixels, K, limits, a.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("raw", "K", "limits")}, indent=1))
    print("wrote", a.out)
    if out["left_over_mm"]["rms"] > 8:
        print("The leftovers are large. Look for a point clicked off the tip or taken while the arm moved (the biggest in 'each'), and do it again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
