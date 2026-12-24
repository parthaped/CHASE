"""The desk panel: one page in the browser for the arm and the camera on the desk.

What it shows and does:
    3D view      the SO-101 (its real CAD meshes) as its servos say it stands, the box where the camera sees it, the
                 camera where the calibration puts it, and in blue what a plan would do before anything moves:
                 a second, translucent arm running through the predicted motion, the hand's path, the box's place
    camera       the OAK-D Lite's picture with what was found drawn on it; click it to calibrate or to say where the box goes
    control      every joint by hand: power on, a slider a joint, hold, return, speed, STOP (the arm panel's controls)
    calibrate    camera to arm: put the jaw's tip somewhere, click it in the picture; six or more points, then solve
    pick, place  find the box from the depth picture, predict the trained policy's moves or the scripted path's, run them
    train        start reinforcement learning in simulation (arm_rl.py), watch its curve, pick a policy

    ~/perception-env/Scripts/python perception/desk_panel.py --open           # the real camera and arm
    ~/perception-env/Scripts/python perception/desk_panel.py --demo --open    # a stand-in camera and arm: nothing plugged in, nothing moves

Safety. The page is served to this computer only (127.0.0.1) and every command needs the page's own key. Nothing
powers the arm but the Power on button, which asks first; a run asks again. Targets are kept inside the arm's
calibrated ranges less two degrees, above the desk, and inside the reach box; a run stops and holds if the page stops
answering for three seconds. STOP (also Esc) switches the torque off at once: the arm then sinks, so keep a hand near it.
After any LeRobot calibration switch the 12 V supply off and on before powering (docs/arm-assembly).
arm_panel.py must be closed first: only one program can hold the arm's port.
"""
import argparse
import glob
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arm_physics  # noqa: E402
import arm_rl  # noqa: E402
import desk_calibrate  # noqa: E402
from arm_model import JOINTS, ArmModel  # noqa: E402
from armlink import ArmLink  # noqa: E402
from desk_sim import COL, DESK_Z, Desk, SimArm, World  # noqa: E402

OUT = os.path.join(HERE, "out")
POLICIES = os.path.join(HERE, "policies")
REACH = dict(x=(0.04, 0.44), y=(-0.32, 0.32), z=(DESK_Z + 0.001, 0.36))      # where the grip point may be sent, arm frame, m
BOX_PROMPT = "a small black box"                                             # the phrase the detector found the OAK-D Lite's box under (2026-12-19)
KNOWN_BOX = (0.110, 0.051, 0.027)                                            # the OAK-D Lite's box, its three sides (the camera's own measurement, 2026-12-19; check with a ruler)
FATTENING = 0.004                                                            # m a depth picture adds to each edge of a small thing at desk distance (measured on the stand-in)
arm_rl.CLEAR, arm_rl.SPREAD = 0.014, 0.044                                    # m: the real arm is off by up to a centimetre at the box (calibration 5 mm, servos stopping short)
PICK_R, PICK_ANG = (0.19, 0.235), np.radians(25.0)                             # m from the base's origin and rad either side of straight ahead: where the scripted path picks up with room to spare (drawn in the camera's picture)
TRIM_MAX = np.radians(4.0)                                                     # rad: the most that is added to a joint's target to make up for a servo that stops short
HIGH = np.array([0.0, -1.0, 0.7, 0.9, 0.0, 1.0])                               # rad: the scripted path's start pose, jaw tips 135 mm above the desk
FIRST_SPEED, RUN_SPEED = 12.0, 30.0                                          # deg/s: the first moves after power-on, and a run


def fit_solid(P, cam, desk_z, known, seed=None):
    """The known box as a solid shape laid into the depth points on it: where it stands, how it is turned and which side
    is up, so that the points lie on its top and sides and its top is covered by points.
    The top-face method below needs a camera that looks down: from the side the camera also sees a side of the box, and
    those points were taken for more top (footprint 104 x 78 mm for a 110 x 27 mm box, 2026-12-20). This one takes any view.
    P: the cluster's points (arm frame). seed: (x, y, yaw, up) of the last answer, tried first.
    Returns (x, y, yaw, up, dims, rms in m) or None."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    if len(P) < 60:
        return None
    Ps = P[::max(1, len(P) // 900)] - (0.0, 0.0, desk_z)
    tree = cKDTree(Ps)
    k = sorted(known, reverse=True)
    m0 = np.median(Ps[:, :2], 0)
    gu, gv = np.meshgrid(np.linspace(-0.42, 0.42, 7), np.linspace(-0.42, 0.42, 3))
    grid = np.stack([gu.ravel(), gv.ravel()], 1)                       # points spread over the top face, in units of its sides

    def cost(p, dims):
        c, s_ = np.cos(p[2]), np.sin(p[2])
        L = np.stack([(Ps[:, 0] - p[0]) * c + (Ps[:, 1] - p[1]) * s_, -(Ps[:, 0] - p[0]) * s_ + (Ps[:, 1] - p[1]) * c, Ps[:, 2] - dims[2] / 2], 1)
        q = np.abs(L) - np.array(dims) / 2
        d = np.linalg.norm(np.maximum(q, 0), axis=1) - np.minimum(np.max(q, axis=1), 0)       # how far each point is from the box's surface
        top = np.stack([p[0] + grid[:, 0] * dims[0] * c - grid[:, 1] * dims[1] * s_, p[1] + grid[:, 0] * dims[0] * s_ + grid[:, 1] * dims[1] * c, np.full(len(grid), dims[2])], 1)
        bare = tree.query(top)[0]                                      # how far each part of the top is from any point: a box slid half out from under its points pays here
        return float(np.mean(np.minimum(d, 0.012) ** 2) + 0.5 * np.mean(np.minimum(bare, 0.012) ** 2))

    def run(up, x, y, yaw):
        rest = [v for j, v in enumerate(k) if j != up]
        dims = (rest[0], rest[1], k[up])
        r = minimize(cost, [x, y, yaw], args=(dims,), method="Nelder-Mead",
                     options=dict(initial_simplex=[[x, y, yaw], [x + 0.015, y, yaw], [x, y + 0.015, yaw], [x, y, yaw + 0.3]], xatol=3e-4, fatol=1e-10, maxiter=200))
        return r.fun, r.x, dims, up

    best = None
    if seed is not None:
        best = run(int(seed[3]), seed[0], seed[1], seed[2])
        if np.sqrt(best[0]) > 0.0065 or np.hypot(best[1][0] - seed[0], best[1][1] - seed[1]) > 0.02:
            best = None                                               # the box has moved or been turned over: look everywhere again
    if best is None:
        for up in range(3):
            for yaw0 in np.radians([-67.0, -22.0, 22.0, 67.0]):
                got = run(up, m0[0], m0[1], yaw0)
                if best is None or got[0] < best[0]:
                    best = got
    fun, x, dims, up = best
    return float(x[0]), float(x[1]), float((x[2] + np.pi / 2) % np.pi - np.pi / 2), up, dims, float(np.sqrt(fun))


def find_box(depth, K, T, desk_z, arm_points, stride=2, known=KNOWN_BOX, seed=None):
    """The box standing on the desk, from the depth picture alone: whatever rises 12 mm or more above the desk inside
    the arm's reach and is not the arm. Its top face gives its middle, heading and size.
    T: arm <- camera. arm_points: points along the arm (arm frame) to keep clear of. Returns a dict or None."""
    import cv2
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    ok = (z > 0.15) & (z < 1.6)
    u, v, z = us[ok], vs[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
    # 18 mm, not 12: the real camera shows a patch 15 mm "high" on the bare desk where the desk is nearest to it (2026-12-20).
    # And nothing further than 34 cm from the base can be picked up, so nothing there is taken for the box.
    P = P[(P[:, 2] > desk_z + 0.018) & (P[:, 2] < desk_z + 0.13) & (P[:, 0] > 0.09) & (P[:, 0] < 0.42) & (np.abs(P[:, 1]) < 0.32) & (np.hypot(P[:, 0], P[:, 1]) < 0.34)]
    arm = np.zeros(len(P), bool)
    for a, b in zip(arm_points[:-1], arm_points[1:]):
        d = b - a
        t = np.clip(((P - a) @ d) / (d @ d + 1e-12), 0, 1)
        arm |= np.linalg.norm(P - (a + t[:, None] * d), axis=1) < 0.045
    A, P = P[arm][::7], P[~arm]
    if len(P) < 50:
        return None
    cell, x0, y0 = 0.003, 0.09, -0.32

    def raster(pts):
        g = np.zeros((int(0.33 / cell) + 2, int(0.64 / cell) + 2), np.uint8)
        g[((pts[:, 0] - x0) / cell).astype(int), ((pts[:, 1] - y0) / cell).astype(int)] = 255
        return g
    g = cv2.morphologyEx(raster(P), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 25:
        return None
    mine = labels[((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)] == big
    P = P[mine]
    top = float(np.percentile(P[:, 2], 90))
    face = P[P[:, 2] > top - 0.007]
    if len(face) < 25:
        return None
    def outline(pts3):
        """The top face's middle, heading and two sides, from its points seen from above."""
        gt = cv2.morphologyEx(raster(pts3), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        (ci, cj), (sa, sb), ang = cv2.minAreaRect(cv2.findNonZero(gt))  # in cells; findNonZero gives (column, row) = (y, x)
        la, lb = (sa + 1) * cell, (sb + 1) * cell
        th = np.radians(ang)                                          # direction of side "a" in (column, row) = (y, x) axes
        yaw_a = np.arctan2(np.cos(th), np.sin(th))                    # ... as a heading in (x, y)
        yaw_ = yaw_a if la >= lb else yaw_a + np.pi / 2
        return x0 + (cj + 0.5) * cell, y0 + (ci + 0.5) * cell, (yaw_ + np.pi / 2) % np.pi - np.pi / 2, max(la, lb) - 2 * FATTENING, min(la, lb) - 2 * FATTENING

    cx, cy, yaw, length, width = outline(face)
    height = top - desk_z
    is_known, solid = False, None
    if known:                                                         # a box whose sides are known: which one stands up says how it lies
        k = sorted(known, reverse=True)
        # which side stands up: the one that fits the height AND leaves the two that fit the top face. The real camera's
        # depth put this box's top 10 mm high (61 for 51 mm, 2026-12-20), so the height alone is given 15 mm.
        fits = []
        for i in range(3):
            r_ = [v for j, v in enumerate(k) if j != i]
            if abs(height - k[i]) < 0.015 and abs(length - r_[0]) < 0.03 and abs(width - r_[1]) < 0.022:      # the real camera reads the 27 mm side as 29 to 46 mm
                fits.append((abs(height - k[i]) + abs(width - r_[1]), i))
        up = min(fits)[1] if fits else int(np.argmin([abs(height - v) for v in k]))
        rest = [v for i, v in enumerate(k) if i != up]
        if fits:
            # the true height is known, so each top-face point is slid along its own line of sight onto the true top:
            # a top read 10 mm high is also read about that much nearer the camera, and the middle would be off by it
            cam, true_top = T[:3, 3], desk_z + k[up]
            t = (true_top - cam[2]) / (face[:, 2] - cam[2])
            moved = cam + (face - cam) * t[:, None]
            keep = (moved[:, 0] > x0) & (moved[:, 0] < x0 + 0.33) & (np.abs(moved[:, 1]) < 0.32)
            if keep.sum() >= 25:
                cx, cy, yaw, _, _ = outline(moved[keep])
            top = true_top
            length, width, height, is_known = rest[0], rest[1], k[up], True
        short = abs(height - k[up]) < 0.015 and length < rest[0] - 0.03          # as tall as the known box but too short: the arm hides part of it from the camera
        solid = fit_solid(P, T[:3, 3], desk_z, known, seed)
        if solid is not None and solid[5] < 0.0065:                   # the points lie on a box of the known size: that answer holds for any view of it
            cx, cy, yaw, up, (length, width, height), fit_mm = solid[0], solid[1], solid[2], solid[3], solid[4], 1000 * solid[5]
            top, is_known, short = desk_z + height, True, False
    hidden = bool(known and short) or bool(len(A) and np.min(np.linalg.norm(A[:, None, :2] - face[None, ::5, :2], axis=2)) < 0.02)       # the arm is on or beside the box: part of it may be missing
    c, s = np.cos(yaw), np.sin(yaw)
    corners = [[cx + sx * length / 2 * c - sy * width / 2 * s, cy + sx * length / 2 * s + sy * width / 2 * c, top] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    out = dict(pos=np.array([cx, cy, desk_z + height / 2]), yaw=float(yaw), dims=np.array([length, width, height]), points=int(len(P)), corners=np.array(corners),
               known=is_known, hidden=hidden)
    if known and solid is not None and solid[5] < 0.0065:
        out["seed"], out["fit_mm"] = (cx, cy, float(yaw), up), fit_mm
    return out


class App:
    def __init__(self, a):
        self.a, self.demo = a, a.demo
        self.lock, self.arm_lock = threading.RLock(), threading.RLock()
        self.token = secrets.token_urlsafe(18)
        self.chain = arm_rl.Chain()
        self.series = 0                                      # runs done: each gets a new place when the place is chosen by the panel
        self.desk = Desk()
        self.view = dict(az=140.0, el=-24.0, dist=0.95)
        self.jpg = dict(view=None, camera=None)
        self.watch = dict(view=0.0, camera=0.0)
        arm_physics.ARM_NM = 3.2 * a.torque / 1000.0         # arm_server.py runs every servo at this share of its torque; the contact model's servos get the same
        self.world = World(seed=a.seed) if a.demo else None
        self.cal_path = os.path.join(OUT, "demo_calibration.json" if a.demo else "desk_calibration.json")
        if a.demo and os.path.exists(self.cal_path) and not a.keep:
            os.remove(self.cal_path)
        # the arm
        self.arm, self.arm_msg, self.state, self.limits = None, "not connected", None, None
        self.model = ArmModel(limits=arm_rl.ARM_LIMITS)
        self.q = None
        self.load_s, self.volts = 0.0, None
        # the camera
        self.cam, self.cam_msg, self.cam_facts, self.frame, self.K, self.fps = None, "starting", {}, None, None, 0.0
        self.depths = []
        self.depth_scale = 1.0                 # the camera's depth times this is what the bare desk says it should be (desk_fit)
        # camera to arm
        self.cal, self.T, self.points, self.cal_msg = None, None, [], ""
        self.cal_at = 0.0                      # when the calibration or the depth factor last changed: a box found from an older picture is not used
        # the box
        self.box, self.box_at, self.box_msg, self.place, self.place_auto, self.click_mode = None, 0.0, "", None, True, "none"
        self.det, self.det_on, self.det_found, self.det_ms = None, not a.no_detector, None, 0.0
        # predicting and running
        self.policy, self.policy_name, self.method = None, None, "scripted"      # the scripted path is the checked driver; a trained policy is chosen in the Pick and place tab
        self.plan, self.plan_key, self.plan_frame = None, None, 0
        self.job, self.job_msg, self.stop_flag, self.last_seen, self.runs = None, "", threading.Event(), time.time(), []
        # training
        self.train = None
        self.log = []
        self.alive = True
        self.load_calibration()
        self.pick_policy(None)
        self.note("Stand-in camera and arm: nothing here is real, nothing moves." if a.demo else "Real camera and arm. Nothing is powered until you press Power on.")
        for f in (self.camera_loop, self.arm_loop, self.see_loop, self.render_loop):
            threading.Thread(target=f, daemon=True).start()

    def note(self, text):
        with self.lock:
            self.log.append(time.strftime("%H:%M:%S  ") + text)
            del self.log[:-60]

    # ------------------------------------------------------------------------------------------------ the camera
    def camera_loop(self):
        last = time.time()
        while self.alive:
            try:
                scale = self.depth_scale
                if self.demo:
                    rgb, depth = self.world.frame()
                    self.K, self.cam_msg, self.cam_facts = self.world.K, "stand-in camera (rendered)", dict(name="stand-in", usb="none")
                    time.sleep(0.07)
                else:
                    if self.cam is None:
                        from oak import OakCamera
                        self.cam_msg = "opening the OAK-D Lite ..."
                        self.cam = OakCamera()
                        self.K, self.cam_facts = self.cam.K, self.cam.facts()
                        usb = self.cam_facts.get("usb", "?")
                        self.cam_msg = "OAK-D Lite, USB " + ("3" if "SUPER" in usb else "2 (works; a blue USB 3 port is faster)")
                        self.note("Camera open: " + self.cam_msg)
                    rgb, depth = self.cam.frame()
                if scale != 1.0:
                    depth = depth * np.float32(scale)
                now = time.time()
                self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
                last = now
                with self.lock:
                    if scale != self.depth_scale:                 # the factor changed while this picture was being taken
                        continue
                    self.frame = (rgb, depth, now)
                    self.depths = (self.depths + [depth])[-4:]
                if now - self.watch["camera"] < 3.0:
                    self.jpg["camera"] = self.draw_camera(rgb)
            except Exception as e:
                if self.cam is not None:
                    try:
                        self.cam.close()
                    except Exception:
                        pass
                self.cam, self.frame = None, None
                self.cam_msg = f"no camera ({type(e).__name__}: {str(e)[:120]}). Plug the OAK-D Lite in; trying again."
                time.sleep(3.0)

    def pixel(self, p_arm):
        """A point in the arm's frame -> its pixel in the camera's picture (or None behind the camera)."""
        Ti = np.linalg.inv(self.T)
        p = Ti[:3, :3] @ np.asarray(p_arm, float) + Ti[:3, 3]
        if p[2] < 0.05:
            return None
        return int(round(self.K[0, 0] * p[0] / p[2] + self.K[0, 2])), int(round(self.K[1, 1] * p[1] / p[2] + self.K[1, 2]))

    def draw_camera(self, rgb):
        import cv2
        img = np.ascontiguousarray(rgb[:, :, ::-1])
        blue, dark, white = (235, 107, 41), (30, 30, 30), (255, 255, 255)
        with self.lock:
            points, box, place, T, det, plan = list(self.points), self.box, self.place, self.T, self.det_found, self.plan
        for i, pt in enumerate(points):
            u, v = int(pt["pixel"][0]), int(pt["pixel"][1])
            cv2.circle(img, (u, v), 6, white, 3, cv2.LINE_AA)
            cv2.circle(img, (u, v), 6, dark, 1, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (u + 9, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 3, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (u + 9, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dark, 1, cv2.LINE_AA)
        if det is not None:
            x0, y0, x1, y1 = [int(v) for v in det["box"]]
            cv2.rectangle(img, (x0, y0), (x1, y1), white, 1, cv2.LINE_AA)
            cv2.putText(img, f"detector {det['score']:.2f}", (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, white, 1, cv2.LINE_AA)
        if T is not None:
            band = [(r, a) for r in (PICK_R[0],) for a in np.linspace(-PICK_ANG, PICK_ANG, 13)] + [(r, a) for r in (PICK_R[1],) for a in np.linspace(PICK_ANG, -PICK_ANG, 13)]
            px = [self.pixel([r * np.cos(a), r * np.sin(a), DESK_Z]) for r, a in band]
            if all(px):                                    # where a box can be picked up: its middle belongs inside this outline
                green = (80, 170, 60)
                cv2.polylines(img, [np.array(px, np.int32)], True, white, 3, cv2.LINE_AA)
                cv2.polylines(img, [np.array(px, np.int32)], True, green, 1, cv2.LINE_AA)
                u, v = px[6]
                cv2.putText(img, "box here", (u - 30, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, white, 3, cv2.LINE_AA)
                cv2.putText(img, "box here", (u - 30, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, green, 1, cv2.LINE_AA)
            if box is not None:
                px = [self.pixel(c) for c in box["corners"]]
                if all(px):
                    cv2.polylines(img, [np.array(px, np.int32)], True, white, 4, cv2.LINE_AA)
                    cv2.polylines(img, [np.array(px, np.int32)], True, dark, 2, cv2.LINE_AA)
            if place is not None and box is not None:
                c, s = np.cos(self.place_yaw()), np.sin(self.place_yaw())
                L, W = box["dims"][0] / 2, box["dims"][1] / 2
                px = [self.pixel([place[0] + sx * L * c - sy * W * s, place[1] + sx * L * s + sy * W * c, DESK_Z]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
                if all(px):
                    cv2.polylines(img, [np.array(px, np.int32)], True, blue, 2, cv2.LINE_AA)
            if plan is not None and plan.get("G") is not None and len(plan["G"]) > 1:
                px = [self.pixel(g) for g in plan["G"]]
                if all(px):
                    cv2.polylines(img, [np.array(px, np.int32)], False, blue, 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()

    # ------------------------------------------------------------------------------------------------ the arm
    def connect(self):
        with self.arm_lock:
            if self.arm is not None:
                return
            try:
                self.arm_msg = "connecting ..."
                self.arm = SimArm(self.world) if self.demo else ArmLink(self.a.arm_port, self.a.id, torque=self.a.torque, speed=FIRST_SPEED)
                self.limits = {j: tuple(v) for j, v in self.arm.limits.items()}
                self.arm_msg = "stand-in arm" if self.demo else f"connected on {self.a.arm_port}"
                self.note("Arm " + self.arm_msg + ". Torque is off.")
                diff = [j for j in JOINTS if tuple(self.limits[j]) != tuple(arm_rl.ARM_LIMITS[j])]
                if diff:
                    self.note("This arm's calibrated ranges differ from the ones the policy was trained in (" + ", ".join(diff) + "): the narrower of the two is kept.")
                self.set_model()
            except Exception as e:
                self.arm = None
                self.arm_msg = str(e)[:300]
                self.note("Arm: " + self.arm_msg)

    def set_model(self):
        """The arm's geometry with what is known: its calibrated ranges, and the joint zeros the camera calibration found."""
        offsets = [self.cal["joint_offsets_rad"][j] for j in JOINTS] if self.cal else None
        self.model = ArmModel(offsets=offsets, limits=self.limits or arm_rl.ARM_LIMITS)
        lim = self.limits or arm_rl.ARM_LIMITS
        lo = self.model.to_rad(np.array([lim[j][0] for j in JOINTS], float))
        hi = self.model.to_rad(np.array([lim[j][1] for j in JOINTS], float))
        self.lo = np.maximum(lo, self.model.range[:, 0]) + arm_rl.MARGIN
        self.hi = np.minimum(hi, self.model.range[:, 1]) - arm_rl.MARGIN

    def ask(self, **req):
        with self.arm_lock:
            if self.arm is None:
                raise RuntimeError("the arm is not connected")
            return self.arm.ask(**req)

    def arm_loop(self):
        self.connect()
        last = time.time()
        while self.alive:
            time.sleep(0.08)
            if self.arm is None:
                continue
            try:
                s = self.ask(cmd="state")
            except Exception as e:
                self.note(f"The arm stopped answering ({str(e)[:160]}). Disconnected.")
                with self.arm_lock:
                    try:
                        self.arm.close()
                    except Exception:
                        pass
                    self.arm, self.state, self.q = None, None, None
                    self.arm_msg = "disconnected: " + str(e)[:200]
                continue
            now = time.time()
            q = self.model.to_rad(s["pos"])
            with self.lock:
                self.state, self.q = s, q
                if s["mode"] == "on":
                    self.load_s += sum(abs(float(s["stat"].get(j, {}).get("load", 0.0) or 0.0)) for j in JOINTS[1:4]) * (now - last)
                self.volts = next((s["stat"][j].get("volts") for j in JOINTS if s["stat"].get(j, {}).get("volts")), None)
            last = now
            self.desk.set_arm(q)

    def arm_points(self, q):
        G, R, tip, J = self.chain.fk(np.asarray(q, float)[None])
        a = float(arm_rl.aperture(q[5]))
        m_tip = G[0] + R[0, :, 2] * (arm_rl.JAW_FIXED + a)
        return [np.array([0.0, 0.0, 0.03])] + [j[0] for j in J] + [G[0], tip[0], G[0], m_tip]

    def power(self, on):
        if not on:
            self.stop("Torque off.")
            return
        if self.arm is None:
            raise RuntimeError("the arm is not connected")
        self.ask(cmd="speed", deg_s=FIRST_SPEED)
        self.ask(cmd="on")
        self.note("Powering the joints one at a time. Speed limit %d deg/s until you raise it." % FIRST_SPEED)

    def stop(self, why="STOP: torque off."):
        """Everything stops and the torque goes off. Safe to call from anywhere, any number of times."""
        self.stop_flag.set()
        try:
            if self.arm is not None:
                self.ask(cmd="off")
        except Exception as e:
            self.note("Could not reach the arm to switch it off: " + str(e)[:160] + ". USE THE 12 V SWITCH.")
        self.note(why)

    def jog(self, joint, deg):
        """One joint's goal by hand, in degrees of the joint, kept inside its calibrated range."""
        if self.state is None or self.state["mode"] != "on":
            raise RuntimeError("power the arm on first")
        if self.job is not None:
            raise RuntimeError("a run is going: stop it first")
        i = JOINTS.index(joint)
        q = np.array(self.model.to_rad(self.state["target"]), float)
        q[i] = np.clip(np.radians(deg), self.lo[i], self.hi[i])
        self.ask(cmd="goto", counts={joint: self.model.to_counts(q)[joint]})

    # ------------------------------------------------------------------------------------------------ camera to arm
    def load_calibration(self):
        if os.path.exists(self.cal_path):
            try:
                T, _, c = desk_calibrate.load(self.cal_path)
                self.cal, self.T = c, T
                self.depth_scale = float(c.get("depth_scale", 1.0))
                self.desk.set_camera(T)
                self.cal_msg = f"made {c['made']}: {c['points']} points, {c['left_over_mm']['rms']} mm rms left over"
            except Exception as e:
                self.cal_msg = f"could not read {os.path.basename(self.cal_path)}: {e}"
        else:
            self.desk.set_camera(None)
        self.set_model()

    def calibration_changed(self):
        """The box, the depth pictures and the prediction belong to the calibration or depth factor before: start them afresh."""
        with self.lock:
            self.cal_at = time.time()
            self.depths, self.box, self.plan, self.plan_key = [], None, None, None

    def reload_calibration(self):
        """Read the calibration file again (hand_marker.py install writes it while the panel runs). A file that cannot be used changes nothing."""
        if self.job is not None:
            raise RuntimeError("something is running: reload the calibration once it has ended")
        name = os.path.basename(self.cal_path)
        if not os.path.exists(self.cal_path):
            raise RuntimeError(f"there is no {name} to load")
        try:
            T, _, c = desk_calibrate.load(self.cal_path)
            whole = T.shape == (4, 4) and np.isfinite(T).all() and all(k in c for k in ("made", "points", "joint_offsets_deg", "camera_position_in_arm_frame_m")) \
                and all(k in c["left_over_mm"] for k in ("rms", "worst"))
            float(c.get("depth_scale", 1.0))
        except Exception as e:
            raise RuntimeError(f"could not read {name} ({type(e).__name__}: {e}): nothing was changed")
        if not whole:
            raise RuntimeError(f"{name} is not a whole calibration: nothing was changed")
        self.load_calibration()
        self.calibration_changed()
        self.note(f"Calibration loaded again: {self.cal_msg}. "
                  + (f"Its depth factor is {self.depth_scale:.4f}." if "depth_scale" in self.cal else "Its depth has not been fitted: clear the desk, turn the arm aside and press Fit depth to bare desk."))

    def depth_at(self, u, v):
        """The distance of the nearest surface in a 9 x 9 patch of the last few depth pictures (the jaw's tip, not the desk behind it)."""
        with self.lock:
            stack = [d[max(0, v - 4):v + 5, max(0, u - 4):u + 5] for d in self.depths]
        vals = np.concatenate([s[s > 0.1].ravel() for s in stack]) if stack else np.zeros(0)
        if len(vals) < 8:
            return None
        near = np.percentile(vals, 10)
        return float(np.median(vals[vals < near + 0.02]))

    def add_point(self, u, v):
        if self.frame is None or self.state is None:
            raise RuntimeError("needs both the camera and the arm")
        s1 = self.ask(cmd="state")
        time.sleep(0.3)
        s2 = self.ask(cmd="state")
        if max(abs(s1["pos"][j] - s2["pos"][j]) for j in JOINTS) > 6:
            raise RuntimeError("the arm is moving: let it rest, then click again")
        z = self.depth_at(int(u), int(v))
        if z is None:
            raise RuntimeError("no depth at that pixel: click on the jaw's tip itself, or move it somewhere the depth picture is filled in")
        K = self.K
        p = [(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
        with self.lock:
            self.points.append(dict(pixel=[float(u), float(v)], cam=[float(x) for x in p], counts={j: float(s2["pos"][j]) for j in JOINTS}))
        self.note(f"Point {len(self.points)}: jaw tip {z:.3f} m from the camera.")

    def solve(self):
        if len(self.points) < 6:
            raise RuntimeError("six points at least; twelve spread over the desk and at different heights are better")
        P = np.array([p["cam"] for p in self.points])
        counts = [p["counts"] for p in self.points]
        res = desk_calibrate.solve(P, counts, self.limits, fit_offsets=len(self.points) >= 9, desk_z=DESK_Z)
        out = desk_calibrate.save(res, counts, P.tolist(), [p["pixel"] for p in self.points], self.K, {j: list(v) for j, v in (self.limits or arm_rl.ARM_LIMITS).items()},
                                  path=self.cal_path)
        self.load_calibration()
        lo = out["left_over_mm"]
        deep = lo.get("depth_at_each_click_off_by") or [0.0]
        self.note(f"Calibrated from {len(self.points)} points: {lo['rms']} mm rms left over across the camera's line of sight, worst {lo['worst']} mm"
                  + (". " if lo["rms"] <= 8 else ". That is too much: redo the worst points. ") + f"The depth at the clicks is off by {float(np.median(np.abs(deep))):.0f} mm (median).")
        with self.lock:
            for p, e in zip(self.points, lo["each"]):
                p["left_mm"] = e
        try:
            self.note(self.desk_depth_check())
        except Exception as e:
            self.note(f"Could not check the depth on the desk ({type(e).__name__}: {e}).")

    def desk_depth_fit(self):
        """With the desk bare: the one factor on the camera's depth that puts the desk where the calibration has it
        (stereo depth is off by a per cent or two of the distance). Kept in the calibration file and used from then on."""
        with self.lock:
            depth = self.depths[-1].copy() if self.depths else None
        if depth is None or self.T is None:
            return "No depth picture to fit the desk with."
        try:
            with open(self.cal_path, encoding="utf-8") as f:
                same = json.load(f)["T_arm_cam"] == self.cal["T_arm_cam"]
        except Exception as e:
            return f"Could not read the calibration file ({type(e).__name__}: {e}): the depth was not fitted."
        if not same:                                       # or the factor for one calibration would be saved in another
            return "The calibration file has changed since it was loaded: press Reload calibration, then fit the depth."
        K, T = self.K, self.T
        h, w = depth.shape
        vs, us = np.mgrid[0:h:3, 0:w:3]
        dirs = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(us.shape)], -1) @ T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.where(dirs[..., 2] < -1e-6, (DESK_Z - T[2, 3]) / dirs[..., 2], np.nan)
        hit = T[:3, 3] + dirs * want[..., None]
        got = depth[::3, ::3]
        ok = np.isfinite(want) & (hit[..., 0] > 0.12) & (hit[..., 0] < 0.42) & (np.abs(hit[..., 1]) < 0.30) & (got > 0.1) & (np.abs(got - want) < 0.06)
        if ok.sum() < 500:
            return "Too little of the bare desk has depth to fit it."
        k = float(np.median(want[ok] / got[ok]))
        new = self.depth_scale * k
        if not 0.95 < new < 1.05:
            return f"The depth would need a factor of {new:.3f}, more than 5 % from 1: not used. Check the calibration."
        self.depth_scale = new
        self.cal["depth_scale"] = round(new, 5)
        self.calibration_changed()
        try:
            with open(self.cal_path, encoding="utf-8") as f:
                c = json.load(f)
            c["depth_scale"] = round(new, 5)
            with open(self.cal_path, "w", encoding="utf-8") as f:
                json.dump(c, f, indent=1)
        except Exception as e:
            return f"Depth factor {new:.4f} in use, but not saved ({type(e).__name__}: {e})."
        return f"Depth factor {new:.4f} fitted to the bare desk and saved with the calibration."

    def desk_depth_check(self):
        """The box is found from the depth picture, so after a calibration: does the depth on the bare desk agree with
        where the calibration says the desk is? Compares the two over the desk inside the arm's reach."""
        with self.lock:
            depth = self.depths[-1].copy() if self.depths else None
        if depth is None or self.T is None:
            return "No depth picture to check the desk with."
        K, T = self.K, self.T
        h, w = depth.shape
        vs, us = np.mgrid[0:h:3, 0:w:3]
        dirs = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(us.shape)], -1) @ T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.where(dirs[..., 2] < -1e-6, (DESK_Z - T[2, 3]) / dirs[..., 2], np.nan)          # the depth at which each line of sight reaches the desk
        hit = T[:3, 3] + dirs * want[..., None]
        area = np.isfinite(want) & (hit[..., 0] > 0.12) & (hit[..., 0] < 0.42) & (np.abs(hit[..., 1]) < 0.30)
        got = depth[::3, ::3]
        have = area & (got > 0.1)
        if area.sum() < 200 or have.sum() < 100:
            return f"The camera gives depth on only {100 * have.sum() / max(1, area.sum()):.0f} % of the desk inside the arm's reach: too little to find the box by."
        diff = 1000 * (got[have] - want[have])
        desk = diff[np.abs(diff) < 60]                                 # not the arm or the box standing on it
        if len(desk) < 100:
            return "The depth on the desk does not lie near where the calibration puts the desk: the box would be found in the wrong place."
        mid, lo_, hi_ = np.percentile(desk, [50, 10, 90])
        verdict = "good" if abs(mid) < 6 and hi_ - lo_ < 25 else "poor: the box may be found up to that far off"
        return (f"Depth on the desk inside the arm's reach ({100 * have.sum() / area.sum():.0f} % of it has depth): {mid:+.0f} mm from where the calibration "
                f"puts the desk (median; 10th to 90th percentile {lo_:+.0f} to {hi_:+.0f} mm). That is {verdict}.")

    # ------------------------------------------------------------------------------------------------ the box
    def see_loop(self):
        while self.alive:
            time.sleep(0.25)
            fr, T = self.frame, self.T
            if fr is None:
                continue
            rgb, depth, at = fr
            if at < self.cal_at:
                continue
            if self.det_on and (self.job is None):
                try:
                    self.detect(rgb)
                except Exception as e:
                    self.det_on = False
                    self.note(f"Detector switched off ({type(e).__name__}: {str(e)[:140]}).")
            if T is None or self.job is not None:
                continue                                              # while the arm works the box stays where it was last seen
            q = self.q if self.q is not None else np.array([0.0, -1.6, 1.5, 1.0, 0.0, 0.2])
            try:
                with self.lock:
                    last = list(self.depths[-3:])
                if len(last) == 3 and all(d.shape == depth.shape for d in last):      # one picture's stray depth (bright desk beside the box) is not in all three
                    stack = np.stack(last)
                    depth = np.where((stack > 0.1).all(0), np.median(stack, 0), 0).astype(np.float32)
                old_ = self.box
                b = find_box(depth, self.K, T, DESK_Z, self.arm_points(q), seed=old_.get("seed") if old_ else None)
            except Exception as e:
                b, self.box_msg = None, f"{type(e).__name__}: {e}"
            with self.lock:
                if at < self.cal_at:                                  # the calibration changed while the box was being looked for
                    continue
                if b is None:
                    if time.time() - self.box_at > 1.5:
                        self.box = None
                        self.box_msg = "nothing stands on the desk inside the arm's reach"
                else:
                    old = self.box
                    hand = self.arm_points(q)[6:]
                    b["clear"] = bool(min(np.hypot(pt[0] - b["pos"][0], pt[1] - b["pos"][1]) for pt in hand) >= 0.12)
                    b["seen"] = time.time()
                    if not b["clear"] and old is not None and old.get("clear") and np.linalg.norm(old["pos"][:2] - b["pos"][:2]) < 0.08:
                        b = old                                       # the hand hangs over the box: its stray depth points move the reading by centimetres (2026-12-20), so the one taken while the hand was clear stays
                    elif b["hidden"] and old is not None and not old["hidden"] and np.linalg.norm(old["pos"][:2] - b["pos"][:2]) < max(0.04, float(max(old["dims"][:2])) / 2 + 0.02):
                        b = old                                       # the arm has moved in front of the box (what is still seen of it lies on the old footprint): the measure taken while it stood clear is the better one
                    elif old is not None and np.linalg.norm(old["pos"] - b["pos"]) < 0.02 and old["known"] == b["known"]:      # steady: average out the depth noise
                        d = (b["yaw"] - old["yaw"] + np.pi / 2) % np.pi - np.pi / 2
                        b["pos"], b["dims"], b["yaw"] = 0.7 * old["pos"] + 0.3 * b["pos"], 0.7 * old["dims"] + 0.3 * b["dims"], old["yaw"] + 0.3 * d
                    self.box, self.box_at, self.box_msg = b, time.time(), ""
                    if self.place_auto or self.place is None:
                        key = getattr(self, "place_key", None)
                        if key is None or key[0] != self.series or np.linalg.norm(key[1] - b["pos"][:2]) > 0.03:
                            rng = np.random.default_rng(1000 + self.series)      # a new place for every run, inside the band where the next run can pick the box up again
                            for _ in range(40):
                                r2, ang2 = rng.uniform(*PICK_R), rng.uniform(-PICK_ANG, PICK_ANG)
                                cand = np.array([r2 * np.cos(ang2), r2 * np.sin(ang2)])
                                if np.linalg.norm(cand - b["pos"][:2]) > 0.10:
                                    break
                            self.place, self.place_key = cand, (self.series, b["pos"][:2].copy())
            self.show_scene()
            self.auto_predict()

    def detect(self, rgb):
        if self.det is None:
            from detect import Detector
            self.note("Loading the detector (YOLOE-26s) ...")
            d = Detector("open", conf=0.08)
            d.model.set_classes([BOX_PROMPT], d.model.get_text_pe([BOX_PROMPT]))
            self.det = d
            self.note(f"Detector ready, looking for \"{BOX_PROMPT}\".")
        t0 = time.time()
        rows = self.det._run(rgb)
        self.det_ms = 1000 * (time.time() - t0)
        best = None
        for x0, y0, x1, y1, score, _ in rows:
            if best is None or score > best["score"]:
                best = dict(box=[float(x0), float(y0), float(x1), float(y1)], score=float(score))
        self.det_found = best
        time.sleep(0.6)

    def place_yaw(self):
        """The box keeps its heading relative to the arm when it is carried round: its heading at the place."""
        b, p = self.box, self.place
        return b["yaw"] + np.arctan2(p[1], p[0]) - np.arctan2(b["pos"][1], b["pos"][0])

    def click(self, u, v):
        if self.click_mode == "calibrate":
            self.add_point(u, v)
        elif self.click_mode == "place":
            if self.T is None:
                raise RuntimeError("calibrate the camera to the arm first")
            K, T = self.K, self.T
            ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            if abs(ray[2]) < 1e-6:
                raise RuntimeError("that pixel does not look at the desk")
            t = (DESK_Z - T[2, 3]) / ray[2]
            p = T[:3, 3] + t * ray
            if not (0.14 <= np.hypot(p[0], p[1]) <= 0.27 and abs(np.arctan2(p[1], p[0])) < 0.9):
                raise RuntimeError(f"({p[0]:.2f}, {p[1]:.2f}) m is outside where the arm can set the box down (0.14 to 0.27 m in front of its base)")
            with self.lock:
                self.place, self.place_auto, self.plan_key = p[:2].copy(), False, None
            self.note(f"The box goes to x {p[0]:.3f}, y {p[1]:.3f} m.")

    def show_scene(self):
        with self.lock:
            b, pl = self.box, self.place
        if b is not None:
            self.desk.set_size(b["dims"])
            self.desk.set_object(b["pos"], b["yaw"])
            self.desk.set_place(pl, self.place_yaw()) if pl is not None else self.desk.set_place(None)
        else:
            self.desk.set_object(None)
            self.desk.set_place(None)

    # ------------------------------------------------------------------------------------------------ predicting
    def policies(self):
        found = sorted(glob.glob(os.path.join(POLICIES, "*.npz"))) + sorted(glob.glob(os.path.join(OUT, "arm_rl", "*", "policy.npz")))
        out = []
        for f in found:
            name = os.path.splitext(os.path.basename(f))[0] if os.path.dirname(f) == POLICIES else os.path.basename(os.path.dirname(f)) + " (training folder)"
            try:
                with np.load(f, allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"]))
                    if meta.get("obs") != arm_rl.OBS:                            # trained on an older set of inputs: cannot be run by this program
                        continue
            except Exception:
                continue
            out.append(dict(name=name, path=f, kept=os.path.dirname(f) == POLICIES, contact=bool(meta.get("counted")), made=os.path.getmtime(f)))
        return out

    def policy_passed(self):
        """A trained policy may drive the real arm only once it has been seen to work in the stand-in panel: that is written
        by hand into the policy's own .json in perception/policies as "stand_in_passed": true."""
        try:
            path = next(p["path"] for p in self.policies() if p["name"] == self.policy_name)
            with open(os.path.splitext(path)[0] + ".json") as f:
                return bool(json.load(f).get("stand_in_passed"))
        except Exception:
            return False

    def pick_policy(self, name):
        ps = self.policies()
        if name:
            chosen = next((p for p in ps if p["name"] == name), None)
        else:                                                                    # none asked for: the newest kept policy that was trained with contact, else the first found
            kept = sorted((p for p in ps if p["kept"] and p["contact"]), key=lambda p: p["made"])
            chosen = kept[-1] if kept else (ps[0] if ps else None)
        if chosen is None:
            self.policy, self.policy_name = None, None
            return
        try:
            self.policy, self.policy_name, self.plan_key = arm_rl.Policy(chosen["path"]), chosen["name"], None
            st = self.policy.meta.get("stats", {})
            self.note(f"Policy {chosen['name']}: trained {self.policy.meta.get('steps', 0) / 1e6:.1f} million steps, placed {100 * st.get('placed', 0):.0f} % of its last training boxes.")
        except Exception as e:
            self.policy, self.policy_name = None, None
            self.note(f"Could not load {chosen['name']}: {e}")

    def start_pose(self):
        """Where a run starts from: the ready pose (the arm is taken there first, slowly)."""
        if self.method == "scripted":                      # the scripted path starts with the hand high: in the ready pose the jaw tips are 8 mm
            return np.clip(HIGH, self.lo, self.hi)         # above a 51 mm box, and the first real run swept the box away on the way to it (2026-12-20)
        return np.clip(arm_rl.READY, self.lo, self.hi)

    def predict(self, method=None):
        method = method or self.method
        with self.lock:
            b, pl = self.box, self.place
        if b is None or pl is None:
            raise RuntimeError("no box seen yet")
        if method == "policy" and self.policy is None:
            raise RuntimeError("no trained policy yet: train one, or use the scripted path")
        dims = np.array(b["dims"])
        # the scripted path and a policy trained with contact are predicted by one try with contact physics, the servos' goals
        # moving no faster than the run's speed limit, as arm_server.py moves them; only a policy from the older rule-based training keeps the rule's picture
        by_contact = method == "scripted" or bool(self.policy.meta.get("counted"))
        if by_contact:
            pr = arm_physics.predict(self.policy if method == "policy" else None, method == "scripted", self.start_pose(), b["pos"], b["yaw"], dims, pl,
                                     ranges=(self.lo, self.hi), speed=self.a.run_speed)
        else:
            pr = arm_rl.predict(self.policy if method == "policy" else None, self.chain, self.start_pose(), b["pos"], b["yaw"], dims, pl,
                                limits=self.limits or arm_rl.ARM_LIMITS, scripted=(method == "scripted"), ranges=(self.lo, self.hi),
                                speed=np.radians(self.a.run_speed))
        pr.update(by_contact=by_contact, method=method, made=time.time(), box=dict(pos=b["pos"].copy(), yaw=b["yaw"], dims=dims), place=np.array(pl), boxes=pr.get("box"))
        problems = []
        if not pr["won"]:
            problems.append(pr.get("why") or "it does not finish")
        if pr.get("steps", 0) > 0:
            G = pr["G"]
            if (G[:, 0] < REACH["x"][0]).any() or (G[:, 0] > REACH["x"][1]).any() or (np.abs(G[:, 1]) > REACH["y"][1]).any() or (G[:, 2] > REACH["z"][1]).any():
                problems.append("the hand would leave the reach box")
            if pr["bump"] > 0.004:
                problems.append(f"it would press {1000 * pr['bump']:.0f} mm into the desk or the box")
        if pr.get("steps", 0) > 0 and not by_contact:         # the same try with contact physics: does the box really leave the desk and reach its place
            try:
                real = arm_physics.one(self.policy if method == "policy" else None, method == "scripted", np.array(b["pos"], float), float(b["yaw"]), dims,
                                       np.array(pl, float), 0.06, q0=self.start_pose(), speed=self.a.run_speed)
                pr["contact"] = real
                narrow = f": it is {1000 * dims[1]:.0f} mm across, stand it on its narrow side" if dims[1] > 0.035 else ""
                if not real.get("planned", True):
                    pass
                elif not real["lifted"]:
                    problems.append(f"with contact physics the jaws do not lift the box{narrow}")
                elif real["tipped"]:
                    problems.append("with contact physics the box ends knocked over or not on the desk")
                elif not real["set_down"]:
                    problems.append(f"with contact physics the box ends {real['off_mm']:.0f} mm from its place")
            except Exception as e:
                self.note(f"Contact check of the prediction: {type(e).__name__}: {e}")
        if method == "policy" and not self.demo and not self.policy_passed():
            problems.append("this policy has not passed in the stand-in panel (--demo): use the scripted path on the real arm")
        if b["hidden"]:
            problems.append("the arm is on or beside the box in the camera's view, so its measure may be off: move the arm back first")
        if dims[1] > arm_rl.WIDEST:
            problems.append(f"the box is {1000 * dims[1]:.0f} mm across its short side: more than the jaws' {1000 * arm_rl.WIDEST:.0f} mm")
        pr["problems"] = problems
        with self.lock:
            self.plan, self.plan_frame = pr, 0
        return pr

    def auto_predict(self):
        """Keep the prediction current while nothing runs: redo it when the box, the place, the method or the policy changes."""
        pol = self.policy
        if pol is not None and self.job is None:           # a policy still being trained is saved anew every few rounds: show the newest
            try:
                made = os.path.getmtime(pol.path)
                if made != getattr(pol, "made", made) and time.time() - made > 1.0:
                    new = arm_rl.Policy(pol.path)
                    new.made = made
                    with self.lock:
                        self.policy, self.plan_key = new, None
                elif not hasattr(pol, "made"):
                    pol.made = made
            except Exception:
                pass
        with self.lock:
            b, pl = self.box, self.place
            if b is None or pl is None or self.job is not None:
                return
            key = (self.method, self.policy_name, tuple(np.round(b["pos"], 2)), round(b["yaw"], 1), tuple(np.round(pl, 3)), tuple(np.round(b["dims"], 2)), self.cal and self.cal["made"])
            if key == self.plan_key:
                return
            self.plan_key = key
        try:
            self.predict()
        except Exception as e:
            with self.lock:
                self.plan = dict(method=self.method, won=False, problems=[str(e)], steps=0, G=None)

    # ------------------------------------------------------------------------------------------------ running
    def start(self, name, fn):
        if self.job is not None:
            raise RuntimeError("something is already running")
        self.stop_flag.clear()

        def work():
            try:
                fn()
            except Exception as e:
                self.job_msg = f"stopped: {e}"
                self.note(f"{name} stopped: {e}")
                try:
                    if self.state is not None and self.state["mode"] == "on" and not self.stop_flag.is_set():
                        self.ask(cmd="hold")
                except Exception:
                    pass
            finally:
                self.job = None
        self.job, self.job_msg = name, name + " ..."
        threading.Thread(target=work, daemon=True).start()

    def check_go(self):
        if self.stop_flag.is_set():
            raise RuntimeError("stopped by hand")
        if time.time() - self.last_seen > 3.0:
            raise RuntimeError("the page stopped answering; the arm holds where it is")
        if self.state is None or self.state["mode"] != "on":
            raise RuntimeError("the torque is off")

    def safe(self, q6):
        """Would these joint angles put any part of the hand under the desk or outside the reach box?"""
        q6 = np.asarray(q6, float)
        out = np.maximum(self.lo - q6, q6 - self.hi)
        if out.max() > 1e-6:
            j = int(np.argmax(out))
            return f"{JOINTS[j].replace('_', ' ')} would be {np.degrees(out[j]):.1f} deg outside its calibrated range (less the {np.degrees(arm_rl.MARGIN):.0f} deg margin)"
        G, R, tip, J = self.chain.fk(q6[None])
        if not (REACH["x"][0] <= G[0, 0] <= REACH["x"][1] and REACH["y"][0] <= G[0, 1] <= REACH["y"][1] and G[0, 2] <= REACH["z"][1]):
            return f"the hand would leave the reach box at {np.round(G[0], 3).tolist()}"
        if min(G[0, 2], tip[0, 2], J[3][0, 2]) < REACH["z"][0]:
            return "the hand would go into the desk"
        return None

    def move_to(self, q6, wait=True, timeout=25.0):
        bad = self.safe(q6)
        if bad:
            raise RuntimeError(bad)
        counts = self.model.to_counts(q6)
        self.ask(cmd="goto", counts={j: float(v) for j, v in counts.items()})
        end, still, before = time.time() + timeout, 0, None
        while wait:
            time.sleep(0.1)
            self.check_go()
            s = self.state
            if "could not follow" in s["msg"]:
                raise RuntimeError(s["msg"])
            there = all(abs(s["pos"][j] - counts[j]) <= 30 for j in JOINTS[:5])
            moved = max(abs(s["pos"][j] - before[j]) for j in JOINTS) if before else 99
            before, still = dict(s["pos"]), (still + 1 if moved <= 3 else 0)
            if there and still >= 2:
                return
            if time.time() > end:
                self.ask(cmd="hold")
                raise RuntimeError("the arm did not get there in time; it holds where it is")

    def to_ready(self, speed=FIRST_SPEED, avoid=None):
        """One joint at a time to the ready pose, the hand lifted first. avoid: (x, y, top) of a box that the hand
        must not sweep through on the way (the one it has just set down)."""
        self.ask(cmd="speed", deg_s=speed)
        q = np.array(self.q, float)
        out = np.maximum(self.lo - q, q - self.hi)
        if out.max() > np.radians(15.0):                   # the real arm's folded rest has the shoulder lift 12 deg past the model's own range (2026-12-20)
            j = int(np.argmax(out))
            raise RuntimeError(f"{JOINTS[j].replace('_', ' ')} is {np.degrees(out[j]):.0f} deg past its calibrated range: power off and move it back by hand")
        q = np.clip(q, self.lo, self.hi)                   # a joint resting just past the margin is brought back inside it with the first move
        ready = self.start_pose()

        def clear(order):
            """Is every stretch of this order of single-joint moves clear of the desk and inside the reach box? (None if so.)"""
            at = q.copy()
            for j in order:
                a, b = at[j], ready[j]
                for f in (0.2, 0.4, 0.6, 0.8, 1.0):
                    at[j] = a + f * (b - a)
                    bad = self.safe(at)
                    if bad:
                        return f"{JOINTS[j].replace('_', ' ')}: {bad}"
                    if avoid is not None:
                        for pt in self.arm_points(at)[5:]:             # the wrist, the grip point and both jaw tips
                            if pt[2] < avoid[2] + 0.010 and np.hypot(pt[0] - avoid[0], pt[1] - avoid[1]) < 0.075:      # the path ends with the jaw tips about 30 mm above the box
                                return f"{JOINTS[j].replace('_', ' ')}: the hand would pass through the box"
            return None

        why = None                                         # which joint may go first depends on how the arm lies: try the orders that lift the hand first
        for first in ((1, 2, 3), (2, 1, 3), (2, 3, 1), (3, 2, 1), (3, 1, 2), (1, 3, 2)):
            order = first + (0, 4, 5)
            why = clear(order)
            if why is None:
                break
        else:
            if avoid is not None:                          # no order clears the box: better to say so and stay than to knock it over
                raise RuntimeError(f"no way back up that clears the box ({why}): the arm holds where it is; move it up with the sliders")
            raise RuntimeError(f"no clear way to the ready pose from here ({why}): raise the hand with the sliders, then try again")
        for j in order:
            self.job_msg = f"to the ready pose: {JOINTS[j]}"
            q[j] = ready[j]
            self.move_to(q)

    def run_plan(self):
        """The policy (or the scripted path) on the arm: read the joints, ask the method for the next targets, send them, ten times a second."""
        with self.lock:
            plan = self.plan
        if plan is None or plan.get("problems"):
            raise RuntimeError("no clean prediction to run: " + "; ".join((plan or {}).get("problems", ["predict first"])))
        box, pl, method = plan["box"], plan["place"], plan["method"]
        with self.lock:
            now = self.box
        if now is None or not now.get("clear") or time.time() - now.get("seen", 0) > 60:
            raise RuntimeError("the box has not been seen with the hand clear of it in the last minute: turn the arm aside (shoulder pan), wait for the prediction, then run")
        out = float(np.hypot(box["pos"][0], box["pos"][1]))
        if method == "scripted" and out > 0.245:           # third real run: box read at 26.7 cm, the arm at full stretch came down on it and pushed it
            raise RuntimeError(f"the box stands {100 * out:.0f} cm out, where the arm is at full stretch: bring it to about 21 cm and predict again")
        self.to_ready()
        self.ask(cmd="speed", deg_s=self.a.run_speed)
        env = arm_rl.GraspEnv(1, random=False, chain=self.chain, limits=self.limits or arm_rl.ARM_LIMITS)
        env.lo, env.hi, env.grab_tol = np.maximum(env.lo, self.lo), np.minimum(env.hi, self.hi), 0.006
        env.arrive_still = 0.02                            # rad: the real servos stop up to 2 deg short under the arm's weight (first real run: the elbow, 2.1 deg, and the path waited 17 s)
        env.grab_still = method == "scripted"              # the scripted path lifts only once the jaws have stopped on the box (they close at the speed limit)
        env.reset(np.array([0]), q0=np.array(self.q)[None], box=box["pos"][None], yaw=np.array([box["yaw"]]), dims=box["dims"][None], place=pl[None])
        act = arm_rl.Scripted(env) if method == "scripted" else (lambda obs, e: self.policy(obs))
        if method == "scripted" and not act.planned[0]:
            raise RuntimeError(act.why[0])
        t0, load0, path, info, rec, stuck = time.time(), self.load_s, [], None, [], None
        trim, last_target, last_q = np.zeros(5), None, None
        start = dict(q=np.array(self.q, float).round(4).tolist(), box=np.asarray(box["pos"], float).round(4).tolist(), yaw=round(float(box["yaw"]), 4),
                     dims=np.asarray(box["dims"], float).round(4).tolist(), place=np.asarray(pl, float).round(4).tolist())
        if self.demo:                                      # the stand-in knows where its box really is
            start["true_box"], start["true_yaw"] = self.world.env.box[0].round(4).tolist(), round(float(self.world.env.yaw[0]), 4)
        let_go = arm_physics.Released(1) if method == "policy" and self.policy.meta.get("counted") else None     # trained with contact: stopped once the arm has let go
        self.note(f"Run: {'trained policy ' + str(self.policy_name) if method == 'policy' else 'scripted path'}.")
        try:
            for k in range(arm_rl.STEPS if method == "policy" else 300):
                tick = time.time()
                self.check_go()
                if method == "scripted":                   # the scripted path waits for servos that stop short, so it may take up to 30 s; it does not look at the clock
                    env.t[0] = min(env.t[0], arm_rl.STEPS - 2)
                q = np.array(self.model.to_rad(self.ask(cmd="state")["pos"]), float)     # read now, not the display's last reading: the jaws' stop is told from one reading to the next
                if method == "scripted":
                    at = (int(act.k[0]), q.copy())                         # the jaws too: while they close the arm is still, and that is not a blocked arm
                    if stuck is None or at[0] != stuck[0][0] or np.abs(q - stuck[0][1]).max() > 0.01:      # 0.6 deg: more than the readings' own flutter
                        stuck = (at, time.time())
                    elif time.time() - stuck[1] > 1.0 and act.k[0] >= len(act.paths[0]) - 1:     # at the path's last point and still: the run is over
                        break                                              # (the real servos stop a little short of it, so the model never calls it done)
                    elif time.time() - stuck[1] > 3.0 and act.k[0] < len(act.paths[0]) - 1:     # not moving and not arriving for 3 s: the arm is pressing on something
                        self.note(f"Run stopped: the arm is blocked on the way to step {int(act.k[0]) + 1} of the path (it has not moved for 3 s). It goes back up.")
                        break
                env.q[0] = q
                obs = env.obs()
                _, _, done, info = env.step(act(obs, env), auto_reset=False, q_now=q[None])
                target = env.tgt[0].copy()
                bad = self.safe(np.append(target[:5], q[5]))
                if bad:
                    self.ask(cmd="hold")
                    raise RuntimeError(bad)
                # A servo comes to rest short of its goal under the arm's weight (2 to 5 deg on 2026-12-20). While a joint's target
                # stands still and the joint has stopped, what is left is added to what is sent, a third at a time, up to 4 deg.
                steady = np.abs(target[:5] - last_target[:5]) < 0.003 if last_target is not None else np.zeros(5, bool)
                still = np.abs(q[:5] - last_q[:5]) < 0.003 if last_q is not None else np.zeros(5, bool)
                trim[steady & still] += 0.35 * (target[:5] - q[:5])[steady & still]
                trim[:] = np.clip(trim, -TRIM_MAX, TRIM_MAX)
                last_target, last_q = target.copy(), q.copy()
                sent = target.copy()
                sent[:5] = np.clip(target[:5] + trim, self.lo[:5], self.hi[:5])
                self.ask(cmd="goto", counts={j: float(v) for j, v in self.model.to_counts(sent).items()})
                path.append(info["G"][0].copy())
                rec.append([round(time.time() - t0, 3)] + q.round(4).tolist() + target.round(4).tolist() + [int(info["held"][0])])
                with self.lock:
                    self.desk.paths = [(np.array(plan["G"]), COL["path"]), (np.array(path), (0.1, 0.1, 0.1, 0.9))]
                self.job_msg = f"step {k + 1}: " + ("carrying the box" if info["held"][0] else "reaching for the box")
                if let_go is not None:
                    if let_go.update(q[None], env.tgt, env.seen_dims[:, 1])[0]:
                        break
                elif done[0] and method != "scripted":     # the scripted path goes on to its end: jaws open, hand up clear of the box.
                    break                                  # (Stopping when the model first called the box placed left the hand round it, and the way back knocked it over.)
                time.sleep(max(0.0, arm_rl.DT - (time.time() - tick)))
        except Exception:                                  # a run that is stopped or fails is kept too: that is the one that needs reading
            try:
                os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
                with open(os.path.join(OUT, "runs", time.strftime("run_%Y%m%d_%H%M%S_stopped.json")), "w") as f:
                    json.dump(dict(result=dict(stopped=True, method=method, seconds=round(time.time() - t0, 1), stand_in=self.demo), start=start,
                                   columns="seconds, six joints read (rad), six joints asked for (rad), the rule's belief that the box is held", steps=rec), f)
            except Exception:
                pass
            raise
        placed = bool(let_go.count[0] >= 2) if let_go is not None else bool(info["won"][0])
        seconds = time.time() - t0
        end = time.time() + 3.0                            # the jaws are given time to open before the hand moves away from the box
        while time.time() < end and abs(self.q[5] - env.tgt[0, 5]) > 0.06:
            self.check_go()
            time.sleep(0.05)
        res = dict(at=time.strftime("%H:%M:%S"), method=method, policy=self.policy_name if method == "policy" else None, finished_as_predicted=placed,
                   seconds=round(seconds, 1), predicted_seconds=round(plan["seconds"], 1), model_joules=round(float(info["joules"][0]), 1),
                   predicted_joules=round(plan["joules"], 1), servo_load_s=round(self.load_s - load0, 1), stand_in=self.demo)
        if self.demo:
            e = self.world.env
            res["box_really_moved_to_mm_of_place"] = round(1000 * float(np.linalg.norm(e.box[0, :2] - pl)), 1)
            res["box_really_let_go"] = bool(not e.held[0])
        self.runs.append(res)
        saved = os.path.join(OUT, "runs", time.strftime("run_%Y%m%d_%H%M%S.json"))
        try:                                               # every run is kept: what it was given and, step by step, the joints as read and as asked for
            os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
            with open(saved, "w") as f:
                json.dump(dict(result=res, start=start, columns="seconds, six joints read (rad), six joints asked for (rad), the rule's belief that the box is held", steps=rec), f)
        except Exception as e:
            self.note(f"The run's record was not saved ({type(e).__name__}: {e}).")
        self.note(f"Run ended after {res['seconds']} s. The arm goes up and aside, then the camera says where the box is.")
        self.job_msg = "back to the ready pose"
        time.sleep(0.4)
        after = self.world.env.box[0] if self.demo else None        # the stand-in knows where the box really went
        self.to_ready(self.a.run_speed, avoid=(float(pl[0]), float(pl[1]), DESK_Z + float(box["dims"][2])) if method == "scripted" else None)
        try:
            self.job_msg = "aside, so the camera sees the box"
            aside = self.start_pose().copy()
            aside[0] = np.clip(np.radians(-60.0 if pl[1] < 0 else 60.0), self.lo[0], self.hi[0])     # to the side away from the place
            self.move_to(aside)
            verdict = self.camera_verdict(np.asarray(box["pos"], float)[:2], np.asarray(pl, float))
            res.update(verdict)
            with open(saved) as f:
                kept = json.load(f)
            kept["result"] = res
            with open(saved, "w") as f:
                json.dump(kept, f)
            self.note("By the camera: " + verdict["camera_says"] + ".")
        except Exception as e:
            self.note(f"The camera gave no verdict on this run ({type(e).__name__}: {str(e)[:120]}).")
        self.ask(cmd="speed", deg_s=FIRST_SPEED)
        with self.lock:
            self.plan_key = None
            self.series += 1                               # the next run gets a new place
            self.box, self.plan, self.box_msg = None, None, "looking for the box again after the run"     # the box has been moved: nothing measured before the run may be used for the next one
        self.job_msg = "done"

    def camera_verdict(self, was, place):
        """Where the box stands after a run, from the camera with the arm out of its way: set down (within 30 mm of the
        place), moved but not there, or not moved. This, not the model's belief, is the result of a real run."""
        seen, end = [], time.time() + 6.0
        stamp = None
        while len(seen) < 5 and time.time() < end:
            time.sleep(0.25)
            fr = self.frame
            if fr is None or fr[2] == stamp:
                continue
            stamp = fr[2]
            b = find_box(fr[1], self.K, self.T, DESK_Z, self.arm_points(self.q))
            if b is not None and b["known"] and not b["hidden"]:
                seen.append(b["pos"][:2])
        if len(seen) < 3:
            return dict(camera_says="the box is not seen standing on the desk (fallen, or out of the reach area)", camera_placed=False)
        at = np.median(np.array(seen), axis=0)
        off, moved = float(np.linalg.norm(at - place)), float(np.linalg.norm(at - was))
        out = dict(camera_box=at.round(4).tolist(), camera_mm_from_place=round(1000 * off, 1), camera_mm_moved=round(1000 * moved, 1), camera_placed=bool(off < 0.030))
        out["camera_says"] = (f"the box was set down {1000 * off:.0f} mm from its place" if off < 0.030 else
                              f"the box was not moved (it stands {1000 * moved:.0f} mm from where it was)" if moved < 0.020 else
                              f"the box was moved {1000 * moved:.0f} mm but stands {1000 * off:.0f} mm from its place")
        return out

    # ------------------------------------------------------------------------------------------------ the 3D view
    def render_loop(self):
        import cv2
        while self.alive:
            t0 = time.time()
            if t0 - self.watch["view"] > 3.0:
                time.sleep(0.2)
                continue
            try:
                with self.lock:
                    plan, v = self.plan, dict(self.view)
                    busy = self.job is not None
                if plan is not None and plan.get("steps", 0) > 0 and not busy:
                    n = len(plan["q"])
                    f = self.plan_frame % (n + 12)                    # the motion, then a short rest on its last frame
                    self.plan_frame += 1
                    i = min(f, n - 1)
                    self.desk.set_ghost(plan["q"][i])
                    self.desk.set_object(plan["boxes"][i], float(plan["yaw"][i]), ghost=True) if plan["held"][i] or i == n - 1 else self.desk.set_object(None, ghost=True)
                    self.desk.paths = [(np.array(plan["G"]), COL["path"])]
                elif not busy:
                    self.desk.set_ghost(None)
                    self.desk.set_object(None, ghost=True)
                    self.desk.paths = []
                else:
                    self.desk.set_ghost(None)
                    self.desk.set_object(None, ghost=True)
                img = self.desk.view(azimuth=v["az"], elevation=v["el"], distance=v["dist"])
                ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.jpg["view"] = buf.tobytes()
            except Exception as e:
                self.note(f"3D view: {type(e).__name__}: {e}")
                time.sleep(1.0)
            time.sleep(max(0.0, 0.1 - (time.time() - t0)))

    # ------------------------------------------------------------------------------------------------ training
    def train_start(self, run, iters):
        if self.train is not None and self.train["proc"].poll() is None:
            raise RuntimeError("a training run is already going")
        run = "".join(c for c in str(run) if c.isalnum() or c in "_-")[:30] or "box_1"
        iters = int(np.clip(int(iters), 10, 1000))
        folder = os.path.join(OUT, "arm_rl", run)
        os.makedirs(folder, exist_ok=True)
        log = open(os.path.join(folder, "console.txt"), "w")
        # with contact physics (arm_contact.py): a grasp counts only if the box really leaves the desk. arm_rl.py's own training has no contact
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "arm_contact.py"), "train", "--run", run, "--iters", str(iters)], stdout=log, stderr=subprocess.STDOUT)
        self.train = dict(run=run, iters=iters, proc=proc, folder=folder, started=time.time())
        self.note(f"Training {run} started, with contact physics: scripted tries first (a few minutes), then {iters} rounds of {256 * 64:,} decisions.")

    def train_stop(self):
        if self.train is None or self.train["proc"].poll() is not None:
            st = self.train_state()
            if not st.get("outside"):
                return
            folder = os.path.join(OUT, "arm_rl", st["run"])
        else:
            folder = self.train["folder"]
        open(os.path.join(folder, "stop"), "w").close()                               # arm_rl.py ends its round, saves and measures the policy
        self.note("Training asked to stop after this round.")

    def train_keep(self):
        """Copy the training folder's policy to perception/policies under the run's name."""
        if self.train is None:
            raise RuntimeError("no training run in this session")
        src = os.path.join(self.train["folder"], "policy.npz")
        if not os.path.exists(src):
            raise RuntimeError("that run has not saved a policy yet")
        os.makedirs(POLICIES, exist_ok=True)
        import shutil
        shutil.copyfile(src, os.path.join(POLICIES, self.train["run"] + ".npz"))
        res = os.path.join(self.train["folder"], "result.json")
        if os.path.exists(res):
            shutil.copyfile(res, os.path.join(POLICIES, self.train["run"] + ".json"))
        self.pick_policy(self.train["run"])

    def train_state(self):
        t = self.train
        folders = sorted(glob.glob(os.path.join(OUT, "arm_rl", "*", "log.jsonl")), key=lambda f: os.path.getctime(os.path.dirname(f)))      # the run begun last
        folder = t["folder"] if t else (os.path.dirname(folders[-1]) if folders else None)
        out = dict(running=bool(t and t["proc"].poll() is None), run=os.path.basename(folder) if folder else None, rows=[], result=None, shown=None, measured=None, contact=False)
        finished = False
        if folder and os.path.exists(os.path.join(folder, "log.jsonl")):
            with open(os.path.join(folder, "log.jsonl")) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("finished"):
                        finished = True
                    if r.get("counted"):
                        out["contact"] = True                      # this run's counts come from contact physics, not from the grasp rule
                    if r.get("stage") == "shown":
                        out["shown"] = dict(round=0, of=None, placed=None, scripted=r["scripted_placed"], episodes=r["demonstrations"], seconds=r["seconds"])
                    elif r.get("stage") == "imitating":
                        out["shown"] = dict(out["shown"] or {}, round=r["round"], of=r["of"], placed=r["placed"], picked_up=r["picked_up"], seconds=r["seconds"])
                    if "measured_placed" in r:
                        out["measured"] = dict(placed=r["measured_placed"], seconds=r["measured_seconds"], joules=r["measured_joules"], steps=r["steps"])
                    if "steps" in r:
                        out["rows"].append([r["steps"], r["placed"], r["picked_up"], r.get("task_seconds"), r.get("task_joules"), r["seconds"], r.get("of"), r.get("iteration")])
        if folder and not out["running"] and not finished and not t:      # a run started outside this panel (from a terminal) that is still writing
            newest = max(os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder))
            out["running"] = time.time() - newest < 900
            out["outside"] = out["running"]
        if folder and os.path.exists(os.path.join(folder, "result.json")) and not out["running"]:
            with open(os.path.join(folder, "result.json")) as f:
                r = json.load(f)
            if "with_errors" in r:
                out["result"] = dict(with_errors=r["with_errors"], without_errors=r["without_errors"])
            else:                                                  # a run of arm_contact.py
                out["result"] = dict(contact=[["boxes near the OAK-D Lite's, with errors", r["boxes_near"]], ["the OAK-D Lite's box, with errors", r["the_box"]],
                                              ["the OAK-D Lite's box, no errors", r["the_box_no_errors"]], ["scripted path, the OAK-D Lite's box, with errors", r["scripted_the_box"]]])
        return out

    # ------------------------------------------------------------------------------------------------ the page's data
    def snapshot(self):
        self.last_seen = time.time()
        with self.lock:
            s, q, box, plan, cal = self.state, self.q, self.box, self.plan, self.cal
            arm = dict(ok=s is not None, msg=self.arm_msg, mode=s["mode"] if s else "none", note=s["msg"] if s else "", speed=s["speed"] if s else None, volts=self.volts, joints=[])
            if s is not None:
                tq = self.model.to_rad(s["target"])
                for i, j in enumerate(JOINTS):
                    st = s["stat"].get(j, {})
                    arm["joints"].append(dict(name=j, counts=int(s["pos"][j]), deg=round(float(np.degrees(q[i])), 1), goal=round(float(np.degrees(tq[i])), 1),
                                              lo=round(float(np.degrees(self.lo[i])), 1), hi=round(float(np.degrees(self.hi[i])), 1),
                                              load=st.get("load"), temp=st.get("temp")))
                G, _, tip, _ = self.chain.fk(q[None])
                arm["hand"] = [round(float(v), 3) for v in G[0]]
            out = dict(demo=self.demo, arm=arm, log=self.log[-14:], job=self.job, job_msg=self.job_msg, click=self.click_mode, method=self.method,
                       camera=dict(ok=self.frame is not None, msg=self.cam_msg, fps=round(self.fps, 1), size=list(self.frame[0].shape[1::-1]) if self.frame else None),
                       cal=dict(ok=cal is not None, msg=self.cal_msg, points=[dict(n=i + 1, left=p.get("left_mm")) for i, p in enumerate(self.points)],
                                rms=cal["left_over_mm"]["rms"] if cal else None, worst=cal["left_over_mm"]["worst"] if cal else None,
                                zeros={j: cal["joint_offsets_deg"][j] for j in JOINTS[1:4]} if cal else None,
                                camera_at=cal["camera_position_in_arm_frame_m"] if cal else None, depth_scale=cal.get("depth_scale") if cal else None),
                       detector=dict(on=self.det_on, found=self.det_found, ms=round(self.det_ms), prompt=BOX_PROMPT),
                       box=None, place=[round(float(v), 3) for v in self.place] if self.place is not None else None, place_auto=self.place_auto,
                       policy=self.policy_name, policies=[p["name"] for p in self.policies()], runs=self.runs[-6:], view=self.view,
                       policy_meta=dict(steps=self.policy.meta.get("steps"), stats=self.policy.meta.get("stats"), made=self.policy.meta.get("made")) if self.policy else None)
            if box is not None:
                d = box["dims"]
                out["box"] = dict(pos=[round(float(v), 3) for v in box["pos"]], yaw=round(float(np.degrees(box["yaw"])), 0), dims=[round(1000 * float(v)) for v in d],
                                  graspable=bool(d[1] <= arm_rl.WIDEST), points=box["points"], known=box["known"], hidden=box["hidden"])
            else:
                out["box_msg"] = self.box_msg if self.T is not None else "calibrate the camera to the arm first: then the box is found from the depth picture"
            if plan is not None:
                out["plan"] = dict(method=plan["method"], won=bool(plan["won"]), problems=plan.get("problems", []), steps=plan.get("steps", 0))
                if plan.get("steps", 0) > 0:
                    out["plan"].update(seconds=round(plan["seconds"], 1), joules=round(plan["joules"], 1), travel=round(float(np.degrees(plan["travel"]))),
                                       place_error=round(1000 * plan["place_error"], 1), spare=round(float(np.degrees(plan["spare_rad"])), 1),
                                       watts=[round(float(w), 2) for w in plan["watts"]], held=[bool(h) for h in plan["held"]])
                    if plan.get("contact") and plan["contact"].get("off_mm") is not None:
                        out["plan"]["contact_off"] = plan["contact"]["off_mm"]
                    out["plan"]["by_contact"] = bool(plan.get("by_contact"))
        out["train"] = self.train_state()
        return out

    def act(self, name, a):
        if name == "stop":
            self.stop()
        elif name == "connect":
            threading.Thread(target=self.connect, daemon=True).start()
        elif name == "power_on":
            if not a.get("confirm"):
                raise RuntimeError("not confirmed")
            self.power(True)
        elif name == "hold":
            self.stop_flag.set()
            self.ask(cmd="hold")
            self.note("Holding here.")
        elif name == "home":
            self.ask(cmd="home")
            self.note("Returning to the pose the arm was powered on in.")
        elif name == "ready":
            self.start("To the ready pose", self.to_ready)
        elif name == "speed":
            self.ask(cmd="speed", deg_s=float(a["deg_s"]))
        elif name == "jog":
            self.jog(a["joint"], float(a["deg"]))
        elif name == "view":
            with self.lock:
                self.view = dict(az=float(a["az"]) % 360.0, el=float(np.clip(a["el"], -89, -2)), dist=float(np.clip(a["dist"], 0.35, 2.5)))
        elif name == "click_mode":
            self.click_mode = a["mode"] if a["mode"] in ("none", "calibrate", "place") else "none"
        elif name == "click":
            self.click(float(a["u"]), float(a["v"]))
        elif name == "undo_point":
            with self.lock:
                self.points = self.points[:-1]
        elif name == "clear_points":
            with self.lock:
                self.points = []
        elif name == "desk_check":
            self.note(self.desk_depth_check())
        elif name == "snap":                                           # the last pictures, kept for working on the box finder (out/ is not in the repository; delete after use)
            with self.lock:
                rgb, depths = self.frame[0].copy(), [d.copy() for d in self.depths]
            f = os.path.join(OUT, "snap_" + time.strftime("%H%M%S") + ".npz")
            np.savez_compressed(f, rgb=rgb, depths=np.stack(depths), K=self.K, T=self.T, q=self.q if self.q is not None else np.zeros(6))
            self.note("Pictures kept for the box finder: " + os.path.basename(f))
        elif name == "reload_calibration":
            self.reload_calibration()
        elif name == "desk_fit":
            if self.job is not None:
                raise RuntimeError("something is running: fit the depth once it has ended")
            self.note(self.desk_depth_fit())
        elif name == "solve":
            self.solve()
        elif name == "drop_worst":
            with self.lock:
                if not self.points or self.points[0].get("left_mm") is None:
                    raise RuntimeError("solve first: then the worst point is known")
                worst = max(range(len(self.points)), key=lambda i: self.points[i].get("left_mm") or 0.0)
                gone = self.points.pop(worst)
            self.note(f"Dropped point {worst + 1} ({gone['left_mm']} mm left over).")
            self.solve()
        elif name == "place_auto":
            with self.lock:
                self.place_auto, self.plan_key = True, None
        elif name == "method":
            with self.lock:
                self.method, self.plan_key = ("scripted" if a["method"] == "scripted" else "policy"), None
        elif name == "policy":
            self.pick_policy(a["name"])
        elif name == "predict":
            with self.lock:
                self.plan_key = None
        elif name == "run":
            if not a.get("confirm"):
                raise RuntimeError("not confirmed")
            if self.state is None or self.state["mode"] != "on":
                raise RuntimeError("power the arm on first")
            self.start("Pick and place", self.run_plan)
        elif name == "detector":
            self.det_on = bool(a["on"])
            if not self.det_on:
                self.det_found = None
        elif name == "train_start":
            self.train_start(a.get("run", "box_1"), a.get("iters", 600))
        elif name == "train_stop":
            self.train_stop()
        elif name == "train_watch":
            run = self.train_state()["run"]
            if not run:
                raise RuntimeError("no training run yet")
            self.method = "policy"
            self.pick_policy(run + " (training folder)")
            if self.policy is None:
                raise RuntimeError(f"run {run} has not saved a policy yet: it does after its first stage")
        elif name == "train_keep":
            self.train_keep()
        elif name == "demo_point" and self.demo:
            if self.state["mode"] != "off":
                raise RuntimeError("the stand-in arm is moved by hand only with its torque off")
            for _ in range(12):                               # a pose in which the camera sees the tip, as a person would choose
                self.world.pose_by_hand()
                with self.lock:
                    self.depths = []
                end = time.time() + 8.0
                while len(self.depths) < 2 and time.time() < end:
                    time.sleep(0.05)
                u, v = self.world.tip_pixel()
                size = self.frame[0].shape
                z = self.depth_at(int(u), int(v)) if 8 < u < size[1] - 8 and 8 < v < size[0] - 8 else None
                if z is not None and abs(z - self.world.tip_depth()) < 0.012:
                    break
            else:
                raise RuntimeError("the stand-in found no pose with the tip in view")
            self.add_point(u + np.random.normal(0, 1.0), v + np.random.normal(0, 1.0))
        elif name == "demo_box" and self.demo:
            self.world.place()
            with self.lock:
                self.place_auto = True
        else:
            raise RuntimeError(f"unknown command {name!r}")

    def close(self):
        self.alive = False
        self.stop_flag.set()
        try:
            if self.arm is not None:
                self.arm.close()                           # ArmLink ends its program, which switches the torque off
        except Exception:
            pass
        try:
            if self.cam is not None:
                self.cam.close()
        except Exception:
            pass
        if self.train is not None and self.train["proc"].poll() is None:
            self.train_stop()


def handler(app, port):
    page_path = os.path.join(HERE, "desk_panel.html")
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, code, body, kind="application/json"):
            if not isinstance(body, bytes):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def stream(self, key):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = None
            try:
                while app.alive:
                    app.watch[key] = time.time()
                    jpg = app.jpg[key]
                    if jpg is None or jpg is last:
                        time.sleep(0.03)
                        continue
                    last = jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionError, OSError):
                pass
            self.close_connection = True

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.send(403, "{}")
            path = self.path.split("?")[0]
            if path == "/":
                with open(page_path, encoding="utf-8") as f:
                    return self.send(200, f.read().replace("__TOKEN__", app.token), "text/html; charset=utf-8")
            if path in ("/view.mjpg", "/camera.mjpg"):
                return self.stream(path[1:-5])
            if path == "/api/state":
                return self.send(200, json.dumps(app.snapshot()))
            self.send(404, "{}")

        def do_POST(self):
            if self.headers.get("Host") not in hosts or self.headers.get("X-Panel-Key") != app.token:
                return self.send(403, json.dumps(dict(error="this page's key is missing: reload the page")))
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                app.act(self.path.rsplit("/", 1)[-1], body)
                self.send(200, json.dumps(dict(ok=True)))
            except Exception as e:
                self.send(200, json.dumps(dict(error=str(e)[:400])))
    return H


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", action="store_true", help="a stand-in camera and arm (simulated): nothing needs to be plugged in")
    ap.add_argument("--port", type=int, default=8796, help="the page's port on this computer")
    ap.add_argument("--arm-port", default="COM3")
    ap.add_argument("--id", default="chase_arm", help="the name the arm was calibrated under in LeRobot")
    ap.add_argument("--torque", type=int, default=500, help="working torque limit, of 1000")
    ap.add_argument("--run-speed", type=float, default=RUN_SPEED, help="speed limit during a run, degrees a second")
    ap.add_argument("--no-detector", action="store_true", help="do not load the object detector (the box is found from depth either way)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--keep", action="store_true", help="with --demo: keep the stand-in's last calibration")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    app = App(a)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app, a.port))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{a.port}/"
    print("desk panel at", url, "(this computer only). Ctrl+C ends it and switches the arm's torque off.", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()


if __name__ == "__main__":
    main()
