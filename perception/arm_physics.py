"""Is a pick-up that the training simulation counts as done a real one? The same policy, with contact physics.

arm_rl.py's simulation decides by a rule whether the jaws have the box (it is between them, they reach down its
sides, they are shut to its width). That is fast, and it can flatter a policy. Here the same policy (or the scripted
path) drives the SO-101's MuJoCo model instead: position servos with the model file's gains and torque limit, a free
box with mass and friction on a desk, the jaws as solid shapes. The rule is still run alongside, fed with the joint
angles of this arm, exactly as desk_panel.py runs it on the real arm; what is counted is what the box really did.

    ~/perception-env/Scripts/python perception/arm_physics.py --policy perception/out/arm_rl/box_3/policy.npz --n 100
    ~/perception-env/Scripts/python perception/arm_physics.py --scripted --n 100
    ~/perception-env/Scripts/python perception/arm_physics.py --policy P --the-box --n 60 --video out.mp4      # --flat: the box lying down

What this has that the training simulation has not: contact, friction, a box that slides, tips and falls, servo
torque limits, the arm's own weight on its servos. What neither has: the real servos' backlash and dead band as
measured, the real box's flaps and give, the camera's real error on this desk.

The fixed jaw's collision shape: MuJoCo collides a mesh as its convex hull, and the hull of the hand's printed part
(palm and fixed jaw in one piece) fills a third of the gap between the jaws. It is replaced here by four boxes
measured from the same mesh (palm, and the finger in three steps). The moving jaw's hull is the jaw, and is kept.
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arm_rl  # noqa: E402
import desk_sim  # noqa: E402
from arm_model import ASSETS, JOINTS, TOOL  # noqa: E402
from arm_rl import DESK_Z, DT, READY, STEPS  # noqa: E402

FRICTION = 0.6            # box against jaw and desk (card on printed plastic and on a desk: 0.4 to 0.7; not measured)
GRIP_NM = 1.5             # N m the gripper's servo may give: LeRobot's SO follower sets its Max_Torque_Limit to 500 of 1000 (so_follower.py)
ARM_NM = None             # N m the five arm servos may give; None is the model's own 3.35. arm_server.py runs every servo at Torque_Limit 500 of 1000: about 1.6
STEP = 0.002


class Physics:
    def __init__(self, dims, kg, friction=FRICTION, grip_nm=GRIP_NM):
        A = mujoco.mjtGeom
        spec = mujoco.MjSpec.from_file(os.path.join(ASSETS, "so101_new_calib.xml"))
        spec.meshdir = ASSETS
        desk_sim.Desk._tint(spec)                            # the arm in the colours the desk panel draws it in
        spec.option.timestep = STEP
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        w = spec.worldbody
        w.add_geom(name="desk", type=A.mjGEOM_PLANE, size=[1, 1, 0.05], pos=[0, 0, DESK_Z], rgba=list(desk_sim.COL["desk"]))
        w.add_light(pos=[0.4, -0.6, 1.4], dir=[-0.2, 0.4, -1.0], diffuse=[0.8, 0.8, 0.8])
        # the hand's printed part: boxes in place of its hull (see the top of the file). Axes of the gripper-frame site:
        # x out along the jaws, y the pivot axis, z the closing direction; numbers are metres from the grip point.
        hand = spec.body("gripper")
        for g in hand.geoms:
            if g.meshname == "wrist_roll_follower_so101_v1" and g.contype:
                g.contype, g.conaffinity = 0, 0
        site = spec.site("gripperframe")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(site.quat))
        R, at = R.reshape(3, 3), np.array(site.pos) + R.reshape(3, 3) @ TOOL
        for name, (x0, x1), half_y, (z0, z1) in (("palm", (-0.077, -0.046), 0.025, (-0.053, 0.014)), ("finger_a", (-0.046, -0.020), 0.011, (-0.050, -0.0305)),
                                                 ("finger_b", (-0.020, 0.006), 0.008, (-0.042, -0.0285)), ("finger_c", (0.006, 0.029), 0.006, (-0.035, -0.0270))):
            hand.add_geom(name=name, type=A.mjGEOM_BOX, size=[(x1 - x0) / 2, half_y, (z1 - z0) / 2], pos=list(at + R @ [(x0 + x1) / 2, 0, (z0 + z1) / 2]),
                          quat=list(site.quat), rgba=[0.9, 0.87, 0.76, 1], group=3)
        box = w.add_body(name="box", pos=[0.2, 0, DESK_Z + dims[2] / 2])
        box.add_freejoint()
        box.add_geom(name="box", type=A.mjGEOM_BOX, size=list(np.asarray(dims) / 2), mass=float(kg), rgba=[0.08, 0.08, 0.09, 1],
                     friction=[friction, 0.01, 0.001], condim=4, priority=2)
        spec.actuator("gripper").forcerange = [-grip_nm, grip_nm]
        if ARM_NM:
            for j in JOINTS[:5]:
                spec.actuator(j).forcerange = [-ARM_NM, ARM_NM]
        for j in JOINTS:                                     # each servo's torque, read out for the energy count
            spec.add_sensor(name="torque_" + j, type=mujoco.mjtSensor.mjSENS_ACTUATORFRC, objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=j)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.adr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.act = np.array([m.actuator(j).id for j in JOINTS])
        self.box_adr = m.joint(m.body("box").jntadr[0]).qposadr[0]
        self.box_id, self.dims = m.body("box").id, np.asarray(dims, float)

    def start(self, q_true, box, yaw):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.adr] = q_true
        d.ctrl[self.act] = q_true
        d.qpos[self.box_adr:self.box_adr + 3] = [box[0], box[1], DESK_Z + self.dims[2] / 2 + 0.0005]
        d.qpos[self.box_adr + 3:self.box_adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for _ in range(int(0.3 / STEP)):
            mujoco.mj_step(m, d)

    def advance(self, target, seconds=DT):
        """The servos' targets move evenly to `target` over the time (a servo with a speed limit, not a jump)."""
        n, was, loss = int(round(seconds / STEP)), self.d.ctrl[self.act].copy(), 0.0
        for k in range(n):
            self.d.ctrl[self.act] = was + (np.asarray(target) - was) * (k + 1) / n
            mujoco.mj_step(self.m, self.d)
            loss += float(((self.d.sensordata[:6] / arm_rl.STALL_NM) ** 2).sum())
        self.watts = arm_rl.STALL_W * loss / n                # the six servos' winding loss over this stretch (goes as torque squared), as arm_contact.py counts it

    @property
    def q(self):
        return self.d.qpos[self.adr].copy()

    def box_now(self):
        """Centre, and how far the box's own up axis is from straight up (rad)."""
        R = self.d.xmat[self.box_id].reshape(3, 3)
        return self.d.xpos[self.box_id].copy(), float(np.arccos(np.clip(R[2, 2], -1, 1)))


class Released:
    """Has the arm let go of what it held? Told from measured joint angles alone, so the real arm can tell it the same
    way: the jaws stood still, held open by something the box's width while asked to close further, and have since
    opened 8 mm wider than the box, two decisions running. A policy trained with contact (arm_contact.py) is stopped there:
    its training tries ended at that moment, and it has never practised what comes after."""

    def __init__(self, n=1):
        self.shut, self.count, self.last = np.zeros(n, bool), np.zeros(n, int), np.full(n, np.nan)

    def reset(self, idx):
        self.shut[idx], self.count[idx], self.last[idx] = False, 0, np.nan

    def update(self, qm, tgt, width):
        a = arm_rl.aperture(qm[:, 5])
        still = np.abs(qm[:, 5] - self.last) < 0.01                      # jaws that are still closing on nothing are not holding anything
        self.last = qm[:, 5].copy()
        self.shut |= still & (tgt[:, 5] < qm[:, 5] - 0.08) & (np.abs(a - width) < 0.008)
        self.count = np.where(self.shut & (a > width + 0.008), self.count + 1, 0)
        return self.count >= 2


def shot(r, ph, cam, held, rise_mm):
    """One picture of the scene with what the rule believes and what the box is really doing written on it."""
    import cv2
    r.update_scene(ph.d, cam)
    im = r.render().copy()
    cv2.rectangle(im, (0, 0), (640, 54), (255, 255, 255), -1)
    cv2.putText(im, "the rule: " + ("HOLDING the box" if held else "not holding"), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 40, 30) if held else (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(im, "contact physics: box %.0f mm off the desk" % max(rise_mm, 0.0), (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 110, 40) if rise_mm >= 12 else (60, 60, 60), 2, cv2.LINE_AA)
    return im


def one(policy, scripted, box, yaw, dims, place, kg, seen=None, off=None, frames=None, friction=FRICTION, q0=None, trace=None, speed=None):
    """One try. seen: (box, yaw, dims) as the camera would give them (default: the truth). off: the joints' zero errors, rad.
    speed: the arm program's speed limit in deg/s (arm_server.py moves each servo's goal, the gripper's too, no
    faster than this); None is no limit."""
    seen = seen or (box, yaw, dims)
    off = np.zeros(6) if off is None else np.asarray(off, float)
    ph = Physics(dims, kg, friction)
    ph.start((READY if q0 is None else np.asarray(q0, float)) + off, box, yaw)
    rest = ph.box_now()[0]
    env = arm_rl.GraspEnv(1, random=False, limits=arm_rl.ARM_LIMITS)
    env.grab_tol, env.grab_still = 0.006, bool(scripted)     # as desk_panel.py sets them for the real arm
    env.reset(np.array([0]), q0=(ph.q - off)[None], box=np.asarray(seen[0], float)[None], yaw=np.array([seen[1]]), dims=np.asarray(seen[2], float)[None],
              place=np.asarray(place, float)[None])
    act = arm_rl.Scripted(env) if scripted else (lambda obs, e: policy(obs))
    out = dict(planned=True, rule_picked_up=False, rule_placed=False, lifted=False, lift_mm=0.0, steps=0)
    if scripted and not act.planned[0]:
        return dict(out, planned=False, set_down=False, off_mm=None, tipped=False, why=act.why[0])
    r = mujoco.Renderer(ph.m, 480, 640) if frames is not None else None

    def keep():                                              # one row of the motion as it really went, for predict()
        R = ph.d.xmat[ph.box_id].reshape(3, 3)
        trace.append((ph.q, env.chain.fk((ph.q - off)[None])[0][0], ph.d.xpos[ph.box_id].copy(), float(np.arctan2(R[1, 0], R[0, 0])),
                      bool(ph.d.xpos[ph.box_id][2] - rest[2] > 0.003), ph.watts))
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.elevation = [(box[0] + place[0]) / 2, (box[1] + place[1]) / 2, 0.05], 0.55, -20
    cam.azimuth = float(np.degrees(np.arctan2(box[1] + place[1], box[0] + place[0]))) + 150
    done = np.array([False])
    cmd = ph.q.copy()                                        # what the servos are asked for, when a speed limit holds it back from the target
    lim = None if speed is None else np.radians(speed) * DT

    def drive(target):
        if lim is None:
            ph.advance(target)
        else:
            cmd[:] = cmd + np.clip(target - cmd, -lim, lim)
            ph.advance(cmd)
    let_go = Released(1) if policy is not None and policy.meta.get("counted") else None      # a policy trained with contact stops when the arm has let go
    for k in range(STEPS):
        qm = ph.q - off
        env.q[0] = qm
        obs = env.obs()
        _, _, done, info = env.step(act(obs, env), auto_reset=False, q_now=qm[None])
        drive(env.tgt[0] + off)
        p, _ = ph.box_now()
        if info["grabbed"][0] and not out["rule_picked_up"]:          # the moment the rule first believes the jaws have the box: where is it really
            out["shoved_mm"] = round(1000 * float(np.linalg.norm(p[:2] - rest[:2])), 1)
            out["leaning_deg"] = round(float(np.degrees(ph.box_now()[1])), 1)
            out["jaw_gap_less_width_mm"] = round(1000 * float(arm_rl.aperture(qm[5:6])[0] - dims[1]), 1)
        out["rule_picked_up"] |= bool(info["grabbed"][0])
        out["lift_mm"] = max(out["lift_mm"], 1000 * float(p[2] - rest[2]))
        if trace is not None:
            keep()
        if r is not None:
            frames.append(shot(r, ph, cam, info["held"][0], 1000 * float(p[2] - rest[2])))
        out["steps"] = k + 1
        if let_go is not None:
            if let_go.update(qm[None], env.tgt, env.seen_dims[:, 1])[0]:
                out["let_go"] = True
                break
        elif done[0]:
            break
    out["rule_placed"] = bool(info["won"][0])
    target = env.tgt[0] + off
    target[5] = min(float(arm_rl.gripper_for(dims[1] + 0.03)), env.hi[5])        # jaws open, then the hand lifted away as desk_panel.py does it (shoulder lift first)
    for k in range(25):
        if k >= 10:
            target[1] += float(np.clip(READY[1] + off[1] - target[1], -0.06, 0.06))
        drive(target)
        if r is not None:
            frames.append(shot(r, ph, cam, False, 1000 * float(ph.box_now()[0][2] - rest[2])))
        if trace is not None:
            keep()
    p, tilt = ph.box_now()
    out["lifted"] = out["lift_mm"] >= 12.0
    out["off_mm"] = round(1000 * float(np.linalg.norm(p[:2] - place)), 1)
    out["tipped"] = bool(tilt > 0.26 or abs(p[2] - rest[2]) > 0.006)
    out["set_down"] = bool(out["lifted"] and out["off_mm"] < 15.0 and not out["tipped"])
    out["lift_mm"] = round(out["lift_mm"], 1)
    return out


def predict(policy, scripted, q0, box, yaw, dims, place, kg=0.06, ranges=None, speed=None):
    """What arm_rl.predict returns (the motion to draw, time, energy, how it ends), but as it goes with contact physics:
    the box only moves if the jaws really carry it. Energy is from the simulated servos' torques, the squeeze included."""
    trace = []
    out = one(policy, scripted, np.asarray(box, float), float(yaw), np.asarray(dims, float), np.asarray(place, float), kg, q0=q0, trace=trace, speed=speed)
    if not out["planned"]:
        return dict(won=False, why=out.get("why"), steps=0, contact=out)
    q, G, boxes, yaws, held, watts = (np.array(c) for c in zip(*trace))
    lo, hi = ranges if ranges is not None else arm_rl.joint_ranges(arm_rl.ARM_LIMITS)
    why = None if out["set_down"] else ("with contact physics the jaws do not lift the box" if not out["lifted"]
                                        else "with contact physics the box ends knocked over" if out["tipped"]
                                        else f"with contact physics the box ends {out['off_mm']:.0f} mm from its place")
    return dict(q=q, G=G, box=boxes, yaw=yaws, held=held, watts=watts, won=bool(out["set_down"]), why=why, steps=out["steps"], seconds=out["steps"] * DT, bump=0.0,
                joules=float(watts[:out["steps"]].sum() * DT), travel=float(np.abs(np.diff(q[:, :5], axis=0)).sum()), grabbed=bool(out["lifted"]), place_error=out["off_mm"] / 1000.0,
                spare_rad=float(np.minimum(q - (lo - arm_rl.MARGIN), (hi + arm_rl.MARGIN) - q).min()), contact=out)


def many(policy, scripted, n, seed, errors=True, the_box=False, friction=FRICTION, video=None, flat=False, speed=None, zero_x=1.0):
    draw = arm_rl.GraspEnv(n, seed=seed, random=errors, limits=arm_rl.ARM_LIMITS)       # the same boxes, places and errors as arm_rl.py's own measure
    rng = np.random.default_rng(seed)
    rows, frames = [], [] if video else None
    for i in range(n):
        box, yaw, dims, place, kg = draw.box[i].copy(), float(draw.yaw[i]), draw.dims[i].copy(), draw.place[i].copy(), float(draw.kg[i])
        seen = (draw.seen_box[i].copy(), float(draw.seen_yaw[i]), draw.seen_dims[i].copy())
        if the_box:                                          # the OAK-D Lite's box, standing on its long narrow side; the camera knows its sides
            dims, kg = np.array([0.110, 0.051, 0.027] if flat else [0.110, 0.027, 0.051]), 0.06
            box[2] = DESK_Z + dims[2] / 2
            seen = (np.append(seen[0][:2], box[2]), seen[1], dims.copy())
        rows.append(one(policy, scripted, box, yaw, dims, place, kg, seen, zero_x * draw.off[i] if errors else None, frames if (video and i < 6) else None, friction, speed=speed))
        rows[-1].update(dims_mm=(1000 * dims).round(0).tolist())
        if (i + 1) % 10 == 0:
            print(f"  {i + 1} of {n}: really set down {np.mean([r_['set_down'] for r_ in rows]):.2f}", flush=True)
    if video and frames:
        import imageio
        imageio.mimsave(video, frames, fps=10, quality=7)                    # ten decisions a second: the video runs at the arm's own speed
    got = lambda key: np.array([bool(r_[key]) for r_ in rows])
    planned, rule_up, rule_placed, lifted, down = got("planned"), got("rule_picked_up"), got("rule_placed"), got("lifted"), got("set_down")
    share = lambda a, b=None: None if (b is not None and not b.any()) else round(float(a.mean() if b is None else a[b].mean()), 3)
    return dict(tries=n, errors="camera and joint-zero errors as in training" if errors else "none", friction=friction,
                boxes=("the OAK-D Lite's box lying flat, 110 x 51 x 27 mm" if flat else "the OAK-D Lite's box, 110 x 27 x 51 mm standing") if the_box else "random boxes as in training",
                planned=share(planned),
                rule_says_picked_up=share(rule_up), really_lifted_12mm=share(lifted),
                rule_says_set_down=share(rule_placed), really_set_down_within_15mm_upright=share(down),
                false_pick_ups=share(~lifted, rule_up),          # of the tries the rule counted as picked up, the share where the box never left the desk
                false_set_downs=share(~down, rule_placed),       # of the tries the rule counted as set down, the share where the box is not there or lies tipped
                missed_by_the_rule=share(down & ~rule_placed),   # really set down, though the rule did not see it
                tipped_or_knocked_over=share(got("tipped")),
                place_error_mm_median=round(float(np.median([r_["off_mm"] for r_ in rows if r_["set_down"]])), 1) if down.any() else None), rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--no-errors", action="store_true")
    ap.add_argument("--the-box", action="store_true", help="only the OAK-D Lite's box, standing")
    ap.add_argument("--flat", action="store_true", help="with --the-box: lying on its wide side")
    ap.add_argument("--friction", type=float, default=FRICTION)
    ap.add_argument("--speed", type=float, help="the arm program's speed limit, deg/s (default: none, as in training)")
    ap.add_argument("--zero-x", type=float, default=1.0, help="the joints' zero errors made this many times larger (1: up to 0.86 deg at the arm joints)")
    ap.add_argument("--arm-nm", type=float, help="torque the five arm servos may give, N m (default: the model's 3.35; arm_server.py's 50 percent limit is about 1.6)")
    ap.add_argument("--video")
    ap.add_argument("--out")
    a = ap.parse_args()
    global ARM_NM
    ARM_NM = a.arm_nm
    policy = arm_rl.Policy(a.policy) if a.policy else None
    if policy is None and not a.scripted:
        ap.error("give --policy FILE or --scripted")
    res, rows = many(policy, a.scripted, a.n, a.seed, not a.no_errors, a.the_box, a.friction, a.video, a.flat, a.speed, a.zero_x)
    res["joint_zero_errors_x"] = a.zero_x
    res["speed_limit_deg_s"] = a.speed
    res["driver"] = "scripted path" if a.scripted else os.path.relpath(a.policy, HERE)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=res, tries=rows), f, indent=1)


if __name__ == "__main__":
    main()
