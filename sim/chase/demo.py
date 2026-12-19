"""Run the CHASE demonstration in MuJoCo and record every state for rendering.

One continuous physics run, no cuts and no teleporting:
  0. request           the robot stands while the person asks for their medicine (the dialogue is drawn on by shots.py)
  1. go from A to B    walk from the start to the shelf table, nose first (trained policy on the velocity command)
  2. grab at A         stand, reach, close the jaws on the bottle (friction only), lift, pull it in over the nose
  3. identify          turn to face the person; the OAK-D's view is rendered from its real position and field of view
  4. bring to B        walk to the coffee table beside the person, stand, set the bottle down, stow the arm

What is simulated: rigid-body dynamics and contacts, the walking policy, joint torque limits of the built joints,
the arm servos at STS3215 limits, the grasp. What is not: perception (object and person poses come from the
simulator), speech, the language model, mapping. The recording says so on screen.

    .venv/Scripts/python sim/chase/demo.py --out sim/chase/out/run.npz
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

import chase_model as cm
import control as ct
import scene as sc

FPS = 30


class Demo:
    def __init__(self, verbose=True):
        spec = cm.build_spec()
        sc.add_room(spec)
        self.m = cm.compile_model(spec)
        self.d = mujoco.MjData(self.m)
        self.scratch = mujoco.MjData(self.m)
        self.r = ct.Robot(self.m, self.d)
        self.r.reset(xy=sc.START, yaw=0.0)
        self.verbose = verbose
        self.frames, self.times, self.phase_of_frame = [], [], []
        self.phases = []                  # (start time, key, caption)
        self.phase = ("idle", "")
        self.every = round(1.0 / FPS / self.m.opt.timestep)
        self.stats = dict(max_tilt=0.0, max_tau=np.zeros(12), max_arm_force=0.0)
        self.bottle = self.m.body("bottle").id
        self.checks = {}

    # ---- bookkeeping
    @property
    def t(self):
        return self.d.time

    def set_phase(self, key, caption):
        self.phase = (key, caption)
        self.phases.append((round(self.t, 3), key, caption))
        if self.verbose:
            print(f"[{self.t:6.2f} s] {key}: {caption}   robot at ({self.r.pos[0]:.2f}, {self.r.pos[1]:.2f}) yaw {np.degrees(self.r.yaw):.0f}")

    def tick(self, seconds=None, steps=None):
        n = steps if steps is not None else max(1, round(seconds / self.m.opt.timestep))
        for _ in range(n):
            if self.r.k % self.every == 0:
                self.frames.append(self.d.qpos.copy())
                self.times.append(self.t)
                self.phase_of_frame.append(len(self.phases) - 1)
            self.r.step()
            s = self.stats
            s["max_tilt"] = max(s["max_tilt"], self.r.tilt_deg())
            s["max_tau"] = np.maximum(s["max_tau"], np.abs(self.r.tau))
            s["max_arm_force"] = max(s["max_arm_force"], float(np.abs(self.d.actuator_force[self.r.ix.arm_u]).max()))
            if self.r.tilt_deg() > 35:
                raise RuntimeError(f"robot fell at t = {self.t:.2f} s")

    # ---- legs
    def walk(self, waypoints, final_yaw=None, v_max=0.55, timeout=40.0):
        r = self.r
        r.policy_on = True
        r.kp, r.kd = ct.KP, ct.KD
        t_end = self.t + timeout
        for i, wp in enumerate(waypoints):
            last = i == len(waypoints) - 1
            while self.t < t_end:
                tol = 0.10 if last else 0.25                 # the last 0.1 m is the dock's: steering at a point this close makes the robot circle it
                dist = r.drive_to(wp, v_max=v_max, tol=tol)
                if dist < tol:
                    break
                self.tick(steps=ct.DECIMATION)
        if final_yaw is not None:
            self.turn(final_yaw)
        r.cmd[:] = 0

    def turn(self, yaw, timeout=12.0):
        r = self.r
        r.policy_on = True
        r.kp, r.kd = ct.KP, ct.KD
        t_end = self.t + timeout
        while self.t < t_end and abs(r.turn_to(yaw)) >= 0.03:
            self.tick(steps=ct.DECIMATION)
        r.cmd[:] = 0

    def stand(self, settle=0.8):
        """Stop stepping: zero command for a moment, then ease the legs to the standing pose and hold it on the
        PD loop. (Freezing the policy's last targets instead tips the robot over: they are a mid-step posture.)
        The body settles a few centimetres from where it stopped; the arm plans from the pose it ends in."""
        r = self.r
        r.cmd[:] = 0
        self.tick(0.2)
        r.policy_on = False
        start = r.leg_target.copy()
        n = round(0.3 / self.m.opt.timestep)
        for i in range(n):
            a = (i + 1) / n
            r.leg_target = (1 - a) * start + a * cm.STAND
            r.kp, r.kd = ct.KP + a * (ct.KP_STAND - ct.KP), ct.KD + a * (ct.KD_STAND - ct.KD)      # stiffen for standing
            self.tick(steps=1)
        self.tick(settle)
        if self.verbose:
            print(f"   standing at t = {self.t:.2f} s: ({r.pos[0]:.3f}, {r.pos[1]:.3f}) yaw {np.degrees(r.yaw):.1f}")

    def resume(self):
        self.r.last_action[:] = 0
        self.r.kp, self.r.kd = ct.KP, ct.KD                 # the gains the policy was trained with
        self.r.policy_on = True

    # ---- arm
    def arm(self, q5=None, grip=None, wait=True, timeout=6.0, extra=0.15):
        r = self.r
        if q5 is not None:
            r.arm_goal[:5] = q5
        if grip is not None:
            r.arm_goal[5] = grip
        if wait:
            t_end = self.t + timeout
            while self.t < t_end and not np.allclose(r.arm_goal, r.arm_cmd, atol=1e-6):
                self.tick(steps=4)
            self.tick(extra)

    def ik(self, target, q0=None, up=1.0):
        q, ep, er = ct.arm_ik(self.r, target, q0=q0 if q0 is not None else self.r.arm_cmd[:5], up=up, scratch=self.scratch)
        return q, ep, er

    def bottle_pos(self):
        return self.d.xpos[self.bottle].copy()

    def pan_axis_xy(self):
        return self.d.xanchor[self.m.joint(cm.ARM_PREFIX + "shoulder_pan").id][:2].copy()

    def tool_pos(self, commanded=True):
        """World position of the tool point (centre of a held 40 mm object), for the commanded or the actual arm pose."""
        m, d2 = self.m, self.scratch
        d2.qpos[:] = self.d.qpos
        if commanded:
            d2.qpos[self.r.ix.arm_q] = self.r.arm_cmd
        mujoco.mj_kinematics(m, d2)
        site = m.site(cm.ARM_PREFIX + "gripperframe").id
        return d2.site_xpos[site] + d2.site_xmat[site].reshape(3, 3) @ ct.TOOL

    def line_to(self, target, step=0.012, extra=0.15):
        """Move the tool point in a straight line, jaw axis vertical, by solving the IK every 12 mm."""
        target = np.asarray(target, float)
        start = self.tool_pos()
        n = max(1, int(np.ceil(np.linalg.norm(target - start) / step)))
        q = self.r.arm_cmd[:5].copy()
        worst = (0.0, 0.0)
        for i in range(1, n + 1):
            q, e, er = self.ik(start + (target - start) * i / n, q0=q, up=self.up)
            worst = (max(worst[0], e), max(worst[1], er))
            self.arm(q5=q, extra=0.0)
        self.tick(extra)
        return worst

    def side_of(self, xy):
        r = self.r
        u = np.asarray(xy[:2], float) - self.pan_axis_xy()
        dist = float(np.linalg.norm(u))
        u = np.append(u / dist, 0.0)
        side = 1.0 if (np.cos(r.yaw) * u[1] - np.sin(r.yaw) * u[0]) > 0 else -1.0   # +1: on the robot's left
        return u, side, dist

    def base_point(self, local):
        base = self.m.body("base_link").id
        return self.d.xpos[base] + self.d.xmat[base].reshape(3, 3) @ np.asarray(local, float)

    def pick(self):
        p = self.bottle_pos()
        u, side, dist = self.side_of(p)
        self.up = 1.0
        roll = -side * np.pi / 2
        pan = -side * np.pi / 2 + (self.r.yaw - np.arctan2(u[1], u[0]) + side * np.pi / 2)   # point the arm at the bottle
        grasp = np.array([p[0], p[1], p[2] + 0.005])
        self.checks["reach_needed_m"] = round(dist, 3)
        # raise the arm clear of the body with the jaws open, turn it to the bottle, then go in on a straight line
        self.arm(q5=[0.0, -0.9, 0.9, 0.6, 0.0], grip=1.25)
        # the bottle is straight ahead of the arm: hold the hand high and short of it, come down behind it, then go in level
        self.arm(q5=[pan, -1.0, 1.4, -0.4, roll])
        self.line_to(grasp - 0.08 * u + [0, 0, 0.05])
        e_pre = self.line_to(grasp - 0.07 * u + [0, 0, 0.012])
        e_at = self.line_to(grasp, extra=0.3)
        self.checks["pick_ik_error_mm_rad"] = [round(e_pre[0] * 1000, 2), round(e_pre[1], 4), round(e_at[0] * 1000, 2), round(e_at[1], 4)]
        z_before = self.bottle_pos()[2]
        self.arm(grip=-0.15, extra=0.6)                    # close: the servo stalls on the bottle at its torque limit
        self.line_to(grasp + [0, 0, 0.08], extra=0.3)
        self.checks["lift_mm"] = round(float(self.bottle_pos()[2] - z_before) * 1000, 1)

    def carry_pose(self):
        """Pull the bottle in over the nose, upright and inside the robot's own outline, and point the arm straight ahead."""
        u, side, dist = self.side_of(self.tool_pos())
        pan_xy = self.pan_axis_xy()
        z = self.base_point([0, 0, 0.38])[2]
        e = self.line_to(np.array([pan_xy[0] + 0.12 * u[0], pan_xy[1] + 0.12 * u[1], z]))
        self.checks["carry_ik_error_mm_rad"] = [round(e[0] * 1000, 2), round(e[1], 4)]
        q = self.r.arm_cmd[:5].copy()
        q[0] = 0.0
        self.arm(q5=q, extra=0.3)

    def place(self, xy, surface_z):
        u, side, dist = self.side_of(xy)
        self.checks["place_reach_needed_m"] = round(dist, 3)
        # the bottle may have settled in the jaws: measure where its base is relative to the tool point
        dz = self.bottle_pos()[2] - self.tool_pos(commanded=False)[2]
        z_set = surface_z + sc.BOTTLE_H / 2 - dz + 0.002
        q = self.r.arm_cmd[:5].copy()
        q[0] = -side * np.pi / 2 + (self.r.yaw - np.arctan2(u[1], u[0]) + side * np.pi / 2)
        self.arm(q5=q)
        e1 = self.line_to([xy[0], xy[1], z_set + 0.07])
        e2 = self.line_to([xy[0], xy[1], z_set], extra=0.4)
        self.checks["place_ik_error_mm_rad"] = [round(e1[0] * 1000, 2), round(e1[1], 4), round(e2[0] * 1000, 2), round(e2[1], 4)]
        self.arm(grip=1.2, extra=0.5)
        back = np.array([xy[0], xy[1], z_set + 0.015]) - 0.06 * u
        self.line_to(back)
        pan_xy = self.pan_axis_xy()
        self.line_to(np.array([pan_xy[0] + 0.25 * u[0], pan_xy[1] + 0.25 * u[1], self.base_point([0, 0, 0.36])[2]]))
        self.arm(q5=[self.r.arm_cmd[0], -0.9, 0.9, 0.6, 0.0], grip=0.0)
        self.arm(q5=[0.0, -0.9, 0.9, 0.6, 0.0])
        self.arm(q5=ct.ARM_STOW[:5], grip=ct.ARM_STOW[5], extra=0.4)

    def dock(self, xy, yaw, timeout=8.0):
        """Fine positioning before standing: small forward, sideways and turning commands until within 2 cm and 2 deg."""
        r = self.r
        r.policy_on = True
        r.kp, r.kd = ct.KP, ct.KD
        t_end = self.t + timeout
        good = 0
        while self.t < t_end and good < 20:          # inside the tolerance and slow for 0.4 s
            dx, dy = np.asarray(xy, float) - r.pos[:2]
            c, s_ = np.cos(r.yaw), np.sin(r.yaw)
            ex, ey, ew = c * dx + s_ * dy, -s_ * dx + c * dy, ct.wrap(yaw - r.yaw)
            v = self.d.qvel[r.ix.base_v:r.ix.base_v + 6]
            slow = np.hypot(v[0], v[1]) < 0.06 and abs(v[5]) < 0.15
            inside = abs(ex) < 0.025 and abs(ey) < 0.025 and abs(ew) < 0.03
            good = good + 1 if (inside and slow) else 0
            if inside:
                r.cmd[:] = 0
            else:
                # the policy stands still for commands under about 0.1, so errors outside the tolerance get at least that
                def push(e, tol, gain, lo, hi):
                    return 0.0 if abs(e) < tol else float(np.sign(e) * np.clip(gain * abs(e), lo, hi))
                r.cmd[:] = [push(ex, 0.015, 1.5, 0.14, 0.3), push(ey, 0.015, 1.5, 0.14, 0.25), push(ew, 0.02, 2.0, 0.2, 0.6)]
            self.tick(steps=ct.DECIMATION)
        r.cmd[:] = 0
        if self.verbose:
            print(f"   dock ended at t = {self.t:.2f} s, {'settled' if good >= 20 else 'timed out'}: ({r.pos[0]:.3f}, {r.pos[1]:.3f}) yaw {np.degrees(r.yaw):.1f}")

    # ---- the storyline
    def run(self):
        P = sc.PERSON["pos"]
        self.set_phase("request", "Spoken request: bring me my medicine")
        self.tick(3.6)
        self.set_phase("ready", "Standing by")
        self.tick(1.2)
        self.set_phase("go", "Go from A to B: walking to the shelf")
        self.resume()
        self.walk([*sc.TO_A, sc.STAND_A], final_yaw=sc.YAW_A)
        self.dock(sc.STAND_A, sc.YAW_A)
        self.stand()
        self.checks["stop_error_A_mm"] = round(float(np.hypot(*(self.r.pos[:2] - sc.STAND_A))) * 1000, 1)
        self.set_phase("grab", "Grab at A: picking up the bottle")
        self.pick()
        self.set_phase("tuck", "Bottle secured for carrying")
        self.carry_pose()
        self.set_phase("identify", "Identify: who is asking?")
        self.resume()
        yaw_p = float(np.arctan2(P[1] - self.r.pos[1], P[0] - self.r.pos[0]))
        self.turn(yaw_p)
        self.stand(settle=2.4)
        self.set_phase("bring", "Bring to B: carrying it to the coffee table")
        self.resume()
        self.walk([*sc.TO_B, sc.STAND_B], final_yaw=sc.YAW_B)
        self.dock(sc.STAND_B, sc.YAW_B)
        self.stand()
        self.checks["stop_error_B_mm"] = round(float(np.hypot(*(self.r.pos[:2] - sc.STAND_B))) * 1000, 1)
        self.checks["bottle_held_after_walk"] = bool(self.bottle_pos()[2] > 0.6)
        self.set_phase("place", "Setting it down within reach")
        self.place(sc.PLACE_B, sc.TABLE_B["height"])
        self.set_phase("done", "Done")
        self.tick(1.5)
        b = self.bottle_pos()
        self.checks["bottle_final_xyz"] = [round(float(x), 3) for x in b]
        self.checks["bottle_upright_on_B"] = bool(abs(b[2] - (sc.TABLE_B["height"] + sc.BOTTLE_H / 2)) < 0.006)
        self.checks["place_error_mm"] = round(float(np.hypot(*(b[:2] - np.array(sc.PLACE_B)))) * 1000, 1)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        s = self.stats
        meta = dict(fps=FPS, phases=self.phases, checks=self.checks, duration=round(self.t, 2),
                    max_tilt_deg=round(s["max_tilt"], 2), max_leg_torque=[round(float(x), 1) for x in s["max_tau"]],
                    max_arm_servo_torque=round(s["max_arm_force"], 2), mass=round(cm.robot_mass(self.m), 2))
        np.savez_compressed(path, qpos=np.array(self.frames), t=np.array(self.times), phase=np.array(self.phase_of_frame),
                            meta=json.dumps(meta))
        return meta


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(cm.HERE, "out", "run.npz"))
    a = ap.parse_args()
    demo = Demo()
    try:
        demo.run()
    finally:
        meta = demo.save(a.out)
        print(json.dumps({k: v for k, v in meta.items() if k != "phases"}, indent=1))
        print("saved", a.out, len(demo.frames), "frames")


if __name__ == "__main__":
    main()
