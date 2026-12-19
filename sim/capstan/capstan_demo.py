"""Run the fetch demonstration on the capstan dog's twin and record every state for rendering.

The storyline, the room, the arm's motions and the navigation are sim/chase/demo.py's, unchanged: one continuous
physics run, no cuts and no teleporting. What differs is the robot (the capstan dog's twin, sim/capstan/capstan_model.py)
and the way it walks: with --policy a trained gait through the non-ideal drive of capstan_real.py (the Round I
deck's run since 2026-12-04), without it the scripted trot in capstan_gait.py on ideal drives.

What is simulated: rigid-body dynamics and contacts, the walk, every motor's torque limit through the rope drive's
ratios, the knee springs, the arm servos at STS3215 limits, the grasp (friction only); with --policy also the drive's
delay, friction, slack, stretch and sensor noise, as estimates. What is not: the rope as a wound cable (without
--policy each drive is an ideal ratio with the rotor's inertia), perception (object and person poses come from the
simulator, as does the body's position the navigation steers by, and the speed and tilt the scripted trot uses),
speech, the language model, mapping.

    .venv/Scripts/python sim/capstan/capstan_demo.py --policy sim/policies/kbr_trote2_1r_policy.pt   # the deck's run
    .venv/Scripts/python sim/capstan/capstan_demo.py --out sim/capstan/out/run.npz                   # scripted trot
"""
import argparse
import json
import os
import sys

import numpy as np

from capstan_gait import cm, ct, dm, sc  # noqa: F401
import capstan_gait as cg


class Demo(dm.Demo):
    def __init__(self, verbose=True, policy=None, world="typical"):
        """policy: a walk trained on a Capstan-*-Real task (sim/policies/kbr_trote2_1r_policy.pt). The robot then walks on
        it, through capstan_real.py's non-ideal drive and world (latency, drive friction, rope slack and stretch,
        sensor noise, no body-speed reading), not on the scripted trot with ideal drives."""
        super().__init__(verbose)
        self.policy, self.world = policy, None
        if policy:
            import capstan_real as cr
            self.world = cr.world(world)
            cr.apply(self.m, self.world)
            self.r = cr.RealRobot(self.m, self.d, policy, self.world)
            self.r.reset(xy=sc.START, yaw=0.0)
        for _ in range(round(0.6 / self.m.opt.timestep)):      # let the robot and the bottle settle on what they stand on before recording starts
            self.r.step()
        self.d.time, self.r.k, self.r.at_limit = 0.0, 0, 0

    def dock(self, xy, yaw, timeout=10.0):
        """Fine positioning before standing. The trot follows small commands, so they are plain proportional ones."""
        r = self.r
        r.policy_on = True
        t_end = self.t + timeout
        good = 0
        while self.t < t_end and good < 20:
            dx, dy = np.asarray(xy, float) - r.pos[:2]
            c, s_ = np.cos(r.yaw), np.sin(r.yaw)
            ex, ey, ew = c * dx + s_ * dy, -s_ * dx + c * dy, ct.wrap(yaw - r.yaw)
            v = self.d.qvel[r.ix.base_v:r.ix.base_v + 6]
            slow = np.hypot(v[0], v[1]) < 0.06 and abs(v[5]) < 0.15
            inside = abs(ex) < 0.02 and abs(ey) < 0.02 and abs(ew) < 0.04
            good = good + 1 if (inside and slow) else 0
            if inside:
                r.cmd[:] = 0
            else:
                def push(e, tol, gain, lo, hi):          # an error outside its tolerance gets at least a command the trot acts on
                    return 0.0 if abs(e) < tol else float(np.sign(e) * np.clip(gain * abs(e), lo, hi))
                lo = (0.12, 0.12, 0.25) if self.policy else (0.06, 0.06, 0.18)       # a trained walk stands still for commands much under 0.1
                r.cmd[:] = [push(ex, 0.012, 2.0, lo[0], 0.25), push(ey, 0.012, 2.0, lo[1], 0.15), push(ew, 0.02, 2.5, lo[2], 0.6)]
            self.tick(steps=ct.DECIMATION)
        r.cmd[:] = 0
        if self.verbose:
            print(f"   dock ended at t = {self.t:.2f} s, {'settled' if good >= 20 else 'timed out'}: ({r.pos[0]:.3f}, {r.pos[1]:.3f}) yaw {np.degrees(r.yaw):.1f}")

    def save(self, path):
        meta = super().save(path)
        steps = max(1, self.r.k)
        extra = dict(robot="capstan dog, fifth draft (21:1 hip and knee)" + (", all four knees pointing back" if cg.KM.KNEES_BACK else ", front legs mirroring the rear"),
                     gait="scripted trot (capstan_gait.py), not a trained policy",
                     stride_period_s=cg.PERIOD, foot_lift_mm=cg.LIFT * 1000, torque_limit_Nm=[float(x) for x in self.r.torque_limit[:3]],
                     share_of_time_a_motor_is_at_its_limit=round(self.r.at_limit / steps, 4))
        if self.policy:
            import capstan_real as cr
            extra.update(gait=f"trained policy {os.path.basename(self.policy)} (Isaac Lab + Newton, a Capstan-Trot-Real task), on the non-ideal drive",
                         world=cr.describe(self.world))
            extra.pop("stride_period_s"), extra.pop("foot_lift_mm")
        meta.update(extra)
        z = np.load(path, allow_pickle=False)
        np.savez_compressed(path, qpos=z["qpos"], t=z["t"], phase=z["phase"], meta=json.dumps(meta))
        return meta


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(cg.HERE, "out", "run.npz"))
    ap.add_argument("--policy", default=None, help="walk on this trained policy, through the non-ideal drive, not on the scripted trot")
    ap.add_argument("--world", default="typical", help="with --policy: the world from capstan_real.py")
    a = ap.parse_args()
    demo = Demo(policy=a.policy, world=a.world)
    try:
        demo.run()
    finally:
        meta = demo.save(a.out)
        print(json.dumps({k: v for k, v in meta.items() if k != "phases"}, indent=1))
        print("saved", a.out, len(demo.frames), "frames")


if __name__ == "__main__":
    main()
