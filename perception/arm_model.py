"""The SO-101 arm as geometry: where its jaw is for given joint angles, and the joint angles that put the jaw somewhere.

The model is TheRobotStudio's (sim/chase/assets/so101/so101_new_calib.xml, the one the simulated dog carries), loaded
on its own with its base at the origin: x forward, y left, z up, the arm stretched forward and level when every joint
is zero. That zero is LeRobot's calibration pose, so a servo reading 2047 is close to a joint at zero; how close is
what desk_calibrate.py measures (a few degrees of error at a shoulder is centimetres at the jaw).

    servo counts -> joint angle:   angle = (counts - 2047) x 2 pi / 4096 + offset          offset from the calibration, 0 before it
    gripper:                       counts from range_min (closed) to range_max (open), onto the model's -0.17 to 1.75 rad

Points on the arm, in the arm's base frame:
    "tip"     the very end of the fixed jaw: what is pointed at or clicked on when calibrating the camera to the arm
    "grip"    the middle of a 40 mm object held between the pads (sim/chase/control.py TOOL)

    .venv/Scripts/python perception/arm_model.py           # prints the arm's reach and checks the inverse kinematics against itself
"""
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
ASSETS = os.path.join(ROOT, "sim", "chase", "assets", "so101")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
COUNTS_PER_RAD = 4096.0 / (2.0 * np.pi)
MID = 2047
TOOL = np.array([-0.022, 0.0, 0.0254])       # the middle of a held 40 mm object, in the gripper-frame site (sim/chase/control.py)


class ArmModel:
    def __init__(self, offsets=None, limits=None):
        """offsets: radians added to each joint's angle (from desk_calibrate.py). limits: {joint: (range_min, range_max)} in counts."""
        spec = mujoco.MjSpec.from_file(os.path.join(ASSETS, "so101_new_calib.xml"))
        spec.meshdir = ASSETS
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.adr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.range = np.array([self.m.joint(j).range for j in JOINTS])
        self.site = self.m.site("gripperframe").id
        self.body = self.m.body("gripper").id
        self.offsets = np.zeros(6) if offsets is None else np.asarray(offsets, float)
        self.limits = limits
        self.tip_local = self._jaw_tip()

    def _jaw_tip(self):
        """The end of the fixed jaw in the gripper body's frame: the furthest point of its mesh along the hand."""
        m, d = self.m, self.d
        d.qpos[:] = 0
        mujoco.mj_kinematics(m, d)
        R, p = d.xmat[self.body].reshape(3, 3), d.xpos[self.body]
        best = None
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != self.body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            if "wrist_roll_follower" not in m.mesh(mid).name:
                continue
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            far = v[v[:, 0] > v[:, 0].max() - 0.001].mean(0)            # at zero the hand points along +x
            if best is None or far[0] > best[0]:
                best = far
        return R.T @ (best - p)

    # ---- servo counts and joint angles
    def to_rad(self, counts):
        """{joint: counts} or six counts in JOINTS order -> six joint angles."""
        c = np.array([counts[j] for j in JOINTS], float) if isinstance(counts, dict) else np.asarray(counts, float)
        q = (c - MID) / COUNTS_PER_RAD + self.offsets
        if self.limits:
            lo, hi = self.limits["gripper"]
            q[5] = self.range[5, 0] + (c[5] - lo) / COUNTS_PER_RAD
        return q

    def to_counts(self, q):
        """Six joint angles -> {joint: counts}, inside the calibrated range if one was given."""
        q = np.asarray(q, float)
        c = (q - self.offsets) * COUNTS_PER_RAD + MID
        if self.limits:
            lo, hi = self.limits["gripper"]
            c[5] = lo + (q[5] - self.range[5, 0]) * COUNTS_PER_RAD
        out = {}
        for j, v in zip(JOINTS, c):
            if self.limits:
                v = min(max(v, self.limits[j][0] + 8), self.limits[j][1] - 8)
            out[j] = int(round(v))
        return out

    # ---- forward
    def _set(self, q):
        q = np.asarray(q, float)
        self.d.qpos[self.adr[:len(q)]] = q
        mujoco.mj_kinematics(self.m, self.d)

    def point(self, q, which="grip"):
        """Where a point on the hand is, in the arm's base frame, for the given joint angles (5 or 6)."""
        self._set(q)
        if which == "tip":
            return self.d.xpos[self.body] + self.d.xmat[self.body].reshape(3, 3) @ self.tip_local
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return self.d.site_xpos[self.site] + R @ TOOL

    def hand_axes(self, q):
        """The gripper-frame site's axes as columns: column 0 points out along the jaws, column 1 is the jaw's pivot axis."""
        self._set(q)
        return self.d.site_xmat[self.site].reshape(3, 3).copy()

    # ---- inverse
    def ik(self, target, q0=None, which="grip", grasp="side", iters=500, closing=None):
        """Five joint angles that put a point of the hand at `target` (arm base frame).

        grasp "side": the jaw's pivot axis vertical, so the jaws close level round an upright object (the simulated pick's way)
              "top":  the jaws pointing straight down, to come onto something lying flat
              None:   position only; the hand's direction is whatever is nearest the start
        closing: with "top", a direction on the desk (x, y) the jaws should close along, either way round (a box's short side)
        Damped least squares on the model's own Jacobian, inside the joint ranges (and the calibrated ranges, if given).
        Returns (q5, position error in m, direction error in rad)."""
        m, d = self.m, self.d
        q = np.array(self.rest() if q0 is None else q0, float)[:5]
        lo, hi = self.range[:5, 0] + 0.02, self.range[:5, 1] - 0.02
        if self.limits:
            lim = np.array([self.limits[j] for j in JOINTS[:5]], float)
            lo = np.maximum(lo, (lim[:, 0] + 8 - MID) / COUNTS_PER_RAD + self.offsets[:5])
            hi = np.minimum(hi, (lim[:, 1] - 8 - MID) / COUNTS_PER_RAD + self.offsets[:5])
        q = np.clip(q, lo, hi)
        target = np.asarray(target, float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        cols = np.array([m.joint(j).dofadr[0] for j in JOINTS[:5]])
        up = np.array([0.0, 0.0, 1.0])

        def errors():
            self._set(q)
            R = d.site_xmat[self.site].reshape(3, 3)
            p = (d.xpos[self.body] + d.xmat[self.body].reshape(3, 3) @ self.tip_local) if which == "tip" else d.site_xpos[self.site] + R @ TOOL
            e_r = np.cross(R[:, 1], up) if grasp == "side" else np.cross(R[:, 0], -up) if grasp == "top" else np.zeros(3)
            if closing is not None:
                c = np.array([closing[0], closing[1], 0.0]) / np.hypot(closing[0], closing[1])
                e_r = e_r + np.cross(R[:, 2], c if R[:, 2] @ c >= 0 else -c)
            return p, target - p, e_r

        for _ in range(iters):
            p, e_p, e_r = errors()
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jac(m, d, jp, jr, p, self.body)
            J = np.vstack([jp[:, cols], 0.08 * jr[:, cols]])
            e = np.concatenate([e_p, 0.08 * e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            dq *= min(1.0, 0.15 / (np.abs(dq).max() + 1e-9))
            q = np.clip(q + dq, lo, hi)
        p, e_p, e_r = errors()
        return q.copy(), float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))

    def rest(self):
        """A pose to start the inverse kinematics from: the hand up and forward, clear of a desk."""
        return np.array([0.0, -0.6, 0.9, 0.5, 0.0])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arm = ArmModel()
    print("at zero: grip point", arm.point(np.zeros(5)).round(4), " jaw tip", arm.point(np.zeros(5), "tip").round(4))
    rng = np.random.default_rng(1)
    worst = dict(side=0.0, top=0.0)
    reach = dict(side=[], top=[])
    for grasp in ("side", "top"):
        for x in np.arange(0.10, 0.46, 0.02):
            for z in (0.02, 0.06, 0.12):
                q, e, er = arm.ik([x, 0.0, z], grasp=grasp)
                if e < 0.002 and er < 0.02:
                    reach[grasp].append((round(float(x), 2), z))
        for _ in range(40):                                    # a pose the arm can be in, found again from its own grip point
            q_true = rng.uniform(arm.range[:5, 0] * 0.6, arm.range[:5, 1] * 0.6)
            p = arm.point(q_true)
            q, e, er = arm.ik(p, q0=q_true + rng.normal(0, 0.15, 5), grasp=None)
            worst[grasp] = max(worst[grasp], e)
    for grasp in ("side", "top"):
        for z in (0.02, 0.06, 0.12):
            xs = [x for x, zz in reach[grasp] if zz == z]
            print(f"grasp from the {grasp:4s} at {1000 * z:3.0f} mm above the base plane: reaches x from {min(xs) if xs else '-'} to {max(xs) if xs else '-'} m")
    print(f"inverse kinematics finds its own poses again within {1000 * max(worst.values()):.2f} mm")


if __name__ == "__main__":
    main()
