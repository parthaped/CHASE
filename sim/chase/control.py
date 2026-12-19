"""Controllers for the CHASE MuJoCo model.

Legs: the walking policy trained in Isaac Lab on Amarel for the built robot's masses and joint limits
(sim/policies/chase_p2_reva_flat_r1_policy.pt), run exactly as sim/mujoco/play_chase.py runs it (48 observations,
Isaac Lab 3 joint order, 50 Hz, PD kp 50 / kd 2), with the joint torque clipped to what the built joints can give.
It was trained before the legs were drawn: on a model with the same total mass but the hip unit on the scapula.
Arm: the SO-101 model's own position servos (STS3215), driven with rate-limited joint targets.
Navigation: go-to-point on the velocity command, using the simulator's pose (no SLAM in the loop).
"""
import os

import mujoco
import numpy as np
import torch

import chase_model as cm

ROOT = cm.ROOT
POLICY = os.path.join(ROOT, "sim", "policies", "chase_p2_reva_flat_r1_policy.pt")
LAB3_LEGS = ["BL", "BR", "FL", "FR"]
LAB3_FROM_MJCF = np.array([cm.LEGS.index(leg) * 3 + j for leg in LAB3_LEGS for j in range(3)])
MJCF_FROM_LAB3 = np.argsort(LAB3_FROM_MJCF)
KP, KD = 50.0, 2.0
# Standing with the policy off (while the arm works) holds the legs stiffer: at the walking gains the 21.7 kg robot
# sags about 0.1 m and sways for seconds. Torque stays clipped to the joints' limits.
KP_STAND, KD_STAND = 150.0, 5.0
ACTION_SCALE = 0.2
DECIMATION = round(0.02 / cm.TIMESTEP)      # policy at 50 Hz

# arm poses (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper), radians
ARM_STOW = np.array([0.0, -0.664, 0.985, 1.466, 0.0, 0.0])      # folded upright over its seat at the front of the back: 4 mm clear of the body, not past the nose, nothing behind the seat
ARM_SPEED = np.array([1.2, 1.2, 1.4, 1.6, 2.0, 2.5])     # rad/s limits on the commanded targets


def quat_rotate_inverse(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z])
    return v * (2.0 * w * w - 1.0) - np.cross(qv, v) * w * 2.0 + qv * np.dot(qv, v) * 2.0


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Robot:
    def __init__(self, m, d, torque_limit=cm.TORQUE_LIMIT):
        self.m, self.d = m, d
        self.ix = cm.Index(m)
        self.policy = torch.jit.load(POLICY, map_location="cpu").eval()
        self.torque_limit = np.asarray(torque_limit, float)
        self.last_action = np.zeros(12)
        self.leg_target = cm.STAND.copy()
        self.cmd = np.zeros(3)
        self.policy_on = False
        self.kp, self.kd = KP_STAND, KD_STAND
        self.k = 0
        self.arm_goal = ARM_STOW.copy()
        self.arm_cmd = ARM_STOW.copy()
        self.tau = np.zeros(12)
        self.log = []

    # ---- state
    @property
    def pos(self):
        return self.d.qpos[self.ix.base_q:self.ix.base_q + 3]

    @property
    def quat(self):
        return self.d.qpos[self.ix.base_q + 3:self.ix.base_q + 7]

    @property
    def yaw(self):
        return yaw_of(self.quat)

    def tilt_deg(self):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.quat)
        return float(np.degrees(np.arccos(np.clip(r[8], -1, 1))))

    def reset(self, xy=(0.0, 0.0), yaw=0.0, arm=ARM_STOW):
        m, d, ix = self.m, self.d, self.ix
        mujoco.mj_resetData(m, d)
        d.qpos[ix.base_q:ix.base_q + 3] = [xy[0], xy[1], 0.46]
        d.qpos[ix.base_q + 3:ix.base_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[ix.leg_q] = cm.STAND
        cm.sync_linkage(m, d)
        if ix.has_arm:
            d.qpos[ix.arm_q] = arm
            self.arm_goal = np.array(arm, float)
            self.arm_cmd = np.array(arm, float)
            d.ctrl[ix.arm_u] = arm
        mujoco.mj_forward(m, d)
        self.last_action[:] = 0
        self.leg_target = cm.STAND.copy()
        self.k = 0

    # ---- one physics step
    def step(self):
        m, d, ix = self.m, self.d, self.ix
        if self.k % DECIMATION == 0 and self.policy_on:
            q = self.quat
            v = d.qvel[ix.base_v:ix.base_v + 3]
            w = d.qvel[ix.base_v + 3:ix.base_v + 6]
            obs = np.concatenate([
                quat_rotate_inverse(q, v), w.copy(), quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0])), self.cmd,
                (d.qpos[ix.leg_q] - cm.STAND)[LAB3_FROM_MJCF], d.qvel[ix.leg_v][LAB3_FROM_MJCF], self.last_action,
            ]).astype(np.float32)
            with torch.no_grad():
                act = self.policy(torch.from_numpy(obs)[None]).numpy()[0]
            self.last_action = act
            self.leg_target = cm.STAND + ACTION_SCALE * act[MJCF_FROM_LAB3]
        tau = self.kp * (self.leg_target - d.qpos[ix.leg_q]) - self.kd * d.qvel[ix.leg_v]
        self.tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        d.ctrl[ix.leg_u] = self.tau
        if ix.has_arm:
            step = ARM_SPEED * m.opt.timestep
            self.arm_cmd += np.clip(self.arm_goal - self.arm_cmd, -step, step)
            d.ctrl[ix.arm_u] = np.clip(self.arm_cmd, ix.arm_range[:, 0], ix.arm_range[:, 1])
        mujoco.mj_step(m, d)
        self.k += 1

    def arm_settled(self, tol=0.03):
        return bool(np.all(np.abs(self.arm_goal - self.arm_cmd) < 1e-6)
                    and np.all(np.abs(self.d.qpos[self.ix.arm_q][:5] - self.arm_cmd[:5]) < tol))

    # ---- navigation on the velocity command
    def drive_to(self, target_xy, v_max=0.6, w_max=0.9, tol=0.06):
        """Set the velocity command toward a point. Returns the distance left."""
        dx, dy = np.asarray(target_xy, float) - self.pos[:2]
        dist = float(np.hypot(dx, dy))
        err = wrap(np.arctan2(dy, dx) - self.yaw)
        if dist < tol:
            self.cmd[:] = 0
            return dist
        wz = float(np.clip(2.0 * err, -w_max, w_max))
        vx = float(np.clip(1.2 * dist, 0.15, v_max)) * max(0.0, np.cos(err)) ** 2
        if abs(err) > 0.6:
            vx = 0.0
        self.cmd[:] = [vx, 0.0, wz]
        return dist

    def turn_to(self, yaw_goal, w_max=0.9, tol=0.03):
        err = wrap(yaw_goal - self.yaw)
        if abs(err) < tol:
            self.cmd[:] = 0
            return err
        self.cmd[:] = [0.0, 0.0, float(np.sign(err) * np.clip(2.5 * abs(err), 0.25, w_max))]      # never less than a trained walk acts on
        return err


# ---- arm inverse kinematics
TOOL = np.array([-0.022, 0.0, 0.0254])   # centre of a 40 mm object held between the pads, in the gripper-frame site


def arm_ik(robot, target, q0=None, up=1.0, tool=TOOL, iters=400, scratch=None):
    """Joint angles (5) that put the tool point at a world position with the jaw pivot axis vertical, so the two
    fingers close horizontally around an upright object. Damped least squares on the model's own Jacobian.
    Returns (q, position error in m, axis error in rad)."""
    m, ix = robot.m, robot.ix
    d2 = scratch if scratch is not None else mujoco.MjData(m)
    d2.qpos[:] = robot.d.qpos
    if q0 is not None:
        d2.qpos[ix.arm_q[:5]] = q0
    site = m.site(cm.ARM_PREFIX + "gripperframe").id
    body = m.body(cm.ARM_PREFIX + "gripper").id
    zw = np.array([0.0, 0.0, up])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    cols = ix.arm_v[:5]
    lo, hi = ix.arm_range[:5, 0] + 0.02, ix.arm_range[:5, 1] - 0.02
    target = np.asarray(target, float)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        R = d2.site_xmat[site].reshape(3, 3)
        p = d2.site_xpos[site] + R @ tool
        e_p = target - p
        e_r = np.cross(R[:, 1], zw)
        if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
            break
        mujoco.mj_jac(m, d2, jp, jr, p, body)
        J = np.vstack([jp[:, cols], 0.08 * jr[:, cols]])
        e = np.concatenate([e_p, 0.08 * e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        dq *= min(1.0, 0.15 / (np.abs(dq).max() + 1e-9))
        d2.qpos[cols_q(ix)] = np.clip(d2.qpos[cols_q(ix)] + dq, lo, hi)
    mujoco.mj_kinematics(m, d2)
    R = d2.site_xmat[site].reshape(3, 3)
    p = d2.site_xpos[site] + R @ tool
    return d2.qpos[ix.arm_q[:5]].copy(), float(np.linalg.norm(target - p)), float(np.linalg.norm(np.cross(R[:, 1], zw)))


def cols_q(ix):
    return ix.arm_q[:5]
