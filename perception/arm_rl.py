"""Reinforcement learning for the arm, in simulation: reach a box the camera has located, close on it from above, lift it.

What is simulated (and what is not). The arm is the SO-101's own geometry (the chain of sim/chase/assets/so101, checked
here against MuJoCo to a hundredth of a millimetre) moved by a model of its position servos: a speed limit, a dead band,
and joint zeros that are off by a few degrees, different in every episode. The box's position, heading and size, as the
policy is told them, are off by what the camera gets wrong. The grasp itself is a rule, not contact physics: the box
is held once the jaws close on it while it lies between them, the hand is upright and square to it, and the pads are
below its top edge. Friction, a box that slides or tips when it is bumped, and the servos' sag under load are not in it.
So a policy that does well here has learned the geometry and to cope with calibration error; whether the real jaws hold
the real box is measured on the desk.

Everything the policy sees can be computed on the real arm: the servos' angles, its own last targets, and the box's
pose from the camera, latched before the arm moves (the arm hides the box once it is over it).

    ~/perception-env/Scripts/python perception/arm_rl.py --check                      # the fast arm model against MuJoCo
    ~/perception-env/Scripts/python perception/arm_rl.py train --run box_1            # PPO; log and policy under perception/out/arm_rl/box_1
    ~/perception-env/Scripts/python perception/arm_rl.py eval --policy perception/policies/box_1.npz

Method: PPO (clipped objective, generalised advantage estimation) on a two-layer network, 2,048 simulated arms at once,
all in this file; nothing is downloaded. The policy is saved as plain arrays (.npz) and run with numpy alone.
"""
import argparse
import shutil
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arm_model import JOINTS, TOOL, ArmModel  # noqa: E402

DT = 0.1                                            # s between the policy's decisions
STEPS = 170                                         # an episode: 17 s
DESK_Z = -0.0024                                    # the desk top in the arm's frame (desk_sim.py)
DELTA = np.array([0.06, 0.06, 0.06, 0.06, 0.08, 0.30])      # rad a target may move in one decision (34 deg/s at the arm's joints)
LEAD = np.array([0.14, 0.14, 0.14, 0.14, 0.20, 0.60])       # rad a target may be ahead of where the joint is
READY = np.array([0.0, -0.6, 0.9, 0.5, 0.0, 1.0])           # where a run starts (desk_reach.py READY), jaws open
# This arm's calibrated ranges in servo counts (LeRobot's calibration file for "chase_arm", read 2026-12-19). The policy
# is trained inside them, less a margin, and its targets are clipped to them: it never asks for more than the arm was shown.
ARM_LIMITS = {"shoulder_pan": (779, 3375), "shoulder_lift": (805, 3199), "elbow_flex": (913, 3117), "wrist_flex": (792, 2814),
              "wrist_roll": (0, 4095), "gripper": (2037, 3103)}
MARGIN = 0.035                                      # rad (2 degrees) kept clear of each end of a calibrated range
# the jaws, measured on the meshes along the closing direction from the grip point (m), against the gripper's angle (rad)
GRIP_Q = np.array([-0.17, 0.0, 0.3, 0.6, 0.9, 1.2])
# The scripted path's room round the box as the jaws come down: the fixed jaw this far clear of it, the jaws this much wider
# than it. 8 and 30 mm are what the policies were trained beside; the real arm needs more (desk_panel.py sets them), since
# on 2026-12-20 the fixed jaw landed on the box's top in three of five real tries with 8 mm.
CLEAR, SPREAD = 0.008, 0.030
JAW_FIXED = -0.0274                                 # the fixed jaw's inner face
JAW_MOVING = np.array([-0.0189, -0.0076, 0.0070, 0.0205, 0.0431, 0.0736])       # the moving jaw's inner face
JAW_REACH = np.array([0.029, 0.029, 0.029, 0.022, 0.007, -0.012])              # how far the moving jaw reaches past the grip point
FIXED_REACH = 0.029
WIDEST = 0.064                                      # m: the widest thing the jaws close on with the moving jaw still reaching down its side
BOX = dict(l=(0.07, 0.15), w=(0.022, 0.060), h=(0.026, 0.060))          # the boxes trained on (long side, short side, height)
# power: what the servos draw to hold the arm up, from the links' masses (the model file's) and the lever each has
MASS = np.array([0.103, 0.104, 0.079, 0.099])       # kg: upper arm, forearm, wrist, hand with its jaw
STALL_NM, STALL_W = 2.94, 32.4                      # an STS3215 at 12 V: stall torque, and 12 V x 2.7 A at stall (winding loss goes as torque squared)
HOLD_W = 2.0                                        # W taken as the gripper's draw while it squeezes (assumed, not measured)
OBS = 40


def aperture(qg):
    """The gap between the jaws' inner faces for a gripper angle."""
    return np.interp(qg, GRIP_Q, JAW_MOVING) - JAW_FIXED


def gripper_for(width):
    """The gripper angle at which the jaws' gap is `width`."""
    return np.interp(width + JAW_FIXED, JAW_MOVING, GRIP_Q)


def joint_ranges(limits=None):
    """(lowest, highest) angle of each joint in rad: the calibrated range in counts, inside the model's own, less the margin."""
    a = ArmModel(limits=limits or ARM_LIMITS)
    lim = limits or ARM_LIMITS
    c = np.array([lim[j] for j in JOINTS], float)
    lo, hi = a.to_rad(c[:, 0]), a.to_rad(c[:, 1])
    return np.maximum(lo, a.range[:, 0]) + MARGIN, np.minimum(hi, a.range[:, 1]) - MARGIN


class Chain:
    """The arm's forward kinematics for many arms at once, from the same model file as everything else."""

    def __init__(self):
        import mujoco
        a = ArmModel()
        m = a.m
        self.p, self.A = [], []
        for n in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper"):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.body(n).quat)
            self.p.append(m.body(n).pos.copy())
            self.A.append(R.reshape(3, 3).copy())
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.site_quat[a.site])
        self.site_p, self.site_A, self.tip_local = m.site_pos[a.site].copy(), R.reshape(3, 3).copy(), a.tip_local.copy()

    def fk(self, q):
        """q: N x 5 (or 6). Returns the grip point (N x 3), the hand's axes (N x 3 x 3; columns: out along the jaws,
        the jaws' pivot axis, the closing direction), the fixed jaw's tip, and the five joints' positions."""
        n = len(q)
        R = np.broadcast_to(np.eye(3), (n, 3, 3))
        p = np.zeros((n, 3))
        joints = []
        for i in range(5):
            p = p + R @ self.p[i]
            M = R @ self.A[i]
            c, s = np.cos(q[:, i])[:, None], np.sin(q[:, i])[:, None]
            R = np.stack([M[:, :, 0] * c + M[:, :, 1] * s, M[:, :, 1] * c - M[:, :, 0] * s, M[:, :, 2]], axis=2)
            joints.append(p)
        Rs = R @ self.site_A
        G = p + R @ self.site_p + Rs @ TOOL
        return G, Rs, p + R @ self.tip_local, joints


def power_w(q, G, J, held, box_kg):
    """Watts the three lifting servos lose in their windings holding this pose against gravity (a model, see STALL_W)."""
    e = np.stack([np.cos(q[:, 0]), -np.sin(q[:, 0])], 1)                    # the way the arm points, seen from above

    def rho(p):
        return ((p - J[1])[:, :2] * e).sum(1)
    r = [rho((J[1] + J[2]) / 2), rho((J[2] + J[3]) / 2), rho((J[3] + J[4]) / 2), rho((J[4] + G) / 2), rho(G)]
    m = [MASS[0], MASS[1], MASS[2], MASS[3], box_kg * held]
    lift = sum(mi * ri for mi, ri in zip(m, r))
    elbow = sum(mi * (ri - rho(J[2])) for mi, ri in zip(m[1:], r[1:]))
    wrist = sum(mi * (ri - rho(J[3])) for mi, ri in zip(m[2:], r[2:]))
    return STALL_W * 9.81 ** 2 * (lift ** 2 + elbow ** 2 + wrist ** 2) / STALL_NM ** 2 + HOLD_W * held


def features(chain, qm, tgt, box, yaw, dims, place, t, held):
    """What the policy is given (N x OBS), from quantities the real arm has: measured angles, its own targets, the box
    as the camera gave it before the arm moved, where the box is to go, the time since the start, and whether the
    jaws have shut on the box (worked out from the measured angles by the same rule on the real arm)."""
    G, R, _, _ = chain.fk(qm)
    rel = np.einsum("nji,nj->ni", R, box - G)                    # the box's middle (where it was seen) in the hand's frame
    by = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)            # the box's short axis on the desk
    r2 = R[:, :2, 2]
    c, s = (r2 * by).sum(1), r2[:, 0] * by[:, 1] - r2[:, 1] * by[:, 0]
    a = aperture(qm[:, 5])
    goal = np.concatenate([place, (DESK_Z + dims[:, 2] / 2)[:, None]], 1)
    stalled = ((tgt[:, 5] < qm[:, 5] - 0.08) & (np.abs(a - dims[:, 1]) < 0.008)).astype(float)       # the jaws are held open by something the box's width
    return np.concatenate([
        qm, (tgt - qm) / LEAD, rel / 0.1, R[:, :, 0], R[:, :, 2], np.stack([c * c - s * s, 2 * c * s], 1),
        box / 0.3, np.stack([np.cos(2 * yaw), np.sin(2 * yaw)], 1), dims / 0.1, ((a - dims[:, 1]) / 0.05)[:, None],
        np.einsum("nji,nj->ni", R, goal - G) / 0.1, place / 0.3, stalled[:, None], (t / STEPS)[:, None], np.asarray(held, float)[:, None],
    ], axis=1).astype(np.float32)


def box_frame(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c, s], 1), np.stack([-s, c], 1)             # long axis, short axis (unit vectors on the desk)


_GRASP_POSES = None


def grasp_poses(n=400, seed=0):
    """Arm poses (M x 5) with the hand down at a box's side, where the jaws would close: found once by inverse
    kinematics inside the calibrated ranges, for training episodes that start with the hand already at the box."""
    global _GRASP_POSES
    if _GRASP_POSES is not None:
        return _GRASP_POSES
    arm, chain, rng = ArmModel(limits=ARM_LIMITS), Chain(), np.random.default_rng(seed)
    lo, hi = joint_ranges()
    out = []
    for i in range(n):
        gz = FIXED_REACH + 0.004 + (0.0 if i % 2 else rng.uniform(0, 0.011))      # the grip point above the desk: as low as the jaw allows, or up to a 60 mm box's
        target = np.array([rng.uniform(0.15, 0.27), 0.0, DESK_Z + gz])
        phi = rng.uniform(-np.pi / 2, np.pi / 2)
        q, _, _ = arm.ik(target, q0=np.array([0.0, 0.3, 0.6, 1.0, rng.choice([0.0, 1.2, -1.2])]), grasp="top",
                         closing=np.array([np.cos(phi), np.sin(phi)]), iters=300)
        q = np.clip(q, lo[:5], hi[:5])
        if np.linalg.norm(arm.point(q) - target) > 0.002:                         # at the edge of the wrist's range the hand leans instead
            q, _, _ = arm.ik(target, q0=q, grasp=None, iters=200)
            q = np.clip(q, lo[:5], hi[:5])
        G, R, tip, J = chain.fk(np.append(q, 1.0)[None])
        if np.linalg.norm(G[0] - target) < 0.002 and np.arccos(np.clip(-R[0, 2, 0], -1, 1)) < 0.6 and min(tip[0, 2], J[3][0, 2]) > DESK_Z + 0.004:
            out.append(q)
    _GRASP_POSES = np.array(out)
    return _GRASP_POSES


class GraspEnv:
    """N arms, each with a box on its desk and a place to put it. random=False: no errors anywhere (what a prediction is drawn from)."""

    def __init__(self, n, seed=0, random=True, chain=None, limits=None):
        self.n, self.rng, self.random = n, np.random.default_rng(seed), random
        self.chain = chain or Chain()
        self.lo, self.hi = joint_ranges(limits)
        z = np.zeros
        self.q, self.tgt, self.off = z((n, 6)), z((n, 6)), z((n, 6))
        self.box, self.yaw, self.dims, self.place = z((n, 3)), z(n), z((n, 3)), z((n, 2))
        self.seen_box, self.seen_yaw, self.seen_dims = z((n, 3)), z(n), z((n, 3))
        self.held, self.rel, self.t, self.prev, self.lean = z(n, bool), z((n, 3)), z(n, int), z((n, 6)), z((n, 2))
        self.vmax, self.bump, self.ret, self.kg = z((n, 6)), z(n), z(n), z(n)
        self.joules, self.travel, self.grabbed, self.drops = z(n), z(n), z(n, bool), z(n, int)
        self.btw, self.ready = z(n, bool), z(n, bool)
        self.easy = 0.0                              # share of episodes that start with the box under the hand (training only: the later steps get practised early)
        self.at_box = 0.0                            # share of episodes that start with the hand down at the box, jaws open either side of it (training only)
        self.near_place = 0.0                        # of the in-hand starts, the share whose place is within 30 mm of the box: setting down and letting go get practised
        self.in_hand = 0.0                           # share of episodes that start with the box already held in the jaws, down at the desk (training only)
        self.grab_tol = 0.0015                    # m: the jaws count as closed on the box once their gap is within this of its width
        self.grab_still = False                   # following a real arm (q_now): the jaws must also have stopped moving, so slow jaws are not believed shut before they touch
        self.reset(np.arange(n))

    # ---- starting an episode
    def reset(self, idx, q0=None, box=None, yaw=None, dims=None, place=None):
        k, rng = len(idx), self.rng
        if k == 0:
            return
        if dims is None:
            dims = np.stack([rng.uniform(*BOX["l"], k), rng.uniform(*BOX["w"], k), rng.uniform(*BOX["h"], k)], 1)
            dims[:, 0] = np.maximum(dims[:, 0], dims[:, 1] + 0.012)
        if box is None:
            r, a = rng.uniform(0.165, 0.265, k), rng.uniform(-0.6, 0.6, k)
            box = np.stack([r * np.cos(a), r * np.sin(a), DESK_Z + dims[:, 2] / 2], 1)
        if place is None:
            r, a = rng.uniform(0.17, 0.255, k), rng.uniform(-0.6, 0.6, k)
            place = np.stack([r * np.cos(a), r * np.sin(a)], 1)
            near = np.linalg.norm(place - box[:, :2], axis=1) < 0.07
            place[near, 1] = -place[near, 1] + np.where(box[near, 1] > 0, -0.08, 0.08)
        if yaw is None:
            yaw = rng.uniform(-np.pi / 2, np.pi / 2, k)
        if q0 is None:
            q0 = READY + rng.uniform(-1, 1, (k, 6)) * np.array([0.5, 0.3, 0.3, 0.3, 0.5, 0.4])
        self.q[idx] = np.clip(q0, self.lo, self.hi)
        _, _, tip, _ = self.chain.fk(self.q[idx])
        low = tip[:, 2] < DESK_Z + 0.03                               # a start with the jaw in the desk is no start: those begin at the ready pose itself
        self.q[idx[low], :5] = READY[:5]
        if self.easy > 0:
            G, R, _, _ = self.chain.fk(self.q[idx])
            r2h = R[:, :2, 2] / (np.linalg.norm(R[:, :2, 2], axis=1, keepdims=True) + 1e-9)
            under = G[:, :2] + r2h * (JAW_FIXED + dims[:, 1] / 2 + 0.008)[:, None] + rng.normal(0, 0.012, (k, 2))
            pick = (rng.random(k) < self.easy) & (np.hypot(under[:, 0], under[:, 1]) > 0.15) & (np.hypot(under[:, 0], under[:, 1]) < 0.28)
            box[pick, :2] = under[pick]
            yaw[pick] = np.arctan2(r2h[pick, 1], r2h[pick, 0]) - np.pi / 2 + rng.normal(0, 0.2, int(pick.sum()))
        gripped = np.zeros(0, int)
        if self.at_box + self.in_hand > 0:
            draw = rng.random(k)
            hit = np.flatnonzero(draw < self.at_box + self.in_hand)
            P = grasp_poses()
            if len(hit) and len(P):
                m = len(hit)
                qs = self.q[idx[hit]]
                qs[:, :5] = P[rng.integers(0, len(P), m)] + rng.normal(0, 0.004, (m, 5))
                qs[:, 0] += rng.uniform(-0.6, 0.6, m)
                qs[:, 5] = np.minimum(gripper_for(dims[hit, 1] + 0.025), self.hi[5])
                qs = np.clip(qs, self.lo, self.hi)
                G, R, _, _ = self.chain.fk(qs)
                gz = G[:, 2] - DESK_Z                                      # the box is made as tall as the hand's height asks for
                dims[hit, 2] = np.clip(np.where(gz < FIXED_REACH + 0.0055, np.minimum(dims[hit, 2], gz + 0.016), gz + 0.016), *BOX["h"])
                r2h = R[:, :2, 2] / (np.linalg.norm(R[:, :2, 2], axis=1, keepdims=True) + 1e-9)
                along = np.stack([r2h[:, 1], -r2h[:, 0]], 1)
                grip = draw[hit] < self.in_hand                             # these start with the jaws shut on the box, hard against the fixed jaw
                box[hit, :2] = (G[:, :2] + r2h * (JAW_FIXED + dims[hit, 1] / 2 + np.where(grip, 0.0, 0.008 + rng.normal(0, 0.002, m)))[:, None]
                                + along * (rng.uniform(-0.4, 0.4, m) * (dims[hit, 0] / 2 - 0.012))[:, None])
                box[hit, 2] = DESK_Z + dims[hit, 2] / 2
                yaw[hit] = np.arctan2(r2h[:, 1], r2h[:, 0]) - np.pi / 2 + np.where(grip, 0.0, rng.normal(0, 0.05, m))
                qs[grip, 5] = gripper_for(dims[hit[grip], 1])
                self.q[idx[hit]] = qs
                gripped = idx[hit[grip]]
                near = hit[grip][rng.random(int(grip.sum())) < self.near_place]
                place[near] = box[near, :2] + rng.uniform(-1, 1, (len(near), 2)) * 0.021
                self.rel[gripped] = np.einsum("nji,nj->ni", R[grip], box[hit[grip]] - G[grip])
                self.lean[gripped] = np.stack([R[grip, 2, 0], R[grip, 2, 2]], 1)
        self.box[idx], self.yaw[idx], self.dims[idx], self.place[idx] = box, yaw, dims, place
        if self.random:
            self.off[idx] = rng.uniform(-1, 1, (k, 6)) * np.array([0.010, 0.015, 0.015, 0.015, 0.015, 0.03])     # joint zeros left after calibration, and sag
            self.vmax[idx] = rng.uniform(0.45, 1.0, (k, 1)) * np.array([0.10, 0.10, 0.10, 0.10, 0.12, 0.40])        # 26 to 57 deg/s
            self.kg[idx] = rng.uniform(0.02, 0.15, k)
        else:
            self.off[idx] = 0
            self.vmax[idx] = np.array([0.08, 0.08, 0.08, 0.08, 0.10, 0.35])
            self.kg[idx] = 0.06
        self.look(idx)
        self.tgt[idx] = self.q[idx] - self.off[idx]
        for arr in (self.held, self.t, self.prev, self.bump, self.ret, self.joules, self.travel, self.grabbed, self.drops, self.btw):
            arr[idx] = 0
        self.held[gripped] = True
        self.tgt[gripped, 5] = np.maximum(self.tgt[gripped, 5] - 0.15, self.lo[5])       # asked to squeeze a little, as after a grab

    def look(self, idx):
        """The camera's reading of the box: taken once, with its error, and kept (the arm hides the box once it is over it)."""
        k, rng = len(idx), self.rng
        if self.random:
            self.seen_box[idx] = self.box[idx] + rng.normal(0, 1, (k, 3)) * np.array([0.004, 0.004, 0.003])
            self.seen_yaw[idx] = self.yaw[idx] + rng.normal(0, 0.07, k)
            self.seen_dims[idx] = self.dims[idx] + rng.normal(0, 0.003, (k, 3))
        else:
            self.seen_box[idx], self.seen_yaw[idx], self.seen_dims[idx] = self.box[idx], self.yaw[idx], self.dims[idx]

    def measured(self):
        noise = self.rng.normal(0, 0.0015, self.q.shape) if self.random else 0.0
        return self.q - self.off + noise

    def obs(self):
        return features(self.chain, self.measured(), self.tgt, self.seen_box, self.seen_yaw, self.seen_dims, self.place, self.t, self.held)

    # ---- one decision
    def step(self, act, auto_reset=True, q_now=None):
        """act: N x 6 in -1..1, how far to move each joint's target. q_now: the joints' angles as just read from a real
        arm (N x 6); with it nothing is simulated, the model only follows the arm and works out the next targets."""
        act = np.clip(act, -1.0, 1.0)
        w, h = self.dims[:, 1], self.dims[:, 2]
        touch = gripper_for(w)
        if q_now is not None:
            move, self.q = np.asarray(q_now, float) - self.q, np.array(q_now, float)
        qm = self.q - self.off
        self.tgt = np.clip(np.clip(self.tgt + act * DELTA, qm - LEAD, qm + LEAD), self.lo, self.hi)
        if q_now is None:
            err = self.tgt + self.off - self.q
            move = np.clip(err, -self.vmax, self.vmax)
            if self.random:
                move[np.abs(err) < 0.004] = 0.0                   # the servos' dead band
            self.q = self.q + move
            self.q[:, 5] = np.where(self.held, np.maximum(self.q[:, 5], touch), self.q[:, 5])
        G, R, tip, J = self.chain.fk(self.q)
        a = aperture(self.q[:, 5])
        r0, r1, r2 = R[:, :, 0], R[:, :, 1], R[:, :, 2]
        top = DESK_Z + h
        bx, by = box_frame(self.yaw)
        was_held = self.held.copy()

        # the hand against the box. The jaws must close along the box's short side; the hand may lean back or forward
        # about that line (this arm's wrist, inside its calibrated range, points straight down only close to the desk).
        tilt = np.arccos(np.clip(-r0[:, 2], -1, 1))                                      # the jaws' direction from straight down
        dot = (r2[:, :2] * by).sum(1)
        yaw_err = np.arccos(np.clip(np.abs(dot), 0, 1))                                  # the closing direction from the box's short axis, in space
        side = np.where(dot >= 0, 1.0, -1.0)[:, None]
        u_goal = JAW_FIXED + w / 2 + 0.008                                               # where the box's middle should lie along the closing direction
        goal = self.box.copy()
        goal[:, :2] -= side * by * u_goal[:, None]
        goal[:, 2] = np.maximum(top - 0.016, DESK_Z + FIXED_REACH + 0.004)
        flat = np.linalg.norm(G[:, :2] - goal[:, :2], axis=1)
        hover = 0.06 * np.clip((flat - 0.012) / 0.06, 0, 1)                                # come down as the hand comes over the box
        d_grasp = np.linalg.norm(G - goal, axis=1)
        d_way = np.sqrt(flat ** 2 + (G[:, 2] - goal[:, 2] - hover) ** 2)

        # is the box between the jaws, and do they close on it
        reach_now, reach_shut = np.interp(self.q[:, 5], GRIP_Q, JAW_REACH), np.interp(touch, GRIP_Q, JAW_REACH)
        u = ((self.box - G) * r2).sum(1)
        v = np.abs(((G - self.box)[:, :2] * bx).sum(1))
        between = (u > JAW_FIXED + w / 2 - 0.004) & (u < JAW_FIXED + a - w / 2 + 0.004)
        deep = (tip[:, 2] < top - 0.008) & (G[:, 2] + r0[:, 2] * reach_shut < top - 0.006)        # both jaws reach down the box's sides
        square = (yaw_err < 0.26) & (tilt < 0.9) & (v < self.dims[:, 0] / 2 - 0.012)
        ready = (between | self.btw) & deep & square & ~self.held                         # the closing jaw pushes the box up against the fixed one
        grab = (a <= w + self.grab_tol) & ready
        if self.grab_still and q_now is not None:
            jaw = np.asarray(q_now, float)[:, 5]
            was = getattr(self, "_jaw_was", None)
            if was is not None and was.shape == jaw.shape:
                grab &= np.abs(jaw - was) < 0.01
            self._jaw_was = jaw.copy()
        self.ready = ready
        # once the closing jaw has reached the box it is pushing it: the box stays "between" until the jaws are shut on it or the hand leaves
        self.btw = between | (self.btw & (a <= w + 0.006) & deep & square)
        self.rel[grab] = np.einsum("nji,nj->ni", R[grab], self.box[grab] - G[grab])
        self.lean[grab] = np.stack([r0[grab, 2], r2[grab, 2]], 1)
        self.held = self.held | grab
        first = grab & ~self.grabbed
        self.grabbed |= grab
        hl = self.held
        self.box[hl] = G[hl] + np.einsum("nij,nj->ni", R[hl], self.rel[hl])
        self.yaw[hl] = np.arctan2(r2[hl, 1], r2[hl, 0]) - np.pi / 2

        # carrying it to its place, setting it down level, letting go
        hb = self.box[:, 2] - h / 2 - DESK_Z                                             # the box's underside above the desk
        flat_p = np.linalg.norm(self.box[:, :2] - self.place, axis=1)
        clear = 0.03 * np.clip((flat_p - 0.010) / 0.03, 0, 1)
        d_place = np.sqrt(flat_p ** 2 + (hb - clear) ** 2)
        lean = (np.abs(r0[:, 2] - self.lean[:, 0]) + np.abs(r2[:, 2] - self.lean[:, 1])) * hl      # how far the box is from level
        at_place = hl & (flat_p < 0.012) & (hb < 0.005) & (lean < 0.12)
        squeeze = touch - (self.tgt[:, 5] + self.off[:, 5])                              # how far past contact the gripper is asked to go
        let_go = was_held & hl & (squeeze < -0.02)
        placed = let_go & (flat_p < 0.015) & (hb < 0.006) & (hb > -0.004) & (lean < 0.15)
        dropped = let_go & ~placed
        self.held = self.held & ~let_go
        self.box[let_go, 2] = DESK_Z + h[let_go] / 2
        self.drops += dropped
        if dropped.any():
            self.look(np.flatnonzero(dropped))                                            # a dropped box is looked for again
        hl = self.held

        # what must not happen: anything under the desk, a jaw or the palm inside the box
        f_face, m_face = (JAW_FIXED - 0.004), (JAW_FIXED + a + 0.004)[:, None]
        m_tip = G + r0 * reach_now[:, None] + r2 * m_face
        solid = [G + r2 * f_face + r0 * s_ for s_ in (-0.025, 0.0, 0.029)] + [G + r2 * m_face + r0 * (reach_now[:, None] - s_) for s_ in (0.0, 0.025, 0.05)]
        solid.append(G - r0 * 0.04 + r2 * (JAW_FIXED + a[:, None] / 2))
        low = sum(np.clip(DESK_Z + 0.004 - p[:, 2], 0, None) for p in (tip, m_tip, G, J[3])) + np.clip(-hb, 0, None) * (was_held | hl)
        inside = np.zeros(self.n)
        for p in solid:
            dx, dy = np.abs(((p - self.box)[:, :2] * bx).sum(1)), np.abs(((p - self.box)[:, :2] * by).sum(1))
            pen = np.minimum(np.minimum(self.dims[:, 0] / 2 - dx, w / 2 - dy), top - p[:, 2])
            inside += np.clip(pen - 0.001, 0, None)
        inside *= ~(was_held | hl)
        self.bump = np.maximum(self.bump, np.maximum(inside, low))

        watts = power_w(self.q, G, J, was_held, self.kg)
        moved = np.abs(move[:, :5]).sum(1)
        self.joules += watts * DT
        self.travel += moved
        cost_reach = (2.6 + 0.6 * np.tanh(d_way / 0.10) + 0.6 * np.tanh(d_grasp / 0.04) + 0.6 * np.tanh(d_grasp / 0.012) + 0.3 * np.clip(tilt - 0.4, 0, 1) + 0.4 * yaw_err / (np.pi / 2)
                      + np.where(ready, 0.6 * np.clip((a - w) / 0.05, 0, 1), np.clip(w + 0.016 - a, 0, 0.05) / 0.05))
        cost_carry = (0.8 * np.tanh(d_place / 0.10) + 0.8 * np.tanh(d_place / 0.02) + 0.5 * np.clip(0.012 - hb, 0, 0.012) / 0.012 * (flat_p > 0.03)
                      + 0.4 * np.clip(lean / 0.5, 0, 1) * (flat_p < 0.06)
                      + np.where(at_place, 0.6 * np.clip((squeeze + 0.02) / 0.6, 0, 1), 0.3 * np.clip((0.15 - squeeze) / 0.15, 0, 1)))
        rew = -0.5 * np.where(was_held, cost_carry, cost_reach) - 0.4 * watts * DT - 0.08 * moved
        rew -= 30.0 * low + 20.0 * inside + 0.02 * (act ** 2).mean(1) + 0.03 * ((act - self.prev) ** 2).mean(1)
        rew += 4.0 * first - 8.0 * dropped + 40.0 * placed
        self.prev = act
        self.t += 1
        done = placed | (self.t >= STEPS)
        self.ret += rew
        info = dict(won=placed, held=hl.copy(), d_grasp=d_grasp, yaw_err=yaw_err, tilt=tilt, ready=ready, lean=lean, bump=self.bump.copy(), ret=self.ret.copy(), t=self.t.copy(), G=G, hb=hb, flat_p=flat_p,
                    joules=self.joules.copy(), travel=self.travel.copy(), drops=self.drops.copy(), grabbed=self.grabbed.copy(), watts=watts,
                    box=self.box.copy(), yaw=self.yaw.copy())
        if auto_reset:
            self.reset(np.flatnonzero(done))
        return self.obs(), rew.astype(np.float32), done, info


# ---------------------------------------------------------------------------------------------------------------------
# the policy as plain arrays

class Policy:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.W = [z[f"W{i}"] for i in range(3)]
        self.b = [z[f"b{i}"] for i in range(3)]
        self.mean, self.std = z["obs_mean"], z["obs_std"]
        self.meta = json.loads(str(z["meta"]))
        self.limits = {j: tuple(v) for j, v in self.meta["limits"].items()}
        self.path = path

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -8, 8)
        x = np.tanh(x @ self.W[0] + self.b[0])
        x = np.tanh(x @ self.W[1] + self.b[1])
        return x @ self.W[2] + self.b[2]


def predict(policy, chain, q0, box, yaw, dims, place, steps=STEPS, limits=None, scripted=False, ranges=None, speed=None):
    """What would happen from joint angles q0 (6) with the box where it is believed to be, in the model with no errors:
    the trained policy's moves, or (scripted=True) the scripted path's. ranges: (lowest, highest) joint angles to keep to.
    Returns dict(q: T x 6 joint angles, G: T x 3 grip point, box: T x 3, held: T, won, steps, ...)."""
    env = GraspEnv(1, random=False, chain=chain, limits=limits or (policy.limits if policy is not None else None))
    if ranges is not None:
        env.lo, env.hi = np.maximum(env.lo, ranges[0]), np.minimum(env.hi, ranges[1])
    if speed is not None:                                  # rad/s the arm's joints will be limited to when this is run
        env.vmax[:, :5] = speed * DT
    one = np.array([0])
    env.reset(one, q0=np.asarray(q0, float)[None], box=np.asarray(box, float)[None], yaw=np.array([yaw]), dims=np.asarray(dims, float)[None],
              place=np.asarray(place, float)[None])
    act = (lambda obs, e: policy(obs))
    if scripted:
        sc = Scripted(env)
        if not sc.planned[0]:
            return dict(won=False, why=sc.why[0], q=env.q.copy(), G=chain.fk(env.q)[0], box=env.box.copy(), yaw=env.yaw.copy(), held=np.zeros(1, bool), steps=0)
        act = sc
    qs, Gs, boxes, yaws, held, watts, won, info = [env.q[0].copy()], [chain.fk(env.q)[0][0]], [env.box[0].copy()], [float(env.yaw[0])], [False], [0.0], False, None
    obs = env.obs()
    for _ in range(steps):
        obs, _, done, info = env.step(act(obs, env), auto_reset=False)
        qs.append(env.q[0].copy())
        Gs.append(info["G"][0].copy())
        boxes.append(info["box"][0].copy())
        yaws.append(float(info["yaw"][0]))
        held.append(bool(info["held"][0]))
        watts.append(float(info["watts"][0]))
        if done[0]:
            won = bool(info["won"][0])
            break
    qs = np.array(qs)
    spare = float(np.minimum(qs - (env.lo - MARGIN), (env.hi + MARGIN) - qs).min())
    why = None if won else ("the box is picked up but not set down in its place" if info["grabbed"][0] else "the jaws never close on the box")
    return dict(q=qs, G=np.array(Gs), box=np.array(boxes), yaw=np.array(yaws), held=np.array(held), watts=np.array(watts), won=won, why=why, steps=len(qs) - 1,
                seconds=(len(qs) - 1) * DT, bump=float(info["bump"][0]), joules=float(info["joules"][0]), travel=float(info["travel"][0]),
                grabbed=bool(info["grabbed"][0]), place_error=float(info["flat_p"][0]), spare_rad=spare)


def evaluate(policy, n=2000, seed=100, random=True, limits=None, act=None):
    """Runs n episodes to their end. act: a stand-in for the policy (obs, env) -> actions, for the scripted comparison."""
    env = GraspEnv(n, seed=seed, random=random, limits=limits or (policy.limits if policy is not None else None))
    obs = env.obs()
    alive = np.ones(n, bool)
    z = np.zeros
    won, t_end, bump, grabbed, drops, joules, travel, err, edge = z(n, bool), z(n), z(n), z(n, bool), z(n), z(n), z(n), z(n), np.full(n, -9.0)
    for _ in range(STEPS):
        obs, _, done, info = env.step(policy(obs) if act is None else act(obs, env), auto_reset=False)
        edge = np.maximum(edge, np.where(alive, np.maximum(env.lo - MARGIN - env.q, env.q - env.hi - MARGIN).max(1), -9))
        end = done & alive
        won[end], t_end[end], bump[end], grabbed[end], drops[end] = info["won"][end], info["t"][end] * DT, info["bump"][end], info["grabbed"][end], info["drops"][end]
        joules[end], travel[end], err[end] = info["joules"][end], info["travel"][end], info["flat_p"][end]
        alive &= ~done
        if not alive.any():
            break
    med = (lambda x: round(float(np.median(x[won])), 2)) if won.any() else (lambda x: None)
    # nearest_to_a_calibrated_end_deg: positive means every joint stayed inside its calibrated range, by at least this much
    return dict(episodes=n, placed=round(float(won.mean()), 4), picked_up=round(float(grabbed.mean()), 4), dropped=round(float((drops > 0).mean()), 4),
                seconds_median=med(t_end), joules_median=med(joules), joint_travel_rad_median=med(travel),
                place_error_mm_median=med(1000 * err), bumped_over_5mm=round(float((bump > 0.005).mean()), 4),
                nearest_to_a_calibrated_end_deg=round(float(np.degrees(-edge.max())), 2), errors="as in training" if random else "none")


# ---------------------------------------------------------------------------------------------------------------------
# the scripted way: straight lines through fixed points, by inverse kinematics. What the policy is compared with.

def scripted_path(arm, q0, box, yaw, dims, place, lo, hi, lift=0.035):
    """Joint targets (K x 6): over the box, down onto it, close, up, across, down, open, up. arm: an ArmModel with the
    calibrated ranges. The hand is square to the box and points straight down where the jaws close and where they let
    go; above those two poses it leans as the wrist's range makes it. Returns (K x 6 array, None) or (None, why not)."""
    w, h = dims[1], dims[2]
    top, by = DESK_Z + h, np.array([-np.sin(yaw), np.cos(yaw)])
    touch = float(gripper_for(w))
    wide, tight = float(min(gripper_for(w + SPREAD), hi[5])), float(max(touch - 0.25, lo[5]))
    turn = np.arctan2(place[1], place[0]) - np.arctan2(box[1], box[0])                  # the place is this far round the arm from the box
    c, s_ = np.cos(turn), np.sin(turn)
    by_put = np.array([c * by[0] - s_ * by[1], s_ * by[0] + c * by[1]])

    def pose(target, closing, seed):
        q, e, er = arm.ik(target, q0=seed, grasp="top", closing=closing, iters=300)
        q = np.clip(q, lo[:5], hi[:5])
        e = float(np.linalg.norm(arm.point(q) - target))
        if e > 0.003:                                       # at the edge of the wrist's range: let the hand lean about the closing line instead
            q2, _, _ = arm.ik(target, q0=q, grasp=None, iters=200)
            q2 = np.clip(q2, lo[:5], hi[:5])
            R = arm.hand_axes(q2)
            lean = float(np.arccos(np.clip(-R[2, 0], -1, 1)))
            turn_ = float(np.arccos(np.clip(abs(R[:2, 2] @ closing) / np.hypot(*closing), 0, 1)))
            e2 = float(np.linalg.norm(arm.point(q2) - target))
            if e2 < 0.003 and lean < 0.6 and turn_ < 0.2:
                return q2, e2, turn_
        return q, e, er

    def rise(q, by_how_much):
        out, p0 = [], arm.point(q)
        for i in range(1, int(np.ceil(by_how_much / 0.012)) + 1):
            q, e, _ = arm.ik(p0 + [0, 0, 0.012 * i], q0=q, grasp=None, iters=80)
            q = np.clip(q, lo[:5], hi[:5])
            if np.linalg.norm(arm.point(q) - (p0 + [0, 0, 0.012 * i])) > 0.004:
                return None
            out.append(q.copy())
        return out

    def way_round(q, closing):
        """+1 or -1: which way round the jaws sit on the box in this pose (the fixed jaw on the side `closing` points away from, or the other)."""
        return 1.0 if arm.hand_axes(q)[:2, 2] @ closing >= 0 else -1.0

    def onto(centre, closing, seed, z):
        """The pose with the box's middle at `centre` between the jaws, 8 mm clear of the fixed one. The hand can sit
        either way round, and the grip point's place depends on which, so it is solved, looked at, and solved again."""
        offset, side = JAW_FIXED + w / 2 + CLEAR, 1.0
        for _ in range(3):
            target = np.array([centre[0] - side * closing[0] * offset, centre[1] - side * closing[1] * offset, z])
            q, e, er = pose(target, closing, seed)
            if way_round(q, closing) == side:
                return q, e, er, side
            side, seed = -side, q
        return q, 1.0, er, side

    best, why = None, "no way found"
    z_grasp = max(top - 0.016, DESK_Z + FIXED_REACH + 0.004)
    found = 0
    for roll in (0.0, 1.3, -1.3, 2.6, -2.6):
        if found >= 2:
            break
        A, e, er, side = onto(box, by, np.array([-np.arctan2(box[1], box[0]), 0.3, 0.6, 1.0, roll]), z_grasp)
        if e > 0.003 or er > 0.25:
            why = f"the hand cannot come square onto the box at {np.round(box[:2], 3).tolist()} inside the calibrated ranges (off by {1000 * e:.0f} mm, {np.degrees(er):.0f} deg)"
            continue
        seed = A.copy()
        seed[0] -= turn
        B, e, er, side_b = onto(place, by_put, seed, z_grasp + 0.002)
        if e > 0.003 or er > 0.25 or side_b != side:
            why = f"the hand cannot set the box down at {np.round(place, 3).tolist()} inside the calibrated ranges (off by {1000 * e:.0f} mm, {np.degrees(er):.0f} deg)"
            continue
        up_a, up_b = rise(A, 0.060) or rise(A, 0.048), rise(B, 0.060) or rise(B, 0.048)
        if up_a is None or up_b is None:
            why = "the hand cannot rise 48 mm from the box inside the calibrated ranges"
            continue
        first = up_a[-1].copy()                               # from wherever the arm is: turn to face the box before coming down to it
        first[1:4] = 0.5 * (first[1:4] + np.asarray(q0)[1:4])
        if arm.point(first)[2] > arm.point(up_a[-1])[2] + 0.01:
            up_a = up_a + [first]
        n_lift = int(round(lift / 0.012))
        knots = [(q, wide) for q in up_a[::-1]] + [(A, wide), (A, tight)] + [(q, tight) for q in up_a[:n_lift]] + [(q, tight) for q in up_b[:n_lift][::-1]]
        knots += [(B, tight), (B, wide)] + [(q, wide) for q in up_b]
        path = np.array([np.append(q, g) for q, g in knots])
        travel = np.abs(np.diff(np.vstack([q0[:5], path[:, :5]]), axis=0)).sum()
        found += 1
        if best is None or travel < best[0]:
            best = (travel, path)
    return (best[1], None) if best else (None, why)


def _plan_some(jobs):
    arm = ArmModel(limits=ARM_LIMITS)
    return [scripted_path(arm, *job) for job in jobs]


class Scripted:
    """Follows scripted_path() in the same simulation, one knot after another: an `act` for evaluate()."""

    def __init__(self, env):
        jobs = [(env.q[i] - env.off[i], env.seen_box[i], env.seen_yaw[i], env.seen_dims[i], env.place[i], env.lo, env.hi) for i in range(env.n)]
        workers = min(10, max(1, (os.cpu_count() or 2) - 2))
        if env.n >= 400 and workers > 1:                   # planning is the slow part (inverse kinematics): shared out over the processor's cores
            from concurrent.futures import ProcessPoolExecutor
            size = int(np.ceil(env.n / (4 * workers)))
            with ProcessPoolExecutor(workers) as pool:
                plans = [p for part in pool.map(_plan_some, [jobs[i:i + size] for i in range(0, env.n, size)]) for p in part]
        else:
            plans = _plan_some(jobs)
        self.paths, self.why, self.k = [p[0] for p in plans], [p[1] for p in plans], np.zeros(env.n, int)
        self.planned = np.array([p is not None for p in self.paths])
        # the knot at which the jaws shut and the one at which they open again (the jaws' tightest setting lies between)
        self.shut = np.array([int(np.argmin(p[:, 5])) if p is not None else 0 for p in self.paths])
        self.open = np.array([len(p) - 1 - int(np.argmin(p[::-1, 5])) + 1 if p is not None else 0 for p in self.paths])
        self.valid = self.planned.copy()                  # is what it says now right for where the arm is (it is not after a box is lost)
        self.jaw_was = np.full(env.n, np.nan)             # the gripper's angle at the last call (for env.grab_still)
        self.jaw_still = np.zeros(env.n, int)             # calls in a row in which it has not moved
        self.arm_was = np.full((env.n, 5), np.nan)        # the arm joints at the last call (for env.arrive_still)
        self.arm_still = np.zeros(env.n, int)             # calls in a row in which they have not moved

    def __call__(self, obs, env):
        act, qm = np.zeros((env.n, 6)), env.q - env.off
        for i, path in enumerate(self.paths):
            if path is None:
                continue
            if env.held[i] and self.k[i] < self.shut[i]:      # the box is already in the hand (someone else drove): go on from there
                self.k[i] = self.shut[i]
            k = self.k[i]
            # where the arm really is decides how far along it is: if it is at a later knot of the same stretch (coming
            # down to the box, carrying, leaving), go on from there. The knots where the jaws shut and open are not skipped.
            last = (self.shut[i] - 1 if k < self.shut[i] else self.open[i] - 1 if k < self.open[i] else len(path) - 1)
            if k < last:
                away = np.abs(path[k:last + 1, :5] - qm[i, :5]).max(1)
                near = int(np.argmin(away))
                if near > 0 and away[near] < 0.05:
                    self.k[i] = k = k + near
            self.valid[i] = env.held[i] or not (self.shut[i] < k < self.open[i])
            knot = path[k]
            arrived = np.abs(qm[i, :5] - knot[:5]).max() < 0.012
            slack = getattr(env, "arrive_still", None)         # a real servo stops a degree or two short under load: there if asked for,
            if slack is not None:                              # stopped, and within this much (rad) of the knot
                self.arm_still[i] = self.arm_still[i] + 1 if np.abs(qm[i, :5] - self.arm_was[i]).max() < 0.004 else 0
                self.arm_was[i] = qm[i, :5]
                arrived = arrived or (np.abs(env.tgt[i, :5] - knot[:5]).max() < 1e-3 and self.arm_still[i] >= 3 and np.abs(qm[i, :5] - knot[:5]).max() < slack)
            settled = abs(qm[i, 5] - knot[5]) < 0.08 or abs(env.tgt[i, 5] - knot[5]) < 0.02          # the gripper is there, or has been asked and is stopped by the box
            if getattr(env, "grab_still", False):              # jaws that move at a speed limit: asked is not enough, they must have stopped too
                self.jaw_still[i] = self.jaw_still[i] + 1 if abs(qm[i, 5] - self.jaw_was[i]) < 0.01 else 0
                settled = abs(qm[i, 5] - knot[5]) < 0.08 or (abs(env.tgt[i, 5] - knot[5]) < 0.02 and self.jaw_still[i] >= 2)     # two in a row: a servo slow to start is not taken for a stopped one
            self.jaw_was[i] = qm[i, 5]
            if k == self.shut[i] - 1 and env.ready[i]:         # over the box with the jaws open: shut them once the box is properly
                arrived = True                                 # between them, not only once every joint is within a hair of the plan
            if env.held[i] and k == self.open[i] - 1:          # carrying, on the way down to the place: let go once the box is there,
                at = env.box[i]                                # not only once every joint is within a hair of the planned pose
                under = at[2] - env.dims[i, 2] / 2 - DESK_Z
                arrived = arrived or (np.linalg.norm(at[:2] - env.place[i]) < 0.008 and -0.002 < under < 0.004)
            if arrived and settled and k < len(path) - 1:
                self.k[i] = k = k + 1
                knot = path[k]
            d = (knot - env.tgt[i]) / DELTA
            d[:5] /= max(1.0, np.abs(d[:5]).max())                    # the five arm joints arrive together: a straight line between knots, not a dip
            act[i] = np.clip(d, -1, 1)
        return act


# ---------------------------------------------------------------------------------------------------------------------
# demonstrations: the scripted way shows the policy what to do before it learns from reward

def demonstrations(n, seed, learner=None, share=1.0, noise=0.0):
    """n episodes of the scripted way in the simulation, errors and all. Returns what the policy would have seen and
    what the scripted way did there (M x OBS, M x 6), and how often the box ended in its place.
    learner: a policy that drives instead in all but `share` of the episodes, while the scripted way still says what
    it would have done (DAgger): the policy is then shown how to recover from where it itself ends up."""
    env = GraspEnv(n, seed=seed)
    sc = Scripted(env)
    rng = np.random.default_rng(seed + 7)
    shown = rng.random(n) < share if learner is not None else np.ones(n, bool)
    obs, alive, won = env.obs(), sc.planned.copy(), np.zeros(n, bool)
    O, A, who = [], [], []
    for _ in range(STEPS):
        want = sc(obs, env)
        use = alive & sc.valid
        O.append(obs[use].astype(np.float32))
        A.append(want[use].astype(np.float32))
        who.append(np.flatnonzero(use))
        act = want if learner is None else np.where(shown[:, None], want, learner(obs))
        obs, _, done, info = env.step(act + noise * rng.normal(size=act.shape), auto_reset=False)
        won |= info["won"] & alive
        alive &= ~done
        if not alive.any():
            break
    O, A, who = np.concatenate(O), np.concatenate(A), np.concatenate(who)
    keep = won[who] | ~shown[who]                 # shown by the scripted way: only the times it worked. Driven by the learner: everything
    return O[keep], A[keep], float(won[sc.planned].mean()) if sc.planned.any() else 0.0


# ---------------------------------------------------------------------------------------------------------------------
# PPO

def train(a):
    import torch
    from torch import nn
    torch.set_num_threads(max(2, (os.cpu_count() or 4) - 2))
    torch.manual_seed(a.seed)
    out = os.path.join(HERE, "out", "arm_rl", a.run)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.jsonl")
    open(log_path, "w").close()
    if os.path.exists(os.path.join(out, "stop")):
        os.remove(os.path.join(out, "stop"))
    env = GraspEnv(a.envs, seed=a.seed)
    env.easy = a.easy
    env.at_box = a.at_box
    in_hand_on = False
    env.reset(np.arange(a.envs))

    def mlp(n_out, gain):
        layers = [nn.Linear(OBS, a.width), nn.Tanh(), nn.Linear(a.width, a.width), nn.Tanh(), nn.Linear(a.width, n_out)]
        for m in layers:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(layers[-1].weight, gain)
        return nn.Sequential(*layers)

    pi, vf = mlp(6, 0.01), mlp(1, 1.0)
    log_std = nn.Parameter(torch.full((6,), -1.0))
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()) + [log_std], lr=a.lr, eps=1e-5)
    mean, var, count = np.zeros(OBS), np.ones(OBS), 1e-4
    T, N = a.horizon, a.envs
    gamma, lam = 0.99, 0.95
    t0 = time.time()

    def say(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def save(path, it, stats):
        sd = pi.state_dict()
        meta = dict(run=a.run, iteration=it, steps=it * T * N, obs=OBS, dt=DT, delta=DELTA.tolist(), lead=LEAD.tolist(), box=BOX, limits=ARM_LIMITS,
                    margin_rad=MARGIN, stats=stats, made=time.strftime("%Y-%m-%d %H:%M"))
        np.savez(path, W0=sd["0.weight"].numpy().T, b0=sd["0.bias"].numpy(), W1=sd["2.weight"].numpy().T, b1=sd["2.bias"].numpy(),
                 W2=sd["4.weight"].numpy().T, b2=sd["4.bias"].numpy(), obs_mean=mean.astype(np.float32), obs_std=np.sqrt(var + 1e-8).astype(np.float32),
                 meta=json.dumps(meta))

    frozen = a.demos > 0                                  # what the policy sees keeps the scale it was shown the demonstrations at
    if a.demos > 0:
        # 1. the scripted way shows it; 2. it drives and the scripted way corrects it, a few rounds (DAgger)
        O, A, rate = demonstrations(a.demos, a.seed + 50000, noise=0.15)
        mean, var, count = O.mean(0).astype(np.float64), O.var(0).astype(np.float64), float(len(O))
        fit = torch.optim.Adam(pi.parameters(), lr=1e-3)

        def imitate(O, A, epochs):
            x, y = torch.as_tensor(np.clip((O - mean) / np.sqrt(var + 1e-8), -8, 8), dtype=torch.float32), torch.as_tensor(A)
            for _ in range(epochs):
                for mb in torch.randperm(len(x)).split(2048):
                    loss = (pi(x[mb]) - y[mb]).pow(2).mean()
                    fit.zero_grad()
                    loss.backward()
                    fit.step()
            return float(loss.detach())

        def as_policy():
            save(os.path.join(out, "policy_tmp.npz"), 0, {})
            os.replace(os.path.join(out, "policy_tmp.npz"), os.path.join(out, "policy.npz"))
            return Policy(os.path.join(out, "policy.npz"))

        say(dict(stage="shown", demonstrations=int(a.demos), scripted_placed=round(rate, 3), examples=int(len(O)), seconds=round(time.time() - t0, 1)))
        top_bc = (-1.0, None)
        for k in range(a.dagger + 1):
            left = imitate(O, A, 30 if k == 0 else 12)
            pol = as_policy()
            ev = evaluate(pol, 1000, seed=900)
            if ev["placed"] > top_bc[0]:
                top_bc = (ev["placed"], {n_: v.clone() for n_, v in pi.state_dict().items()}, ev)
            say(dict(stage="imitating", round=k, of=a.dagger, examples=int(len(O)), fit=round(left, 4), placed=ev["placed"], picked_up=ev["picked_up"],
                     task_seconds=ev["seconds_median"], task_joules=ev["joules_median"], seconds=round(time.time() - t0, 1)))
            if k == a.dagger or os.path.exists(os.path.join(out, "stop")):
                break
            O2, A2, _ = demonstrations(a.demos // 2, a.seed + 60000 + k, learner=pol, share=0.3, noise=0.05)
            O, A = np.concatenate([O, O2]), np.concatenate([A, A2])
            if len(O) > 1_500_000:
                pick = np.random.default_rng(k).choice(len(O), 1_500_000, replace=False)
                O, A = O[pick], A[pick]
        pi.load_state_dict(top_bc[1])                     # the round that set down the most boxes is where reward training starts
        ev = top_bc[2]
        as_policy()
        with torch.no_grad():
            log_std.fill_(-1.6)
        best = (ev["placed"] - 0.004 * (ev["joules_median"] or 99), 0)
        shutil.copyfile(os.path.join(out, "policy.npz"), os.path.join(out, "best.npz"))
    else:
        best = (-1.0, 0)

    obs = env.obs()
    ended, wins, picks, rets, secs, joules = 0, 0, 0, [], [], []
    for it in range(1, a.iters + 1):
        if os.path.exists(os.path.join(out, "stop")):
            break
        warm = a.demos > 0 and it <= a.warm               # first the value estimate learns what the shown policy is worth; only then may the policy change
        buf_o, buf_a, buf_lp, buf_r, buf_d, buf_v = (np.zeros((T, N) + s, np.float32) for s in ((OBS,), (6,), (), (), (), ()))
        for t in range(T):
            if not frozen:
                flat = obs.astype(np.float64)
                bm, bv, bc = flat.mean(0), flat.var(0), len(flat)                # running mean and variance of what the policy sees
                tot = count + bc
                var = (var * count + bv * bc + (bm - mean) ** 2 * count * bc / tot) / tot
                mean, count = mean + (bm - mean) * bc / tot, tot
            x = torch.as_tensor(np.clip((obs - mean) / np.sqrt(var + 1e-8), -8, 8), dtype=torch.float32)
            with torch.no_grad():
                mu, v = pi(x), vf(x).squeeze(-1)
                dist = torch.distributions.Normal(mu, log_std.exp())
                act = dist.sample()
                lp = dist.log_prob(act).sum(-1)
            buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = x.numpy(), act.numpy(), lp.numpy(), v.numpy()
            obs, rew, done, info = env.step(act.numpy())
            buf_r[t], buf_d[t] = 0.1 * rew, done                                # scaled so the value estimate has numbers of ordinary size to learn
            ended += int(done.sum())
            wins += int(info["won"].sum())
            picks += int(info["grabbed"][done].sum())
            rets += info["ret"][done].tolist()
            secs += (info["t"][info["won"]] * DT).tolist()
            joules += info["joules"][info["won"]].tolist()
        with torch.no_grad():
            last = vf(torch.as_tensor(np.clip((obs - mean) / np.sqrt(var + 1e-8), -8, 8), dtype=torch.float32)).squeeze(-1).numpy()
        adv, g = np.zeros((T, N), np.float32), np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nxt = last if t == T - 1 else buf_v[t + 1]
            delta = buf_r[t] + gamma * nxt * (1 - buf_d[t]) - buf_v[t]
            g = delta + gamma * lam * (1 - buf_d[t]) * g
            adv[t] = g
        ret = adv + buf_v
        o, ac, lp0, ad, rt = (torch.as_tensor(b.reshape((T * N,) + b.shape[2:])) for b in (buf_o, buf_a, buf_lp, adv, ret))
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        lr = a.lr * (1 - 0.9 * it / a.iters)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        for _ in range(a.epochs):
            perm = torch.randperm(T * N)
            for mb in perm.split(T * N // a.batches):
                dist = torch.distributions.Normal(pi(o[mb]), log_std.exp())
                lp = dist.log_prob(ac[mb]).sum(-1)
                ratio = (lp - lp0[mb]).exp()
                loss_pi = -torch.min(ratio * ad[mb], ratio.clamp(0.8, 1.2) * ad[mb]).mean()
                loss_v = 0.5 * (vf(o[mb]).squeeze(-1) - rt[mb]).pow(2).mean()
                loss = (0.0 if warm else 1.0) * loss_pi + 0.5 * loss_v
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                opt.step()
        if it % a.every == 0 or it == a.iters:
            stats = dict(iteration=it, of=a.iters, steps=it * T * N, seconds=round(time.time() - t0, 1), episodes=ended, placed=round(wins / max(ended, 1), 4),
                         picked_up=round(picks / max(ended, 1), 4), mean_return=round(float(np.mean(rets)) if rets else 0.0, 2),
                         task_seconds=round(float(np.median(secs)), 2) if secs else None, task_joules=round(float(np.median(joules)), 2) if joules else None,
                         noise=round(float(log_std.exp().mean()), 3))
            save(os.path.join(out, "policy_tmp.npz"), it, stats)
            os.replace(os.path.join(out, "policy_tmp.npz"), os.path.join(out, "policy.npz"))
            if it % (4 * a.every) == 0 or it == a.iters:                         # measured without the exploring noise; the best one is the one kept
                ev = evaluate(Policy(os.path.join(out, "policy.npz")), 1000, seed=950)
                stats.update(measured_placed=ev["placed"], measured_seconds=ev["seconds_median"], measured_joules=ev["joules_median"])
                score = ev["placed"] - 0.004 * (ev["joules_median"] or 99)       # more boxes placed first, then less energy
                if score > best[0]:
                    best = (score, it)
                    shutil.copyfile(os.path.join(out, "policy.npz"), os.path.join(out, "best.npz"))
            if a.in_hand > 0 and not in_hand_on and stats["picked_up"] >= a.in_hand_after:
                env.in_hand, env.near_place, in_hand_on = a.in_hand, a.near_place, True                          # picking up is learnt: now a share of starts practise the carry
            stats["starts_in_hand"] = env.in_hand
            say(stats)
            ended, wins, picks, rets, secs, joules = 0, 0, 0, [], [], []
    if os.path.exists(os.path.join(out, "best.npz")):
        shutil.copyfile(os.path.join(out, "best.npz"), os.path.join(out, "policy.npz"))
    pol = Policy(os.path.join(out, "policy.npz"))
    res = dict(run=a.run, trained=pol.meta, with_errors=evaluate(pol, 4000, seed=1000), without_errors=evaluate(pol, 2000, seed=2000, random=False))
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    with open(log_path, "a") as f:
        f.write(json.dumps(dict(finished=True, placed_with_errors=res["with_errors"]["placed"])) + "\n")


def compare(a, n=300):
    """The trained policy and the scripted way on the same boxes, with the same errors."""
    pol = Policy(a.policy)
    res = dict(policy=os.path.basename(a.policy), boxes=n)
    res["trained_policy"] = evaluate(pol, n, seed=3000)
    env = GraspEnv(n, seed=3000, limits=pol.limits)                  # the same seed: the same boxes, places and errors
    sc = Scripted(env)
    res["scripted"] = evaluate(pol, n, seed=3000, act=lambda obs, e, sc=sc: sc(obs, e))
    res["scripted"]["no_plan_found"] = round(float(1 - sc.planned.mean()), 4)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return res


def check():
    chain, arm = Chain(), ArmModel()
    rng = np.random.default_rng(0)
    q = rng.uniform(arm.range[:5, 0], arm.range[:5, 1], (300, 5))
    G, R, tip, _ = chain.fk(q)
    eg = max(np.linalg.norm(G[i] - arm.point(q[i])) for i in range(300))
    et = max(np.linalg.norm(tip[i] - arm.point(q[i], "tip")) for i in range(300))
    er = max(np.abs(R[i] - arm.hand_axes(q[i])).max() for i in range(300))
    print(f"fast model against MuJoCo over 300 poses: grip point within {1e6 * eg:.2f} um, jaw tip {1e6 * et:.2f} um, axes {er:.1e}")
    print("jaws' gap (mm) at gripper angles", GRIP_Q.tolist(), ":", (1000 * aperture(GRIP_Q)).round(1).tolist())
    lo, hi = joint_ranges()
    print("joint ranges trained in (deg):", {j: (round(float(np.degrees(a)), 1), round(float(np.degrees(b)), 1)) for j, a, b in zip(JOINTS, lo, hi)})
    for name, q6 in (("ready pose", READY), ("stretched out level", np.zeros(6))):
        G, _, _, J = chain.fk(q6[None])
        print(f"power to hold the {name}: {power_w(q6[None], G, J, np.zeros(1), np.zeros(1))[0]:.2f} W (model)")
    env = GraspEnv(4096, seed=1)
    t0 = time.time()
    for _ in range(50):
        env.step(env.rng.uniform(-1, 1, (4096, 6)))
    print(f"{4096 * 50 / (time.time() - t0):,.0f} simulated decisions a second")
    assert eg < 1e-6 and et < 1e-6 and er < 1e-6
    print("PASS")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", nargs="?", choices=("train", "eval", "compare"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", default="box_1")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--easy", type=float, default=0.35, help="share of training episodes that start with the box under the hand")
    ap.add_argument("--at-box", type=float, default=0.0, help="share of training episodes that start with the hand down at the box, jaws open either side of it")
    ap.add_argument("--in-hand", type=float, default=0.0, help="share of training episodes that start with the box already held, once picking up is learnt")
    ap.add_argument("--near-place", type=float, default=0.0, help="of the in-hand starts, the share whose place is within 30 mm of the box")
    ap.add_argument("--in-hand-after", type=float, default=0.35, help="the share of training episodes picked up at which the in-hand starts begin")
    ap.add_argument("--demos", type=int, default=3000, help="scripted episodes the policy is shown first (0: learn from reward alone)")
    ap.add_argument("--dagger", type=int, default=0, help="rounds in which the policy drives and the scripted way corrects it")
    ap.add_argument("--warm", type=int, default=15, help="rounds at the start in which only the value estimate learns")
    ap.add_argument("--policy")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.what == "train":
        return train(a)
    if a.what == "eval":
        pol = Policy(a.policy)
        print(json.dumps(dict(with_errors=evaluate(pol, 4000, seed=1000), without_errors=evaluate(pol, 2000, seed=2000, random=False)), indent=1))
        return
    if a.what == "compare":
        return compare(a)
    ap.print_help()


if __name__ == "__main__":
    main()
