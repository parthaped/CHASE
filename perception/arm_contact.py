"""Pick-and-place of the box, trained where a grasp only counts if it holds: with contact physics.

arm_rl.py trains in a simulation with no contact; a rule says whether the jaws have the box, and a policy trained
there learns the rule (arm_physics.py showed it: 87 % by the rule, 19 % real lifts). Here every training arm is the
SO-101's MuJoCo model with a free box, friction and the servos' torque limits (arm_physics.Physics), many of them
stepped at once on the processor's threads. The reward and every count come from what the box really does:

    picked up   the box is in the hand and its underside at least 12 mm off the desk
    set down    it was picked up, and now stands upright and still within 15 mm of its place with the jaws open

What the policy sees and what its actions do are unchanged from arm_rl.py and from the real arm (desk_panel.py):
measured joint angles, its own targets, the box as the camera gave it once, the place, the time, and the rule's
belief "the jaws have it" worked out from the measured angles. So a policy trained here runs in the panel as it is.

Order of training: the scripted path is tried on every arm and only the tries that really set the box down are kept;
the policy copies those; then PPO on the true reward (servo energy from the simulated torques included).

    ~/perception-env/Scripts/python perception/arm_contact.py train --run contact_1
    ~/perception-env/Scripts/python perception/arm_contact.py eval --policy perception/out/arm_rl/contact_1/policy.npz
    ~/perception-env/Scripts/python perception/arm_contact.py --check

Boxes: the OAK-D Lite's own box standing on its long narrow side (110 x 27 x 51 mm) and boxes near it (90 to 130 long,
24 to 32 wide, 44 to 58 high, 40 to 90 g, friction 0.4 to 0.9). Wider boxes are left out: with contact the jaws do
not hold them (docs/perception, section 7).
"""
import argparse
import json
import os
import shutil
import sys
import time

import mujoco
import numpy as np
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arm_rl  # noqa: E402
from arm_physics import FRICTION, STEP, Physics  # noqa: E402
from arm_rl import (ARM_LIMITS, DELTA, DESK_Z, DT, FIXED_REACH, GRIP_Q, JAW_FIXED, JAW_REACH, LEAD, MARGIN, OBS, READY, STALL_NM, STALL_W, STEPS,  # noqa: E402
                    Policy, aperture, box_frame, gripper_for)

SUB = int(round(DT / STEP))                        # physics steps in one decision
THE_BOX = (0.110, 0.027, 0.051)                    # the OAK-D Lite's box standing on its long narrow side
ZERO_X = 1.0                                       # the joints' zero errors, times this (1: up to 0.86 deg at the arm joints; a camera calibration from twelve points left 2.5 deg in the stand-in)
SPEED = None                                       # deg/s: the arm program's speed limit (arm_server.py moves each servo's goal, the gripper's too, no faster than this); None is no limit
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


class ContactEnv:
    """N arms with contact, each with a box on its desk and a place to put it. errors: camera and joint-zero errors as
    arm_rl.py draws them. the_box: only the OAK-D Lite's box (else that box and `variants` - 1 boxes near it)."""

    def __init__(self, n, seed=0, errors=True, variants=12, the_box=False, friction=None, threads=None, speed=None):
        self.n, self.rng, self.errors = n, np.random.default_rng(seed), errors
        rng = self.rng
        speed = SPEED if speed is None else speed
        self.lim = None if not speed else np.radians(speed) * DT * (rng.uniform(0.88, 1.12, (n, 1)) if errors else np.ones((n, 1)))      # how far a servo's goal may move in one decision
        kinds = [(THE_BOX, 0.06, friction or FRICTION)]
        for _ in range(variants - 1):
            mu = friction or float(rng.uniform(0.4, 0.9))
            kinds.append((THE_BOX, 0.06, mu) if the_box else ((rng.uniform(0.09, 0.13), rng.uniform(0.024, 0.032), rng.uniform(0.044, 0.058)), float(rng.uniform(0.04, 0.09)), mu))
        self.phys = [Physics(d, kg, mu) for d, kg, mu in kinds]
        kind = np.arange(n) % len(kinds)
        self.models = [self.phys[k].m for k in kind]
        self.dims = np.array([kinds[k][0] for k in kind], float)
        self.kg, self.mu = np.array([kinds[k][1] for k in kind]), np.array([kinds[k][2] for k in kind])
        m = self.phys[0].m
        threads = threads or max(2, (os.cpu_count() or 4) - 2)
        self.datas = [mujoco.MjData(m) for _ in range(threads)]
        self.roll = rollout.Rollout(nthread=threads)
        self.nq, self.adr, self.badr = m.nq, self.phys[0].adr, self.phys[0].box_adr
        self.bvel = 1 + m.nq + int(m.body("box").dofadr[0])
        self.state = np.zeros((n, mujoco.mj_stateSize(m, FULL)))
        self._st, self._se = np.zeros((n, SUB, self.state.shape[1])), np.zeros((n, SUB, m.nsensordata))
        self.ramp = (np.arange(1, SUB + 1) / SUB)[None, :, None]
        # what the arm believes, exactly as desk_panel.py keeps it on the real arm: arm_rl's rule fed with measured angles
        self.bel = arm_rl.GraspEnv(n, seed=seed + 1, random=False, limits=ARM_LIMITS)
        self.bel.grab_tol = 0.006
        self.chain, self.lo, self.hi = self.bel.chain, self.bel.lo, self.bel.hi
        z = np.zeros
        self.off, self.ctrl, self.qm, self.place, self.start = z((n, 6)), z((n, 6)), z((n, 6)), z((n, 2)), z((n, 2))
        self.t, self.still, self.prev, self.ret = z(n, int), z(n, int), z((n, 6)), z(n)
        self.lifted, self.joules, self.travel, self.rise, self.shoved = z(n, bool), z(n), z(n), z(n), z(n)
        self.reset(np.arange(n))

    def close(self):
        self.roll.close()

    # ---- starting an episode
    def reset(self, idx):
        k, rng = len(idx), self.rng
        if k == 0:
            return
        dims = self.dims[idx]
        r, a = rng.uniform(0.165, 0.265, k), rng.uniform(-0.6, 0.6, k)
        box = np.stack([r * np.cos(a), r * np.sin(a), DESK_Z + dims[:, 2] / 2], 1)
        r, a = rng.uniform(0.17, 0.255, k), rng.uniform(-0.6, 0.6, k)
        place = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        near = np.linalg.norm(place - box[:, :2], axis=1) < 0.07
        place[near, 1] = -place[near, 1] + np.where(box[near, 1] > 0, -0.08, 0.08)
        yaw = rng.uniform(-np.pi / 2, np.pi / 2, k)
        q0 = np.clip(READY + rng.uniform(-1, 1, (k, 6)) * np.array([0.25, 0.15, 0.15, 0.15, 0.25, 0.2]), self.lo, self.hi)
        low = self.chain.fk(q0)[2][:, 2] < DESK_Z + 0.03
        q0[low, :5] = READY[:5]
        self.off[idx] = ZERO_X * rng.uniform(-1, 1, (k, 6)) * np.array([0.010, 0.015, 0.015, 0.015, 0.015, 0.03 / ZERO_X]) if self.errors else 0.0
        st = np.zeros((k, self.state.shape[1]))
        st[:, 1 + self.adr] = q0 + self.off[idx]
        st[:, 1 + self.badr:1 + self.badr + 3] = box + [0, 0, 0.0005]
        st[:, 1 + self.badr + 3], st[:, 1 + self.badr + 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        self.state[idx] = st
        self.ctrl[idx] = q0 + self.off[idx]
        if self.errors:                              # the camera's one look at the box, as arm_rl.GraspEnv.look draws it; its sides it knows better
            seen = (box + rng.normal(0, 1, (k, 3)) * np.array([0.004, 0.004, 0.003]), yaw + rng.normal(0, 0.07, k), dims + rng.normal(0, 0.0015, (k, 3)))
        else:
            seen = (box.copy(), yaw.copy(), dims.copy())
        self.bel.reset(idx, q0=q0.copy(), box=seen[0], yaw=seen[1], dims=seen[2], place=place.copy())
        self.place[idx], self.start[idx] = place, box[:, :2]
        for arr in (self.t, self.still, self.prev, self.ret, self.lifted, self.joules, self.travel, self.rise, self.shoved):
            arr[idx] = 0
        self.qm[idx] = self._measured(idx)

    def _measured(self, idx):
        q = self.state[idx][:, 1 + self.adr] - self.off[idx]
        return q + self.rng.normal(0, 0.0015, q.shape) if self.errors else q

    def obs(self):
        self.bel.q[:] = self.qm
        return self.bel.obs()

    def truth(self):
        """Joint angles, the box's middle, how far its up axis is from straight up, its turn on the desk, its speed."""
        s, b = self.state, 1 + self.badr
        w, x, y, z = (s[:, b + 3 + i] for i in range(4))
        return (s[:, 1 + self.adr], s[:, b:b + 3], np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)), np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)),
                np.linalg.norm(s[:, self.bvel:self.bvel + 3], axis=1))

    # ---- one decision
    def step(self, act, auto_reset=True):
        act = np.clip(act, -1.0, 1.0)
        q_before = self.state[:, 1 + self.adr].copy()
        self.bel.step(act, auto_reset=False, q_now=self.qm)                # the rule's belief and the next targets, as on the real arm
        was = self.ctrl
        self.ctrl = self.bel.tgt + self.off
        if self.lim is not None:                                           # the arm program lets each servo's goal move no faster than its speed limit
            self.ctrl = was + np.clip(self.ctrl - was, -self.lim, self.lim)
        self.roll.rollout(self.models, self.datas, self.state, was[:, None, :] + (self.ctrl - was)[:, None, :] * self.ramp, state=self._st, sensordata=self._se)
        self.state = self._st[:, -1].copy()
        watts = STALL_W * ((self._se / STALL_NM) ** 2).sum(2).mean(1)      # winding loss goes as torque squared; all six servos, the squeeze included
        q, c, tiltb, yawb, speed = self.truth()
        l, w, h = self.dims.T
        G, R, tip, J = self.chain.fk(q)
        a = aperture(q[:, 5])
        r0, r2 = R[:, :, 0], R[:, :, 2]
        bx, by = box_frame(yawb)
        top = c[:, 2] + h / 2

        # the hand against the box, as arm_rl.GraspEnv.step has it, on the true box
        tilt = np.arccos(np.clip(-r0[:, 2], -1, 1))
        dot = (r2[:, :2] * by).sum(1)
        yaw_err = np.arccos(np.clip(np.abs(dot), 0, 1))
        side = np.where(dot >= 0, 1.0, -1.0)[:, None]
        goal = c.copy()
        goal[:, :2] -= side * by * (JAW_FIXED + w / 2 + 0.008)[:, None]
        goal[:, 2] = np.maximum(top - 0.016, DESK_Z + FIXED_REACH + 0.004)
        flat = np.linalg.norm(G[:, :2] - goal[:, :2], axis=1)
        hover = 0.06 * np.clip((flat - 0.012) / 0.06, 0, 1)
        d_grasp = np.linalg.norm(G - goal, axis=1)
        d_way = np.sqrt(flat ** 2 + (G[:, 2] - goal[:, 2] - hover) ** 2)
        touch = gripper_for(w)
        u = ((c - G) * r2).sum(1)
        v = np.abs(((G - c)[:, :2] * bx).sum(1))
        between = (u > JAW_FIXED + w / 2 - 0.004) & (u < JAW_FIXED + a - w / 2 + 0.004)
        deep = (tip[:, 2] < top - 0.008) & (G[:, 2] + r0[:, 2] * np.interp(touch, GRIP_Q, JAW_REACH) < top - 0.006)
        ready = between & deep & (yaw_err < 0.26) & (tilt < 0.9) & (v < l / 2 - 0.012)
        hb = c[:, 2] - h / 2 - DESK_Z                                      # the box's underside above the desk
        in_hand = np.linalg.norm(c - G, axis=1) < 0.06
        have = (ready & (a <= w + 0.004)) | ((hb > 0.003) & in_hand & (tiltb < 0.6))     # the jaws are shut on it, or it is off the desk in the hand
        first = (hb > 0.012) & in_hand & ~self.lifted
        self.lifted |= first
        self.rise = np.maximum(self.rise, hb * in_hand)

        # carrying it to its place, setting it down upright, letting go
        flat_p = np.linalg.norm(c[:, :2] - self.place, axis=1)
        clear = 0.03 * np.clip((flat_p - 0.010) / 0.03, 0, 1)
        d_place = np.sqrt(flat_p ** 2 + (hb - clear) ** 2)
        at_place = have & (flat_p < 0.012) & (hb < 0.005) & (tiltb < 0.12)
        squeeze = touch - self.ctrl[:, 5]                                   # how far past contact the gripper is asked to go
        down = self.lifted & (flat_p < 0.015) & (np.abs(hb) < 0.004) & (tiltb < 0.15) & (speed < 0.03) & (a > w + 0.008)
        self.still = np.where(down, self.still + 1, 0)
        won = self.still >= 2
        lost = (tiltb > 0.6) | (np.hypot(c[:, 0], c[:, 1]) > 0.36) | (c[:, 2] < DESK_Z - 0.01)      # knocked over, or off the desk

        moved = np.abs(q[:, :5] - q_before[:, :5]).sum(1)
        shove = speed * DT * ~have * ~self.lifted                           # the box pushed along the desk before it is in the hand
        self.shoved += shove
        self.joules += watts * DT
        self.travel += moved
        self.t += 1
        cost_reach = (2.6 + 0.6 * np.tanh(d_way / 0.10) + 0.6 * np.tanh(d_grasp / 0.04) + 0.6 * np.tanh(d_grasp / 0.012) + 0.3 * np.clip(tilt - 0.4, 0, 1) + 0.4 * yaw_err / (np.pi / 2)
                      + np.where(ready, 0.6 * np.clip((a - w) / 0.05, 0, 1), np.clip(w + 0.016 - a, 0, 0.05) / 0.05))
        cost_carry = (0.8 * np.tanh(d_place / 0.10) + 0.8 * np.tanh(d_place / 0.02) + 0.5 * np.clip(0.012 - hb, 0, 0.012) / 0.012 * (flat_p > 0.03)
                      + 0.4 * np.clip(tiltb / 0.5, 0, 1) * (flat_p < 0.06)
                      + np.where(at_place, 0.6 * np.clip((squeeze + 0.02) / 0.6, 0, 1), 0.3 * np.clip((0.15 - squeeze) / 0.15, 0, 1)))
        rew = -0.5 * np.where(have, cost_carry, cost_reach) - 0.1 * watts * DT - 0.08 * moved - 40.0 * shove
        rew -= 0.02 * (act ** 2).mean(1) + 0.03 * ((act - self.prev) ** 2).mean(1)
        rew += 4.0 * first + 40.0 * won - 1.3 * lost * (STEPS - self.t)     # a lost box costs what the rest of the time would have
        self.prev = act
        done = won | lost | (self.t >= STEPS)
        self.ret += rew
        info = dict(won=won, lifted=self.lifted.copy(), lost=lost, held=have, belief=self.bel.held.copy(), t=self.t.copy(), ret=self.ret.copy(), joules=self.joules.copy(),
                    travel=self.travel.copy(), rise=self.rise.copy(), shoved=self.shoved.copy(), place_error=flat_p, watts=watts, G=G, box=c.copy(), tilt=tiltb)
        if auto_reset:
            self.reset(np.flatnonzero(done))
        idx = np.arange(self.n)
        self.qm = self._measured(idx)
        return self.obs(), rew.astype(np.float32), done, info


# ---------------------------------------------------------------------------------------------------------------------
# measuring, and the scripted path as teacher

def evaluate(policy, n=240, seed=1000, errors=True, the_box=False, friction=None, scripted=False):
    """n tries with no exploring. Returns the shares really picked up and really set down, and the time and energy of those set down."""
    env = ContactEnv(n, seed=seed, errors=errors, the_box=the_box, friction=friction)
    env.bel.grab_still = bool(scripted)
    act = arm_rl.Scripted(env.bel) if scripted else (lambda obs, e: policy(obs))
    alive = act.planned.copy() if scripted else np.ones(n, bool)
    planned = alive.copy()
    won, lifted, lost, secs, joules, err, shoved = tuple(np.zeros(n, bool) for _ in range(3)) + tuple(np.full(n, np.nan) for _ in range(4))
    obs = env.obs()
    for _ in range(STEPS):
        obs, _, done, info = env.step(act(obs, env.bel), auto_reset=False)
        end = done & alive
        won[end], lifted[end], lost[end], shoved[end] = info["won"][end], info["lifted"][end], info["lost"][end], info["shoved"][end]
        secs[end & info["won"]], joules[end & info["won"]], err[end & info["won"]] = info["t"][end & info["won"]] * DT, info["joules"][end & info["won"]], info["place_error"][end & info["won"]]
        alive &= ~done
        if not alive.any():
            break
    env.close()
    med = lambda x: round(float(np.nanmedian(x)), 2) if np.isfinite(x).any() else None
    return dict(tries=n, planned=round(float(planned.mean()), 3), placed=round(float(won.mean()), 3), picked_up=round(float(lifted.mean()), 3),
                knocked_over=round(float(lost.mean()), 3), seconds_median=med(secs), joules_median=med(joules),
                place_error_mm_median=None if med(err) is None else round(1000 * float(np.nanmedian(err)), 1), shoved_mm_median=round(1000 * float(np.nanmedian(shoved)), 1),
                errors=errors, boxes="the OAK-D Lite's box standing" if the_box else "that box and boxes near it", friction=friction or "0.4 to 0.9")


def demonstrations(n, seed, noise=0.1):
    """The scripted path on n arms with contact. Kept: what the policy would have seen and what the scripted path did
    there, from the tries that really set the box down. Returns (O, A, share really set down, share planned)."""
    env = ContactEnv(n, seed=seed)
    sc = arm_rl.Scripted(env.bel)
    rng = np.random.default_rng(seed + 7)
    obs, alive, won = env.obs(), sc.planned.copy(), np.zeros(n, bool)
    O, A, who = [], [], []
    for _ in range(STEPS):
        want = sc(obs, env.bel)
        use = alive & sc.valid
        O.append(obs[use].astype(np.float32))
        A.append(want[use].astype(np.float32))
        who.append(np.flatnonzero(use))
        obs, _, done, info = env.step(want + noise * rng.normal(size=want.shape), auto_reset=False)
        won |= info["won"] & alive
        alive &= ~done
        if not alive.any():
            break
    env.close()
    O, A, who = np.concatenate(O), np.concatenate(A), np.concatenate(who)
    return O[won[who]], A[won[who]], float(won.mean()), float(sc.planned.mean())


# ---------------------------------------------------------------------------------------------------------------------
# copying the scripted path, then PPO on the true reward

def train(a):
    import torch
    from torch import nn
    torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
    torch.manual_seed(a.seed)
    out = os.path.join(HERE, "out", "arm_rl", a.run)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.jsonl")
    open(log_path, "w").close()
    if os.path.exists(os.path.join(out, "stop")):
        os.remove(os.path.join(out, "stop"))
    stop = lambda: os.path.exists(os.path.join(out, "stop"))
    t0 = time.time()

    def say(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def mlp(n_out, gain):
        layers = [nn.Linear(OBS, a.width), nn.Tanh(), nn.Linear(a.width, a.width), nn.Tanh(), nn.Linear(a.width, n_out)]
        for m in layers:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(layers[-1].weight, gain)
        return nn.Sequential(*layers)

    pi, vf = mlp(6, 0.01), mlp(1, 1.0)
    log_std = nn.Parameter(torch.full((6,), a.log_std))
    T, N = a.horizon, a.envs
    steps_done = 0

    def save(name, it, stats):
        sd = pi.state_dict()
        meta = dict(run=a.run, iteration=it, steps=steps_done, obs=OBS, dt=DT, delta=DELTA.tolist(), lead=LEAD.tolist(), limits=ARM_LIMITS, margin_rad=MARGIN,
                    stats=stats, made=time.strftime("%Y-%m-%d %H:%M"), counted="with contact physics (arm_contact.py)", speed_limit_deg_s=SPEED, joint_zero_errors_x=ZERO_X, boxes="the OAK-D Lite's box standing and boxes near it")
        tmp = os.path.join(out, "tmp_" + name)
        np.savez(tmp, W0=sd["0.weight"].numpy().T, b0=sd["0.bias"].numpy(), W1=sd["2.weight"].numpy().T, b1=sd["2.bias"].numpy(),
                 W2=sd["4.weight"].numpy().T, b2=sd["4.bias"].numpy(), obs_mean=mean.astype(np.float32), obs_std=np.sqrt(var + 1e-8).astype(np.float32), meta=json.dumps(meta))
        for _ in range(40):                               # Windows refuses to replace a file another program has open (the panel reads it as it changes)
            try:
                os.replace(tmp, os.path.join(out, name))
                break
            except PermissionError:
                time.sleep(0.25)
        return Policy(tmp if os.path.exists(tmp) else os.path.join(out, name))

    norm = lambda o: torch.as_tensor(np.clip((o - mean) / np.sqrt(var + 1e-8), -8, 8), dtype=torch.float32)

    if a.init:                                            # go on from a policy trained earlier: no copying stage
        old = Policy(a.init)
        mean, var = old.mean.astype(np.float64), old.std.astype(np.float64) ** 2
        with torch.no_grad():
            for i, k in enumerate((0, 2, 4)):
                pi[k].weight.copy_(torch.as_tensor(old.W[i].T))
                pi[k].bias.copy_(torch.as_tensor(old.b[i]))
        ev = evaluate(save("policy.npz", 0, {}), a.measure, seed=900)
        say(dict(stage="started", started_from=os.path.relpath(a.init, HERE), placed=ev["placed"], picked_up=ev["picked_up"], knocked_over=ev["knocked_over"],
                 task_seconds=ev["seconds_median"], task_joules=ev["joules_median"], counted="with contact", seconds=round(time.time() - t0, 1)))
    # 1. the scripted path's tries that really set the box down
    elif a.demo_file and os.path.exists(a.demo_file):
        z = np.load(a.demo_file)
        O, A, rate, planned = z["O"], z["A"], float(z["rate"]), float(z["planned"])
    else:
        parts = [demonstrations(a.demos // 2, a.seed + 50000 + k) for k in range(2)]
        O, A = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        rate, planned = float(np.mean([p[2] for p in parts])), float(np.mean([p[3] for p in parts]))
        np.savez(os.path.join(out, "demos.npz"), O=O, A=A, rate=rate, planned=planned)
    if not a.init:
        mean, var = O.mean(0).astype(np.float64), O.var(0).astype(np.float64)
        say(dict(stage="shown", demonstrations=int(a.demos), scripted_placed=round(rate, 3), scripted_planned=round(planned, 3), examples=int(len(O)),
                 counted="with contact", seconds=round(time.time() - t0, 1)))

        # 2. the policy copies them
        fit = torch.optim.Adam(pi.parameters(), lr=1e-3)
        x, y = norm(O), torch.as_tensor(A)
        for ep in range(a.fit_epochs):
            for g in fit.param_groups:
                g["lr"] = 1e-3 * (1 - 0.9 * ep / a.fit_epochs)
            for mb in torch.randperm(len(x)).split(2048):
                loss = (pi(x[mb]) - y[mb]).pow(2).mean()
                fit.zero_grad()
                loss.backward()
                fit.step()
            if stop():
                break
        ev = evaluate(save("policy.npz", 0, {}), a.measure, seed=900)
        say(dict(stage="imitating", round=0, of=0, examples=int(len(O)), fit=round(float(loss.detach()), 4), placed=ev["placed"], picked_up=ev["picked_up"],
                 knocked_over=ev["knocked_over"], task_seconds=ev["seconds_median"], task_joules=ev["joules_median"], seconds=round(time.time() - t0, 1)))
    score = lambda e: e["placed"] - 0.002 * (e["joules_median"] or 99)       # more boxes set down first, then less energy
    best = (score(ev), 0, ev)
    shutil.copyfile(os.path.join(out, "policy.npz"), os.path.join(out, "best.npz"))

    # 3. PPO on what the box really does
    env = ContactEnv(N, seed=a.seed)
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()) + [log_std], lr=a.lr, eps=1e-5)
    gamma, lam = 0.99, 0.95
    obs = env.obs()
    ended, wins, lifts, losts, rets, secs, joules = 0, 0, 0, 0, [], [], []
    for it in range(1, a.iters + 1):
        if stop():
            break
        warm = it <= a.warm                               # first the value estimate learns what the copied policy is worth; only then may the policy change
        buf_o, buf_a, buf_lp, buf_r, buf_d, buf_v = (np.zeros((T, N) + s, np.float32) for s in ((OBS,), (6,), (), (), (), ()))
        for t in range(T):
            xo = norm(obs)
            with torch.no_grad():
                mu, v = pi(xo), vf(xo).squeeze(-1)
                dist = torch.distributions.Normal(mu, log_std.exp())
                act = dist.sample()
                lp = dist.log_prob(act).sum(-1)
            buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = xo.numpy(), act.numpy(), lp.numpy(), v.numpy()
            obs, rew, done, info = env.step(act.numpy())
            buf_r[t], buf_d[t] = 0.1 * rew, done
            ended += int(done.sum())
            wins += int(info["won"].sum())
            lifts += int(info["lifted"][done].sum())
            losts += int(info["lost"].sum())
            rets += info["ret"][done].tolist()
            secs += (info["t"][info["won"]] * DT).tolist()
            joules += info["joules"][info["won"]].tolist()
        steps_done += T * N
        with torch.no_grad():
            last = vf(norm(obs)).squeeze(-1).numpy()
        adv, g = np.zeros((T, N), np.float32), np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nxt = last if t == T - 1 else buf_v[t + 1]
            delta = buf_r[t] + gamma * nxt * (1 - buf_d[t]) - buf_v[t]
            g = delta + gamma * lam * (1 - buf_d[t]) * g
            adv[t] = g
        ret = adv + buf_v
        o, ac, lp0, ad, rt = (torch.as_tensor(b.reshape((T * N,) + b.shape[2:])) for b in (buf_o, buf_a, buf_lp, adv, ret))
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        for gparam in opt.param_groups:
            gparam["lr"] = a.lr * (1 - 0.9 * it / a.iters)
        for _ in range(a.epochs):
            for mb in torch.randperm(T * N).split(T * N // a.batches):
                dist = torch.distributions.Normal(pi(o[mb]), log_std.exp())
                lp = dist.log_prob(ac[mb]).sum(-1)
                ratio = (lp - lp0[mb]).exp()
                loss_pi = -torch.min(ratio * ad[mb], ratio.clamp(1 - a.clip, 1 + a.clip) * ad[mb]).mean()
                loss_v = 0.5 * (vf(o[mb]).squeeze(-1) - rt[mb]).pow(2).mean()
                loss = (0.0 if warm else 1.0) * loss_pi + 0.5 * loss_v
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                opt.step()
        if it * T <= STEPS and it != a.iters:              # every arm started together: the first tries to end are the quick ones, and would flatter the count
            ended, wins, lifts, losts, rets, secs, joules = 0, 0, 0, 0, [], [], []
        elif it % a.every == 0 or it == a.iters:
            stats = dict(iteration=it, of=a.iters, steps=steps_done, seconds=round(time.time() - t0, 1), episodes=ended, placed=round(wins / max(ended, 1), 4),
                         picked_up=round(lifts / max(ended, 1), 4), knocked_over=round(losts / max(ended, 1), 4), mean_return=round(float(np.mean(rets)) if rets else 0.0, 2),
                         task_seconds=round(float(np.median(secs)), 2) if secs else None, task_joules=round(float(np.median(joules)), 2) if joules else None,
                         noise=round(float(log_std.exp().mean()), 3), counted="with contact")
            pol = save("policy.npz", it, stats)
            if it % (a.measure_every * a.every) == 0 or it == a.iters:    # measured without the exploring noise; the best one is the one kept
                ev = evaluate(pol, a.measure, seed=900)
                stats.update(measured_placed=ev["placed"], measured_picked_up=ev["picked_up"], measured_seconds=ev["seconds_median"], measured_joules=ev["joules_median"])
                if score(ev) > best[0]:
                    best = (score(ev), it, ev)
                    shutil.copyfile(pol.path, os.path.join(out, "best.npz"))
            say(stats)
            ended, wins, lifts, losts, rets, secs, joules = 0, 0, 0, 0, [], [], []
    env.close()
    shutil.copyfile(os.path.join(out, "best.npz"), os.path.join(out, "policy.npz"))
    pol = Policy(os.path.join(out, "policy.npz"))
    res = dict(run=a.run, kept_from_round=best[1], counted="with contact physics", speed_limit_deg_s=SPEED, joint_zero_errors_x=ZERO_X,
               boxes_near=evaluate(pol, 480, seed=1000), the_box=evaluate(pol, 480, seed=2000, the_box=True),
               the_box_no_errors=evaluate(pol, 240, seed=3000, the_box=True, errors=False),
               scripted_the_box=evaluate(None, 480, seed=2000, the_box=True, scripted=True))
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    say(dict(finished=True, placed_with_errors=res["boxes_near"]["placed"], the_box_placed=res["the_box"]["placed"], scripted_the_box_placed=res["scripted_the_box"]["placed"]))
    print(json.dumps(res, indent=1))


def check():
    """The many-arms world against arm_physics.py's one arm, and its speed."""
    env = ContactEnv(64, seed=3, errors=False, the_box=True)
    obs, t0, n = env.obs(), time.time(), 0
    for _ in range(20):
        obs, rew, done, info = env.step(np.zeros((64, 6)))
        n += 64
    rate = n / (time.time() - t0)
    q, c, tilt, _, speed = env.truth()
    ok = bool(np.isfinite(obs).all() and np.abs(c[:, 2] - DESK_Z - THE_BOX[2] / 2).max() < 0.002 and tilt.max() < 0.02 and speed.max() < 0.01
              and np.abs(q - env.ctrl).max() < 0.06)
    print(f"arms holding still for 2 s: box at rest {ok}; sag at the joints up to {np.degrees(np.abs(q - env.ctrl).max()):.1f} deg; "
          f"{info['watts'].mean():.2f} W holding the ready pose; {rate:,.0f} decisions a second")
    env.close()
    sc = evaluate(None, 96, seed=5, the_box=True, scripted=True)
    print("scripted path, the box, 96 tries with errors:", json.dumps({k: sc[k] for k in ("planned", "picked_up", "placed", "knocked_over", "seconds_median", "joules_median")}))
    print("PASS" if ok and sc["placed"] > 0.5 else "FAIL")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    tr = sub.add_parser("train")
    tr.add_argument("--run", default="contact_1")
    tr.add_argument("--demos", type=int, default=3000)
    tr.add_argument("--demo-file", help="demonstrations saved by an earlier run (its demos.npz)")
    tr.add_argument("--init", help="a policy to go on from (skips the copying stage)")
    tr.add_argument("--fit-epochs", type=int, default=40)
    tr.add_argument("--iters", type=int, default=150)
    tr.add_argument("--envs", type=int, default=256)
    tr.add_argument("--horizon", type=int, default=64)
    tr.add_argument("--epochs", type=int, default=4)
    tr.add_argument("--batches", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--clip", type=float, default=0.15)
    tr.add_argument("--log-std", type=float, default=-1.9)
    tr.add_argument("--warm", type=int, default=8)
    tr.add_argument("--width", type=int, default=256)
    tr.add_argument("--every", type=int, default=2)
    tr.add_argument("--measure-every", type=int, default=5)
    tr.add_argument("--measure", type=int, default=240)
    tr.add_argument("--seed", type=int, default=0)
    ev = sub.add_parser("eval")
    ev.add_argument("--policy")
    ev.add_argument("--scripted", action="store_true")
    ev.add_argument("--n", type=int, default=480)
    ev.add_argument("--seed", type=int, default=1000)
    ev.add_argument("--the-box", action="store_true")
    ev.add_argument("--no-errors", action="store_true")
    ev.add_argument("--friction", type=float)
    for sub in (tr, ev):
        sub.add_argument("--speed", type=float, help="the arm program's speed limit in deg/s, as desk_panel.py sets it for a run (30); default none")
        sub.add_argument("--zero-x", type=float, default=1.0, help="the joints' zero errors made this many times larger")
    a = ap.parse_args()
    global SPEED, ZERO_X
    SPEED, ZERO_X = getattr(a, "speed", None), getattr(a, "zero_x", 1.0)
    if a.check:
        check()
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        print(json.dumps(evaluate(Policy(a.policy) if a.policy else None, a.n, a.seed, not a.no_errors, a.the_box, a.friction, a.scripted or not a.policy), indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
