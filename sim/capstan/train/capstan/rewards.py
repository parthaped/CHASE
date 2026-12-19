"""Reward and observation terms of the capstan dog's tasks that Isaac Lab does not have.

Written against the Isaac Lab commit the Amarel env is packed from (b03345bb): asset and sensor data are read through
`.torch`, quaternions are (x, y, z, w).

  walking   motor_heat, and for the longer, smoother stride (Capstan-Stride-v0): swing_time, foot_lift
  hop       hop_phase (observation) and the hop_* / rest_* rewards (Capstan-Hop-v0)
  clips     acts.py (Capstan-Act-v0)
"""
from __future__ import annotations

import math

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .capstan_actuator import CapstanLegs
from .capstan_asset import MODEL

FOOT = tuple(MODEL.get("foot_from_knee_m", (0.0, 0.0, -0.27)))        # the foot's centre in the shank's frame
FOOT_R = float(MODEL.get("foot_radius_m", 0.031))


def motor_heat(env) -> torch.Tensor:
    """Sum over the twelve motors of (torque / the torque it can hold for good) squared: copper loss, in units of
    the loss each motor can shed. The stock torque penalty reads the joints' torques, and on this robot the hip
    motor's work does not show there: it carries the knee motor's reaction, and the two cancel at the hip joint."""
    a = CapstanLegs.last
    return torch.sum(torch.square(a.motor_effort / a.continuous), dim=1)


def motor_power(env) -> torch.Tensor:
    """Watts the twelve leg motors draw from the bus: winding heat, plus what each motor's output delivers; a motor
    driven backwards gives nothing back. The heat per N.m squared follows from the drive's own torque-speed line (at
    stall, stall torque x no-load speed is all heat), so it is an estimate like the line. kbr_trotf_1 draws 165 W at
    0.39 m/s on the twin and 154 W of it is heat: holding the body up on bent knees, not moving it."""
    a = CapstanLegs.last
    heat = torch.square(a.motor_effort) * (a._no_load / a._stall)
    return torch.sum(torch.relu(a.motor_effort * a.motor_speed + heat), dim=1)


def height_band(env, low: float, high: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sensor_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """How far the body is outside a band of heights above the ground, squared. Inside the band the policy is free:
    a straighter knee holds the same weight with less torque, and the fixed walking height never let it find that.
    With a height scanner (sensor_cfg) the ground is the mean of what the scanner hits, as the stock height term."""
    z = env.scene[asset_cfg.name].data.root_pos_w.torch[:, 2]
    if sensor_cfg is not None:
        hits = env.scene[sensor_cfg.name].data.ray_hits_w.torch[..., 2]
        seen = torch.isfinite(hits)                                    # a ray off the edge of the terrain hits nothing
        z = z - torch.where(seen, hits, torch.zeros_like(hits)).sum(dim=1) / seen.sum(dim=1).clamp(min=1)
    return torch.square(torch.relu(low - z) + torch.relu(z - high))


# ---------------------------------------------------------------------------------------------------------- walking
def _moving(env, command_name: str) -> torch.Tensor:
    return torch.linalg.norm(env.command_manager.get_command(command_name)[:, :3], dim=1) > 0.1


def _air_time(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene.sensors[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]


def foot_pos(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Centre of each foot in the world. Shape (envs, feet, 3)."""
    data = env.scene[asset_cfg.name].data
    pos = data.body_pos_w.torch[:, asset_cfg.body_ids]
    quat = data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT, device=pos.device, dtype=pos.dtype).expand(pos.shape)
    return pos + quat_apply(quat.reshape(-1, 4), offset.reshape(-1, 3)).reshape(pos.shape)


def foot_height(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height of each foot's lowest point above flat ground at z = 0. Shape (envs, feet)."""
    return foot_pos(env, asset_cfg)[..., 2] - FOOT_R


def swing_time(env, command_name: str, sensor_cfg: SceneEntityCfg, target: float = 0.30) -> torch.Tensor:
    """At each touchdown, minus the time the swing that just ended fell short of `target` seconds. Run 2 took 3.7
    steps a second with 0.09 s swings at 0.4 m/s: the stock air-time term (weight 0.25, 0.5 s) is far too weak to
    lengthen a stride on this robot, and past the target a longer swing earns nothing here."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air = sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    return torch.sum((torch.clamp(last_air, max=target) - target) * first_contact, dim=1) * _moving(env, command_name)


def foot_lift(env, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, target: float = 0.05, longest: float = 0.35) -> torch.Tensor:
    """For each foot in the air for no more than `longest` seconds, its height up to `target`, as a share of it. Run 2
    lifted its feet under 10 mm. Without the time limit a foot held up for good earns this for good: s2 stood on
    three feet with the fourth in the air and never walked."""
    air = _air_time(env, sensor_cfg)
    swinging = (air > 0.0) & (air <= longest)
    h = torch.clamp(foot_height(env, asset_cfg), min=0.0, max=target) / target
    return torch.sum(h * swinging, dim=1) * _moving(env, command_name)


def foot_too_high(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, ceiling: float = 0.045) -> torch.Tensor:
    """For each foot in the air, how far it is above `ceiling`, in metres. s3 was paid for lift up to 30 mm and
    lifted 60 to 70: nothing said stop."""
    swinging = _air_time(env, sensor_cfg) > 0.0
    return torch.sum(torch.relu(foot_height(env, asset_cfg) - ceiling) * swinging, dim=1)


def _ground_under(env, xy: torch.Tensor, scan_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height of the ground under each point (envs, points, 2): the nearest ray of the body's height scanner, whose
    rays are 0.1 m apart. A point with no ray near it (off the edge of the terrain) gets a ground far above it."""
    hits = env.scene[scan_cfg.name].data.ray_hits_w.torch
    seen = torch.isfinite(hits).all(dim=-1)
    hits = torch.where(seen[..., None], hits, torch.full_like(hits, 1.0e6))
    d = torch.linalg.norm(hits[:, None, :, :2] - xy[:, :, None, :], dim=-1)
    return torch.gather(hits[..., 2], 1, d.argmin(dim=-1))


def foot_clearance(env, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, scan_cfg: SceneEntityCfg,
                   target: float = 0.09, longest: float = 0.40) -> torch.Tensor:
    """foot_lift on ground that is not flat: for each foot in the air for no more than `longest` seconds, its height
    above the ground under it, up to `target`, as a share of it. The first terrain policies (kbr_terrain_1,
    kbr_terrainh_1) lifted their feet 11 to 28 mm on the twin and stopped at a 72 mm step: a robot that cannot see a
    step has to swing over it as a habit."""
    air = _air_time(env, sensor_cfg)
    swinging = (air > 0.0) & (air <= longest)
    p = foot_pos(env, asset_cfg)
    h = torch.clamp(p[..., 2] - FOOT_R - _ground_under(env, p[..., :2], scan_cfg), min=0.0, max=target) / target
    return torch.sum(h * swinging, dim=1) * _moving(env, command_name)


def foot_stumble(env, sensor_cfg: SceneEntityCfg, ratio: float = 3.0) -> torch.Tensor:
    """The number of feet (shanks) pushed sideways more than `ratio` times as hard as they are pushed up: a foot or a
    shin against a riser, not on a tread. kbr_terrainh_1 stood against a 72 mm riser with 90 % of its time at a
    motor's torque limit."""
    f = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, 0, sensor_cfg.body_ids]
    return (torch.linalg.norm(f[..., :2], dim=-1) > ratio * f[..., 2].abs() + 2.0).sum(dim=1).float()


def foot_held_up(env, sensor_cfg: SceneEntityCfg, longest: float = 0.45) -> torch.Tensor:
    """The number of feet that have been off the ground for more than `longest` seconds: a swing ends."""
    return (_air_time(env, sensor_cfg) > longest).sum(dim=1).float()


def feet_support(env, sensor_cfg: SceneEntityCfg, least: int = 2) -> torch.Tensor:
    """1 while fewer than `least` feet are on the ground. The first stride run (s1) got its long steps by bounding:
    feet down 43 % of the time, knee motors at 1.5 times what they can hold. A trot always has two feet down."""
    down = (_air_time(env, sensor_cfg) <= 0.0).sum(dim=1)
    return (down < least).float()


def stand_feet_up(env, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """With no speed asked for: the number of feet off the ground (s1 stepped on the spot when told to stand)."""
    up = (_air_time(env, sensor_cfg) > 0.0).sum(dim=1).float()
    return up * (~_moving(env, command_name))


# ------------------------------------------------------------------------------------------------------- trot clock
# The first terrain policy (kbr_terrainh_1) was free to step as it liked and it shuffled: 7 steps a second on three
# legs and 4 on the fourth, feet travelling 30 to 40 mm under the body, the back right leg braking 2.7 times as much
# as it pushed, the back left carrying 40 % of the weight (capstan_legs.py). A clock fixes the rhythm and makes the
# four legs equal by construction: GAIT_HZ stride cycles a second, the diagonal pair FR + BL asked into the air for
# the GAIT_SWING share of each cycle, FL + BR half a cycle later. At 0.4 m/s a foot then travels
# 0.4 x (1 - swing share) / GAIT_HZ under the body in each stance: 133 mm at 1.8 Hz, against 35.
# Robots start their clocks at different times, so the policy has to read the clock, not count.
GAIT_HZ = 1.8
GAIT_SWING = (0.05, 0.45)


def gait_p(env, hz: float = GAIT_HZ) -> torch.Tensor:
    """Phase of the stride cycle for every robot, 0 to 1. A task with its own rhythm (the run) gives its own hz."""
    offset = torch.remainder(torch.arange(env.num_envs, device=env.device) * 0.6180339887, 1.0)
    return torch.remainder(env.episode_length_buf.float() * env.step_dt * hz + offset, 1.0)


def gait_clock(env, hz: float = GAIT_HZ) -> torch.Tensor:
    """Observation: sin and cos of the stride cycle's phase. On the robot this is a timer, not a sensor."""
    a = 2.0 * math.pi * gait_p(env, hz)
    return torch.stack([torch.sin(a), torch.cos(a)], dim=-1)


_FIRST_PAIR = {}


def _legs_of(names) -> list:
    return [n[:2] for n in names]


def _gait_swing(env, sensor_cfg: SceneEntityCfg, hz: float = GAIT_HZ, swing=GAIT_SWING) -> torch.Tensor:
    """Which feet the clock asks to be in the air now. Shape (envs, feet), in the contact sensor's order."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first = _FIRST_PAIR.get(sensor_cfg.name)
    if first is None or first.device != torch.device(env.device):
        ids = sensor_cfg.body_ids
        names = sensor.body_names[ids] if isinstance(ids, slice) else [sensor.body_names[i] for i in ids]
        legs = _legs_of(names)
        if sorted(legs) != ["BL", "BR", "FL", "FR"]:
            raise RuntimeError(f"gait clock: the feet are {names}, not one shank per leg")
        first = _FIRST_PAIR[sensor_cfg.name] = torch.tensor([leg in ("FR", "BL") for leg in legs], device=env.device)
    p = gait_p(env, hz)[:, None]
    p = torch.where(first[None, :], p, torch.remainder(p + 0.5, 1.0))
    return (p >= swing[0]) & (p < swing[1])


def gait_follow(env, command_name: str, sensor_cfg: SceneEntityCfg, hz: float = GAIT_HZ, swing=GAIT_SWING) -> torch.Tensor:
    """The share of the feet doing what the clock asks: in the air inside their swing window, on the ground outside
    it. With no speed asked for, every foot is asked to stay down."""
    up = _air_time(env, sensor_cfg) > 0.0
    want = _gait_swing(env, sensor_cfg, hz, swing) & _moving(env, command_name)[:, None]
    return (up == want).float().mean(dim=1)


def foot_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Horizontal speed (up to 1 m/s) of each foot that is on the ground: a foot that stands should not be dragged.
    The speed is the foot centre's move since the last step. kbr_terrainh_1's back left foot slid 111 mm for every
    metre walked."""
    sensor, robot = env.scene.sensors[sensor_cfg.name], env.scene[asset_cfg.name]
    cache = env.__dict__.setdefault("_capstan_foot_slide", {})
    if "checked" not in cache:
        a, b = sensor_cfg.body_ids, asset_cfg.body_ids
        sa = sensor.body_names[a] if isinstance(a, slice) else [sensor.body_names[i] for i in a]
        sb = robot.body_names[b] if isinstance(b, slice) else [robot.body_names[i] for i in b]
        if _legs_of(sa) != _legs_of(sb):
            raise RuntimeError(f"foot_slide: the contact sensor lists the feet as {sa} and the robot as {sb}")
        cache["checked"] = True
    xy = foot_pos(env, asset_cfg)[..., :2]
    last = cache.get("xy")
    cache["xy"] = xy.clone()
    if last is None or last.shape != xy.shape:
        return torch.zeros(env.num_envs, device=env.device)
    v = torch.clamp((xy - last).norm(dim=-1) / env.step_dt, max=1.0)
    down = _air_time(env, sensor_cfg) <= 0.0
    return torch.sum(v * down, dim=1) * (env.episode_length_buf > 1).float()     # the first step after a reset has no last position


def terrain_levels(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The stock terrain ladder (mdp.terrain_levels_vel) with a rule this robot can meet. Stock: up a level after
    walking half a patch (4 m) in an episode, down after less than half the commanded distance. At this robot's
    speeds (0.6 m/s at most, 20 s episodes) a robot commanded under 0.2 m/s can never walk 4 m, so most robots could
    only ever go down, and the first runs stopped at level 2.2 of 10. Here: up after three quarters of the commanded
    distance (or half a patch, whichever is less) when a speed over 0.15 m/s was asked; down after less than 0.4."""
    asset, terrain = env.scene[asset_cfg.name], env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    asked = torch.linalg.norm(command[env_ids, :2], dim=1)
    far = torch.clamp(0.75 * asked * env.max_episode_length_s, max=terrain.cfg.terrain_generator.size[0] / 2)
    move_up = (distance > far) & (asked > 0.15)
    move_down = (distance < 0.4 * asked * env.max_episode_length_s) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


# -------------------------------------------------------------------------------------------------------------- hop
# One hop every HOP_PERIOD seconds: the robot stands for HOP_REST, then the phase p runs from 0 to 1 over HOP_TIME.
#   p 0.00 .. 0.36   gather (free)      p 0.36 .. 0.50   in the air      p 0.50 .. 0.80   land (free)      then stand
# h1 had the air window at 0.30 .. 0.55 (0.3 s) and nothing against height: it learned to be off the ground for the
# whole window and more, a 0.53 s jump with the body 340 mm up and motors at their limit a third of the time. A mini
# hop is the 0.17 s window below, feet off outside it cost, and so does a body more than HOP_HEIGHT above standing.
# h2 (that window, height cost at weight -200, feet-off-outside at -0.5, motor heat at -0.02) was a smaller jump, not
# yet a mini hop: 0.24 s off the ground, feet 95 mm clear, body 130 mm up, and the abduction motors at 2.3 times what
# they can hold. h3: the push may reach 0.75 m/s, not 0.9, and the weights are raised in capstan_env_cfg.py.
# h3, trained with the real drive (kbr_hop_3), did not train: with every cost raised, a random policy's life was worth
# less than nothing, so it learned to fall in 0.7 s and end the episode. h4 pays for staying up, charges a fall, and
# puts the extra motor-heat cost only between hops (rest_motor_heat), where h2 wasted it.
# Robots start their cycle at different times (by index), so the policy has to read the phase, not count time, and a
# hop can be asked for at any moment afterwards by running the phase once.
HOP_REST, HOP_TIME = 1.8, 1.2
HOP_PERIOD = HOP_REST + HOP_TIME
HOP_PUSH, HOP_AIR, HOP_SETTLED = (0.26, 0.40), (0.36, 0.50), 0.80
HOP_HEIGHT = 0.07


def hop_p(env) -> torch.Tensor:
    """Phase of the hop for every robot: 0 while it stands, 0 to 1 through the hop."""
    offset = torch.remainder(torch.arange(env.num_envs, device=env.device) * 0.6180339887, 1.0) * HOP_PERIOD
    u = torch.remainder(env.episode_length_buf.float() * env.step_dt + offset, HOP_PERIOD)
    return torch.clamp((u - HOP_REST) / HOP_TIME, min=0.0, max=1.0)


def hop_phase(env) -> torch.Tensor:
    """Observation: sin and cos of the hop's phase, (0, 1) while standing."""
    a = 2.0 * math.pi * hop_p(env)
    return torch.stack([torch.sin(a), torch.cos(a)], dim=-1)


def _within(p: torch.Tensor, window) -> torch.Tensor:
    return (p >= window[0]) & (p < window[1])


def _resting(env) -> torch.Tensor:
    p = hop_p(env)
    return (p <= 0.0) | (p >= HOP_SETTLED)


def hop_rise(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Upward speed of the body while it pushes off (up to 0.75 m/s, enough for 0.15 s off the ground): the slope
    that leads to leaving the ground."""
    vz = env.scene[asset_cfg.name].data.root_lin_vel_w.torch[:, 2]
    return torch.clamp(vz, min=0.0, max=0.75) * _within(hop_p(env), HOP_PUSH)


def hop_too_high(env, target_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """How far the body is above standing height + HOP_HEIGHT, squared: a mini hop, not a jump."""
    z = env.scene[asset_cfg.name].data.root_pos_w.torch[:, 2]
    return torch.square(torch.relu(z - target_height - HOP_HEIGHT))


def hop_feet_off_outside(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Number of feet off the ground outside the hop's window and the 0.05 of phase either side of it."""
    p = hop_p(env)
    outside = ~((p >= HOP_AIR[0] - 0.05) & (p < HOP_AIR[1] + 0.05))
    return (_air_time(env, sensor_cfg) > 0.0).sum(dim=1).float() * outside


def hop_airborne(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, clearance: float = 0.04) -> torch.Tensor:
    """In the hop's window: a quarter for each foot off the ground up to three, and with all four off, 1 plus the
    lowest foot's height as a share of `clearance`. A body that only stands tall earns nothing here."""
    off = _air_time(env, sensor_cfg) > 0.0
    n = off.sum(dim=1)
    low = torch.clamp(foot_height(env, asset_cfg).min(dim=1)[0], min=0.0, max=clearance) / clearance
    reward = torch.where(n == off.shape[1], 1.0 + low, 0.25 * torch.clamp(n, max=3).float())
    return reward * _within(hop_p(env), HOP_AIR)


def _hop_anchor(env, asset_cfg: SceneEntityCfg):
    """Where each robot stood and which way it faced when its present cycle began (the moment the last hop's phase
    ran out and the standing began, or a reset), with where it is now. Kept on the env; taking it twice in one step
    changes nothing."""
    data = env.scene[asset_cfg.name].data
    xy = data.root_pos_w.torch[:, :2]
    q = data.root_quat_w.torch                                      # (x, y, z, w)
    yaw = torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))
    offset = torch.remainder(torch.arange(env.num_envs, device=env.device) * 0.6180339887, 1.0) * HOP_PERIOD
    u = torch.remainder(env.episode_length_buf.float() * env.step_dt + offset, HOP_PERIOD)
    a = getattr(env, "_hop_anchor_state", None)
    if a is None:
        a = env._hop_anchor_state = dict(xy=xy.clone(), yaw=yaw.clone(), u=u.clone())
    new = (u < a["u"]) | (env.episode_length_buf <= 1)
    a["xy"] = torch.where(new[:, None], xy, a["xy"])
    a["yaw"] = torch.where(new, yaw, a["yaw"])
    a["u"] = u.clone()
    return a, xy, yaw


def hop_strays(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Metres the body is, over the ground, from where it stood when the cycle began: a hop on the spot comes down
    where it went up. h5 had nothing against travelling (the stock speed term forgives 0.1 m/s) and landed 70 to
    140 mm away each hop."""
    a, xy, _ = _hop_anchor(env, asset_cfg)
    return torch.linalg.norm(xy - a["xy"], dim=1)


def hop_turns(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Radians the body has turned from the way it faced when the cycle began."""
    a, _, yaw = _hop_anchor(env, asset_cfg)
    d = yaw - a["yaw"]
    return torch.abs(torch.atan2(torch.sin(d), torch.cos(d)))


def hop_stray(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """For the critic only: the offset from the cycle's start, forward and left in the body's present heading (m),
    and the turn (rad). The robot has no sensor for it."""
    a, xy, yaw = _hop_anchor(env, asset_cfg)
    d = xy - a["xy"]
    c, s = torch.cos(yaw), torch.sin(yaw)
    t = yaw - a["yaw"]
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], torch.atan2(torch.sin(t), torch.cos(t))], dim=-1)


def rest_height_l2(env, target_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Between hops: the body's height from where it stands, squared."""
    z = env.scene[asset_cfg.name].data.root_pos_w.torch[:, 2]
    return torch.square(z - target_height) * _resting(env)


def rest_lin_vel_z_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Between hops: vertical speed squared (the stock term would punish the hop itself)."""
    return torch.square(env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, 2]) * _resting(env)


def rest_feet_down(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Between hops: 1 while all four feet are on the ground."""
    return (torch.all(_air_time(env, sensor_cfg) <= 0.0, dim=1) & _resting(env)).float()


def alive(env) -> torch.Tensor:
    """1 for every step the robot has not fallen."""
    return (~env.termination_manager.terminated).float()


def fell(env) -> torch.Tensor:
    """1 on the step the episode ends in a fall (not when it runs out of time)."""
    return env.termination_manager.terminated.float()


def rest_motor_heat(env) -> torch.Tensor:
    """Between hops: the motors' heat (motor_heat). h2 stood between hops with its feet planted and its joints set
    against each other: 11 N.m in one abduction motor and 12 in a hip, doing nothing."""
    return motor_heat(env) * _resting(env)


def rest_motor_strain(env, free: float = 0.5) -> torch.Tensor:
    """Between hops: what each motor holds beyond `free` of the torque it can hold for good, squared and summed.
    kbr_hop_6r, asked to stay where it stood, parked itself: the two front abduction motors pushed against each other
    through the floor at 1.0 and 1.3 times their continuous torque, standing still. rest_motor_heat charges that 0.16
    a step and the grip saved as much in drift. This term is nothing for a relaxed stand and steep for a clamped one."""
    a = CapstanLegs.last
    over = torch.clamp(torch.abs(a.motor_effort / a.continuous) - free, min=0.0)
    return torch.sum(torch.square(over), dim=1) * _resting(env)


def rest_splay_l1(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Between hops: how far the named joints (the abduction joints) are from the standing pose, summed. kbr_hop_7r
    stopped clamping the floor but stands with its front legs 21 to 30 degrees out to the sides, at the end of the
    joints' travel, and holding that takes 1.2 times the abduction motors' continuous torque."""
    data = env.scene[asset_cfg.name].data
    off = data.joint_pos.torch[:, asset_cfg.joint_ids] - data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(off), dim=1) * _resting(env)


def rest_pose_l1(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Between hops: how far the joints are from the standing pose."""
    data = env.scene[asset_cfg.name].data
    return torch.sum(torch.abs(data.joint_pos.torch - data.default_joint_pos.torch), dim=1) * _resting(env)
