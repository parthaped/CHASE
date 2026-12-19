"""Velocity tracking on flat ground for the capstan dog (fifth draft): twelve joints, the arm stowed on its back.

The task is the CHASE phase 2 flat task (same bodies, sensors, terrain and reward set) with what this robot changes:
  robot      capstan/mjcf/capstan_dog.xml and the motor model in capstan_actuator.py, where the knee motor turns
             hip + knee and every motor has its own torque limit. The actuators run in Python for that reason, not
             in Newton.
  pose       the default pose is the one the scripted trot walks at (hip axes 382 mm above the feet's centres), and
             the height reward asks for that height.
  speeds     indoor speeds. The joints turn at 10.8 rad/s with no load, so this is not a fast robot.
  observations and actions   48 and 12, in the articulation's alphabetical joint order (BL, BR, FL, FR; collar, hip,
             knee), as the CHASE phase 2 policies.
"""
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass, replace
from isaaclab_tasks.contrib.mevius2.flat_env_cfg import Mevius2FlatEnvCfg
from isaaclab_tasks.contrib.mevius2.rough_env_cfg import Mevius2Rewards
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import ObservationsCfg

from .capstan_asset import CAPSTAN_CFG, MODEL
from . import acts as A
from . import real as X
from . import rewards as R
from .capstan_actuator import REAL
from .rewards import motor_heat

COLLAR_JOINTS = [".*_collar_joint"]


@configclass
class CapstanRewards(Mevius2Rewards):
    collar_deviation_l1 = RewTerm(func=mdp.joint_deviation_l1, weight=-0.2,
                                  params={"asset_cfg": SceneEntityCfg("robot", joint_names=COLLAR_JOINTS)})
    # run 1 (no such term) walked well but stood with the abduction motors at their estimated continuous torque and
    # walked with hip motors at it: nothing in the stock rewards sees a motor's own torque on this drive
    motor_heat = RewTerm(func=motor_heat, weight=-0.03)


@configclass
class CapstanFlatEnvCfg(Mevius2FlatEnvCfg):
    rewards: CapstanRewards = CapstanRewards()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = replace(CAPSTAN_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.sim.use_newton_actuators = False            # the coupled knee drive is a Python actuator model
        newton = self.sim.physics.newton_mjwarp
        newton.solver_cfg.njmax = 240                    # the body and carriages are boxes: a fallen robot makes more contacts
        newton.solver_cfg.nconmax = 96
        self.rewards.base_height_l2.params["target_height"] = MODEL["walk_height_m"]
        self.commands.base_velocity.ranges.lin_vel_x = (-0.3, 0.6)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.2, 0.2)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)
        self.commands.base_velocity.rel_standing_envs = 0.1


@configclass
class CapstanFlatEnvCfg_PLAY(CapstanFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.play_mode()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.commands.base_velocity.ranges.lin_vel_x = (0.4, 0.4)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)


def _feet_sensor():
    return SceneEntityCfg("contact_forces", body_names=".*_calf_link")      # the feet are spheres on the shanks


def _feet_bodies():
    return SceneEntityCfg("robot", body_names=".*_calf_link")


@configclass
class CapstanStrideEnvCfg(CapstanFlatEnvCfg):
    """The flat task with a slightly longer, smoother stride asked for. Run 2 walks at 0.4 m/s on 0.11 m strides,
    3.7 steps a second, feet lifted under 10 mm.

    s1 (swing 0.30 s at weight 4, lift 50 mm at 0.4, no other change to the gait's rewards) overshot: 0.30 m strides
    and 64 mm of lift, but by bounding, with the knee motors at 1.5 times their estimated continuous torque, twice
    the body rocking of run 2, and stepping on the spot when told to stand.
    s2 (a swing shorter than 0.20 s costs at each touchdown, a lifted foot earns up to 30 mm, fewer than two feet on
    the ground costs, feet off the ground while standing cost, motor heat at -0.05, and jerky targets, joint
    accelerations and body rocking at four times run 2's weights) did not walk at all: it stood on three feet with
    the fourth held up, which earned the lift reward for good, never paid the swing term (that is charged at
    touchdown) and saved every smoothness cost.
    s3 (a lifted foot earns only for the first 0.35 s it is up and a foot up for more than 0.45 s costs; following
    the commanded speed is worth half as much again; the smoothness costs twice run 2's; motor heat back at run 2's
    weight), trained with the real drive as kbr_walk_3, walks in every direction and never fell on the real twin, but
    it is too much: 0.27 m strides at 0.4 m/s, feet 60 to 70 mm up, knee motors at 1.1 to 1.4 times continuous, and
    standing it squeezes the ground sideways with the abduction motors at twice what they can hold (so that no foot
    reads as lifted: the standing term's doing). Meanwhile the plain trot trained with the real drive (kbr_trot_1)
    already takes 0.16 m strides, a third longer than before, and rocks a third less.
    s4, below, asks for a little more than that trot, not twice: a swing under 0.16 s costs, lift earns up to 25 mm
    for 0.25 s and a foot above 45 mm costs, the standing term is gone, and motor heat costs 1.7 times run 2's."""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.feet_air_time.weight = 0.0
        r.swing_time = RewTerm(func=R.swing_time, weight=1.0, params={"command_name": "base_velocity", "sensor_cfg": _feet_sensor(), "target": 0.16})
        r.foot_lift = RewTerm(func=R.foot_lift, weight=0.1,
                              params={"command_name": "base_velocity", "sensor_cfg": _feet_sensor(), "asset_cfg": _feet_bodies(), "target": 0.025, "longest": 0.25})
        r.foot_too_high = RewTerm(func=R.foot_too_high, weight=-5.0, params={"sensor_cfg": _feet_sensor(), "asset_cfg": _feet_bodies(), "ceiling": 0.045})
        r.foot_held_up = RewTerm(func=R.foot_held_up, weight=-1.0, params={"sensor_cfg": _feet_sensor(), "longest": 0.45})
        r.feet_support = RewTerm(func=R.feet_support, weight=-0.5, params={"sensor_cfg": _feet_sensor(), "least": 2})
        r.motor_heat.weight = -0.05
        r.track_lin_vel_xy_exp.weight *= 1.5
        r.track_ang_vel_z_exp.weight *= 1.5
        r.action_rate_l2.weight *= 2.0
        r.dof_acc_l2.weight *= 2.0
        r.ang_vel_xy_l2.weight *= 2.0


@configclass
class CapstanStrideEnvCfg_PLAY(CapstanStrideEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.commands.base_velocity.ranges.lin_vel_x = (0.4, 0.4)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)


@configclass
class CapstanHopEnvCfg(CapstanFlatEnvCfg):
    """A mini hop on the spot: all four feet a few centimetres off the ground once every three seconds, standing in
    between (h1, with a longer window and no cap on height, jumped 340 mm: see rewards.py). The policy
    sees two more numbers than the walking one (sin and cos of the hop's phase, rewards.hop_phase), 50 in all, so a
    hop can be asked for at any moment by running the phase once. Velocity commands are zero throughout."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = 1.0          # every robot's velocity command is zero
        self.observations.policy.hop_phase = ObsTerm(func=R.hop_phase)
        r = self.rewards
        r.feet_air_time.weight = 0.0
        r.lin_vel_z_l2.weight = 0.0                                  # these two would punish the hop itself:
        r.base_height_l2.weight = 0.0                                # they come back below, between hops only
        r.motor_heat.weight = -0.02                                  # a hop is a burst; the standing between hops is charged below
        r.rest_motor_heat = RewTerm(func=R.rest_motor_heat, weight=-0.06)
        r.alive = RewTerm(func=R.alive, weight=1.0)                  # h3 learned to fall at once: living was worth less than nothing
        r.fell = RewTerm(func=R.fell, weight=-200.0)
        r.hop_rise = RewTerm(func=R.hop_rise, weight=5.0)
        r.hop_airborne = RewTerm(func=R.hop_airborne, weight=10.0, params={"sensor_cfg": _feet_sensor(), "asset_cfg": _feet_bodies(), "clearance": 0.03})
        # h4, trained with the real drive as kbr_hop_4, hops in the ideal, typical and worn world without a fall: 0.19 to
        # 0.24 s off the ground, feet 90 to 115 mm clear (33 on the worn drive), a motor at its limit 12 to 25 % of the
        # cycle against h2's two thirds. Left to fix, h5: it waits crouched 41 mm under walking height (the height term
        # was worth 0.05 a second), peaks 77 mm over it, and pitches 10 degrees. So: the ceiling comes down to 40 mm
        # over walking height (the term adds rewards.HOP_HEIGHT, 70 mm, to the height it is given), standing height is
        # worth five times more, and a tilted body four times more.
        r.hop_too_high = RewTerm(func=R.hop_too_high, weight=-600.0, params={"target_height": MODEL["walk_height_m"] - 0.03})
        r.hop_feet_off_outside = RewTerm(func=R.hop_feet_off_outside, weight=-1.0, params={"sensor_cfg": _feet_sensor()})
        r.rest_height_l2 = RewTerm(func=R.rest_height_l2, weight=-150.0, params={"target_height": MODEL["walk_height_m"]})
        r.flat_orientation_l2.weight = -10.0
        r.rest_lin_vel_z_l2 = RewTerm(func=R.rest_lin_vel_z_l2, weight=-2.0)
        r.rest_feet_down = RewTerm(func=R.rest_feet_down, weight=0.5, params={"sensor_cfg": _feet_sensor()})
        r.rest_pose_l1 = RewTerm(func=R.rest_pose_l1, weight=-0.3)


@configclass
class CapstanHopEnvCfg_PLAY(CapstanHopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanActEnvCfg(CapstanFlatEnvCfg):
    """Following body-language clips on the spot (acts.py, acts.npz): play bow, wag, slump, tilt, stretch, paw, nod.
    Each robot stands a second, plays its clip and starts again. The policy sees 24 more numbers than the walking
    one (the clip's joint angles now and 0.1 s on), 72 in all, and is not told which clip it is, so it learns to
    follow the joint angles it is handed and keep its balance. Velocity commands are zero throughout."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = 1.0
        self.observations.policy.act_reference = ObsTerm(func=A.act_reference)
        r = self.rewards
        r.act_joint_pos = RewTerm(func=A.act_joint_pos, weight=3.0, params={"sigma": 0.35})
        r.act_body = RewTerm(func=A.act_body, weight=2.0, params={"sigma_z": 0.03, "sigma_g": 0.10})
        r.act_feet = RewTerm(func=A.act_feet, weight=-1.0, params={"sensor_cfg": _feet_sensor(), "asset_cfg": _feet_bodies()})
        r.act_feet_slide = RewTerm(func=A.act_feet_slide, weight=-1.0, params={"asset_cfg": _feet_bodies()})
        # what the walking task asks of the body and the clips ask otherwise: a level body at one height, feet that
        # step, collars at rest, and no turning (the wag turns the body 70 degrees a second)
        r.base_height_l2.weight = 0.0
        r.flat_orientation_l2.weight = 0.0
        r.feet_air_time.weight = 0.0
        r.collar_deviation_l1.weight = 0.0
        r.track_ang_vel_z_exp.weight = 0.0
        r.track_lin_vel_xy_exp.weight = 0.5                          # still: stay where you are
        r.lin_vel_z_l2.weight = -0.5
        r.ang_vel_xy_l2.weight = -0.01
        r.motor_heat.weight = -0.02                                  # a held crouch is warm work, and the clip asks for it (a1, at -0.01, ran abduction up to 1.2 times continuous)


@configclass
class CapstanActEnvCfg_PLAY(CapstanActEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ------------------------------------------------------------------------------------------- the real robot's world
@configclass
class PrivilegedCfg(ObsGroup):
    """What only the critic sees while training: the body's true velocity and the drive this robot drew."""
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    drive = ObsTerm(func=X.drive_state)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class RealObservations(ObservationsCfg):
    privileged: PrivilegedCfg = PrivilegedCfg()


def _real(cfg, history: int = 0):
    """Turn a task into its real-world version. Gravity is Earth's already (9.81 m/s2). Changed here:
      drive      latency, friction and damping, rope slack, stretch and zero error, motor tolerance (REAL)
      sensing    no body velocity (the robot has no sensor for it); joint angles read on the motors' side
      ground     friction from slippery to grippy, drawn for each robot
      body       mass and centre of mass shifted (payload, battery, build tolerance), and shoves while walking
    Air drag is not here: at 0.6 m/s it is about 0.05 N on a 167 N robot. The MuJoCo twin has it."""
    legs = replace(CAPSTAN_CFG.actuators["legs"], real=REAL)
    cfg.scene.robot = replace(CAPSTAN_CFG, prim_path="{ENV_REGEX_NS}/Robot", actuators={"legs": legs})
    p = cfg.observations.policy
    p.base_lin_vel = None
    p.joint_pos = ObsTerm(func=X.joint_pos_measured, noise=Unoise(n_min=-0.01, n_max=0.01))
    if history:
        p.history_length = history
    ground = cfg.scene.terrain.physics_material
    ground.static_friction, ground.dynamic_friction = 0.5, 0.5
    cfg.events.physics_material.params["static_friction_range"] = (0.3, 1.1)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.1)
    cfg.events.add_base_mass.params["mass_distribution_params"] = (0.9, 1.25)
    cfg.events.push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(6.0, 10.0),
                                      params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}})


@configclass
class CapstanTrotRealEnvCfg(CapstanFlatEnvCfg):
    """Run 2's walking task in the real robot's world."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)


def _fine(cfg):
    """Pay for following the commanded speed closely, not roughly. The stock terms forgive a 0.09 m/s miss with 3 %
    of the reward (their width is 0.5 m/s, on a robot commanded 0.6 at most), so kbr_trot_1 had no reason to notice
    that a worn drive carried it at 0.31 m/s for 0.4. These two are added beside them, 0.15 m/s and 0.25 rad/s wide;
    the wide ones stay so that a robot far from the command still has a slope to climb."""
    r = cfg.rewards
    r.track_lin_fine = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.15})
    r.track_ang_fine = RewTerm(func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.25})


@configclass
class CapstanTrotRealFEnvCfg(CapstanFlatEnvCfg):
    """Run 2's walking task in the real robot's world, with speed followed closely (_fine)."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)
        _fine(self)


def _efficient(cfg, per_watt: float, band=(0.395, 0.445)):
    """Pay for the watts the motors draw (rewards.motor_power) in place of the heat index, and let the body ride
    anywhere between a little under the walking height and the standing height. motor_heat at -0.03 was 0.0009 a watt."""
    r = cfg.rewards
    r.motor_heat.weight = 0.0
    r.motor_power = RewTerm(func=R.motor_power, weight=-per_watt)
    r.base_height_l2.weight = 0.0
    r.height_band = RewTerm(func=R.height_band, weight=-100.0, params={"low": band[0], "high": band[1]})


@configclass
class CapstanTrotRealE1EnvCfg(CapstanFlatEnvCfg):
    """Efficiency, first sweep: kbr_trotf_1's task (CapstanTrotRealFEnvCfg) paying 0.002 for every watt drawn, with the
    body's height free in a band. E2 pays 0.004 and E3 0.008. Judged on the twin by capstan_real.py's energy figures:
    watts from the bus and cost of transport at the commanded speeds, with the speed-following limits unchanged."""
    observations: RealObservations = RealObservations()
    per_watt: float = 0.002

    def __post_init__(self):
        super().__post_init__()
        _real(self)
        _fine(self)
        _efficient(self, self.per_watt)


@configclass
class CapstanTrotRealE2EnvCfg(CapstanTrotRealE1EnvCfg):
    per_watt: float = 0.004


@configclass
class CapstanTrotRealE3EnvCfg(CapstanTrotRealE1EnvCfg):
    per_watt: float = 0.008


@configclass
class CapstanTrotRealE7EnvCfg(CapstanTrotRealE1EnvCfg):
    """Between E2 and E3, for runs that continue kbr_trote2_1r (E2's price on kbr_trotf_1's weights: 144 W against
    165 W with no failure in the ideal and typical worlds, which E2 from scratch could not do)."""
    per_watt: float = 0.006


def _spring(cfg, factor: float):
    """A what-if on a part that is not drawn: knee helper springs `factor` times as strong as the drawn one (which is
    sized to carry the knee's torque standing on four legs, 4.3 N.m, and is at 698 of its 750 MPa folded)."""
    legs = cfg.scene.robot.actuators["legs"]
    cfg.scene.robot = replace(cfg.scene.robot, actuators={"legs": replace(legs, knee_spring_stiffness=factor * legs.knee_spring_stiffness)})


@configclass
class CapstanTrotRealE4EnvCfg(CapstanTrotRealE1EnvCfg):
    """Efficiency, second sweep. E1 (0.002 a watt) changed nothing; E2 (0.004) stands as tall as the band lets it and
    draws 144 W at 0.38 m/s where kbr_trotf_1 draws 165 at 0.39, but on a worn drive it walks at 0.32 for 0.4: it
    saves watts by going slower. E4 is E2 with following the commanded speed closely worth half as much again."""
    per_watt: float = 0.004

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_fine.weight = 1.5
        self.rewards.track_ang_fine.weight = 0.75


@configclass
class CapstanTrotRealE5EnvCfg(CapstanTrotRealE4EnvCfg):
    """E4 with three feet on the ground asked for. In a trot two legs carry the robot half the time each, and winding
    heat goes with torque squared: (2 x a quarter of the weight) squared x 0.5. With three legs down it is
    (4/3) squared x 0.75, a third less, if the load is shared evenly."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.feet_support = RewTerm(func=R.feet_support, weight=-0.4, params={"sensor_cfg": _feet_sensor(), "least": 3})


@configclass
class CapstanTrotRealE6EnvCfg(CapstanTrotRealE4EnvCfg):
    """E4 on knee springs twice as strong (_spring): a what-if, not the drawn robot. The drawn spring carries about a
    third of a trotting stance leg's knee torque (4.3 of 11 to 13 N.m); the motor carries the rest as heat."""

    def __post_init__(self):
        super().__post_init__()
        _spring(self, 2.0)


@configclass
class CapstanTrotRealTallEnvCfg(CapstanFlatEnvCfg):
    """Efficiency, third try, for a run that starts from kbr_trotf_1's weights. From scratch, paying by the watt gave
    walks that draw 144 to 177 W against 165 and cannot go sideways or backwards (E2, E4), a worse one with three
    feet asked down (E5, 228 W), and one that will not walk (E3). What E2 gained it gained by riding 30 mm taller. So:
    kbr_trotf_1's task and rewards unchanged, except that the body is asked to ride between 0.435 and 0.450 m."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)
        _fine(self)
        self.rewards.base_height_l2.weight = 0.0
        self.rewards.height_band = RewTerm(func=R.height_band, weight=-100.0, params={"low": 0.435, "high": 0.450})


# ------------------------------------------------------------------------------------------------- uneven ground
# Sized for this dog (hip axes 0.38 m over the feet, 31 mm feet, 0.6 m/s at most), not for the Go2 the stock set is
# for. Ten levels of difficulty; a robot that crosses half a patch moves up one, one that covers less than half the
# distance it was told to moves down (the stock terrain_levels_vel). Level 9 is the far end of every range.
CAPSTAN_TERRAINS = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20, horizontal_scale=0.1, vertical_scale=0.005,
    slope_threshold=0.75, use_cache=False, curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(proportion=0.20, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25),
        "slope_down": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.15, slope_range=(0.0, 0.36), platform_width=2.0, border_width=0.25),       # 0.36 is 20 degrees
        "slope_up": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=0.15, slope_range=(0.0, 0.36), platform_width=2.0, border_width=0.25),
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.15, step_height_range=(0.02, 0.17), step_width=0.30, platform_width=3.0,
                                                               border_width=1.0, holes=False),                                                  # 0.17 x 0.30: a house stair
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.15, step_height_range=(0.02, 0.17), step_width=0.30, platform_width=3.0,
                                                                     border_width=1.0, holes=False),
        "blocks": terrain_gen.MeshRandomGridTerrainCfg(proportion=0.10, grid_width=0.45, grid_height_range=(0.02, 0.10), platform_width=2.0),
    },
)


# Half of the patches stairs, as the blind stair-climbing policies in the literature train (HIMLoco: 60 %).
CAPSTAN_STAIR_TERRAINS = replace(CAPSTAN_TERRAINS, sub_terrains={k: replace(v, proportion=p) for (k, v), p in zip(
    CAPSTAN_TERRAINS.sub_terrains.items(), (0.05, 0.15, 0.10, 0.10, 0.25, 0.25, 0.10))})


def _terrain(cfg, band=(0.34, 0.445)):
    """Put a flat-ground task on CAPSTAN_TERRAINS. The policy stays blind: the robot has nothing that measures the
    ground ahead, so it gets no height scan; the critic does (privileged), which is free in training.
      ground     the generated patches with the difficulty ladder; robots start on levels 0 to 2
      critic     187 heights of the ground around the body (1.6 x 1.0 m, 0.1 m apart)
      height     the body's height is judged above the ground under it, in a band, not at one number
      posture    staying level is worth a fifth of what it is on a floor: on a slope the body should follow the slope
      falls      the lowest patches go about 2.5 m down, so the fall-through floor is at -5 m"""
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = CAPSTAN_TERRAINS
    cfg.scene.terrain.max_init_terrain_level = 2
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link", offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)), ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]), debug_vis=False, mesh_prim_paths=["/World/ground"],
        global_world_only=True, update_period=cfg.decimation * cfg.sim.dt)
    scan = SceneEntityCfg("height_scanner")
    cfg.observations.privileged.height_scan = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": scan}, clip=(-1.0, 1.0))
    cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    cfg.terminations.fell_through.params["minimum_height"] = -5.0
    newton = cfg.sim.physics.newton_mjwarp
    newton.solver_cfg.njmax, newton.solver_cfg.nconmax = 320, 128      # a foot on a step's edge and a body on a stair make more contacts than a floor
    r = cfg.rewards
    r.base_height_l2.weight = 0.0
    r.height_band = RewTerm(func=R.height_band, weight=-50.0, params={"low": band[0], "high": band[1], "sensor_cfg": scan})
    r.flat_orientation_l2.weight = -0.5


@configclass
class CapstanTerrainRealEnvCfg(CapstanFlatEnvCfg):
    """t1: kbr_trotf_1's task (the real robot's world, speed followed closely) on uneven ground: rough ground to 6 cm,
    slopes to 20 degrees both ways, stairs to 17 cm both ways, blocks to 10 cm. The policy is blind (_terrain)."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)
        _fine(self)
        _terrain(self)


@configclass
class CapstanTerrainRealHEnvCfg(CapstanFlatEnvCfg):
    """t1 with the last five steps given to the policy: a blind robot can only know a step by having felt it."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self, history=5)
        _fine(self)
        _terrain(self)


def _steps(cfg, heat: float):
    """What the first terrain policies got wrong on the twin (kbr_terrainh_1, the better of the two): on a floor it
    takes 70 mm strides six times a second with the knee motors at 1.75 times their continuous torque (389 W, against
    165 W for kbr_trotf_1), it lifts its feet 11 mm, and it stops at a 72 mm step, pushing. So:
      swing      a swing shorter than 0.20 s costs (the stock air-time term, 0.5 s, asked for nothing it could give)
      clearance  a swinging foot earns for its height over the ground under it, up to 90 mm, for 0.40 s
      stumble    a foot or shin pushed sideways against a riser costs
      heat       motor heat costs `heat` (t1: -0.03)"""
    r = cfg.rewards
    scan = SceneEntityCfg("height_scanner")
    r.feet_air_time.weight = 0.0
    r.swing_time = RewTerm(func=R.swing_time, weight=1.0, params={"command_name": "base_velocity", "sensor_cfg": _feet_sensor(), "target": 0.20})
    r.foot_clearance = RewTerm(func=R.foot_clearance, weight=0.2, params={"command_name": "base_velocity", "sensor_cfg": _feet_sensor(),
                                                                          "asset_cfg": _feet_bodies(), "scan_cfg": scan, "target": 0.09, "longest": 0.40})
    r.foot_held_up = RewTerm(func=R.foot_held_up, weight=-1.0, params={"sensor_cfg": _feet_sensor(), "longest": 0.5})
    r.foot_stumble = RewTerm(func=R.foot_stumble, weight=-0.5, params={"sensor_cfg": _feet_sensor()})
    r.motor_heat.weight = heat


def _gait(cfg, lift: float, heat: float, scan: bool):
    """Walk to a clock (rewards.py, trot clock). Asked for after the first yard video: "the back right leg seems to be
    continuously stuck and jittery, the entire motion is jittery, increase the radius of travel for each leg so that it
    is not taking such small steps", "the front two legs are doing most of the work and dragging the back along".
      clock      the policy is given the stride cycle's phase (a timer on the robot), 1.8 cycles a second (robots
                 with legs this long step 1.5 to 2.5 times a second: ANYmal 1.25 Hz, Spot about 1.7, Go1 3)
      rhythm     a foot earns for being in the air in its pair's swing window and on the ground outside it; the two
                 diagonal pairs are half a cycle apart, so all four legs get the same job
      lift       a swinging foot earns for its height up to `lift` (over the ground under it when there is a scanner)
      dragging   a foot on the ground that moves over it costs; a foot or shin pushed against a riser costs
      heat       motor heat costs `heat`"""
    r = cfg.rewards
    feet, bodies, cmd = _feet_sensor(), _feet_bodies(), "base_velocity"
    cfg.observations.policy.gait_clock = ObsTerm(func=R.gait_clock)
    r.feet_air_time.weight = 0.0
    r.gait_follow = RewTerm(func=R.gait_follow, weight=2.0, params={"command_name": cmd, "sensor_cfg": feet})
    if scan:
        r.foot_clearance = RewTerm(func=R.foot_clearance, weight=0.3, params={"command_name": cmd, "sensor_cfg": feet, "asset_cfg": bodies,
                                                                              "scan_cfg": SceneEntityCfg("height_scanner"), "target": lift, "longest": 0.40})
    else:
        r.foot_lift = RewTerm(func=R.foot_lift, weight=0.3, params={"command_name": cmd, "sensor_cfg": feet, "asset_cfg": bodies, "target": lift, "longest": 0.40})
        r.foot_too_high = RewTerm(func=R.foot_too_high, weight=-5.0, params={"sensor_cfg": feet, "asset_cfg": bodies, "ceiling": lift + 0.04})
    r.foot_held_up = RewTerm(func=R.foot_held_up, weight=-1.0, params={"sensor_cfg": feet, "longest": 0.5})
    r.foot_slide = RewTerm(func=R.foot_slide, weight=-0.5, params={"sensor_cfg": feet, "asset_cfg": bodies})
    r.foot_stumble = RewTerm(func=R.foot_stumble, weight=-0.5, params={"sensor_cfg": feet})
    r.motor_heat.weight = heat


@configclass
class CapstanTrotRealGEnvCfg(CapstanFlatEnvCfg):
    """g1: kbr_trotf_1's task (a floor, the real robot's world, last five steps seen) walked to the clock, feet lifted
    80 mm (other robots swing 0.15 to 0.2 of their leg length clear on a floor; this leg is 0.5 m). kbr_trotf_1 takes
    3 steps a second with 80 mm of foot travel and lifts its feet 6 to 22 mm."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self, history=5)
        _fine(self)
        _gait(self, lift=0.08, heat=-0.05, scan=False)


@configclass
class CapstanTrotRealG2EnvCfg(CapstanTrotRealGEnvCfg):
    """g2, for a run that continues kbr_trotg_1. That walk keeps the clock (1.7 steps a second, 250 mm strides, no
    command missed in 90 runs on the twin) but lifts its feet 39 to 92 mm, draws 184 W at 0.4 m/s where kbr_trote2_1r
    draws 144, runs its rear knees at 1.0 of estimated continuous and holds a motor at its limit 9 % of the time.
    Here the feet are asked for `lift` and every watt costs `per_watt`, as in the E tasks, in place of the heat
    index; the body's height is free in a band."""
    lift: float = 0.05
    per_watt: float = 0.004

    def __post_init__(self):
        super().__post_init__()
        _gait(self, lift=self.lift, heat=0.0, scan=False)
        _efficient(self, self.per_watt)


@configclass
class CapstanTrotRealG3EnvCfg(CapstanTrotRealG2EnvCfg):
    """g3: g2 at half the price a watt and 60 mm of lift, in case g2 buys its watts back by shuffling."""
    lift: float = 0.06
    per_watt: float = 0.002


@configclass
class CapstanRunRealEnvCfg(CapstanTrotRealGEnvCfg):
    """r1: a run, blind like every task here (nothing measures the ground). The clock walk's task with a faster clock
    and faster commands, for a run that continues kbr_trotg2_1.
      speeds     0.3 to `top` m/s forward, less sideways and turning than the walk. The joints turn at 10.8 rad/s
                 with no load and their torque falls in a line to nothing there, so the top is what training finds,
                 not what is asked: at 1 m/s on a 2.4 Hz clock a swinging leg needs about 5 rad/s.
      clock      `hz` stride cycles a second. At 1.8 a foot would travel 0.33 m under the body at 1 m/s and swing
                 back at 6 to 7 rad/s; at 2.4 it travels 0.21 m.
      rhythm     each diagonal pair is asked into the air for the `swing` share of the cycle. With half the cycle
                 there is no time with all four feet down; more than half asks for a moment with none down.
      lift       60 mm: the swing lasts 0.2 s
      heat       the walk's price. A run works the knees over their continuous torque, so it is for short stretches;
                 the twin's figures say for how long."""
    hz: float = 2.4
    swing: tuple = (0.0, 0.5)
    top: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        _gait(self, lift=0.06, heat=-0.03, scan=False)
        self.observations.policy.gait_clock.params = {"hz": self.hz}
        self.rewards.gait_follow.params.update(hz=self.hz, swing=self.swing)
        c = self.commands.base_velocity.ranges
        c.lin_vel_x, c.lin_vel_y, c.ang_vel_z = (0.3, self.top), (-0.1, 0.1), (-0.5, 0.5)


@configclass
class CapstanRunRealFastEnvCfg(CapstanRunRealEnvCfg):
    """r2: asked for more than the drive is expected to give, to find where it stops: 3 cycles a second, each pair
    in the air for 0.55 of the cycle (a flying trot), up to 1.6 m/s."""
    hz: float = 3.0
    swing: tuple = (0.0, 0.55)
    top: float = 1.6


@configclass
class CapstanTerrainRealGEnvCfg(CapstanTerrainRealHEnvCfg):
    """t4: the terrain task walked to the clock, feet lifted 120 mm over the ground under them (a blind robot needs
    about 1.3 times a step's height: ANYmal lifted 225 mm for a 168 mm step), half the patches stairs, and a ladder
    this robot's speeds can climb (rewards.terrain_levels)."""
    def __post_init__(self):
        super().__post_init__()
        _gait(self, lift=0.12, heat=-0.08, scan=True)
        self.scene.terrain.terrain_generator = CAPSTAN_STAIR_TERRAINS
        self.curriculum.terrain_levels = CurrTerm(func=R.terrain_levels)


@configclass
class CapstanTerrainRealH2EnvCfg(CapstanTerrainRealHEnvCfg):
    """t2, for a run that continues kbr_terrainh_1: the same task with _steps, motor heat at 2.7 times t1's price."""
    def __post_init__(self):
        super().__post_init__()
        _steps(self, heat=-0.08)


@configclass
class CapstanTerrainRealH3EnvCfg(CapstanTerrainRealHEnvCfg):
    """t3: t2 with motor heat at 5 times t1's price."""
    def __post_init__(self):
        super().__post_init__()
        _steps(self, heat=-0.15)


@configclass
class CapstanTerrainRealScanEnvCfg(CapstanTerrainRealHEnvCfg):
    """A what-if, not the drawn robot: t2 for a robot that can see the ground around it (the 187 heights the critic
    gets, with 3 cm of noise). The drawn robot has no sensor that would give this; the run answers whether these
    legs and motors can take a house stair at all when the policy knows it is there."""
    def __post_init__(self):
        super().__post_init__()
        _steps(self, heat=-0.08)
        self.observations.policy.height_scan = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                                                       noise=Unoise(n_min=-0.03, n_max=0.03), clip=(-1.0, 1.0))


@configclass
class CapstanTrotRealFHEnvCfg(CapstanFlatEnvCfg):
    """As CapstanTrotRealFEnvCfg, and the policy sees its last five steps: enough to tell its own speed from how its
    joints moved."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self, history=5)
        _fine(self)


@configclass
class CapstanWalkRealEnvCfg(CapstanStrideEnvCfg):
    """The longer, smoother stride in the real robot's world."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)


@configclass
class CapstanWalkRealFEnvCfg(CapstanStrideEnvCfg):
    """The longer stride (s4) in the real robot's world with speed followed closely (_fine), and motor heat back at
    the flat task's weight: kbr_walk_4, at 1.7 times that, would not step sideways on anything but an ideal drive
    (0.01 m/s for 0.2 in the typical world), the abduction motors being the ones with the least to give."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)
        _fine(self)
        self.rewards.motor_heat.weight = -0.03


@configclass
class CapstanWalkRealFHEnvCfg(CapstanStrideEnvCfg):
    """Speed followed closely, the last five steps seen, and a stride that is made to count.

    kbr_trotfh_1 (the plain trot with those two) is the first policy to hold its speed in every world: 0.4 m/s
    commanded comes out 0.44 / 0.40 / 0.41 on an ideal, a typical and a worn drive, and 2 of 90 runs miss a limit
    where kbr_trot_1 missed 13. But it patters: 76 mm strides, 5.5 steps a foot a second, as kbr_walkh_4 did (81 mm)
    even with s4's stride terms. A policy that sees its own last steps can correct itself faster by stepping faster,
    and s4's swing term could not stop it: it is charged once per touchdown, which over a second is a fiftieth of a
    term charged every step (a patter at 0.08 s swings cost 0.03 a second against 4 for following the speed).
    Here that term is thirty times heavier (about 1 a second for the patter, 0.2 for kbr_trot_1's 0.13 s swings).
    Result (kbr_walkfh_5): not kept. It bounds (a foot down 35 % of the time), runs 0.49 m/s for 0.4, drifts when
    told to stand and has a motor at its limit half the time; 50 of 90 twin runs miss a limit. The two policies
    without history (kbr_trotf_1, kbr_walkf_1) miss 1 of 90 each: history is not needed on flat ground."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self, history=5)
        _fine(self)
        self.rewards.swing_time.weight = 30.0
        self.rewards.motor_heat.weight = -0.03


@configclass
class CapstanWalkRealHEnvCfg(CapstanStrideEnvCfg):
    """As CapstanWalkRealEnvCfg, and the policy also sees its last five steps (0.1 s), from which it can tell its own
    speed, how late its drive is and how much slack it has."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self, history=5)


@configclass
class CapstanHopRealEnvCfg(CapstanHopEnvCfg):
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)


@configclass
class CapstanHopStayRealEnvCfg(CapstanHopRealEnvCfg):
    """h6, the hop that comes down where it went up. kbr_hop_5 lands 70 to 140 mm from where it took off, because
    nothing in h5 asks it to stay: the speed term it inherits forgives 0.1 m/s. Two costs are added and nothing else
    is changed: the body's distance over the ground from where it stood when the cycle began (rewards.hop_strays;
    100 mm costs 3 a step, three times what staying up earns), and its turn from the way it faced
    (rewards.hop_turns). The critic is told the offset (the robot has no sensor for it, so the policy is not)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.hop_strays = RewTerm(func=R.hop_strays, weight=-30.0)
        self.rewards.hop_turns = RewTerm(func=R.hop_turns, weight=-10.0)
        self.observations.privileged.hop_stray = ObsTerm(func=R.hop_stray)


@configclass
class CapstanHopStayMoreRealEnvCfg(CapstanHopRealEnvCfg):
    """h6 for a run that starts from kbr_hop_5's weights (train_set.sbatch with TRAIN_ARGS="--checkpoint <full path>/model_1999.pt"): the same two costs, and a critic that sees what h5's saw, so the checkpoint fits."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.hop_strays = RewTerm(func=R.hop_strays, weight=-30.0)
        self.rewards.hop_turns = RewTerm(func=R.hop_turns, weight=-10.0)


@configclass
class CapstanHopStillRealEnvCfg(CapstanHopStayRealEnvCfg):
    """h7: h6 without the parking brake. kbr_hop_6r lands 18 to 38 mm from where it took off (kbr_hop_5: 70 to 138)
    but stands between hops with its front abduction motors set against each other through the floor, at 1.1 to 2.0
    times their estimated continuous torque. One cost is added (rewards.rest_motor_strain): a motor holding 1.3 times
    its continuous torque while standing costs 1.3 a step, one holding half of it costs nothing."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.rest_motor_strain = RewTerm(func=R.rest_motor_strain, weight=-2.0)


@configclass
class CapstanHopStillMoreRealEnvCfg(CapstanHopStayMoreRealEnvCfg):
    """h7 for a run that starts from kbr_hop_6r's weights (TRAIN_ARGS="--checkpoint <full path>/model_3198.pt")."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.rest_motor_strain = RewTerm(func=R.rest_motor_strain, weight=-2.0)


@configclass
class CapstanHopNarrowMoreRealEnvCfg(CapstanHopStillMoreRealEnvCfg):
    """h8, for a run that starts from kbr_hop_7r's weights. kbr_hop_7r lands 6 to 24 mm from where it took off in the
    typical world and no longer clamps the floor there, but it stands with the front legs splayed 21 to 30 degrees and
    crouched 40 mm under the walking height. Added: the abduction joints' distance from the standing pose between hops
    (rewards.rest_splay_l1; 25 degrees on two legs costs 1.7 a step), and the standing height held twice as firmly."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.rest_splay_l1 = RewTerm(func=R.rest_splay_l1, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=COLLAR_JOINTS)})
        self.rewards.rest_height_l2.weight = -300.0


@configclass
class CapstanActRealEnvCfg(CapstanActEnvCfg):
    """The clips in the real robot's world.

    kbr_act_1 (the ideal task's rewards, the walking task's shoves of up to 0.4 m/s) never fell on the real twin, with
    or without a shove, where the clip's own angles sent straight to the motors go over in five clips of seven when
    shoved. But it hedges: it leaves out the long half of the stretch (joints up to 30 degrees from the clip: it lifts
    the rear feet as the body starts forward, then stands splayed), slides its feet 94 to 135 mm in the stretch and
    the slump, and stands braced, the abduction motors at 1.2 to 1.8 times what they can hold. The clip's angles alone
    do the stretch within 2 degrees and slide 16 mm in the same world, on a floor of friction 0.2 as well, so the
    poses and the floor are not the reason.
    a2 (kbr_act_2: shoves halved to 0.2 m/s, motor heat three times dearer, a sliding planted foot twice dearer, the
    clip's joint angles worth a third more) was worse, not better: the stretch 55 degrees off and sliding 268 mm, the
    paw sliding 170 mm, and the nod falling to an 80 N shove. Its settings are not kept; this class is kbr_act_1's.
    CapstanActRealCalmEnvCfg below takes the shoves away altogether, to find out whether they are the reason."""
    observations: RealObservations = RealObservations()

    def __post_init__(self):
        super().__post_init__()
        _real(self)


@configclass
class CapstanActRealCalmEnvCfg(CapstanActRealEnvCfg):
    """As CapstanActRealEnvCfg with no shoves in training: one cause taken away, to see what kbr_act_1's hedging is
    a defence against."""

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot = None


@configclass
class CapstanActRealNudgeEnvCfg(CapstanActRealEnvCfg):
    """As CapstanActRealEnvCfg with shoves of 0.2 m/s, not 0.4, and nothing else changed. kbr_actcalm_1 (no shoves)
    follows the clips about twice as closely as kbr_act_1 (the stretch 3.9 degrees RMS against 8.1, feet sliding
    74 mm against 135, abduction motors at 0.5 to 1.3 of continuous against 0.6 to 1.8) and stands up to a 40 N
    nudge in every clip, but an 80 N shove tips it in the stretch. So the shoves are what kbr_act_1 hedges against;
    a2 failed for its other changes. This is the middle: a nudge it can train against."""

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot.params["velocity_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}


@configclass
class CapstanTrotRealEnvCfg_PLAY(CapstanTrotRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealFEnvCfg_PLAY(CapstanTrotRealFEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE1EnvCfg_PLAY(CapstanTrotRealE1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE2EnvCfg_PLAY(CapstanTrotRealE2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE7EnvCfg_PLAY(CapstanTrotRealE7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE3EnvCfg_PLAY(CapstanTrotRealE3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTerrainRealEnvCfg_PLAY(CapstanTerrainRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTerrainRealHEnvCfg_PLAY(CapstanTerrainRealHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE4EnvCfg_PLAY(CapstanTrotRealE4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE5EnvCfg_PLAY(CapstanTrotRealE5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealE6EnvCfg_PLAY(CapstanTrotRealE6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealTallEnvCfg_PLAY(CapstanTrotRealTallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealGEnvCfg_PLAY(CapstanTrotRealGEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealG2EnvCfg_PLAY(CapstanTrotRealG2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealG3EnvCfg_PLAY(CapstanTrotRealG3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanRunRealEnvCfg_PLAY(CapstanRunRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)


@configclass
class CapstanRunRealFastEnvCfg_PLAY(CapstanRunRealFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)


@configclass
class CapstanTerrainRealGEnvCfg_PLAY(CapstanTerrainRealGEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTerrainRealH2EnvCfg_PLAY(CapstanTerrainRealH2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTerrainRealH3EnvCfg_PLAY(CapstanTerrainRealH3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTerrainRealScanEnvCfg_PLAY(CapstanTerrainRealScanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanTrotRealFHEnvCfg_PLAY(CapstanTrotRealFHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanWalkRealEnvCfg_PLAY(CapstanWalkRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanWalkRealFEnvCfg_PLAY(CapstanWalkRealFEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanWalkRealFHEnvCfg_PLAY(CapstanWalkRealFHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanWalkRealHEnvCfg_PLAY(CapstanWalkRealHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopStayRealEnvCfg_PLAY(CapstanHopStayRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopStayMoreRealEnvCfg_PLAY(CapstanHopStayMoreRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopStillRealEnvCfg_PLAY(CapstanHopStillRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopStillMoreRealEnvCfg_PLAY(CapstanHopStillMoreRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopNarrowMoreRealEnvCfg_PLAY(CapstanHopNarrowMoreRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanHopRealEnvCfg_PLAY(CapstanHopRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanActRealNudgeEnvCfg_PLAY(CapstanActRealNudgeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanActRealCalmEnvCfg_PLAY(CapstanActRealCalmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class CapstanActRealEnvCfg_PLAY(CapstanActRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


def _play(cfg):
    cfg.play_mode()
    cfg.scene.num_envs = 16
    cfg.scene.env_spacing = 2.5
    cfg.observations.policy.enable_corruption = False
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None
