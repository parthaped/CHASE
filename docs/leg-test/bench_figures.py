"""The pass figures of the leg bench test, each taken from a file of the repository and written to bench_figures.json.

    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/bench_figures.py

Nothing here is measured: every figure is a design figure, a simulation's or an estimate, and says which. The guide
(make_leg_test_guide.py) prints them; the bench program (the sibling job in robot/) can read the same file for its limits.

How the scale reads a motor's torque. The knee motor sits in the carriage and sets the shank's angle to the carriage
through the crank and rod, so a push straight down on the foot loads each motor by the level length of its own link:
the hip motor by the thigh's, the knee motor by the shank's. With the thigh hanging and the shank level only the knee
motor works against the scale (lever 270 mm); with the thigh level and the shank hanging only the hip motor (230 mm).
For abduction a hanging scale pulls level and outboard on the foot of the standing leg (lever 430 mm).

In each pose the leg's own weight, and the knee spring when it is fitted, already push the foot the same way, so
    scale force x lever = motor's torque at the joint + own torque of the pose.
The own torques come from the MuJoCo twin (sim/capstan/capstan_model.py), whose masses carry a 10 percent margin.
"""
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, os.path.join(ROOT, "sim", "capstan"))
sys.path.insert(0, os.path.join(ROOT, "docs", "leg-build"))
import capstan_dog as G  # noqa: E402
import capstan_model as M  # noqa: E402
import rope_plan as RP  # noqa: E402

WALK = "kbr_trote2_1r"
SRC = dict(summary="cad/stl/capstan_dog_knees_back/summary.json", loads="docs/chase-dog/capstan_loads.json",
           real=f"docs/chase-dog/capstan_real_{WALK}.json", legs=f"docs/chase-dog/capstan_legs_{WALK}_typical.json",
           twin="docs/chase-dog/capstan_twin_knees_back.json", req="docs/requirements.md (PR-3)", rope="docs/leg-build/rope_plan.py",
           guide="docs/leg-build/leg_build_guide.html", stand="cad/stl/capstan_dog_knees_back/test_stand/stand.json")
JOINTS = ("collar", "hip", "knee")                       # the repository's order: abduction, hip, knee
NAME = dict(collar="Abduction", hip="Hip", knee="Knee")
G0 = 9.81

# docs/requirements.md, PR-3: at the output, at 6 rad/s or faster. Typed here because that file is prose.
PR3 = dict(speed_rad_s=6.0, continuous_Nm=dict(collar=3.0, hip=5.0, knee=10.0), peak_Nm=dict(collar=8.0, hip=15.0, knee=25.0))
# The same file's basis table (an earlier gait at 0.5 m/s, 18 kg): the only joint speeds the repository records.
PR3_SPEED_99 = dict(collar=1.5, hip=4.1, knee=5.2)
WINDING_STOP_C = 80.0                                    # leg build guide, section 6: stop the heat test when the windings pass this
ROPE_NO_CREEP = dict(share_of_breaking_load=0.20, below_C=40.0)   # the maker's claim, as the build guide and capstan_dog.py use it


def read(key):
    with open(os.path.join(ROOT, SRC[key]), encoding="utf-8") as f:
        return json.load(f)


def poses():
    r = math.radians
    return dict(knee=dict(q=(0.0, 0.0, r(-90.0)), words="thigh hanging straight down, shank level, foot on the scale", lever_mm=abs(G.FOOT[2])),
                hip=dict(q=(0.0, r(90.0), r(-90.0)), words="thigh level, pointing to the tail, shank hanging straight down, foot on the scale", lever_mm=abs(G.KNEE_OFF[2])),
                collar=dict(q=tuple(G.STAND), words="leg standing; a hanging scale pulls level and outboard on the foot", lever_mm=None))


def own_torque():
    """What the leg's weight and the knee spring put on each motor in each test pose, N m at the joint, from the twin.
    Returned as the torque that already pushes the foot the way the test loads it (down on the scale; for abduction it
    is the torque the outboard pull has to overcome first)."""
    m = M.CM.compile_model(M.build_spec(arm=False))
    d = mujoco.MjData(m)
    dof = {k: m.joint(f"FL_{k}_joint").dofadr[0] for k in JOINTS}
    adr = {k: m.joint(f"FL_{k}_joint").qposadr[0] for k in JOINTS}
    out = {}
    for name, p in poses().items():
        mujoco.mj_resetData(m, d)
        for k, v in zip(JOINTS, p["q"]):
            d.qpos[adr[k]] = v
        M.sync_linkage(m, d)
        mujoco.mj_forward(m, d)
        w = {k: -float(d.qfrc_bias[dof[k]]) for k in JOINTS}          # gravity's push on each joint
        s = {k: float(d.qfrc_passive[dof[k]]) for k in JOINTS}        # the spring's (it acts at the knee joint only)
        # the motors' own coordinates: abduction, thigh, shank to carriage (hip + knee); the hip motor feels joint hip - joint knee
        mw = dict(collar=w["collar"], hip=w["hip"] - w["knee"], knee=w["knee"])
        ms = dict(collar=0.0, hip=-s["knee"], knee=s["knee"])
        sign = dict(collar=-1.0, hip=-1.0, knee=1.0)[name]            # the way the test loads that motor
        out[name] = dict(weight_Nm=round(sign * mw[name], 2), spring_Nm=round(sign * ms[name], 2),
                         other_motor_holds_the_spring_Nm=round(abs(s["knee"]), 2) if name in ("hip", "knee") else 0.0)
    return out


def standing():
    """The whole leg standing with its foot on the scale under the hip: what a push F on the foot asks of the hip and the knee
    motor. Each motor feels F times the level length of its own link, less what the leg's weight and the knee spring already give."""
    m = M.CM.compile_model(M.build_spec(arm=False))
    d = mujoco.MjData(m)
    q = tuple(G.STAND)
    for k, v in zip(JOINTS, q):
        d.qpos[m.joint(f"FL_{k}_joint").qposadr[0]] = v
    M.sync_linkage(m, d)
    mujoco.mj_forward(m, d)
    dof = {k: m.joint(f"FL_{k}_joint").dofadr[0] for k in JOINTS}
    w = {k: -float(d.qfrc_bias[dof[k]]) for k in JOINTS}
    sp = float(d.qfrc_passive[dof["knee"]])
    thigh = abs(G.KNEE_OFF[2]) * math.sin(q[1])                # level length of the thigh, mm
    shank = abs(G.FOOT[2]) * math.sin(-(q[1] + q[2]))          # and of the shank
    # the motors' own coordinates: thigh angle, and shank to carriage. A push F up on the foot folds the leg; each motor resists.
    own_hip = -(w["hip"] - w["knee"])                          # weight helping the hip motor press down
    own_knee = w["knee"]
    return dict(joint_deg=[round(math.degrees(v), 1) for v in q], thigh_level_mm=round(thigh, 1), shank_level_mm=round(shank, 1),
                foot_ahead_of_the_hip_mm=round(shank - thigh, 1), weight_helps_hip_motor_Nm=round(own_hip, 2), weight_helps_knee_motor_Nm=round(own_knee, 2),
                spring_helps_each_motor_Nm=round(sp, 2))


def standing_hold(st, knee_torque, spring):
    """Foot force that puts knee_torque on the knee motor in the standing pose, and what the hip motor then gives."""
    s = st["spring_helps_each_motor_Nm"] if spring else 0.0
    f = (knee_torque + st["weight_helps_knee_motor_Nm"] + s) / (st["shank_level_mm"] / 1000.0)
    hip = f * st["thigh_level_mm"] / 1000.0 - st["weight_helps_hip_motor_Nm"] - s
    return dict(foot_force_N=round(f, 1), scale_kg=round(f / G0, 2), hip_motor_Nm=round(hip, 1))


def scale(torque, own, lever_mm):
    """Scale force for a motor torque at the joint, as N and as the kg a scale shows."""
    f = (torque + own) / (lever_mm / 1000.0)
    return dict(N=round(f, 1), kg=round(f / G0, 2))


def build():
    S, L, R, LG, T = read("summary"), read("loads"), read("real"), read("legs"), read("twin")
    motor = S["drive"]["motor"]
    kt = 8.27 / motor["kv"]
    eff = G.CS.EFF_CAPSTAN
    typ, worn, fresh = (R["worlds"][k]["world"] for k in ("typical", "worn", "fresh"))
    walk = R["worlds"]["typical"]["cases"]["forward_0.4"]
    walk_worn = R["worlds"]["worn"]["cases"]["forward_0.4"]
    stand_case = R["worlds"]["typical"]["cases"]["stand"]
    fl = LG["legs"]["FL"]
    cont = T["capstan"]["expected_continuous_torque_Nm"]
    own = own_torque()
    P = poses()
    hipz = S["layout"]["hip_height_standing_mm"]
    P["collar"]["lever_mm"] = hipz + S["layout"]["carriage"]["abduction_axis_above_hip_axis_mm"]
    key = dict(collar="abduction", hip="hip", knee="knee")
    out = dict(
        what="Pass figures for the bench test of the front left leg. Design figures, simulation results and estimates; nothing measured.",
        walk=WALK, sources=SRC,
        motor=dict(name=motor["name"], kv=motor["kv"], torque_constant_Nm_per_A=round(kt, 4), peak_Nm=motor["peak_Nm"], continuous_Nm_a_guess=motor["cont_Nm"],
                   peak_A=round(motor["peak_Nm"] / kt, 1), continuous_A_a_guess=round(motor["cont_Nm"] / kt, 1), supply_V=G.CS.V_BUS,
                   no_load_rpm_at_supply=round(motor["kv"] * G.CS.V_BUS), kv_accepted=[90, 106], drive_efficiency_assumed=eff,
                   winding_stop_C=WINDING_STOP_C),
        requirement_PR3=PR3, speed_99th_percentile_of_the_earlier_gait_rad_s=PR3_SPEED_99,
        rope=dict(name=S["drive"]["rope"]["name"], breaks_N=S["drive"]["rope"]["breaks_N"], makers_work_load_N=S["drive"]["rope"]["makers_work_load_N"],
                  no_creep_claim=ROPE_NO_CREEP, no_creep_below_N=round(ROPE_NO_CREEP["share_of_breaking_load"] * S["drive"]["rope"]["breaks_N"])),
        leg=dict(mass_kg=S["one_leg_with_its_three_joints_kg"], standing_foot_force_N=L["loads"]["standing_foot_force_N"],
                 foot_force_the_leg_motors_can_hold_N=L["loads"]["foot_force_the_leg_motors_can_hold_N"],
                 sideways_foot_force_abduction_can_hold_N=L["loads"]["sideways_foot_force_abduction_can_hold_N"],
                 thigh_mm=S["layout"]["thigh_mm"], shank_mm=S["layout"]["calf_mm"], hip_height_standing_mm=hipz,
                 stand_deg=[round(math.degrees(v), 1) for v in S["layout"]["stand"]],
                 share_of_weight_walking=fl["share_of_weight"], steps_per_s=fl["steps_per_s"], swing_s=fl["swing_s"], joint_swing_deg=fl["joint_swing_deg"],
                 rms_over_continuous_walking=fl["rms_over_continuous"]),
        knee_spring=dict(fitted_in_the_model=bool(S.get("knee_spring")), torque_Nm=S["knee_spring"]["torque_Nm"], pull_N=S["knee_spring"]["pull_N"],
                         rate_N_per_mm=S["knee_spring"]["rate_N_per_mm"], knee_deg=S["knee_spring"]["knee_deg"]),
        walking=dict(case="forward 0.4 m/s, 'typical' world", speed_m_s=walk["speed_m_s"], share_of_time_a_motor_is_at_its_limit=walk["share_of_time_a_motor_is_at_its_limit"],
                     winding_heat_W_twelve_motors=walk["energy"]["winding_heat_W"], heat_over_what_the_motors_can_shed=walk["energy"]["heat_over_what_the_motors_can_shed"],
                     runs=R["summary"]["runs"], failed=R["summary"]["failed"]),
        joints={})
    for i, j in enumerate(JOINTS):
        sj = S["joints"][j]
        per_amp = sj["ratio"] * kt * eff
        rp = RP.PLANS[j]
        lever = P[j]["lever_mm"]
        ow, osp = own[j]["weight_Nm"], own[j]["spring_Nm"]
        levels = dict(standing_rms=stand_case[key[j]]["rms_Nm"], walking_rms=walk[key[j]]["rms_Nm"], walking_rms_worn_world=walk_worn[key[j]]["rms_Nm"],
                      PR3_continuous=PR3["continuous_Nm"][j], expected_continuous=cont[j], walking_peak=walk[key[j]]["peak_Nm"],
                      PR3_peak=PR3["peak_Nm"][j], design_peak=sj["peak_Nm"])
        rows = {}
        for k, t in levels.items():
            rows[k] = dict(torque_Nm=t, current_A=round(t / per_amp, 2), scale_no_spring=scale(t, ow, lever), scale_with_spring=scale(t, ow + osp, lever))
        rng = S["layout"]["range_rad"][j]
        out["joints"][j] = dict(
            name=NAME[j], ratio=sj["ratio"], torque_per_amp_Nm=round(per_amp, 3), peak_Nm=sj["peak_Nm"], expected_continuous_Nm=cont[j],
            no_load_speed_rad_s=sj["no_load_speed_rad_s"], no_load_speed_typical_world_rad_s=round(sj["no_load_speed_rad_s"] * typ["no_load_speed_scale"], 1),
            no_load_speed_worn_world_rad_s=round(sj["no_load_speed_rad_s"] * worn["no_load_speed_scale"], 1),
            travel_deg=sj["sector_travel_deg"], range_deg=[round(math.degrees(v), 1) for v in rng], motor_turns_over_travel=rp["motor_turns_over_travel"],
            rim_left_under_rope_at_end_of_travel_deg=rp["rim_left_under_rope_at_end_of_travel_deg"],
            ropes=rp["ropes"], preload_N=rp["preload_N"], least_preload_N=round(rp["rope_force_at_motor_peak_N"] / 2), tight_side_N=rp["tight_side_N"],
            rope_pull_at_peak_N=rp["rope_force_at_motor_peak_N"], stretch_at_preload_mm=rp["stretch_at_preload_mm"], rope_gives_at_peak_deg=rp["rope_gives_at_peak_deg"],
            test_pose=dict(words=P[j]["words"], joint_deg=[round(math.degrees(v), 1) for v in P[j]["q"]], lever_mm=lever, own_weight_Nm=ow, knee_spring_Nm=osp,
                           other_motor_holds_the_spring_Nm=own[j]["other_motor_holds_the_spring_Nm"],
                           scale_with_motor_idle_no_spring=scale(0.0, ow, lever), scale_with_motor_idle_with_spring=scale(0.0, ow + osp, lever)),
            levels=rows,
            drive_assumed={w: dict(dry_friction_Nm=d["dry_friction_Nm"][i], viscous_Nm_s_rad=d["viscous_Nm_s_rad"][i], slack_rad=d["slack_rad"][i],
                                   slack_deg=round(math.degrees(d["slack_rad"][i]), 2), slack_at_lever_mm=round(d["slack_rad"][i] * lever, 2),
                                   zero_error_rad=d["zero_error_rad_abs"][i], rope_stiffness_Nm_rad=d["rope_stiffness_Nm_rad"][i], motor_strength=d["motor_strength"][i],
                                   friction_as_current_A=round(d["dry_friction_Nm"][i] / per_amp, 3), friction_as_force_at_lever_N=round(d["dry_friction_Nm"][i] / (lever / 1000.0), 2))
                           for w, d in (("fresh", fresh), ("typical", typ), ("worn", worn))})
    st = standing()
    kt_j = out["joints"]["knee"]["torque_per_amp_Nm"]
    f_stand = L["loads"]["standing_foot_force_N"]
    st["at_the_standing_foot_force"] = {
        name: dict(foot_force_N=f_stand, scale_kg=round(f_stand / G0, 2),
                   knee_motor_Nm=round(f_stand * st["shank_level_mm"] / 1000.0 - st["weight_helps_knee_motor_Nm"] - (st["spring_helps_each_motor_Nm"] if sp else 0.0), 2),
                   hip_motor_Nm=round(f_stand * st["thigh_level_mm"] / 1000.0 - st["weight_helps_hip_motor_Nm"] - (st["spring_helps_each_motor_Nm"] if sp else 0.0), 2))
        for name, sp in (("no_spring", False), ("with_spring", True))}
    st["twin_standing_holding_torque_Nm"] = T["capstan"]["cases"]["standing"]["holding_torque_Nm"]
    t_walk = out["joints"]["knee"]["levels"]["walking_rms"]["torque_Nm"]
    st["walking_load_hold"] = dict(knee_motor_Nm=t_walk, knee_current_A=round(t_walk / kt_j, 2), minutes=10,
                                   no_spring=standing_hold(st, t_walk, False), with_spring=standing_hold(st, t_walk, True))
    out["whole_leg_standing"] = st
    out["shank_range_deg"] = [round(math.degrees(v), 1) for v in S["layout"]["shank_range_rad"]]
    out["latency_ms"] = dict(typical=typ["latency_ms"], worn=worn["latency_ms"])
    out["free_leg_peak_acceleration_rad_s2"] = T["capstan"]["measured"]["peak_acceleration_of_a_free_leg_rad_s2"]
    out["no_figure_in_the_repository"] = [
        "the temperature the printed parts beside a motor may reach (PLA softens near 55 to 60 °C: a general figure, not the repository's)",
        "a rule for when a temperature has settled",
        "the torque a joint gives at 6 rad/s (PR-3's speed): a scale and a lever only load a joint that stands still",
        "how much tension a rope may lose before it is tightened again (the build guide says only: expect to re-tension once or twice)",
        "the joint speeds of the walk kbr_trote2_1r (the only recorded speeds are the earlier gait's, in PR-3's basis table)",
        "the knee spring as a bought part: the model's spring is a drawn one, no catalogue spring is chosen",
    ]
    return out


if __name__ == "__main__":
    out = build()
    path = os.path.join(HERE, "bench_figures.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)
    for j, d in out["joints"].items():
        tp = d["test_pose"]
        print(f"{d['name']:10s} lever {tp['lever_mm']:.0f} mm, own weight {tp['own_weight_Nm']} N m, spring {tp['knee_spring_Nm']} N m, {d['torque_per_amp_Nm']} N m/A")
        for k, r in d["levels"].items():
            print(f"    {k:24s} {r['torque_Nm']:5.1f} N m  {r['current_A']:5.2f} A   scale {r['scale_no_spring']['kg']:6.2f} kg  (spring fitted {r['scale_with_spring']['kg']:6.2f} kg)")
