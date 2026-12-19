"""Four checks the Round I deck quotes about the capstan dog, each on the same MuJoCo twin the demonstration runs on.

    .venv/Scripts/python sim/capstan/capstan_checks.py        # writes docs/chase-dog/capstan_checks.json

1. Phase 1 has eight joints: does the robot walk and turn with the four abduction joints held at zero?
   (They are pinned every step, which stands in for a printed bracket in place of each abduction drive.)
2. How far out does the arm reach with a level gripper, at table height and at the floor, standing and crouched?
3. How far away must a standing person be for the camera to see their face?
4. Strength: the torque each joint has, against the torque walking asks of it on this robot, and against requirement
   PR-3 of docs/requirements.md (written on 2026-11-29 for the 18 kg robot on MEVIUS2's geometry at 0.5 m/s).

Like the rest of this study it is a simulation of a model: nothing here has been built or measured.
"""
import json
import os
import sys

import mujoco
import numpy as np

from capstan_gait import cm, ct
import capstan_gait as cg
import capstan_model as KM

OUT = os.path.join(cm.ROOT, "docs", "chase-dog", f"capstan_checks{KM.VARIANT}.json")


def fresh():
    spec = cm.build_spec()
    cm.add_studio(spec)
    m = cm.compile_model(spec)
    return m, mujoco.MjData(m)


class Locked(cg.Robot):
    """The scripted trot with no abduction command."""

    def gait(self):
        out = super().gait()
        out[0::3] = 0.0
        return out


def locked_abduction():
    m, d = fresh()
    res = {}
    for label, cmd in (("forward_0.30", [0.3, 0, 0]), ("forward_0.45", [0.45, 0, 0]), ("turn_0.6_rad_s", [0, 0, 0.6]), ("forward_0.30_and_turn_0.4", [0.3, 0, 0.4])):
        r = Locked(m, d)
        r.reset()
        r.policy_on = True
        n = round(8.0 / m.opt.timestep)
        tilt, start = 0.0, None
        turned, last = 0.0, r.yaw                          # the turn is summed step by step, so more than half a turn is not lost
        for k in range(n):
            r.cmd[:] = cmd
            d.qpos[r.ix.leg_q[0::3]] = 0.0
            d.qvel[r.ix.leg_v[0::3]] = 0.0
            r.step()
            tilt = max(tilt, r.tilt_deg())
            turned += ct.wrap(r.yaw - last)
            last = r.yaw
            if k == round(2.0 / m.opt.timestep):           # measured after the first two seconds
                start = (r.pos[:2].copy(), turned, d.time)
        dt = d.time - start[2]
        res[label] = dict(commanded=cmd, speed_m_s=round(float(np.linalg.norm(r.pos[:2] - start[0]) / dt), 3),
                          turn_deg_s=round(float(np.degrees(turned - start[1]) / dt), 1),
                          max_tilt_deg=round(float(tilt), 1), share_of_time_a_motor_is_at_its_limit=round(r.at_limit / n, 3))
        print(label, res[label])
    return res


CONTINUOUS_MOTOR_NM = 0.45          # the rewound TYI 5008: a guess, nobody rates it (cad/capstan_dog.py)
EFFICIENCY = 0.95                   # assumed
PR3 = {"abduction": dict(continuous_Nm=3.0, peak_Nm=8.0), "hip": dict(continuous_Nm=5.0, peak_Nm=15.0), "knee": dict(continuous_Nm=10.0, peak_Nm=25.0)}


def strength():
    """What the joints have, what the scripted trot takes from them, and what PR-3 asks."""
    J = KM._dog["joints"]
    names = (("abduction", "collar"), ("hip", "hip"), ("knee", "knee"))
    have = {n: dict(peak_Nm=J[k]["peak_Nm"], continuous_Nm_estimated=round(CONTINUOUS_MOTOR_NM * J[k]["ratio"] * EFFICIENCY, 1),
                    no_load_speed_rad_s=J[k]["no_load_speed_rad_s"]) for n, k in names}
    m, d = fresh()
    used = {}
    for label, cmd in (("trot_forward_0.30", [0.3, 0, 0]), ("trot_forward_0.45", [0.45, 0, 0]), ("turn_0.6_rad_s", [0, 0, 0.6])):
        r = cg.Robot(m, d)
        r.reset()
        r.policy_on = True
        n = round(8.0 / m.opt.timestep)
        k0 = round(2.0 / m.opt.timestep)
        tau, start = [], None
        for k in range(n):
            r.cmd[:] = cmd
            r.step()
            if k == k0:
                start = (r.pos[:2].copy(), d.time)
            if k >= k0:
                tau.append(r.tau.copy())
        tau = np.array(tau).reshape(len(tau), 4, 3)
        row = dict(commanded=cmd, speed_m_s=round(float(np.linalg.norm(r.pos[:2] - start[0]) / (d.time - start[1])), 3),
                   share_of_time_a_motor_is_at_its_limit=round(r.at_limit / n, 3))
        for j, (nm, _) in enumerate(names):
            rms = float(np.sqrt((tau[:, :, j] ** 2).mean(0)).max())          # the hardest worked of the four legs
            peak = float(np.abs(tau[:, :, j]).max())
            row[nm] = dict(rms_Nm=round(rms, 1), peak_Nm=round(peak, 1), rms_over_continuous=round(rms / have[nm]["continuous_Nm_estimated"], 2),
                           peak_over_peak=round(peak / have[nm]["peak_Nm"], 2))
        used[label] = row
        print(label, row)
    pr3 = {n: dict(asked=PR3[n], peak_met=bool(have[n]["peak_Nm"] >= PR3[n]["peak_Nm"]),
                   continuous_met_on_the_estimate=bool(have[n]["continuous_Nm_estimated"] >= PR3[n]["continuous_Nm"]),
                   speed_6_rad_s_met=bool(have[n]["no_load_speed_rad_s"] >= 6.0)) for n in have}
    print("PR-3", pr3)
    return dict(what_the_joints_have=have, what_the_scripted_trot_takes=used, requirement_PR3=pr3,
                note="PR-3 came from a trained gait replayed on the 18 kg robot with MEVIUS2's legs at 0.5 m/s and no knee springs; this robot is 16.2 kg, "
                     "has a spring at each knee and has only a scripted trot at 0.2 to 0.4 m/s. The continuous torque is an estimate for a hand-rewound motor.")


def reach_and_view():
    m, d = fresh()
    r = cg.Robot(m, d)
    lay = KM._dog["layout"]

    def pose(leg_q, hip_h):
        r.reset()
        d.qpos[r.ix.leg_q] = leg_q
        cm.sync_linkage(m, d)
        d.qpos[r.ix.base_q + 2] = hip_h + 0.031
        mujoco.mj_forward(m, d)

    reach = {}
    for name, q, h in (("standing", KM.STAND, lay["hip_height_standing_mm"] / 1000), ("crouched", KM.CROUCH, lay["hip_height_crouched_mm"] / 1000)):
        pose(q, h)
        pan = d.xanchor[m.joint("arm_shoulder_pan").id]
        reach[name] = dict(pan_axis_height_m=round(float(pan[2]), 3))
        # the gripper level, at the middle of an upright 90 mm bottle: standing on the floor, and on a 0.6 m table
        for z, what in ((0.045, "floor"), (0.645, "table_0.6_m")):
            span = {}
            for way, step, starts in (("sideways", (0.0, -1.0), ([-1.57, -0.5, 0.9, -0.4, -1.57], [1.57, 0.6, 0.6, 0.4, -1.57], [1.57, 0.9, -0.3, 0.9, -1.57])),
                                      ("ahead", (1.0, 0.0), ([0.0, -0.5, 0.9, -0.4, -1.57], [0.0, 0.6, 0.6, 0.4, -1.57], [0.0, 0.9, -0.3, 0.9, -1.57]))):
                ok = []
                for rad in np.arange(0.16, 0.50, 0.02):
                    tgt = np.array([pan[0] + step[0] * rad, pan[1] + step[1] * rad, z])
                    best = None
                    for q0 in starts:
                        _, ep, er = ct.arm_ik(r, tgt, q0=np.array(q0), up=1.0)
                        if best is None or ep + 0.05 * er < best[0] + 0.05 * best[1]:
                            best = (ep, er)
                    if best[0] < 0.002 and best[1] < 0.02:
                        ok.append(round(float(rad), 2))
                span[way] = [ok[0], ok[-1]] if ok else None
            nose = lay["nose_front_mm"] / 1000 - float(pan[0] - d.xpos[m.body("base_link").id][0])       # the nose ahead of the arm's pan axis
            reach[name][what] = dict(reaches=bool(span["sideways"] or span["ahead"]), sideways_from_pan_axis_m=span["sideways"], ahead_from_pan_axis_m=span["ahead"],
                                     ahead_of_the_nose_m=round(span["ahead"][1] - nose, 3) if span["ahead"] else None,
                                     note="inverse kinematics only: the arm is not checked against the body or the floor here (docs/chase-dog/arm_front_mount has that)")
        print(name, reach[name])
    pose(KM.STAND, lay["hip_height_standing_mm"] / 1000)
    cid = m.camera("oakd_rgb").id
    zc = float(d.cam_xpos[cid][2])
    half = np.tan(np.radians(m.cam_fovy[cid] / 2))
    view = {"camera_height_m": round(zc, 3), "vertical_field_of_view_deg": round(float(m.cam_fovy[cid]), 1), "camera_looks": "level",
            "closest_distance_to_see_a_face_at_1.60_m": round(float((1.60 - zc) / half), 2),
            "closest_distance_to_see_the_top_of_a_1.75_m_head": round(float((1.75 - zc) / half), 2)}
    print("camera", view)
    return reach, view


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    walk = locked_abduction()
    reach, view = reach_and_view()
    strong = strength()
    out = dict(robot="capstan dog, fifth draft (21:1 hip and knee)", note="MuJoCo model, scripted trot; nothing here has been built or measured",
               walking_with_abduction_joints_held_at_zero=walk, arm_reach_with_a_level_gripper=reach, camera_view_of_a_standing_person=view, strength=strong)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
