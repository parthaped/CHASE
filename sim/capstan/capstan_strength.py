"""Does the capstan dog as drawn still carry the arm and added weight? The same cases for whichever draft is drawn.

    .venv/Scripts/python sim/capstan/capstan_strength.py --tag draft3     # the dog that is drawn now -> capstan_strength_draft3.json
    .venv/Scripts/python sim/capstan/capstan_strength.py                  # -> capstan_strength.json, and the figure if a draft3 file is there

The twin (sim/capstan/capstan_twin.py) always carries the SO-101 arm on its seat at the front of the back. Here it is loaded further:
  weight on the back    added to the body at its centre of mass: standing, a 50 mm drop, getting up from the lowest
                        crouch, a trot on the spot; and the heaviest load it still stands with and gets up with.
  the arm stretched out forward and to the side at its longest reach, with a weight in the gripper, with and without
                        weight on the back, standing and trotting on the spot.
Open loop: each motor on its own controller (kp 150, kd 5, torque clipped to the motor's peak), no balance control
and no trained gait, so a trot here is a load case for the motors, not a walk. Nothing is measured on hardware.
"""
import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_twin as T  # noqa: E402

KM, CM = T.KM, T.CM
OUT = T.OUT
HAND_KG = 0.25                                      # in the gripper: more than the 80 g the project asks the arm to carry
BACK_KG = (0.0, 2.0, 5.0, 10.0)


def reach_pose(t, pan):
    """The arm's longest horizontal reach with the shoulder turned by `pan`: searched over the three pitch joints."""
    m, d, ix = t.m, t.d, t.ix
    t.place(t.stand, 0.0)
    grip, base = m.body(CM.ARM_PREFIX + "gripper").id, m.body(CM.ARM_PREFIX + "shoulder").id
    best, pose = -1.0, None
    lo, hi = ix.arm_range[:, 0], ix.arm_range[:, 1]
    for a in np.linspace(lo[1], hi[1], 15):
        for b in np.linspace(lo[2], hi[2], 15):
            for c in np.linspace(lo[3], hi[3], 7):
                q = np.array([pan, a, b, c, 0.0, 0.0])
                d.qpos[ix.arm_q] = q
                mujoco.mj_kinematics(m, d)
                r = d.xpos[grip] - d.xpos[base]
                out = math.hypot(r[0], r[1])
                if out > best and r[2] > -0.02:      # not reaching down into the body
                    best, pose = out, q
    return pose, best


def centre_of_mass(t):
    """Of the whole robot with whatever load its bodies carry now. Not d.subtree_com: that divides by the mass the
    model was compiled with, so a load added afterwards pushed the reported point outwards (corrected 2026-12-03)."""
    mass = t.m.body_mass[1:]
    return (mass[:, None] * t.d.xipos[1:]).sum(axis=0) / mass.sum()


def stand_with_arm(t, pose, hand_kg, back_kg, seconds=3.0):
    m = t.m
    grip = m.body(CM.ARM_PREFIX + "gripper").id
    keep, t.arm = float(m.body_mass[grip]), pose.copy()
    m.body_mass[grip] = keep + hand_kg
    try:
        c = t.standing(back_kg, seconds)
        com = centre_of_mass(t)
        feet = np.array([t.d.geom_xpos[g] for g in t.feet])
        mid = feet.mean(axis=0)
        half_track, half_base = np.ptp(feet[:, 1]) / 2, np.ptp(feet[:, 0]) / 2
        c.update(centre_of_mass_off_the_middle_of_the_feet_mm=[round(float(com[0] - mid[0]) * 1000, 1), round(float(com[1] - mid[1]) * 1000, 1)],
                 share_of_the_way_to_the_feet=[round(abs(float(com[0] - mid[0])) / half_base, 3), round(abs(float(com[1] - mid[1])) / half_track, 3)])
        trot = t.trot(0.0, payload=back_kg)
    finally:
        m.body_mass[grip], t.arm = keep, T.ARM_STOW.copy()
    c["trot_on_the_spot"] = {k: trot[k] for k in ("upright", "max_tilt_deg", "peak_torque_Nm", "rms_over_expected_continuous", "share_of_time_at_a_torque_limit")}
    return c


def heaviest(test, hi=80.0, steps=8):
    lo = 0.0
    if not test(0.0):
        return None
    for _ in range(steps):
        mid = (lo + hi) / 2
        if test(mid):
            lo = mid
        else:
            hi = mid
    return round(lo, 1)


def study(t):
    ms = t.measure()
    rep = dict(method="MuJoCo twin of the dog as drawn, arm on its seat at the front of the back. kp 150, kd 5 at each motor's output, torque clipped to each motor's peak; no balance control, no trained gait. "
                      "Weight on the back is added at the body's centre of mass.",
               mass_kg=ms["mass_kg"], peak_torque_Nm=[round(float(v), 1) for v in t.limit[:3]], expected_continuous_torque_Nm=[round(float(v), 1) for v in t.cont],
               motor=t.motor["name"], ratio=t.ratio)
    back = {}
    for kg in BACK_KG:
        s = t.standing(kg)
        tr = t.trot(0.0, payload=kg)
        back[f"{kg:.0f} kg"] = dict(standing_upright=s["upright"], sag_mm=s["sag_mm"], hip_and_knee_motor_share_of_peak=s["share_of_peak"][1:],
                                    holding_over_expected_continuous=[round(float(h / c), 3) for h, c in zip(s["holding_torque_Nm"], t.cont)],
                                    dropped_50_mm=t_drop(t, kg), getting_up=t.get_up(KM.CROUCH, payload=kg),
                                    trot_on_the_spot={k: tr[k] for k in ("upright", "max_tilt_deg", "peak_torque_Nm", "rms_torque_Nm", "rms_over_expected_continuous",
                                                                         "share_of_time_at_a_torque_limit")})
        print("back", kg, json.dumps(back[f"{kg:.0f} kg"]))
    rep["weight_on_the_back"] = back
    rep.update(limits(t))
    print("heaviest:", {k: v for k, v in rep.items() if k.startswith("heaviest")})
    arm = {}
    for name, pan in (("forward", 0.0), ("to the side", math.pi / 2)):
        pose, out = reach_pose(t, pan)
        arm[name] = dict(reach_from_the_shoulder_mm=round(out * 1000), pose_rad=[round(float(v), 3) for v in pose], in_the_gripper_kg=HAND_KG,
                         **{f"with {kg:.0f} kg on the back": stand_with_arm(t, pose, HAND_KG, kg) for kg in (0.0, 5.0)})
        print("arm", name, json.dumps(arm[name]))
    rep["arm_stretched_out"] = arm
    return rep


def limits(t):
    """The heaviest load on the back it still stands with, gets up from its lowest crouch with, and trots on the spot with."""
    return dict(
        heaviest_load_it_stands_with_kg=heaviest(lambda kg: (lambda s: s["upright"] and s["sag_mm"] < 30.0)(t.standing(kg))),
        heaviest_load_it_gets_up_with_kg=heaviest(lambda kg: t.get_up(KM.CROUCH, payload=kg)["up"], hi=40.0),
        heaviest_load_it_trots_on_the_spot_with_kg=heaviest(lambda kg: (lambda r: r["upright"] and r["share_of_time_at_a_torque_limit"] < 0.05)(t.trot(0.0, payload=kg)), hi=40.0))


def t_drop(t, kg):
    """A 50 mm drop onto the feet with weight on the back."""
    t.place(t.stand, 0.05)
    z0 = float(t.d.qpos[t.ix.base_q + 2]) - 0.05
    tau, z, tilt = t.run(1.5, t.stand, kg)
    return dict(peak_torque_Nm=t.by_joint(tau), deepest_sag_mm=round((z0 - float(z.min())) * 1000, 1), upright=bool(tilt < 20 and z[-1] > 0.8 * z0),
                share_of_time_at_a_torque_limit=round(float((np.abs(tau) >= t.limit - 1e-6).any(axis=1).mean()), 3))


C_THIRD, C_FOURTH, C_WEAK = "#1f9e89", "#2a78d6", "#d9730d"      # checked for colour-blind separation (dataviz validator)
C_BARE = "#a9c9ef"                                               # the fourth draft's blue, lighter: the same dog before its knee springs; always named in the legend
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def figure(new, old, path, bare=None):
    """The fourth draft against the third: what is left of the strength once the motor is a fifth of the price."""
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=(17.5, 9.6), dpi=130)
    fig.suptitle("Does the capstan dog on the rewound TYI 5008 still carry the arm and added weight? (simulated, arm on its front seat in every case)",
                 x=0.03, y=0.975, ha="left", fontsize=15, color=INK, fontweight="bold")
    weak = new.get("if_the_rewind_gives_four_fifths_of_the_torque")
    fig.text(0.03, 0.932 if bare else 0.938, va="center", linespacing=1.3, s=f"Third draft: Eaglepower LA8308, 12:1, {old['mass_kg']} kg, hip and knee motors peak at {old['peak_torque_Nm'][1]:g} N·m at the joint.   "
                          f"Fifth draft: TYI 5008 rewound to 90 KV, 21:1 at hip and knee, {new['mass_kg']} kg, {new['peak_torque_Nm'][1]:g} N·m"
                          + (f".\nFourth draft: the same drive at 16:1, {bare['mass_kg']} kg, {bare['peak_torque_Nm'][1]:g} N·m.   " if bare else ".   ") +
                          "Open loop, no balance control, no trained gait; nothing measured on hardware.", fontsize=10.5, color=INK2)
    gs = fig.add_gridspec(2, 3, left=0.105, right=0.985, top=0.875, bottom=-0.06, wspace=0.26, hspace=0.36, width_ratios=[1.15, 1.0, 1.0])

    def tidy(ax, title):
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(labelsize=9.5, colors=INK2, length=0)
        ax.set_axisbelow(True)

    # ---- the heaviest load on the back
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, "Heaviest load on its back, on top of the arm (kg)")
    keys = (("heaviest_load_it_stands_with_kg", "stands"), ("heaviest_load_it_gets_up_with_kg", "gets up from\nits lowest crouch"),
            ("heaviest_load_it_trots_on_the_spot_with_kg", "trots on the spot,\nunder 5 % of the\ntime at a limit"))
    fourth = "fifth draft, 21:1"
    series = [("third draft", old, C_THIRD), (fourth, new, C_FOURTH)] + ([("fifth, rewind gives 4/5", weak, C_WEAK)] if weak else [])
    bars = series[:1] + ([("fourth draft, 16:1", bare, C_BARE)] if bare else []) + series[1:]
    h = 0.8 / len(bars)
    top = max((d[k] or 0.0) for _, d, _ in bars for k, _ in keys)
    for i, (k, _) in enumerate(keys):
        for j, (name, d, col) in enumerate(bars):
            v = d[k]
            y = i + (j - (len(bars) - 1) / 2) * h
            ax.barh(y, v or 0.0, height=h * 0.86, color=col)
            ax.text((v or 0.0) + top * 0.012, y, f"{v:g} kg" if v is not None else "does not, even unloaded", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lab for _, lab in keys], fontsize=10, color=INK)
    ax.set_ylim(len(keys) - 0.45, -0.55)
    ax.set_xlim(0, top * 1.55)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in bars], [n for n, _, _ in bars], loc="lower right", frameon=False, fontsize=9.5)

    # ---- standing and trotting against the weight on the back
    kgs = [float(k.split()[0]) for k in new["weight_on_the_back"]]

    def line(ax, pick, ref=None, ref_text=""):
        both = [[pick(d["weight_on_the_back"][k]) for k in d["weight_on_the_back"]] for _, d, _ in series[:2]]
        span = 1.12 * max([ref or 0.0] + [v for ys in both for v in ys])
        for n, ((name, d, col), ys) in enumerate(zip(series[:2], both)):
            ax.plot(kgs, ys, color=col, linewidth=2.0, marker="o", markersize=6)
            for i, x, ha in ((-1, kgs[-1] + 0.3, "left"), (0, kgs[0] - 0.3, "right")):      # a value at each end, pushed apart where the two lines meet
                near = abs(ys[i] - both[1 - n][i]) < 0.075 * span
                va = "center" if not near else ("bottom" if (ys[i], n) > (both[1 - n][i], 1 - n) else "top")
                ax.text(x, ys[i], f"{ys[i]:.2f}", va=va, ha=ha, fontsize=9.5, color=INK)
        ax.legend([plt.Line2D([0], [0], color=c, linewidth=2.0, marker="o", markersize=6) for _, _, c in series[:2]], [nm for nm, _, _ in series[:2]],
                  loc="lower right", frameon=False, fontsize=9.5)
        if ref is not None:
            ax.axhline(ref, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.text(13.9, ref + 0.012 * span, ref_text, va="bottom", ha="right", fontsize=9, color=INK2)
        ax.set_xlim(-1.8, 14.2)
        ax.set_xticks(kgs)
        ax.set_xlabel("weight on the back, kg", fontsize=9.5, color=INK2)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_ylim(0, span)

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, "Standing: busiest leg motor's share of its peak torque")
    line(ax, lambda c: max(c["hip_and_knee_motor_share_of_peak"]), 1.0, "its peak")
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax, "Trot on the spot: RMS torque over continuous torque")
    line(ax, lambda c: max(c["trot_on_the_spot"]["rms_over_expected_continuous"][1:]), 1.0, "overheats above this")
    ax.text(1.0, -0.2, "The TYI's continuous torque (0.45 N·m) is a guess: nobody rates the rewound motor.", ha="right", fontsize=9, color=INK2, transform=ax.transAxes)

    # ---- the arm stretched out
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    ax.set_title(f"The arm stretched to its longest reach with {new['arm_stretched_out']['forward']['in_the_gripper_kg']:g} kg in the gripper", loc="left", fontsize=11.5, color=INK)
    cols = [0.0, 0.17, 0.30, 0.44, 0.58, 0.72, 0.86]
    heads = ("", "", "stays up,\nstanding", "busiest leg motor,\nshare of peak", "centre of mass off\ncentre, of the way\nto the feet", "trot on the spot:\nRMS over continuous", "trot: share of time\nat a torque limit")
    y = 0.90
    for x, t in zip(cols, heads):
        ax.text(x, y, t, fontsize=9.8, color=INK2, va="bottom", transform=ax.transAxes, linespacing=1.25)
    y -= 0.07
    for where in ("forward", "to the side"):
        for load in ("with 0 kg on the back", "with 5 kg on the back"):
            for name, d, col in series[:2]:
                c = d["arm_stretched_out"][where][load]
                tr = c["trot_on_the_spot"]
                ax.plot([cols[1] - 0.012], [y + 0.012], marker="s", markersize=8, color=col, transform=ax.transAxes, clip_on=False)
                cells = (f"arm {where}, {load.replace('with ', '').replace(' on the back', '')} on the back" if name == "third draft" else "", name.split(",")[0],
                         "yes" if c["upright"] else "falls", f"{max(c['share_of_peak'][1:]):.2f}", f"{max(c['share_of_the_way_to_the_feet']):.2f}",
                         f"{max(tr['rms_over_expected_continuous'][1:]):.2f}" if tr["upright"] else "falls", f"{100 * tr['share_of_time_at_a_torque_limit']:.1f} %")
                for x, t in zip(cols, cells):
                    ax.text(x, y, t, fontsize=10.2, color=INK, va="bottom", transform=ax.transAxes)
                y -= 0.075
            y -= 0.02
        ax.plot([0, 1], [y + 0.055, y + 0.055], color=GRID, linewidth=0.8, transform=ax.transAxes, clip_on=False)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="name the result after a draft, e.g. draft3")
    ap.add_argument("--draw", action="store_true", help="only draw the figure again from the saved results")
    a = ap.parse_args()
    third = os.path.join(OUT, "capstan_strength_draft3.json")
    bare = os.path.join(OUT, "capstan_strength_draft4.json")            # the fourth draft (16:1), drawn beside the fifth in a lighter blue
    bare = json.load(open(bare, encoding="utf-8")) if os.path.exists(bare) and KM.KNEE_SPRING else None
    if a.draw:
        figure(json.load(open(os.path.join(OUT, "capstan_strength.json"), encoding="utf-8")), json.load(open(third, encoding="utf-8")), os.path.join(OUT, "capstan_strength.png"), bare)
        return
    rep = study(T.Twin("capstan"))
    if not a.tag:                                   # the drawn dog if its hand-rewound motors give four fifths of the torque Aaed Musa measured
        d = T.DRAWN
        weak = T.Twin("capstan", dict(d, name=d["name"] + ", four fifths of the measured torque", peak_Nm=0.8 * d["peak_Nm"], cont_Nm=0.8 * d["cont_Nm"]), KM.RATIO)
        s, tr = weak.standing(), weak.trot(0.0)
        rep["if_the_rewind_gives_four_fifths_of_the_torque"] = dict(
            peak_torque_Nm=[round(float(v), 1) for v in weak.limit[:3]], standing_share_of_peak=s["share_of_peak"][1:], standing_upright=s["upright"],
            with_5_kg=(lambda c: dict(upright=c["upright"], share_of_peak=c["share_of_peak"][1:]))(weak.standing(5.0)),
            trot_on_the_spot={k: tr[k] for k in ("upright", "rms_over_expected_continuous", "share_of_time_at_a_torque_limit")}, **limits(weak))
        print("weaker rewind", json.dumps(rep["if_the_rewind_gives_four_fifths_of_the_torque"]))
    v = KM.VARIANT                                  # each leg layout keeps its own results: *_knees_back is the main one, no suffix the mirrored one
    rep["knees"] = "back" if KM.KNEES_BACK else "front legs mirror the rear legs"
    name = "capstan_strength" + ("_" + a.tag if a.tag else "") + v + ".json"
    json.dump(rep, open(os.path.join(OUT, name), "w", encoding="utf-8"), indent=1)
    print("wrote", name)
    if not a.tag and os.path.exists(third):
        figure(rep, json.load(open(third, encoding="utf-8")), os.path.join(OUT, f"capstan_strength{v}.png"), bare)
        print(f"wrote capstan_strength{v}.png")


if __name__ == "__main__":
    main()
