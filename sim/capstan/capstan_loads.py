"""Every load-carrying part of the capstan dog checked by hand formulas, against the loads its own motors and the twin
put on it.

    .venv/Scripts/python cad/capstan_dog.py
    .venv/Scripts/python sim/capstan/capstan_twin.py
    .venv/Scripts/python sim/capstan/capstan_loads.py      # writes docs/chase-dog/capstan_loads.json and .png

What this is: beam, pin, bearing and buckling formulas on the sections as drawn (cad/capstan_dog.py), with the
forces that follow from each motor's peak torque and from the twin's cases. What it is not: a finite-element run or a
test. Printed parts are taken at 70 percent of a solid section (the fill the masses use). Strengths are assumptions,
stated below; nothing here has been printed or loaded.
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "cad"))
import capstan_dog as G  # noqa: E402
import capstan_study as CS  # noqa: E402

OUT = CS.OUT
FILL = 0.70                                         # printed sections carry this share of a solid one
PLA_PEAK, PLA_HELD = 30.0, 10.0                     # MPa: a short peak in the layers' plane; a load held for hours (creep)
PLA_SHEAR = 15.0
E_PLA, G_PLA = 3000.0, 1100.0
AL_YIELD, E_AL = 240.0, 69000.0                     # 6061-T6
PIN_YIELD, PIN_SHEAR, E_STEEL = 400.0, 230.0, 200000.0      # a plain steel dowel
C0 = {"30x42x7": 2900.0, "6x19x6": 950.0}           # N, static ratings of 61806 and 626 from memory of the catalogue: confirm before buying
MOTOR_BEARINGS = 300.0                              # N the motor's own bearings may carry sideways all the time: a guess, the maker gives no rating
NEED_PEAK, NEED_HELD = 2.0, 1.5                     # safety factors asked for


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


def round_bar(m, d):
    return 32.0 * m / (math.pi * d ** 3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dog = load(os.path.relpath(os.path.join(G.OUT, "summary.json"), ROOT))
    tw = load("docs/chase-dog/capstan_twin" + ("_knees_back" if G.KNEES_BACK else "") + ".json")["capstan"]
    cases, mass = tw["cases"], tw["measured"]["mass_kg"]
    W = mass * 9.81
    peak = {k: dog["joints"][k]["peak_Nm"] for k in ("collar", "hip", "knee")}
    cap = dog["capstan_check"]
    pre, tight = cap["hip"]["preload_N"], cap["hip"]["rope_tight_side_N"]
    pull = 2.0 * pre                                 # what the rope's two legs pull a drum and its sector together with, all the time
    hold = cases["standing"]["holding_torque_Nm"]
    # the knee's helper spring, if one is drawn: its pull is there all the time, most with the dog lying at its lowest crouch
    ks = dog.get("knee_spring")
    spring_Nm = ks["torque_Nm"]["standing"] if ks else 0.0
    spring_fold = ks["pull_N"]["folded"] if ks else 0.0
    # the largest foot force the leg motors can hold in the standing pose, and the largest sideways force abduction can.
    # The spring's torque at the knee comes off what the hip motor holds, so the weight asks hold + spring of the hip motor.
    foot = W / 4.0 * (peak["hip"] + spring_Nm) / (hold[1] + spring_Nm)
    reach = (G.HIP_STANDING + G.ZA) / 1000.0
    side = peak["collar"] / reach
    rod_mid = peak["knee"] / (G.R_CRANK / 1000.0)                       # rod at right angles to the crank
    rod_worst = rod_mid / math.sin(math.radians(30.0))                  # knee folded to either end of its travel
    knee_pin = math.hypot(rod_worst, foot) + spring_fold               # the spring pulls the shank against the knee pin; taken as adding straight on
    loads = dict(robot_weight_N=round(W, 1), standing_foot_force_N=round(W / 4, 1), foot_force_the_leg_motors_can_hold_N=round(foot),
                 sideways_foot_force_abduction_can_hold_N=round(side), rope_preload_N=pre, rope_tight_side_N=tight, rope_pull_on_each_drum_N=round(pull),
                 rod_force_at_knee_peak_N=dict(crank_square_to_rod=round(rod_mid), knee_at_either_end_of_travel=round(rod_worst)),
                 knee_pin_force_N=round(knee_pin), motor_peak_Nm=peak)
    rows, revised = [], []

    def row(part, check, value, allow, need, load_text, unit="MPa", note="", fix=""):
        sf = allow / value if value > 0 else 99.0
        rows.append(dict(part=part, check=check, load=load_text, value=round(value, 1), unit=unit, allowable=allow, safety_factor=round(sf, 2), asked=need,
                         ok=bool(sf >= need), note=note, fix=fix))

    v = lambda band: (band[0] + band[1]) / 2          # noqa: E731
    # ---- rope
    rope = G.ROPE
    row("rope at hip and knee, one 1 mm DM20", "tight side against the maker's breaking load", tight, rope["breaks_N"], 5.0, "motor peak plus preload", "N",
        "CARA 2.0 runs the same rope on the same motor and drum at this factor; 5 is what this study asked of the 2 mm rope",
        "pull a sample to breaking on this drum and anchor; if it does not hold, two ropes here as on abduction (each leg band about 10 mm wider, the body about 40)")
    if rope.get("makers_work_load_N"):
        row("rope at hip and knee, one 1 mm DM20", "tight side against the maker's own work load", tight, rope["makers_work_load_N"], 1.0, "motor peak plus preload", "N")
    ca = cap["collar"]
    if ca.get("ropes_side_by_side", 1) > 1:        # abduction on ropes side by side: each rope's own share, taken as shared evenly
        n_a = ca["ropes_side_by_side"]
        row(f"rope at abduction, {n_a} side by side", "each rope's tight side against the maker's breaking load", ca["rope_tight_side_N"], rope["breaks_N"], 5.0,
            "motor peak plus preload, shared evenly", "N", "even sharing is an assumption: each rope has its own tensioner and has to be set to the same pull")
        row(f"rope at abduction, {n_a} side by side", f"preload of each, held all the time, against {rope.get('held_share', 0.2) * 100:.0f} percent of its breaking load",
            ca["preload_N"], rope.get("held_share", 0.2) * rope["breaks_N"], 1.0, "preload", "N")
    else:                       # no work load is published: half the breaking load is taken as lost to the anchor's knot and the tight bend together
        row(f"rope, {rope['name']}", f"the same with half its strength taken as lost to a knot and the {G.SMALL_ROOT / G.ROPE_D:.1f} diameter bend",
            tight, 0.5 * rope["breaks_N"], 5.0, "motor peak plus preload", "N", "the half is an allowance, not a measurement: splice or clamp the ends and pull one to breaking")
    share = rope.get("held_share", 0.2)
    row("rope at hip and knee, one 1 mm DM20", f"preload, held all the time, against {share * 100:.0f} percent of its breaking load", pre, share * rope["breaks_N"], 1.0, "preload", "N",
        "DM20's creep figure is quoted at 20 percent; this fibre is SK99, which creeps more, and its maker gives no figure, so a tenth is allowed" if share < 0.2
        else "held above that share the rope creeps and the preload has to be taken up again")
    # ---- motor drums: a beam from the motor's face to the bearing in the outer plate, the rope's pull at its band
    span = G.V_FLANGE[1] - v(G.V_PLATE)
    for name, band in (("hip", G.V_BAND1), ("knee", G.V_BAND2)):
        a, b = G.V_FLANGE[1] - v(band), v(band) - v(G.V_PLATE)
        m = pull * a * b / span
        d_root = G.SMALL_ROOT
        d_pin = 2 * G.DRUM_PIN_R
        bare = round_bar(m, d_root)
        revised.append(dict(part=f"{name} motor drum", found=f"printed alone, the rope's constant {pull:.0f} N bends it to {bare:.1f} MPa at the grooves against {PLA_HELD:.0f} MPa "
                                 f"held (factor {PLA_HELD / bare:.2f}, asked {NEED_HELD}): it would creep and the rope go slack",
                            change=f"a {d_pin:.0f} mm steel dowel through the drum from the motor's flange to the outboard bearing; the print only carries the grooves"))
        row(f"{name} motor drum's steel pin", "bending, the pin taken alone", round_bar(m, d_pin), PIN_YIELD, NEED_PEAK, f"rope pull {pull:.0f} N", "MPa",
            f"sags {pull * a * a * b * b / (3 * E_STEEL * math.pi * d_pin ** 4 / 64 * span):.3f} mm")
        row(f"{name} drum's outboard bearing 6x19x6", "radial load against its static rating", pull * a / span, C0["6x19x6"], NEED_PEAK, "rope pull", "N")
        row(f"{name} motor's own bearings", "side load they carry all the time", pull * b / span, MOTOR_BEARINGS, 1.0, "rope pull", "N",
            "allowable is a guess: no radial rating is published for the TYI 5008", "measure the motor's bearings, or add a bearing at the flange")
    # ---- the abduction motor's drum: the same beam, from the motor's face to the bearing in the core's brace
    pull_a = cap["collar"].get("rope_pull_on_the_drum_N", pull)
    span_a = v(G.XC_BRACE) - G.XC_FLANGE[1]
    a, b = v(G.XC_BAND) - G.XC_FLANGE[1], v(G.XC_BRACE) - v(G.XC_BAND)
    m = pull_a * a * b / span_a
    row("abduction motor drum's steel pin", "bending, the pin taken alone", round_bar(m, 2 * G.DRUM_PIN_R), PIN_YIELD, NEED_PEAK, f"rope pull {pull_a:.0f} N", "MPa",
        f"sags {pull_a * a * a * b * b / (3 * E_STEEL * math.pi * (2 * G.DRUM_PIN_R) ** 4 / 64 * span_a):.3f} mm")
    row("abduction drum's outboard bearing 6x19x6", "radial load against its static rating", pull_a * a / span_a, C0["6x19x6"], NEED_PEAK, "rope pull", "N")
    row("abduction motor's own bearings", "side load they carry all the time", pull_a * b / span_a, MOTOR_BEARINGS, 1.0, "rope pull", "N",
        "allowable is a guess: no radial rating is published for the TYI 5008", "measure the motor's bearings, or add a bearing at the flange")
    # ---- the hip axis: the thigh's printed hub between the two plates, both sectors pulling on it, and the foot
    L = v(G.V_WALL) - v(G.V_PLATE)
    p1, a1 = pull, v(G.V_BAND2) - v(G.V_PLATE)                      # knee sector, through its two bearings
    p2, a2 = pull + foot, G.V_THIGH - v(G.V_PLATE)                  # hip sector and the leg, taken in one plane (they are 60 degrees apart)
    r_wall = (p1 * a1 + p2 * a2) / L
    r_out = p1 + p2 - r_wall
    row("thigh's hub on the hip axis, printed 30 mm", "bending between the plates", round_bar(r_wall * (L - a2), 2 * G.R_HUB) / FILL, PLA_PEAK, NEED_PEAK,
        f"both sectors' rope pull and a {foot:.0f} N foot")
    row("thigh's hub on the hip axis, printed 30 mm", "the part of that held all the time", round_bar((2 * pull * a1 / L) * (L - a2), 2 * G.R_HUB) / FILL, PLA_HELD, NEED_HELD,
        "rope pull alone")
    row("hip axis bearings 30x42x7", "radial load against the static rating", max(r_wall, r_out), C0["30x42x7"], NEED_PEAK, "rope pull and foot", "N")
    # ---- large drums (sectors): three spokes carry the drive force as beams built in at the hub and guided at the rim
    drive = peak["hip"] / ((G.R_LEG - G.LAND + G.ROPE_D / 2) / 1000.0)
    m = drive / 3.0 * (G.R_LEG - 10.0 - 24.0) / 2.0
    row("hip and knee sectors, printed", "spoke bending from the drive force", m / (G.T_WEB * 12.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK, f"{drive:.0f} N at the rim")
    row("hip and knee sectors, printed", "spokes in compression from the rope's pull, held", pull / (3 * 12.0 * G.T_WEB) / FILL, PLA_HELD, NEED_HELD, f"{pull:.0f} N")
    row("tensioner block, printed", "shear where it joins the rim, held", tight / (G.TENSIONER[0] * G.T_WEB) / FILL, PLA_HELD / 2, NEED_HELD, f"rope end {tight} N")
    # ---- thigh: 16 thick, 48 deep at the hip to 32 at the knee
    row("thigh beam, printed 16 x 48", "bending in the leg's plane at the hip", peak["hip"] * 1000 / (16.0 * 48.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK, "hip motor peak")
    m_side = side * G.HIP_STANDING + foot * (G.V_THIGH - G.V_SHANK)
    row("thigh beam, printed 16 x 48", "bending sideways at the hip", m_side / (48.0 * 16.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK,
        f"{side:.0f} N sideways at the foot, and the foot standing {G.V_THIGH - G.V_SHANK:.0f} mm outboard of the thigh")
    # ---- knee: a 10 mm pin through the thigh's end and a cheek outside the shank
    cheek_at = G.V_THIGH - (G.V_SHANK - 9.0 - G.CHEEK_T / 2)        # from the thigh's plane
    shank_at = G.V_THIGH - G.V_SHANK
    r_cheek = knee_pin * shank_at / cheek_at
    row("knee pin, steel 10 mm", "bending between thigh and cheek", round_bar(knee_pin * shank_at * (cheek_at - shank_at) / cheek_at, 10.0), PIN_YIELD, NEED_PEAK,
        f"{knee_pin:.0f} N: rod force at the worst knee angle with the foot force" + (" and the spring's pull" if ks else ""))
    row("thigh's cheek at the knee, printed", "bearing under the pin", r_cheek / (G.CHEEK_T * 10.0) / FILL, PLA_PEAK, NEED_PEAK, f"{r_cheek:.0f} N of the pin's load")
    arm = cheek_at - 8.0
    z_bridge = 2 * G.BRIDGE_R * (18.0 + 2 * G.BRIDGE_R) ** 2 / 6.0
    row("bridge from the thigh to its cheek, printed", "bending, load along the leg", r_cheek * arm / z_bridge / FILL, PLA_PEAK, NEED_PEAK, f"{r_cheek:.0f} N on a {arm:.0f} mm arm",
        "MPa", "at the knee's ends of travel with the knee motor at its peak; half that with the crank square to the rod")
    row("shank at the knee, printed 16", "bearing under the pin", knee_pin / (16.0 * 10.0) / FILL, PLA_PEAK, NEED_PEAK, f"{knee_pin:.0f} N")
    # ---- rod and its two pins
    d = 2 * G.ROD_PIN_R
    for label, f in (("crank square to the rod", rod_mid), ("knee at either end of its travel", rod_worst)):
        row("rod, 6 x 12 aluminium flat", f"buckling ({label})", f, math.pi ** 2 * E_AL * (12.0 * 6.0 ** 3 / 12.0) / G.L_THIGH ** 2, NEED_PEAK, "knee motor peak", "N")
        row(f"rod pins, steel {d:.0f} mm", f"shear ({label})", f / (math.pi * d * d / 4), PIN_SHEAR, NEED_PEAK, "knee motor peak")
        row("rod's eye, aluminium", f"bearing under the pin ({label})", f / (6.0 * d), AL_YIELD, NEED_PEAK, "knee motor peak")
        db = 2 * G.BUSH_R
        row(f"shank's boss, printed, round a {db:.0f} mm steel bush", f"bearing under the bush ({label})", f / (G.BUSH_L * db) / FILL, PLA_PEAK, NEED_PEAK, "knee motor peak")
        row(f"crank lug on the knee sector, printed, round a {db:.0f} mm steel bush", f"bearing under the bush ({label})", f / (G.BUSH_L * db) / FILL, PLA_PEAK, NEED_PEAK,
            "knee motor peak")
        if f == rod_worst:
            revised.append(dict(part="shank's boss and crank lug at the rod's pins",
                                found=f"with the 8 mm pin straight in the print, {f:.0f} N at the knee's ends of travel bears at {f / (G.BUSH_L * d) / FILL:.1f} and "
                                      f"{f / (G.BUSH_L * d) / FILL:.1f} MPa against {PLA_PEAK:.0f} (factors {PLA_PEAK / (f / (G.BUSH_L * d) / FILL):.2f} and "
                                      f"{PLA_PEAK / (f / (G.BUSH_L * d) / FILL):.2f}, asked {NEED_PEAK})",
                                change=f"a {db:.0f} mm steel bush round each pin"))
    # ---- shank
    depth = 32.0 - 10.0 * G.R_CRANK / (G.L_CALF - 32.0)
    row("shank beam, printed 16 thick", "bending in the leg's plane at the rod pin", peak["knee"] * 1000 * (1 - G.R_CRANK / G.L_CALF) / (16.0 * depth ** 2 / 6.0) / FILL,
        PLA_PEAK, NEED_PEAK, "knee motor peak")
    row("shank beam, printed 16 thick", "bending sideways at the knee", side * G.L_CALF / (depth * 16.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK, f"{side:.0f} N sideways at the foot")
    # ---- the knee's helper spring: spring, cord, heel, fork, anchor, and what its pull does to the shank and the knee
    if ks:
        sp = G.SPRING
        f_stand, f_low, f_fold = ks["pull_N"]["standing"], ks["pull_N"]["crouched"], ks["pull_N"]["folded"]
        r_cam, cd = sp["cam_radius_mm"], sp["cord_mm"]
        loads["knee_spring_pull_N"] = dict(standing=f_stand, lying_at_the_lowest_crouch=f_low, knee_folded_to_its_stop=f_fold)
        name = f"knee spring, {sp['wire_mm']:g} mm wire, {sp['outside_mm']:g} mm outside"
        row(name, "shear stress in the coils, knee folded to its stop", ks["stress_folded_MPa"], sp["stress_allowed_MPa"], 1.0, f"{f_fold:.0f} N", "MPa",
            "the allowable is already 45 percent of music wire's strength; the hooks are weaker than the coils and are not checked",
            "ends with threaded plugs or swivel eyes instead of bent hooks")
        row("spring cord, 3 mm Dyneema", "pull against the maker's breaking load", f_fold, sp["cord_breaks_N"], 5.0, "knee folded", "N")
        row("spring cord, 3 mm Dyneema", "pull held lying down, against the 20 percent share its creep figure is quoted at", f_low, 0.2 * sp["cord_breaks_N"], 1.0, "lowest crouch", "N")
        row("spring cord, 3 mm Dyneema", "the heel's diameter against seven cord diameters (what the motor drums give their rope)", 7.0 * cd, 2 * r_cam - cd, 1.0, "bend round the heel", "mm")
        row("shank's heel, printed", "pressure under the cord, held lying down", f_low / ((r_cam - cd / 2) * cd) / FILL, PLA_HELD, NEED_HELD, f"{f_low:.0f} N on a {cd:g} mm cord")
        t_cheek = 8.0 - sp["wire_mm"] / 2 - 1.0
        row("fork for the spring's lower hook, printed", "bearing under the 8 mm pin, held lying down", f_low / 2 / (2 * G.SPRING_PIN_R * t_cheek) / FILL, PLA_HELD, NEED_HELD,
            f"{f_low / 2:.0f} N on each cheek")
        arm_f = abs(G.SPRING_PIN[0]) - (16.0 - 5.0 * abs(G.SPRING_PIN[1]) / (G.L_CALF - 32.0))
        row("fork for the spring's lower hook, printed", "bending where it joins the shank, held lying down", 6 * f_low * arm_f / (2 * t_cheek * 35.0 ** 2) / FILL, PLA_HELD, NEED_HELD,
            f"{f_low:.0f} N on a {arm_f:.0f} mm arm")
        row("cord's pin in the thigh's bridge, steel 6 mm", "bearing in the print either side of the slot, held lying down", f_low / (2 * G.CORD_PIN_R * 20.0) / FILL, PLA_HELD, NEED_HELD,
            f"{f_low:.0f} N")
        span, a_c = cheek_at, cheek_at - shank_at
        row("bridge from the thigh to its cheek, printed", "bending from the spring's cord, held lying down", f_low * a_c * (span - a_c) / span / z_bridge / FILL, PLA_HELD, NEED_HELD,
            f"{f_low:.0f} N in the shank's plane")
        off, deep = r_cam - (r_cam - abs(G.SPRING_PIN[0])) * 120.0 / abs(G.SPRING_PIN[1]), 32.0 - 10.0 * 120.0 / (G.L_CALF - 32.0)
        row("shank beam, printed 16 thick", "bending in the leg's plane from the spring behind it, held lying down", f_low * off / (16.0 * deep ** 2 / 6.0) / FILL, PLA_HELD, NEED_HELD,
            f"{f_low:.0f} N on a line {off:.0f} mm behind the shank's middle", "MPa", "standing it is under half of this; a dog parked for days should be parked standing on a block or with the cords unhooked")
        row("shank at the knee, printed 16", "bearing under the pin from the spring alone, held lying down", f_low / (16.0 * 10.0) / FILL, PLA_HELD, NEED_HELD, f"{f_low:.0f} N")
        row("thigh's cheek at the knee, printed", "bearing under the pin from the spring alone, held lying down", f_low * shank_at / cheek_at / (G.CHEEK_T * 10.0) / FILL, PLA_HELD, NEED_HELD,
            f"{f_low * shank_at / cheek_at:.0f} N of the pin's load")
        revised.append(dict(part="knee spring's position",
                            found="drawn first on the shank's inboard face, 20 mm from the shank's plane, its pull bent the shank sideways and pried the knee pin in its bore: "
                                  "about 13 MPa held in the shank against 10, lying down",
                            change="the spring moved into the shank's own plane, behind the shank, its cord over a heel on the shank's knee end to a steel pin in the thigh's bridge"))
    # ---- abduction: the carriage's printed hub carries the sector's torque and the rope's pull between two bearings
    row("carriage hub (abduction axis), printed 30 mm", "torsion", 16.0 * peak["collar"] * 1000 / (math.pi * (2 * G.R_HUB) ** 3) / FILL, PLA_SHEAR, NEED_PEAK, "abduction motor peak")
    xs, xa, xb = v(G.XC_BAND), v(G.XC_WALL), v(G.XC_BRACE)
    row("carriage hub (abduction axis), printed 30 mm", "bending between the core's two bearings, held", round_bar(pull_a * (xs - xa) * (xb - xs) / (xb - xa), 2 * G.R_HUB) / FILL,
        PLA_HELD, NEED_HELD, f"rope pull {pull_a:.0f} N")
    row("abduction axis bearings 30x42x7", "radial load against the static rating", pull_a + foot, C0["30x42x7"], NEED_PEAK, "rope pull and a whole foot force on one bearing", "N")
    # ---- the spine: a box beam from the core to each end plate. Half of each leg's load reaches the end plate.
    b, h, t = 2 * G.BAY["half"], G.BAY["z1"] - G.BAY["z0"], G.BAY["t"]
    lever = G.X_ENDP[0] - G.XC_BRACE[1]
    inertia = (b * h ** 3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12.0
    row("spine box beam, printed", "bending at the core, both feet of one end loaded", foot * lever * (h / 2) / inertia / FILL, PLA_PEAK, NEED_PEAK,
        f"{foot:.0f} N at the end plate on a {lever:.0f} mm arm")
    torque = foot / 2 * G.YA
    enclosed = (b - t) * (h - t)
    row("spine box beam, printed", "shear from twist, one foot of a diagonal pair loaded", torque / (2 * enclosed * t) / FILL, PLA_SHEAR, NEED_PEAK,
        f"{torque / 1000:.1f} N.m about the spine", "MPa",
        f"twists {math.degrees(torque * lever * 2 * (b + h - 2 * t) / (4 * enclosed ** 2 * G_PLA * t * FILL)):.2f} deg; the box has to be closed for this: open on top it twists by tens of degrees")
    # ---- the arm's seat at the front of the back: a printed tub, open underneath, standing on the front beam. The arm's own weight and
    # servo torque are small beside a knock on the outstretched hand, so that is the case taken.
    seat = dog["layout"].get("arm_seat")
    if seat:
        knock, out = 50.0, 400.0                                        # N on the hand, mm from the seat with the arm stretched level
        bx, by, tw_ = seat["to_mm"] - seat["from_mm"], 2 * seat["half_mm"], 6.0
        i_seat = min((by * bx ** 3 - (by - 2 * tw_) * (bx - 2 * tw_) ** 3) / 12.0, (bx * by ** 3 - (bx - 2 * tw_) * (by - 2 * tw_) ** 3) / 12.0)
        row("arm seat at the front of the back, printed tub", "bending at its foot, a knock on the outstretched hand", knock * out * (max(bx, by) / 2) / i_seat / FILL, PLA_PEAK, NEED_PEAK,
            f"{knock:.0f} N on the hand {out:.0f} mm out", "MPa",
            f"its screws to the beam and the arm's own four screws are not drawn; on a 60 mm pattern this knock asks about {knock * out / 60.0 / 2:.0f} N of each of two")
    # ---- what the twin says about the motors themselves
    motors = []
    cont = tw["expected_continuous_torque_Nm"]
    for name, key in (("standing", "standing"), ("standing with its own weight again", "with_its_own_weight_again")):
        c = cases[key]
        motors.append(dict(case=name, hip_motor_Nm=c["holding_torque_Nm"][1], knee_motor_Nm=c["holding_torque_Nm"][2], abduction_Nm=c["holding_torque_Nm"][0],
                           hip_motor_over_continuous=round(c["holding_torque_Nm"][1] / cont["hip"], 2)))
    for name, key in (("trot on the spot (open loop)", "trot_on_the_spot"), ("side step trot, 8 deg (open loop)", "side_step_trot")):
        if key in cases:
            c = cases[key]
            motors.append(dict(case=name, rms_Nm=c["rms_torque_Nm"], rms_over_continuous=c["rms_over_expected_continuous"], peak_Nm=c["peak_torque_Nm"],
                               share_of_time_at_a_limit=c["share_of_time_at_a_torque_limit"], upright=c["upright"]))
    revised += [
        dict(part="rod pins, rod eyes, knee fork's cheek and bridge", found="below a factor of 2 with the knee motor at its peak and the knee at either end of its travel, "
             "where the rod works on half its lever", change="8 mm pins, 20 mm eyes, a 10 mm cheek and an 18 mm bridge"),
        dict(part="spine", found="drawn as a trough open on top it had almost no stiffness in twist, and a trot loads it in twist every step",
             change="a closed box, open only at its two ends for the cables; the back's skin sits over it"),
    ]
    failing = [r for r in rows if not r["ok"]]
    rep = dict(method="hand formulas on the sections as drawn; printed parts at 70 percent of solid; not a finite-element run and not a test",
               assumed=dict(pla_peak_MPa=PLA_PEAK, pla_held_MPa=PLA_HELD, pla_shear_MPa=PLA_SHEAR, aluminium_yield_MPa=AL_YIELD, steel_pin_yield_MPa=PIN_YIELD,
                            bearing_static_ratings_N=C0, fill=FILL, safety_factor_asked=dict(peak=NEED_PEAK, held=NEED_HELD)),
               loads=loads, checks=rows, passing=len(rows) - len(failing), failing=[f"{r['part']}: {r['check']}" for r in failing],
               revised_after_the_first_pass=revised, motors=motors)
    json.dump(rep, open(os.path.join(OUT, "capstan_loads.json"), "w", encoding="utf-8"), indent=1)
    figure(rep, os.path.join(OUT, "capstan_loads.png"))
    print(json.dumps(loads))
    for r in rows:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['safety_factor']:6.2f} (asked {r['asked']})  {r['part']:44s} {r['check']:62s} {r['value']:8.1f} {r['unit']} of {r['allowable']}")
    print(f"{rep['passing']} of {len(rows)} pass")
    for r in revised:
        print("   revised:", r["part"], "|", r["found"], "->", r["change"])
    for mrow in motors:
        print("  ", mrow)
    print("wrote capstan_loads.json and capstan_loads.png")


def figure(rep, path):
    INK, INK2, GRID, ACCENT, BAD = CS.INK, CS.INK2, CS.GRID, CS.ACCENT, "#c0392b"
    rows = rep["checks"]
    n = len(rows)
    fig = plt.figure(figsize=(21.5, 0.34 * n + 3.0), dpi=120)
    fig.suptitle("Capstan dog, fifth draft (21:1 hip and knee): every load-carrying part against its load (hand formulas, nothing printed or tested)", x=0.02, y=0.985, ha="left",
                 fontsize=15, color=INK, fontweight="bold")
    ax = fig.add_axes([0.385, 0.09, 0.25, 0.83])
    top = 10.0
    for i, r in enumerate(rows):
        sf = min(r["safety_factor"], top)
        ax.barh(i, sf, height=0.62, color=ACCENT if r["ok"] else BAD)
        ax.plot([r["asked"], r["asked"]], [i - 0.42, i + 0.42], color=INK, linewidth=1.4)
        ax.text((sf if r["ok"] or sf > r["asked"] else r["asked"]) + 0.12, i, f"{r['safety_factor']:.1f}" + ("+" if r["safety_factor"] > top else "") + ("" if r["ok"] else f"   below the {r['asked']:g} asked"), va="center", fontsize=9,
                color=INK if r["ok"] else BAD, fontweight="normal" if r["ok"] else "bold")
        ax.text(-0.02, i, f"{r['part']}:  {r['check']}", va="center", ha="right", fontsize=8.8, color=INK, transform=ax.get_yaxis_transform())
        ax.text(1.20, i, f"{r['value']:,.1f} {r['unit']} of {r['allowable']:,.0f}   ({r['load']})", va="center", ha="left", fontsize=8.2, color=INK2, transform=ax.get_yaxis_transform(),
                clip_on=False)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_xlim(0, top + 1.2)
    ax.set_yticks([])
    ax.set_xlabel("safety factor: strength over load (black tick: the factor asked for, 2 on a peak, 1.5 on a load held all the time)", fontsize=9.5, color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", labelsize=9, colors=INK2)
    a = rep["assumed"]
    fig.text(0.02, 0.012, f"Assumed: printed PLA {a['pla_peak_MPa']:.0f} MPa on a peak, {a['pla_held_MPa']:.0f} MPa held (creep), sections at {a['fill'] * 100:.0f} percent of solid; "
                          f"6061 aluminium {a['aluminium_yield_MPa']:.0f} MPa; steel pins {a['steel_pin_yield_MPa']:.0f} MPa; bearing ratings from memory of the catalogue. "
                          "\n" f"{rep['passing']} of {n} checks pass." + ("  Below what is asked: " + "; ".join(rep["failing"]) + "." if rep["failing"] else ""), fontsize=9.5, color=INK2, linespacing=1.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
