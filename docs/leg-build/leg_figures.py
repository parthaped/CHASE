"""Drawings for the leg build guide, all to scale from the dog as it is drawn (cad/capstan_dog.py) and the rope plan
(rope_plan.py). Line drawings only: the rope's path, the motor drum, the stack of parts across a carriage, the knee's
helper spring, and the winding scheme of the motor.

    .venv/Scripts/python docs/leg-build/leg_figures.py
"""
import math, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon as MPoly, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rope_plan as RP  # noqa: E402

G = RP.G
IMG = os.path.join(HERE, "img")
INK, INK2, GRID = "#2B2E33", "#5A5E66", "#C9CCD1"
PART, PART2, SAND = "#D9DCE0", "#B9BEC6", "#E3C28F"
ROPE = "#1B6FD0"                                       # the rope, in every drawing
PHASE = dict(A="#1B6FD0", B="#B8741A", C="#2B2E33")
plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["font.size"] = 10.5


def poly(ax, shape, **kw):
    for g in getattr(shape, "geoms", [shape]):
        ax.add_patch(MPoly(np.asarray(g.exterior.coords), closed=True, **kw))


def note(ax, text, xy, xytext, ha="left", va="center", color=INK, size=10.5, weight="normal"):
    ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=size, color=color, fontweight=weight,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9, shrinkA=2, shrinkB=1))


def head(fig, title, sub, y=0.955, dy=0.04):
    """the picture's title and, under it, a line or two on what it shows"""
    import textwrap
    fig.text(0.012, y, title, fontsize=15.5, fontweight="bold", color=INK)
    fig.text(0.012, y - dy, textwrap.fill(sub, int(fig.get_figwidth() * 12.5)), fontsize=10.5, color=INK2, va="top", linespacing=1.35)


def lab(ax, text, xy, frac, ha="left", va="top", color=INK, weight="normal", size=10.5):
    """a label at a place given as a fraction of the panel, with a leader to a point of the drawing"""
    ax.annotate(text, xy=xy, xytext=frac, textcoords="axes fraction", ha=ha, va=va, fontsize=size, color=color, fontweight=weight,
                linespacing=1.25, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9, shrinkA=3, shrinkB=1))


def arc(r, a0, a1, c=(0.0, 0.0), n=120):
    """points on a circle; angles in degrees from straight up towards the right"""
    a = np.radians(np.linspace(a0, a1, n))
    return c[0] + r * np.sin(a), c[1] + r * np.cos(a)


def rope_path(ax, p, turn=0.0, labels=True):
    """One joint's two drums and its rope, seen along the joint's axis, motor straight above the joint's axis.
    turn: how far the sector has turned from the middle of its travel, degrees."""
    R, r, c = p["rope_centre_radius_sector_mm"], p["rope_centre_radius_motor_drum_mm"], p["centre_distance_mm"]
    al, half = p["tangent_point_from_line_of_centres_deg"], p["rim_arc_deg"] / 2
    land = R - G.ROPE_D / 2 + G.LAND
    a0, a1 = -half + turn, half + turn
    rim, web = G.drum_sector(land, a0, a1)
    poly(ax, web, facecolor=PART, edgecolor=INK2, lw=0.8)
    poly(ax, rim, facecolor=PART2, edgecolor=INK, lw=0.9)
    poly(ax, G.tensioner_blocks(land, a0, a1, length=G.TENSIONER_COLLAR if p["joint"] == "collar" else None), facecolor=SAND, edgecolor=INK, lw=0.9)
    ax.add_patch(Circle((0, 0), 15.0, facecolor="white", edgecolor=INK, lw=0.9))
    ax.plot([0], [0], marker="+", color=INK, ms=8)
    ax.add_patch(Circle((0, c), G.R_MOTOR, facecolor="none", edgecolor=INK2, lw=0.9, ls=(0, (4, 3))))
    ax.add_patch(Circle((0, c), G.R_PIN, facecolor=PART, edgecolor=INK, lw=0.9))
    ax.add_patch(Circle((0, c), G.DRUM_PIN_R, facecolor=INK2, edgecolor=INK, lw=0.6))
    # the rope: on the rim from each end to its tangent point, across to the far side of the motor drum, round it
    ends = []
    for s in (-1, 1):
        end = s * half + turn                                   # this end of the rim
        tan = s * al                                            # where this side's rope leaves the rim
        on = (end - tan) * s > 0                                # is there rim under the rope on this side?
        P = (R * math.sin(math.radians(tan)), R * math.cos(math.radians(tan)))
        Q = (-s * r * math.sin(math.radians(al)), c - r * math.cos(math.radians(al)))
        if on:
            x, y = arc(R, tan, end)
            ax.plot(x, y, color=ROPE, lw=2.2, solid_capstyle="round")
            ax.plot([P[0], Q[0]], [P[1], Q[1]], color=ROPE, lw=2.2, solid_capstyle="round")
        else:                                                   # the rim ends before the tangent point: the rope leaves from the rim's end
            E = (R * math.sin(math.radians(end)), R * math.cos(math.radians(end)))
            ax.plot([E[0], Q[0]], [E[1], Q[1]], color=ROPE, lw=2.2, solid_capstyle="round")
        # from the rim's end round to the tensioner block inside the rim
        e = math.radians(end)
        E = (R * math.sin(e), R * math.cos(e))
        Ti = ((land - 15.0) * math.sin(e - s * math.radians(9.0)), (land - 15.0) * math.cos(e - s * math.radians(9.0)))
        ax.plot([E[0], (land - 12.0) * math.sin(e + s * 0.02), Ti[0]], [E[1], (land - 12.0) * math.cos(e + s * 0.02), Ti[1]], color=ROPE, lw=1.6, ls=(0, (1.5, 1.5)))
        ends.append((s, end, P, Q, E, Ti, on))
    x, y = arc(r, 0, 360, (0, c))
    ax.plot(x, y, color=ROPE, lw=2.2)
    return ends


def fig_rope(name, fn, title):
    p = RP.PLANS[name]
    R, r, c = p["rope_centre_radius_sector_mm"], p["rope_centre_radius_motor_drum_mm"], p["centre_distance_mm"]
    al = p["tangent_point_from_line_of_centres_deg"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.3), dpi=170)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.01, wspace=0.03)
    half_t = p["travel_deg"] / 2
    for ax, turn, head_ in ((axes[0], 0.0, "Middle of the joint's travel"), (axes[1], half_t, f"End of travel (sector turned {half_t:g}°)")):
        ends = rope_path(ax, p, turn)
        ax.set_aspect("equal")
        ax.axis("off")
        w = R + 50
        ax.set_xlim(-w - 20, w + 20)
        ax.set_ylim(-0.75 * R, c + G.R_MOTOR + 16)
        ax.set_title(head_, fontsize=12.5, color=INK, loc="left", pad=6, fontweight="bold")
        ax.plot([0, 0], [0, c], color=INK2, lw=0.7, ls=(0, (6, 3, 1, 3)))
        k = 0.7071 * G.R_MOTOR
        if turn == 0.0:
            (s0, e0, P0, Q0, E0, T0, on0), (s1, e1, P1, Q1, E1, T1, on1) = ends
            lab(ax, f"motor, {2 * G.R_MOTOR:g} mm across\n(dashed)", (-k, c + k), (0.02, 0.98))
            lab(ax, f"the rope leaves the rim\n{al:.1f}° from the line\nof centres", P0, (0.02, 0.80))
            lab(ax, f"motor drum: {p['turns_on_motor_drum']:g} turns\nof rope ({p['on_motor_drum_mm']:g} mm)", (3.5, c + 3.5), (0.68, 0.98))
            lab(ax, f"free between the\ndrums: {p['free_span_mm']:g} mm\non each side", ((P1[0] + Q1[0]) / 2, (P1[1] + Q1[1]) / 2), (0.73, 0.80))
            a_mid = math.radians((p["rim_arc_deg"] / 2 + al) / 2 + 8)
            lab(ax, f"{p['on_rim_each_side_mid_travel_mm']:g} mm\non the rim,\neach side", (R * math.sin(a_mid), R * math.cos(a_mid)), (0.84, 0.56))
            lab(ax, "tensioner block: the\nrope's end goes round\nthe rim's end to it", T1, (0.64, 0.16))
            ax.text(0, -31, "joint axis", ha="center", va="top", fontsize=9.5, color=INK2)
            # the crossing at the motor drum, enlarged
            ins = ax.inset_axes([0.0, 0.0, 0.30, 0.31])
            ins.add_patch(Circle((0, 0), R - G.ROPE_D / 2 + G.LAND, facecolor=PART2, edgecolor=INK, lw=0.9))
            ins.add_patch(Circle((0, c), G.R_PIN, facecolor=PART, edgecolor=INK, lw=0.9))
            ins.add_patch(Circle((0, c), G.DRUM_PIN_R, facecolor=INK2, edgecolor=INK, lw=0.6))
            for s_, e_, P, Q, E, T, on in ends:
                x, y = arc(R, s_ * al, s_ * (al + 25))
                ins.plot(x, y, color=ROPE, lw=2.4)
                ins.plot([P[0], Q[0]], [P[1], Q[1]], color=ROPE, lw=2.4)
            x, y = arc(r, 0, 360, (0, c))
            ins.plot(x, y, color=ROPE, lw=2.4)
            ins.set_xlim(-21, 21)
            ins.set_ylim(c - 20, c + 20)
            ins.set_aspect("equal")
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_color(GRID)
            ins.text(0.03, 0.97, f"at the motor drum, \nenlarged: {G.GAP:g} mm gap", transform=ins.transAxes, fontsize=8.6, color=INK2, va="top")
        else:
            s_, e_, P, Q, E, T, on = ends[0]
            left = p["rim_left_under_rope_at_end_of_travel_mm"]
            if on:
                lab(ax, f"short side: {left:g} mm of rim\nstill under the rope", ((P[0] + E[0]) / 2, (P[1] + E[1]) / 2), (0.02, 0.98))
            else:
                lab(ax, f"the rim ends {-p['rim_left_under_rope_at_end_of_travel_deg']:.1f}° ({-left:g} mm)\nbefore the rope's tangent\npoint: the rope runs off\nthe rim's end", E, (0.02, 0.98), color="#9A1B1B", weight="bold")
            s_, e_, P, Q, E, T, on = ends[1]
            a_mid = math.radians((e_ + al) / 2)
            long_mm = math.radians(e_ - al) * R
            lab(ax, f"long side: {long_mm:.0f} mm\non the rim", (R * math.sin(a_mid), R * math.cos(a_mid)), (0.72, 0.98))
    head(fig, title, f"To scale, seen along the joint's axis. Blue: the rope's centre line. Sector {R:g} mm and motor drum {r:g} mm to the rope's centre: {p['ratio']:g} to 1. "
         "Sand: the two tensioner blocks, shown here as plain blocks; section 4.6 shows what is inside them. The dotted line is the rope's tail to its tensioner.", y=0.955, dy=0.035)
    fig.savefig(os.path.join(IMG, fn), facecolor="white")
    plt.close(fig)
    print(fn)


def fig_drum(fn):
    """A leg motor's drum from the side, with the rope's turns where they sit at the two ends of the joint's travel."""
    p = RP.PLANS["hip"]
    pitch, n_cut, held = p["groove_pitch_mm"], p["groove_turns_to_cut_on_motor_drum"], p["turns_on_motor_drum"]
    walk = p["rope_walks_along_drum_mm"]
    root, land, d = G.SMALL_ROOT / 2, G.R_PIN, G.ROPE_D
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), dpi=170)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, hspace=0.04)
    x0 = 0.5                                                # the groove starts half a millimetre from the flange
    end = 2 * G.L_BAND + 1.0
    for ax, shift, head_ in ((axes[0], 0.0, "one end of\nthe joint's\ntravel"), (axes[1], walk, "the other\nend of the\ntravel")):
        ax.add_patch(Rectangle((-G.T_FLANGE - 14, -G.R_MOTOR), 14, 2 * G.R_MOTOR, facecolor=PART, edgecolor=INK, lw=0.9))
        ax.text(-G.T_FLANGE - 7, 0, "motor", ha="center", va="center", rotation=90, fontsize=10, color=INK)
        ax.add_patch(Rectangle((-G.T_FLANGE, -G.R_FLANGE), G.T_FLANGE, 2 * G.R_FLANGE, facecolor=PART2, edgecolor=INK, lw=0.9))
        ax.add_patch(Rectangle((0, -land), end, 2 * land, facecolor=PART2, edgecolor=INK, lw=0.9))
        xs = np.arange(0, n_cut + 0.01, 1.0) * pitch + x0 + d / 2
        for x in xs:                                        # the groove, cut through on both sides of the drum
            for sgn in (1, -1):
                ax.add_patch(Circle((x + (0 if sgn > 0 else pitch / 2), sgn * (root + d / 2)), d / 2 + 0.08, facecolor="white", edgecolor=INK2, lw=0.5))
        k0 = shift / pitch
        for k in np.arange(0, held + 0.01, 1.0):
            for sgn in (1, -1):
                x = (k0 + k) * pitch + x0 + d / 2 + (0 if sgn > 0 else pitch / 2)
                if sgn < 0 and k > held - 0.6:
                    continue
                ax.add_patch(Circle((x, sgn * (root + d / 2)), d / 2, facecolor=ROPE, edgecolor="none"))
        xa, xb = k0 * pitch + x0 + d / 2, (k0 + held) * pitch + x0 + d / 2
        ax.plot([xa, xa - 2.0], [root + d / 2, 21], color=ROPE, lw=2.0)
        ax.plot([xb, xb + 2.0], [root + d / 2, 21], color=ROPE, lw=2.0)
        ax.text((xa + xb) / 2, 22.5, "to the sector's rim", ha="center", va="bottom", fontsize=9.5, color=ROPE)
        ax.add_patch(Rectangle((end, -G.R_PB), G.T_PLATE + 1.0, 2 * G.R_PB, facecolor=INK2, edgecolor=INK, lw=0.8))
        ax.add_patch(Rectangle((end + 1.0, G.R_PB), G.T_PLATE, G.R_PBO - G.R_PB, facecolor=SAND, edgecolor=INK, lw=0.8))
        ax.add_patch(Rectangle((end + 1.0, -G.R_PBO), G.T_PLATE, G.R_PBO - G.R_PB, facecolor=SAND, edgecolor=INK, lw=0.8))
        ax.plot([-G.T_FLANGE, end + G.T_PLATE + 1], [0, 0], color=INK2, lw=0.7, ls=(0, (6, 3, 1, 3)))
        ax.text(-60, 0, head_, ha="left", va="center", fontsize=12, fontweight="bold", color=INK, linespacing=1.25)
        ax.set_xlim(-62, end + 66)
        ax.set_ylim(-28, 27)
        ax.set_aspect("equal")
        ax.axis("off")
    ax = axes[0]
    note(ax, "drum's flange, on the\nmotor's bell", (-G.T_FLANGE / 2, -G.R_FLANGE + 2), (3, -22), ha="left")
    note(ax, "6 x 19 x 6 bearing\nin the outer plate", (end + 4.5, -G.R_PBO + 1), (end + 12, -18), ha="left")
    note(ax, "6 mm steel pin through\nthe drum's whole length", (end + 5, 0), (end + 12, 6), ha="left")
    ax.text(end + 12, 22, f"{held:g} turns of rope stay on the drum.", ha="left", va="center", fontsize=10.5, color=INK)
    ax = axes[1]
    note(ax, f"groove, {pitch:g} mm pitch: the rope\nuses {p['motor_turns_over_travel'] + held:.0f} turns over the travel;\nhalf a spare turn at each end", (10, -land - 0.5), (3, -22), ha="left")
    note(ax, "this half is under the knee's sector\non a hip motor: plain, no rope", (G.L_BAND + 16, -land), (G.L_BAND + 20, -22), ha="left")
    ax.text(end + 12, 14, f"The turns have walked {walk:g} mm\nalong the drum, and the joint\nhas gone through its whole travel\n({p['motor_turns_over_travel']:g} turns of the motor).", ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.3)
    head(fig, "A leg motor's drum, and where the rope's turns sit on it",
         f"To scale, cut along the motor's axis; hip motor shown (on a knee motor the groove is in the outer half of the drum instead). Groove {G.SMALL_ROOT:g} mm across at its root, "
         f"rope {d:g} mm in a groove {G.GROOVE_W:g} mm wide, {pitch - G.GROOVE_W:.2f} mm of print between turns. A raised lip closes each end of the groove.", y=0.955, dy=0.035)
    fig.savefig(os.path.join(IMG, fn), facecolor="white")
    plt.close(fig)
    print(fn)


def fig_stack(fn):
    """What sits where across a carriage, outer face on the left: on the hip axis and on a motor's axis. Half sections."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 10.4), dpi=170, gridspec_kw=dict(height_ratios=[G.R_LEG + 46, 96]))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.895, bottom=0.01, hspace=0.06)
    V = G
    R = G.R_LEG
    b2, b1 = V.V_BAND2, V.V_BAND1
    mid2 = (b2[0] + b2[1]) / 2
    X0, X1, COL = -34.0, 252.0, 156.0

    def rect(ax, v, r0, r1, colour, lw=0.9):
        ax.add_patch(Rectangle((v[0], r0), v[1] - v[0], r1 - r0, facecolor=colour, edgecolor=INK, lw=lw))

    def col(ax, text, xy, y):
        note(ax, text, xy, (COL, y), ha="left")

    ax = axes[0]
    rect(ax, (0, V.V_WALL[1]), 0, G.R_HUB, PART)                                    # the thigh's hub, right across
    rect(ax, V.V_PLATE, G.R_BRG, G.R_BOSS + 14, PART2)
    rect(ax, V.V_PLATE, G.R_HUB, G.R_BRG, SAND)
    rect(ax, V.V_WALL, G.R_BRG, G.R_BOSS + 14, PART2)
    rect(ax, V.V_WALL, G.R_HUB, G.R_BRG, SAND)
    rect(ax, (b2[0] + 0.5, b2[1] - 0.5), R - 10, R, PART2)                          # knee sector: rim, web, hub on two bearings
    rect(ax, (mid2 - G.T_WEB / 2, mid2 + G.T_WEB / 2), 25.0, R - 10, PART)
    rect(ax, (b2[0] + 0.5, b2[1] - 0.5), G.R_BRG, 25.0, PART)
    rect(ax, (b2[0] + 1.0, b2[0] + 8.0), G.R_HUB, G.R_BRG, SAND)
    rect(ax, (b2[1] - 8.0, b2[1] - 1.0), G.R_HUB, G.R_BRG, SAND)
    rect(ax, (b1[0] + 0.5, b1[1] - 0.5), R - 10, R, PART2)                          # hip sector: rim over its band, web in the thigh's plane
    rect(ax, (V.V_THIGH - G.T_WEB / 2, V.V_THIGH + G.T_WEB / 2), G.R_HUB, R - 10, PART)
    rect(ax, V.V_ROD, 38.0, 58.0, INK2)                                             # the rod's eye on the crank pin, 48 mm from the axis
    for b_ in (b1, b2):                                                             # rope on each rim
        ax.add_patch(Rectangle((b_[0] + 1.5, R), b_[1] - b_[0] - 3.0, 1.0, facecolor=ROPE, edgecolor="none"))
    ax.plot([X0 + 2, V.V_COVER[1] + 6], [0, 0], color=INK2, lw=0.7, ls=(0, (6, 3, 1, 3)))
    ax.text(X0 + 2, -2.5, "hip axis", fontsize=9.5, color=INK2, ha="left", va="top")
    ax.text(X0 + 2, R + 30, "On the hip axis (the upper half of the section; everything here turns about the bottom line)", fontsize=12, fontweight="bold", color=INK, va="center")
    col(ax, "knee sector's rim, its rope on it", (mid2 + 6, R + 0.5), R + 14)
    col(ax, "hip sector's rim, its rope on it", ((b1[0] + b1[1]) / 2 + 6, R + 0.5), R + 2)
    col(ax, "knee sector's web", (mid2 + 3, 86), 98)
    col(ax, "hip sector's web: the top of the thigh, in the thigh's plane", (V.V_THIGH + 3, 76), 86)
    col(ax, "the rod's eye on the crank pin, 48 mm from the axis", (V.V_ROD[1], 50), 70)
    col(ax, "inner (wall) plate", (V.V_WALL[0] + 3.5, 36), 56)
    col(ax, "its 30 x 42 x 7 bearing", (V.V_WALL[0] + 3.5, 18), 44)
    col(ax, "the knee sector's two 30 x 42 x 7 bearings, on the thigh's hub", (b2[1] - 4.5, 18.5), 32)
    col(ax, "thigh's 30 mm hub, from the outer face to the inner plate", (86, 8), 20)
    note(ax, "outer plate", (2.5, 36), (X0 + 2, 60), ha="left")
    note(ax, "its 30 x 42 x 7\nbearing", (2.5, 18), (X0 + 2, 34), ha="left")
    ax.set_xlim(X0, X1)
    ax.set_ylim(-8, R + 38)
    ax.set_aspect("equal")
    ax.axis("off")

    ax = axes[1]
    rect(ax, V.V_PLATE, G.R_PBO, G.R_PBO + 9.0, PART2)
    rect(ax, V.V_PLATE, G.R_PB, G.R_PBO, SAND)
    rect(ax, (V.V_PLATE[1], b2[0]), 0, G.R_PB, PART2)
    rect(ax, (b2[0], b1[1]), 0, G.R_PIN, PART2)
    rect(ax, V.V_FLANGE, 0, G.R_FLANGE, PART2)
    rect(ax, V.V_MOTOR, 0, G.R_MOTOR, PART)
    rect(ax, V.V_WALL, 8.0, G.R_MOTOR + 8.0, PART2)
    hb = G.CS.BOARD
    rect(ax, (V.V_COVER[1] - hb["height"] + 1.0, V.V_COVER[1] - 1.0), 0, hb["width"] / 2, "#9AA0A8")
    ax.add_patch(Rectangle((V.V_COVER[0], 0), V.V_COVER[1] - V.V_COVER[0], hb["width"] / 2 + 2.5, facecolor="none", edgecolor=INK, lw=0.9))
    ax.add_patch(Rectangle((0, 0), V.V_FLANGE[0], G.DRUM_PIN_R, facecolor=INK2, edgecolor=INK, lw=0.6))
    ax.add_patch(Rectangle((b1[0] + 1.5, G.R_PIN), b1[1] - b1[0] - 3.0, 1.0, facecolor=ROPE, edgecolor="none"))
    ax.plot([X0 + 2, V.V_COVER[1] + 6], [0, 0], color=INK2, lw=0.7, ls=(0, (6, 3, 1, 3)))
    ax.text(X0 + 2, -2.0, "motor's axis", fontsize=9.5, color=INK2, ha="left", va="top")
    ax.text(X0 + 2, 60, f"On a leg motor's axis (hip motor shown; {G.J['hip']['centre_distance_mm']:g} mm from the hip axis)", fontsize=12, fontweight="bold", color=INK, va="center")
    ax.text((V.V_MOTOR[0] + V.V_MOTOR[1]) / 2, 14, "motor", ha="center", va="center", fontsize=10.5, color=INK)
    note(ax, "6 x 19 x 6 bearing\nin the outer plate", (2.5, 7), (X0 + 2, 30), ha="left")
    note(ax, "motor drum: the hip rope lies on\nthe half next to the motor", (50, G.R_PIN + 1.2), (2, 48), ha="left")
    note(ax, "6 mm steel pin", (24, 1.5), (16, 26), ha="left")
    note(ax, "drum's flange", (V.V_FLANGE[0] + 2, 17), (56, 36), ha="left")
    col(ax, "driver board under its cover", (128, 24), 46)
    col(ax, "inner (wall) plate: the motor is screwed to it", (V.V_WALL[0] + 3.5, 32), 34)
    bands = [("outer plate", V.V_PLATE, 0), ("knee sector", b2, 1), ("hip sector", b1, 0), ("flange", V.V_FLANGE, 1), ("motors", V.V_MOTOR, 0),
             ("inner plate", V.V_WALL, 1), ("board covers", V.V_COVER, 0)]
    for name, v, row in bands:
        y = -9.0 - 9.5 * row
        ax.plot([v[0], v[0], v[1], v[1]], [y + 1.5, y, y, y + 1.5], color=INK2, lw=0.8)
        ax.text((v[0] + v[1]) / 2, y - 1.0, f"{name}\n{v[0]:g} to {v[1]:g}", ha="center", va="top", fontsize=8.8, color=INK2, linespacing=1.15)
    ax.text(COL, -14, "millimetres inboard from the\ncarriage's outer face", fontsize=9.5, color=INK2, va="center")
    ax.set_xlim(X0, X1)
    ax.set_ylim(-30, 66)
    ax.set_aspect("equal")
    ax.axis("off")
    head(fig, "Across a carriage: what sits where, from the outer face inwards",
         "To scale, from the model. Sand: bearings. Blue: rope. Screws, inserts and the grooves are not in the model yet.", y=0.965, dy=0.028)
    fig.savefig(os.path.join(IMG, fn), facecolor="white")
    plt.close(fig)
    print(fn)


def fig_spring(fn):
    """The knee's helper spring, its cord and where the cord is tied, in the shank's own plane, standing."""
    ks = G.knee_spring()
    knee = G.STAND[2]
    (ax_, az_), t, u, reach, a_t = G.spring_line()
    r = G.SPRING["cam_radius_mm"]
    fig, ax = plt.subplots(figsize=(9.6, 9.0), dpi=170)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02)
    # the shank: knee at the origin, foot straight down
    ax.plot([0, 0], [0, -G.L_CALF], color=PART2, lw=22, solid_capstyle="round", zorder=1)
    ax.add_patch(Circle((0, -G.L_CALF), G.FOOT_R, facecolor=PART, edgecolor=INK, lw=0.9, zorder=2))
    # the thigh, seen in the shank's frame: it leans by the knee's angle
    th = -knee                                           # the thigh's direction from the knee, radians from straight up towards +x
    c_, s_ = math.cos(th), math.sin(th)
    tp = lambda x, z: (x * c_ + z * s_, -x * s_ + z * c_)          # noqa: E731   a point of the thigh's frame (from the knee) in the shank's
    up = tp(0, 150.0)
    ax.plot([0, up[0]], [0, up[1]], color=PART, lw=22, solid_capstyle="butt", zorder=0)
    ax.text(up[0] * 0.80 + 16, up[1] * 0.80 + 8, "thigh", fontsize=10.5, color=INK2, rotation=math.degrees(math.atan2(up[1], up[0])), ha="center", va="center")
    anchor = tp(*G.CORD_ANCHOR)
    ax.add_patch(Circle(anchor, 9.0, facecolor=PART, edgecolor=INK, lw=0.9, zorder=2))
    ax.add_patch(Circle(anchor, G.CORD_PIN_R, facecolor=INK2, edgecolor=INK, lw=0.6, zorder=3))
    # the heel and the cord on it
    x, y = arc(r, a_t - 6, G.cord_leaves(G.RANGE["knee"][0]) + 6)
    ax.plot(x, y, color=INK, lw=5.5, solid_capstyle="butt", zorder=2)
    leave = G.cord_leaves(knee)
    x, y = arc(r, a_t, leave)
    ax.plot(x, y, color=ROPE, lw=2.4, zorder=4)
    L = (r * math.sin(math.radians(leave)), r * math.cos(math.radians(leave)))
    ax.plot([L[0], anchor[0]], [L[1], anchor[1]], color=ROPE, lw=2.4, zorder=4)
    hook = ks["length_mm"]["standing"] - G.SPRING_PIN_R
    H = (ax_ + u[0] * hook, az_ + u[1] * hook)
    ax.plot([H[0], t[0]], [H[1], t[1]], color=ROPE, lw=2.4, zorder=4)
    # the spring as a zigzag between its two hooks
    n = 2 * G.SPRING["active_coils"]
    body0, body1 = 14.0, hook - 14.0
    k = np.linspace(body0, body1, n + 1)
    side = np.array([(-1) ** i for i in range(n + 1)]) * 9.0
    side[0] = side[-1] = 0.0
    nx, nz = u[1], -u[0]
    xs = np.concatenate([[ax_], ax_ + u[0] * k + nx * side, [H[0]]])
    zs = np.concatenate([[az_], az_ + u[1] * k + nz * side, [H[1]]])
    ax.plot(xs, zs, color=INK, lw=1.3, zorder=3)
    ax.add_patch(Circle((ax_, az_), G.SPRING_PIN_R, facecolor=INK2, edgecolor=INK, lw=0.6, zorder=4))
    ax.plot([0], [0], marker="+", color=INK, ms=9, zorder=5)
    note(ax, "knee pin", (0, 0), (46, -22))
    note(ax, f"6 mm steel pin across a slot in the\nthigh's bridge: the cord is tied round it", anchor, (-262, 92), ha="left")
    note(ax, f"round heel on the shank, {r:g} mm:\nthe cord lies in its groove", (r * math.sin(math.radians(-70)), r * math.cos(math.radians(-70))), (-262, 30), ha="left")
    note(ax, f"3 mm Dyneema cord:\n{ks['geometry']['cord_from_anchor_to_standing_hook_knee_straight_mm']:.0f} mm from the thigh's pin\nto the spring's upper hook", ((H[0] + t[0]) / 2, (H[1] + t[1]) / 2), (-262, -48), ha="left")
    note(ax, f"extension spring: {ks['wire_mm']:g} mm wire, {ks['outside_mm']:g} mm across,\n{ks['active_coils']} coils, {ks['free_length_inside_hooks_mm']:g} mm inside its hooks when free;\n"
         f"{ks['length_mm']['standing']:g} mm standing, {ks['length_mm']['folded']:g} mm with the knee folded", (ax_ + u[0] * hook * 0.5 + nx * 9, az_ + u[1] * hook * 0.5), (-262, -140), ha="left")
    note(ax, f"8 mm pin across a fork on the\nback of the shank, {abs(az_):g} mm below the knee", (ax_, az_), (-262, -232), ha="left")
    note(ax, "shank", (0, -150), (40, -150))
    note(ax, "silicone ball foot", (0, -G.L_CALF + 10), (46, -G.L_CALF + 30))
    ax.set_xlim(-268, 150)
    ax.set_ylim(-G.L_CALF - 36, 110)
    ax.set_aspect("equal")
    ax.axis("off")
    head(fig, "The knee's helper spring and its cord",
         f"To scale, in the shank's own plane, standing (knee bent {abs(math.degrees(knee)):.0f}°). Blue: the cord. The spring pulls {ks['pull_N']['standing']:.0f} N standing and "
         f"{ks['pull_N']['folded']:.0f} N folded. No catalogue spring is chosen yet, and its hooks are not checked.", y=0.962, dy=0.032)
    fig.savefig(os.path.join(IMG, fn), facecolor="white")
    plt.close(fig)
    print(fn)


SCHEME = "AabBCcaABbcC"                                   # 12 teeth, 14 magnets: capital = clockwise, small = anticlockwise


def fig_winding(fn):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.6), dpi=170, gridspec_kw=dict(width_ratios=[1.0, 1.05]))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.03, wspace=0.02)
    ax = axes[0]
    r0, r1, rt = 20.0, 42.0, 50.0
    ax.add_patch(Circle((0, 0), r0, facecolor=PART, edgecolor=INK, lw=1.0))
    for i, ch in enumerate(SCHEME):
        a = math.radians(i * 30.0)
        cx, cy = math.sin(a), math.cos(a)
        col = PHASE[ch.upper()]
        tooth = np.array([(-3.2, r0), (3.2, r0), (3.2, r1), (8.5, r1), (8.5, r1 + 3.5), (-8.5, r1 + 3.5), (-8.5, r1), (-3.2, r1)])
        rot = np.array([[cy, -cx], [cx, cy]])
        ax.add_patch(MPoly(tooth @ rot, closed=True, facecolor=PART2, edgecolor=INK, lw=0.9))
        coil = np.array([(-7.2, r0 + 3.0), (7.2, r0 + 3.0), (7.2, r1 - 1.5), (-7.2, r1 - 1.5)])
        ax.add_patch(MPoly(coil @ rot, closed=True, facecolor=col, edgecolor="none", alpha=0.85))
        ax.text(rt * cx * 1.14, rt * cy * 1.14, str(i + 1), ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(31 * cx, 31 * cy, ch.upper(), ha="center", va="center", fontsize=11.5, fontweight="bold", color="white")
        ax.text(rt * cx * 1.38, rt * cy * 1.38, "CW" if ch.isupper() else "ACW", ha="center", va="center", fontsize=9.5, color=col, fontweight="bold")
    ax.text(0, 0, "stator,\nlead side\nfacing you", ha="center", va="center", fontsize=9.5, color=INK2)
    ax.set_xlim(-80, 80)
    ax.set_ylim(-78, 78)
    ax.set_aspect("equal")
    ax.axis("off")
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 137)
    ax.set_ylim(0, 100)
    rows = {"A": [1, 2, 7, 8], "B": [9, 10, 3, 4], "C": [5, 6, 11, 12]}
    y = 80.0
    for ph, teeth in rows.items():
        col = PHASE[ph]
        ax.text(1, y, f"Phase {ph}", fontsize=12.5, fontweight="bold", color=col, va="center")
        ax.text(1, y - 6.5, "one unbroken wire", fontsize=9.5, color=INK2, va="center")
        x = 24.0
        ax.text(x - 2.5, y, "start", fontsize=10, color=INK, ha="right", va="center")
        for k, tnum in enumerate(teeth):
            d = "CW" if SCHEME[tnum - 1].isupper() else "ACW"
            ax.add_patch(Rectangle((x, y - 5.5), 17.0, 11, facecolor=col, edgecolor="none", alpha=0.88))
            ax.text(x + 8.5, y + 1.6, f"tooth {tnum}", fontsize=10.5, color="white", ha="center", va="center", fontweight="bold")
            ax.text(x + 8.5, y - 2.6, f"40 turns {d}", fontsize=9, color="white", ha="center", va="center")
            if k < 3:
                ax.add_patch(FancyArrowPatch((x + 17.0, y), (x + 21.0, y), arrowstyle="-|>", mutation_scale=11, color=INK, lw=1.0))
            x += 21.0
        ax.plot([x - 4.0, x - 2.0], [y, y], color=INK, lw=1.0)
        y -= 20.0
    ax.plot([106, 106], [80, 40], color=INK, lw=1.0)
    ax.plot([106], [60], marker="o", ms=9, color=INK)
    ax.text(109.5, 60, "star point:\nthe three ends\nsoldered together,\nsleeved, tied down", fontsize=9.8, color=INK, ha="left", va="center", linespacing=1.25)
    ax.text(1, 16, "The three starts are the motor's three leads.\n"
            "CW and ACW are as you see the tooth from outside the stator, looking in at its tip.\n"
            "Every phase is the same four moves. Between teeth 2 and 7 (10 and 3, 6 and 11)\nthe wire runs round the hub side of the stator.", fontsize=10.2, color=INK, va="top")
    head(fig, "Winding scheme: 12 teeth, 14 magnets, star",
         "The usual scheme for a 12-tooth, 14-magnet motor (AabBCcaABbcC). 40 turns a tooth of one strand of 24 AWG wire and the star connection are Aaed Musa's figures for this motor; "
         "his page does not give the tooth order, so the order here is the standard one, not his.", y=0.955, dy=0.035)
    fig.savefig(os.path.join(IMG, fn), facecolor="white")
    plt.close(fig)
    print(fn)


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    fig_rope("hip", "rope_hip.png", "Hip and knee rope: where it runs (hip shown; the knee's is the same but for 3 mm more rim)")
    fig_rope("collar", "rope_abduction.png", "Abduction rope (two of these side by side): where it runs")
    fig_drum("drum.png")
    fig_stack("stack.png")
    fig_spring("spring.png")
    fig_winding("winding.png")
