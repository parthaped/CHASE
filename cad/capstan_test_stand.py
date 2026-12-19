"""A bench stand for ONE leg (the front left), so that the leg can be tested before the body exists.

    .venv/Scripts/python -X utf8 -W ignore cad/capstan_test_stand.py            # checks, then writes cad/stl/capstan_dog_knees_back/test_stand/
    .venv/Scripts/python -X utf8 -W ignore cad/capstan_test_stand.py --quick    # a coarser sweep
    .venv/Scripts/python -X utf8 -W ignore cad/capstan_test_stand.py --keep-sweep   # everything but the sweep (about 25 minutes), which is taken from stand.json

On the robot a leg's carriage is held by its two hubs: the short hub turns in the nose plate, the long hub in the core's
brace and wall, and the abduction motor stands between those two with its drum's far end in the brace
(cad/capstan_dog.py: carriage, abduction_drive, body_parts). The stand is that corner of the body and nothing else:

  three brackets   printed. Each is one of those three plates, 7 mm thick, at the robot's own station along the body, with the
                   robot's own bearing seats (30 x 42 x 7 for the hubs, 6 x 19 x 6 for the abduction drum's pin) and the
                   same hole for the abduction motor's shaft. So the leg goes on the stand exactly as it goes on the robot,
                   abduction drive and all, and comes off again unchanged. Each plate has a foot on its free side: a flange
                   10 mm thick with two M6 screws, and ribs. A bracket prints flat, seat face down, with no supports.
  two tie rods     M6 threaded rod between the wall and the brace, two nuts at each plate: they set the 72.2 mm between
                   the two plates and carry what pushes along the body.
  a board          18 mm plywood, 520 x 450 mm, which the team supplies. The brackets stand along one edge, held by
                   countersunk M6 screws from below, so the board's underside stays flat. It lies on a bench with that edge
                   past the bench's edge, held by two clamps. The leg hangs beside the board and swings under it; the foot
                   is free, or stands on a scale on a box.

How far the board has to stand out past the bench depends on the bench. With the foot swung in as far as abduction goes,
the leg reaches under the board. A bench that is closed below its top (a cabinet) must stop short of all of that: the
stand is drawn that way, 220 mm out, which is the worst case. A table that is open below its top needs far less; the
table in stand.json (reach_under_the_board) says how far the leg reaches at each depth, to hold against the bench at hand.

Nothing of the leg is changed and nothing here is on the robot. The brackets' outlines are kept where no part of the leg
can come: this file sweeps the whole leg through abduction, hip and knee against the brackets, tie rods, screws, board,
clamps and bench and reports the smallest gap.

  an abduction lock  two M6 x 20 bolts screwed through the nose bracket, one above the abduction axis and one below. Screwed in,
                   their ends stand beside the inboard edge of the carriage's nose end plate and the carriage cannot turn
                   either way: the hip and the knee can then be tested with no abduction drive on the leg, and a push on
                   the foot (which stands 68.5 mm outboard of the abduction axis) goes into the stand and not into the
                   abduction joint. For an abduction test both bolts are taken out.

Not here, as on the robot, because they need a measured motor: the abduction motor's bolt circle in the wall bracket and
the driver board's mount. No lever is drawn: the thigh (230 mm) and the shank (270 mm) are the levers. The foot presses on
a scale for the hip and the knee, and a hanging scale pulls on the foot for abduction (docs/leg-test).

Frame: the body's, as in cad/capstan_dog.py (x forward, y left, z up, z = 0 on the hip axis). The abduction axis of the
front left leg is the line y = 101, z = 20.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from manifold3d import Manifold
from shapely.geometry import Point, Polygon, box as sbox

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402
import capstan_split as S  # noqa: E402

D = G.D
OUT = os.path.join(HERE, "stl", "capstan_dog_knees_back", "test_stand")
LEG = "FL"
BED, EDGE = 220.0, 12.0                   # the printer's bed, and what the plate tool keeps clear at its edge for a part with supports

YA, ZA = G.YA, G.ZA                       # the abduction axis
MY, MZ = G.M_YZ                           # the abduction motor from that axis
H_AXIS = 70.0                             # the axis above the board's top: the abduction sector swings to 48 mm below the axis
BOARD = dict(t=18.0, x=(-30.0, 490.0), edge=45.0, deep=450.0)     # its outboard edge is `edge` inboard of the axis; `deep` across the bench
OVERHANG = 220.0                          # the board's outboard edge past the bench's edge, as drawn: a bench closed below its top
BENCH_T = 40.0                            # the bench's top as drawn
MARGIN = 25.0                             # kept between the leg and a bench
FOOT = dict(y=(-155.0, -47.0), t=10.0, long=45.0)                  # a bracket's flange: from the axis (y), thickness, length along the body
RIB_T = 6.0
M6 = dict(clear_r=3.3, nut_r=5.8, nut_h=5.0, washer_r=6.0, washer_h=1.6, rod_r=3.0, csk_r=6.0)       # ISO 4032 nut, ISO 7089 washer, ISO 10642 countersunk screw
SCREW_L = 35.0                            # the six screws: board 18 + flange 10 + washer and nut 6.6
TIES = ((-45.0, 90.0), (-143.0, -12.0))   # the two tie rods, from the axis: both further from it than anything on the carriage's end reaches
TIE_BOSS = 9.0
LOCK = dict(z=(-22.0, 38.0), clear=0.3, tap_r=2.6, boss_r=10.0, reach=6.4, bolt=20.0, head_h=4.0)   # the two lock bolts: z from the axis, gap to the end plate's edge,
#                                           the hole the bolt cuts its thread in, the plate round it, how far the end stands out of the seat face
Y_LOCK = G.band_from(G.V_WALL, G.V_AXIS)[0] - LOCK["clear"] - M6["rod_r"]   # the bolts' axes from the abduction axis: beside the end plate's inboard edge
GAP_ASKED = 5.0                           # mm between the stand and anything that moves, other than the robot's own running gaps
SEARCH = 40.0                             # gaps are measured up to this

Z_TOP = ZA - H_AXIS                       # the board's top
Z_FOOT = Z_TOP + FOOT["t"]
Z_BENCH = Z_TOP - BOARD["t"]              # the bench's top
Y_EDGE = YA - BOARD["edge"]               # the board's outboard edge
Y_BENCH = Y_EDGE - OVERHANG               # the bench's edge

# the three plates: where they stand along the body, which side the foot is on, the ribs (where each starts in y, and how high it
# stands, both from the axis) and the two screws (y from the axis)
PLATES = dict(
    wall=dict(x=G.XC_WALL, side=-1, ribs=((-151.0, -26.0), (-53.0, -10.0)), bolts=(-128.0, -72.0), what="the core wall's corner: long hub's end bearing, abduction motor"),
    brace=dict(x=G.XC_BRACE, side=-1, ribs=((-151.0, -26.0), (-110.0, -10.0)), bolts=(-128.0, -75.0), what="the core brace's corner: long hub's bearing, abduction drum's pin bearing"),
    nose=dict(x=G.X_ENDP, side=1, ribs=((-151.0, -8.0), (-104.0, -8.0), (-53.0, -8.0)), bolts=(-128.0, -76.0), what="the nose plate's corner: short hub's bearing"),
)


def rel(y, z):
    return YA + y, ZA + z


def disc(y, z, r):
    return Point(*rel(y, z)).buffer(r, resolution=32)


def shapes(name):
    """What a plate's outline is the convex hull of: (what, y, z from the axis, radius or None for the foot's rectangle)."""
    out = [("bearing boss", 0.0, 0.0, G.R_BOSS), ("foot", None, None, None)]
    if name == "nose":
        out.append(("back post", *TIES[1], TIE_BOSS))            # no rod here: it makes the plate as tall at its inboard end as the other two
        out += [(f"lock bolt's boss {i + 1}", Y_LOCK, z, LOCK["boss_r"]) for i, z in enumerate(LOCK["z"])]
    else:
        out.append(("motor seat", MY, MZ, G.R_MOTOR + 2.0 if name == "wall" else G.R_PBO + 6.5))
        out += [(f"tie rod boss {i + 1}", y, z, TIE_BOSS) for i, (y, z) in enumerate(TIES)]
    return out


def outline(name):
    """A plate's outline in (y, z). A convex hull of shapes none of which the leg can reach, so the leg cannot reach the hull either
    (see reach_check)."""
    y0, y1 = FOOT["y"]
    return D.hull(*[sbox(YA + y0, Z_TOP, YA + y1, Z_FOOT) if r is None else disc(y, z, r) for what, y, z, r in shapes(name)])


def holes(name):
    """(radius, y, z) of what goes through a plate."""
    out = [(G.R_BRG, *rel(0, 0))]
    if name == "wall":
        out.append((8.0, *rel(MY, MZ)))                       # the motor's shaft and magnet, as the model's core wall has it
    if name == "brace":
        out.append((G.R_PBO, *rel(MY, MZ)))
    if name != "nose":
        out += [(M6["clear_r"], *rel(y, z)) for y, z in TIES]
    else:
        out += [(LOCK["tap_r"], *rel(Y_LOCK, z)) for z in LOCK["z"]]      # an M6 bolt cuts its own thread in these
    return out


def slab(name):
    """The plate alone, drawn the way the model draws the body's plates, so that the bearings sit in it as they do there."""
    return G.plate_x(outline(name), PLATES[name]["x"], holes(name))


def bolt_xy(name):
    """Where a bracket's two screws go through the board: (x, y) in the body's frame."""
    p = PLATES[name]
    x = (p["x"][0] - FOOT["long"] / 2) if p["side"] < 0 else (p["x"][1] + FOOT["long"] / 2)
    return [(x, YA + y) for y in p["bolts"]]


def rib_top(name, y0):
    """How high a rib may stand at y0 (from the axis): it stays 1 mm inside the plate's outline, which it leans on."""
    o = outline(name)
    tops = [o.intersection(sbox(YA + y - 0.01, -900, YA + y + 0.01, 900)).bounds[3] for y in (y0, y0 + RIB_T)]
    return min(tops) - ZA - 1.0


def bracket(name):
    """One bracket where it stands, in the body's frame."""
    p = PLATES[name]
    x0, x1 = p["x"]
    m = slab(name)
    xa, xb = (x0, x0 - FOOT["long"]) if p["side"] < 0 else (x1, x1 + FOOT["long"])
    into = 0.5 * (1 if p["side"] < 0 else -1)                   # the foot and the ribs start this far inside the plate, so they are one solid with it
    fy0, fy1 = YA + FOOT["y"][0], YA + FOOT["y"][1]
    m += G.box(min(xa + into, xb), max(xa + into, xb), fy0, fy1, Z_TOP, Z_FOOT)
    for y0, top in p["ribs"]:                                   # a rib: from the flange's end up the plate's face
        top = min(top, rib_top(name, y0))
        quad = Polygon([(xa + into, Z_FOOT - 0.5), (xb, Z_FOOT - 0.5), (xb, Z_FOOT + 4.0), (xa + into, ZA + top)])
        m += D.prism_y(quad, YA + y0, YA + y0 + RIB_T)
    for x, y in bolt_xy(name):
        m -= Manifold.cylinder(FOOT["t"] + 2.0, M6["clear_r"], M6["clear_r"], 32).translate([x, y, Z_TOP - 1.0])
    return m


def on_bed(name, m):
    """The bracket as it prints: the plate flat on the bed with its seat face down, the foot and the ribs standing up."""
    p = PLATES[name]
    if p["side"] > 0:                                           # the foot is towards +x: the face at x0 goes down
        q = m.translate([-p["x"][0], 0, 0]).transform([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    else:                                                       # towards -x: the face at x1 goes down
        q = m.translate([-p["x"][1], 0, 0]).transform([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]])
    b = q.bounding_box()
    return q.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])


def clamp(x, y, turn):
    """An F-clamp as a plain shape: its bar stands at (x, y) in front of the bench's edge and beside the board's end, its arms reach in
    over the board's corner along `turn` (degrees from +x towards +y)."""
    reach, pad = 95.0, 80.0
    z_low, z_up = Z_BENCH - BENCH_T - 55.0, Z_TOP + 60.0
    parts = [G.box(-4.0, 4.0, -12.0, 12.0, z_low, z_up + 18.0), G.box(0.0, reach, -4.0, 4.0, z_up, z_up + 18.0), G.box(0.0, reach, -4.0, 4.0, z_low, z_low + 18.0),
             Manifold.cylinder(z_up - Z_TOP, 9.0, 9.0, 24).translate([pad, 0, Z_TOP]), Manifold.cylinder(Z_BENCH - BENCH_T - z_low - 18.0, 5.0, 5.0, 16).translate([pad, 0, z_low + 18.0]),
             Manifold.cylinder(5.0, 12.0, 12.0, 24).translate([pad, 0, Z_BENCH - BENCH_T - 5.0])]
    return D.union(parts).rotate([0, 0, turn]).translate([x, y, 0])


def hardware():
    """The bought parts, as solids: tie rods with their nuts, the six screws with washers and nuts, the board, the clamps and the bench."""
    xw, xb = G.XC_WALL, G.XC_BRACE
    stack = M6["washer_h"] + M6["nut_h"]
    rods, nuts = [], []
    for y, z in TIES:
        yy, zz = rel(y, z)
        rods.append(D.cyl_x(M6["rod_r"], xw[0] - stack - 1.5, xb[1] + stack, yy, zz, 24))      # flush with its nut at the brace's far face, where the carriage's end passes
        for x0, x1 in ((xw[0] - stack, xw[0]), (xw[1], xw[1] + stack), (xb[0] - stack, xb[0]), (xb[1], xb[1] + stack)):
            nuts.append(D.cyl_x(M6["nut_r"], x0, x1, yy, zz, 6))
    screws = []
    for name in PLATES:
        for x, y in bolt_xy(name):
            screws.append(Manifold.cylinder(SCREW_L, M6["rod_r"], M6["rod_r"], 24).translate([x, y, Z_BENCH]))
            screws.append(Manifold.cylinder(stack, M6["washer_r"], M6["washer_r"], 24).translate([x, y, Z_FOOT]))
    board = G.box(*BOARD["x"], Y_EDGE - BOARD["deep"], Y_EDGE, Z_BENCH, Z_TOP)
    bench = G.box(BOARD["x"][0] - 160.0, BOARD["x"][1] + 160.0, Y_EDGE - BOARD["deep"] - 120.0, Y_BENCH, Z_BENCH - BENCH_T, Z_BENCH)
    clamps = clamp(BOARD["x"][0] - 14.0, Y_BENCH + 14.0, -45.0) + clamp(BOARD["x"][1] + 14.0, Y_BENCH + 14.0, -135.0)
    return dict(tie_rods=D.union(rods), tie_nuts=D.union(nuts), screws=D.union(screws), board=board, clamps=clamps, bench=bench, lock_bolts=lock_bolts())


def lock_bolts():
    """The two lock bolts screwed in: the end of each stands LOCK['reach'] out of the nose bracket's seat face, beside the carriage's
    end plate. A nut and a washer on each bolt, under its head, set that depth: 20 mm of bolt less the nut, the washer and the 7 mm plate."""
    x0, x1 = G.X_ENDP
    tip = x0 - LOCK["reach"]
    parts = []
    for z in LOCK["z"]:
        yy, zz = rel(Y_LOCK, z)
        parts += [D.cyl_x(M6["rod_r"], tip, tip + LOCK["bolt"], yy, zz, 24), D.cyl_x(M6["washer_r"], x1, x1 + M6["washer_h"], yy, zz, 24),
                  D.cyl_x(M6["nut_r"], x1 + M6["washer_h"], x1 + M6["washer_h"] + M6["nut_h"], yy, zz, 6),
                  D.cyl_x(M6["nut_r"], tip + LOCK["bolt"], tip + LOCK["bolt"] + LOCK["head_h"], yy, zz, 6)]
    return D.union(parts)


def bench_solid(overhang):
    """A bench closed below its top, its front flush with its edge."""
    y = Y_EDGE - overhang
    return G.box(BOARD["x"][0] - 600.0, BOARD["x"][1] + 600.0, y - 700.0, y, Z_BENCH - 900.0, Z_BENCH)


# ================================================================== checks
def reach_check():
    """Every shape a plate's outline is the hull of must lie where the leg cannot come.

    Every part of the leg that moves outside the carriage lies outboard of the plane 27 mm from the abduction axis (the hip sector's
    inboard face; the thigh's is at 29.5), and abduction turns that plane by 30 degrees each way. So a point is out of the leg's reach
    if, seen along the axis, it lies less than 27 mm from the axis in every direction between 30 degrees below and 30 degrees above
    straight outboard. For a convex outline it is enough that every shape it is the hull of does."""
    rows = []
    lo, hi = (math.degrees(v) for v in G.RANGE["collar"])
    limit = G.V_AXIS - G.V_BAND1[1]                               # 27 mm: the hip sector's inboard face from the axis
    y0, y1 = FOOT["y"]
    for name in PLATES:
        for what, y, z, r in shapes(name):
            pts = [(y0, -H_AXIS + FOOT["t"], 0.0), (y1, -H_AXIS + FOOT["t"], 0.0), (y1, -H_AXIS, 0.0)] if r is None else [(y, z, r)]
            worst = max(py * math.cos(math.radians(a)) + pz * math.sin(math.radians(a)) + pr for py, pz, pr in pts for a in np.arange(lo, hi + 0.1, 1.0))
            rows.append(dict(plate=name, shape=what, furthest_outboard_mm=round(worst, 1), limit_mm=limit, ok=bool(worst <= limit + 1e-6)))
    return rows


def poses(quick):
    """Joint angles (degrees) the sweep visits: every hip and knee angle the two motors can reach together, at five abduction angles."""
    step = 21.0 if quick else 10.5
    s_lo, s_hi = (math.degrees(v) for v in G.SHANK)
    h_lo, h_hi = (math.degrees(v) for v in G.RANGE["hip"])
    k_lo, k_hi = (math.degrees(v) for v in G.RANGE["knee"])
    hs = np.linspace(h_lo, h_hi, int(round((h_hi - h_lo) / step)) + 1)
    ks = np.linspace(k_lo, k_hi, int(round((k_hi - k_lo) / step)) + 1)
    out = []
    for c in ((-30.0, 0.0, 30.0) if quick else (-30.0, -15.0, 0.0, 15.0, 30.0)):
        for h in hs:
            for k in ks:
                if s_lo - 1e-6 <= h + k <= s_hi + 1e-6:
                    out.append((c, float(h), float(k)))
            for sh in (s_lo, s_hi):                              # and the shank at each end of the knee motor's travel
                k = sh - h
                if k_lo - 1e-6 <= k <= k_hi + 1e-6:
                    out.append((c, float(h), float(k)))
    return out


def sweep(dog, groups, quick):
    """Smallest gap between each link of the leg and each group of the stand's solids, over the poses; 0 means they touch or overlap.
    Also how far inboard of the board's edge the leg reaches at each depth below the bench's top."""
    links = {k: v for k, v in dog.link_solids(LEG).items() if k != "base"}
    verts = {k: np.asarray(D.to_tm(v).vertices) for k, v in links.items()}
    found = {}
    bands = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 400), (400, 520)]
    under = {b: 0.0 for b in bands}
    ps = poses(quick)
    for c, h, k in ps:
        q = (math.radians(c), math.radians(h), math.radians(k))
        T = dog.frames(LEG, q)
        for link, v in verts.items():
            w = v @ T[link][:3, :3].T + T[link][:3, 3]
            for b in bands:
                sel = (w[:, 2] <= Z_BENCH - b[0]) & (w[:, 2] > Z_BENCH - b[1])
                if sel.any():
                    under[b] = max(under[b], float(Y_EDGE - w[sel, 1].min()))
        placed = {link: D.tf(m, T[link]) for link, m in links.items()}
        for gname, solid in groups.items():
            gb = solid.bounding_box()
            for link, m in placed.items():
                b = m.bounding_box()
                grown = (b[0] - SEARCH, b[1] - SEARCH, b[2] - SEARCH, b[3] + SEARCH, b[4] + SEARCH, b[5] + SEARCH)
                if not D.bb_hit(grown, gb):
                    continue
                over = D.vol(m, solid)
                gap = 0.0 if over > D.CUT else float(m.min_gap(solid, SEARCH))
                key = (gname, link)
                if key not in found or gap < found[key]["gap_mm"]:
                    found[key] = dict(stand=gname, link=link, gap_mm=round(gap, 2), at_deg=dict(abduction=c, hip=round(h, 1), knee=round(k, 1)), overlap_mm3=round(over, 1))
    table = [dict(below_the_bench_top_mm=list(b), leg_reaches_inboard_of_the_boards_edge_mm=round(v, 1)) for b, v in under.items()]
    return sorted(found.values(), key=lambda r: r["gap_mm"]), len(ps), table


def seat_check(dog, brackets, hw):
    """The parts the leg leaves on the body (abduction motor, drum, pin, bearings, board, cover) against the stand: they must sit in it
    as they sit in the robot's core. A gap of 0 with no overlap is a part sitting in its seat or against its plate."""
    rows = []
    stand = dict(brackets, **{k: hw[k] for k in ("tie_rods", "tie_nuts", "screws", "board")})
    for n, (link, m, kind, tag) in dog.leg_items(LEG).items():
        if link != "base":
            continue
        for sname, s in stand.items():
            over = D.vol(m, s)
            gap = 0.0 if over > D.CUT else float(m.min_gap(s, SEARCH))
            if gap < 12.0:
                rows.append(dict(part=n, stand=sname, gap_mm=round(gap, 2), overlap_mm3=round(over, 1)))
    return sorted(rows, key=lambda r: r["gap_mm"])


def lock_check(dog, bolts):
    """The abduction lock: with both bolts in and abduction at 0, what each bolt stands beside, how far the carriage can still turn
    each way, that nothing else of the leg comes near the bolts over the hip's and the knee's travel, and what the bolts carry."""
    items = dog.leg_items(LEG)
    T0 = dog.frames(LEG, (0.0, 0.0, 0.0))
    near = []
    for n, (link, m, kind, tag) in items.items():
        if link != "scapula":
            continue
        s = D.tf(m, T0[link])
        over = D.vol(s, bolts)
        gap = 0.0 if over > D.CUT else float(s.min_gap(bolts, 15.0))
        if gap < 15.0:
            near.append(dict(part=n, gap_mm=round(gap, 2), overlap_mm3=round(over, 1)))
    near.sort(key=lambda r: r["gap_mm"])
    end = items["end_plates"][1]
    play = {}
    for sign, name in ((1.0, "foot_outboard"), (-1.0, "foot_inboard")):
        play[name] = None
        for a in np.arange(0.05, 3.001, 0.05):
            if D.vol(D.tf(end, dog.frames(LEG, (math.radians(sign * a), 0.0, 0.0))["scapula"]), bolts) > 0.05:
                play[name] = round(float(a), 2)
                break
    links = {k: v for k, v in dog.link_solids(LEG).items() if k not in ("base", "scapula")}
    moving = {}
    for c, h, k in poses(False):
        if c != 0.0:
            continue
        T = dog.frames(LEG, (0.0, math.radians(h), math.radians(k)))
        for link, m in links.items():
            g = float(D.tf(m, T[link]).min_gap(bolts, SEARCH))
            if link not in moving or g < moving[link]:
                moving[link] = round(g, 2)
    L = json.load(open(os.path.join(G.ROOT, "docs", "chase-dog", "capstan_loads.json"), encoding="utf-8"))
    a, f_foot = L["assumed"], float(L["loads"]["foot_force_the_leg_motors_can_hold_N"])
    arm = G.HIP_OFF[1] + G.KNEE_OFF[1]                                        # the foot outboard of the abduction axis
    torque = f_foot * arm / 1000.0
    f_pin = torque / (max(LOCK["z"]) / 1000.0)
    bearing = f_pin / (2 * M6["rod_r"] * G.T_PLATE) / a["fill"]
    root = 4.9                                                               # an M6 thread's root diameter
    bend = f_pin * (1.5 + (LOCK["reach"] - 1.5) / 2.0) / (math.pi * root ** 3 / 32.0)
    return dict(
        what="two M6 x 20 bolts through the nose bracket, their ends beside the inboard edge of the carriage's nose end plate, one above the abduction axis and one below",
        bolts_from_the_axis_mm=[dict(y=round(Y_LOCK, 2), z=z) for z in LOCK["z"]], end_stands_out_of_the_seat_face_mm=LOCK["reach"], gap_to_the_end_plates_edge_as_drawn_mm=LOCK["clear"],
        hole_printed_mm=round(2 * LOCK["tap_r"], 1), nearest_parts_of_the_carriage=near[:6], carriage_can_still_turn_deg=play,
        nearest_moving_link_over_hip_and_knee_travel_mm=moving,
        loads=dict(foot_pressed_down_N=f_foot, foot_outboard_of_the_abduction_axis_mm=arm, torque_on_the_lock_Nm=round(torque, 1), on_the_upper_bolt_N=round(f_pin),
                   bracket_plate_under_the_bolt_MPa=round(bearing, 1), allowable_MPa=a["pla_peak_MPa"], safety_factor=round(a["pla_peak_MPa"] / bearing, 2), asked=2.0,
                   bolt_bending_MPa=round(bend), bolt_yield_MPa=a["steel_pin_yield_MPa"], bolt_safety_factor=round(a["steel_pin_yield_MPa"] / bend, 2),
                   note="the foot pressed down as hard as the two leg motors can; the torque tests of docs/leg-test press with at most 140 N"),
        use="put a nut and then a washer on each bolt, up against its head; with abduction at 0 screw each bolt into its hole until the washer seats on the bracket, and nip it up. "
            "The nut and washer set how far the bolt's end stands out. Take both bolts out for an abduction test.")


def loads():
    """Hand formulas on the stand, with the figures docs/chase-dog/capstan_loads.json uses for the leg's own parts."""
    L = json.load(open(os.path.join(G.ROOT, "docs", "chase-dog", "capstan_loads.json"), encoding="utf-8"))
    a, ld = L["assumed"], L["loads"]
    f_foot = float(ld["foot_force_the_leg_motors_can_hold_N"])                # the most the two leg motors can press the foot down with
    leg_N = dog_summary()["one_leg_with_its_three_joints_kg"] * 9.81        # one leg with its three joints
    total = f_foot + leg_N
    core_x = (G.XC_WALL[0] + G.XC_BRACE[1]) / 2
    span = (G.X_ENDP[0] + G.X_ENDP[1]) / 2 - core_x
    at_nose = total * (G.X_HIP - core_x) / span
    at_core = total - at_nose
    worst = max(at_nose, at_core)
    rows = []

    def row(part, check, value, unit, allowable, asked, note=""):
        sf = allowable / value if value > 0 else 99.0
        rows.append(dict(part=part, check=check, value=round(value, 2), unit=unit, allowable=round(allowable, 2), safety_factor=round(sf, 2), asked=asked, ok=bool(sf >= asked), note=note))

    lever = -FOOT["y"][1]                                                    # the axis from the foot's outboard end
    depth = 1e9                                                              # the shallowest of the three plates there
    for n in PLATES:
        cut = outline(n).intersection(sbox(YA + FOOT["y"][1] - 0.5, -900, YA + FOOT["y"][1] + 0.5, 900))
        depth = min(depth, cut.bounds[3] - cut.bounds[1])
    row("a bracket's plate where it leaves its foot", "bending, the hub's load at the axis", worst * lever / (G.T_PLATE * depth ** 2 / 6.0 * a["fill"]), "MPa", a["pla_peak_MPa"], 2.0,
        f"{worst:.0f} N on one bracket, {lever:.0f} mm lever, section {G.T_PLATE:.0f} x {depth:.0f} mm")
    row("a bracket's bearing seat", "bearing pressure of the 42 mm bearing in its 7 mm seat", worst / (2 * G.R_BRG * G.T_PLATE) / a["fill"], "MPa", a["pla_peak_MPa"], 2.0)
    y_in, y_out = sorted(PLATES["nose"]["bolts"])
    pull = worst * (-y_out) / (y_out - y_in)
    ring = math.pi * (M6["washer_r"] ** 2 - M6["clear_r"] ** 2)
    row("a bracket's flange under a washer", "bearing pressure, the inboard screw holding the bracket down", pull / ring / a["fill"], "MPa", a["pla_held_MPa"], 1.5, f"{pull:.0f} N in the screw")
    push = 100.0
    root = (FOOT["y"][1] - FOOT["y"][0]) * FOOT["t"] ** 2 / 6.0 * a["fill"]
    row("a flange's root, across the layers", "bending by a push along the body at the axis, ribs and tie rods left out", push * H_AXIS / root, "MPa", a["pla_held_MPa"], 1.5,
        f"{push:.0f} N along the body on one bracket alone (a hanging scale pulling the foot fore and aft at the knee's peak torque is 94 N); printed flat, this is the one place loaded across the layers")
    foot_y = YA + G.HIP_OFF[1] + G.KNEE_OFF[1]                               # the foot's plane
    cases = []
    for what, over in (("bench closed below its top", OVERHANG), ("open table", None)):
        cases.append((what, over))
    out = dict(taken=dict(foot_pressed_down_N=f_foot, leg_weight_N=round(leg_N, 1), on_the_nose_bracket_N=round(at_nose), on_the_core_brackets_N=round(at_core),
                          standing_foot_force_N=ld["standing_foot_force_N"]), method=L["method"], checks=rows)
    out["_board"] = dict(total=total, foot_y=foot_y, standing=float(ld["standing_foot_force_N"]) + leg_N)
    return out, row


def board_rows(L, row, overhang, what):
    """The board and the clamps with the board's edge `overhang` past the bench's edge."""
    total, foot_y = L["_board"]["total"], L["_board"]["foot_y"]
    arm = foot_y - (Y_EDGE - overhang)
    wide = BOARD["x"][1] - BOARD["x"][0]
    row(f"the board at the bench's edge, {what}", "bending, the foot pressed down as hard as the motors can", total * arm / (wide * BOARD["t"] ** 2 / 6.0), "MPa", 30.0, 3.0,
        f"{total * arm / 1000.0:.0f} N.m; 30 MPa is a low figure for plywood")
    sag = total * overhang ** 2 * (overhang / 3.0 + (foot_y - Y_EDGE) / 2.0) / (8000.0 * wide * BOARD["t"] ** 3 / 12.0)
    pad = 45.0
    for load, name in ((total, "the foot pressed down as hard as the motors can"), (L["_board"]["standing"], "the foot carrying its standing load")):
        row(f"each clamp, its pad {pad:.0f} mm back from the bench's edge, {what}", f"holding the board down, {name}", load * arm / pad / 2.0, "N", 1500.0, 1.5,
            "1500 N is a small F-clamp's rating; a one-handed bar clamp holds about 650 N")
    return round(sag, 2)


def dog_summary():
    return json.load(open(os.path.join(HERE, "stl", "capstan_dog_knees_back", "summary.json"), encoding="utf-8"))


# ================================================================== run
def build():
    dog = G.Dog()
    brackets = {name: bracket(name) for name in PLATES}
    return dog, brackets, hardware()


def main(quick=False, keep_sweep=False):
    """keep_sweep: take the sweep and the reach under the board from the stand.json already there (for a change that moves no solid)."""
    os.makedirs(OUT, exist_ok=True)
    old = json.load(open(os.path.join(OUT, "stand.json"), encoding="utf-8")) if keep_sweep else None
    dog, brackets, hw = build()
    rep = dict(what="bench stand for the front left leg: three printed brackets on a board; see cad/capstan_test_stand.py", frame="the body's: x forward, y left, z up, z = 0 on the hip axis",
               abduction_axis=dict(y=YA, z=ZA), axis_above_board_mm=H_AXIS, hip_axis_above_bench_top_mm=round(-Z_BENCH, 1),
               standing_foot_below_bench_top_mm=round(G.HIP_STANDING + D.FOOT_R + Z_BENCH, 1))
    # ---- the printed parts
    files, wrong = [], []
    for name, m in brackets.items():
        q = on_bed(name, m)
        b = q.bounding_box()
        size = [round(b[3] - b[0], 1), round(b[4] - b[1], 1), round(b[5] - b[2], 1)]
        closed = S.write_stl(q, os.path.join(OUT, f"stand_{name}.stl"))
        fits = max(size[0], size[1]) <= BED - 2 * EDGE and size[2] <= BED
        one = len(S.bodies(q)) == 1
        files.append(dict(file=f"stand_{name}.stl", what=PLATES[name]["what"], on_the_bed_mm=size, volume_cm3=round(q.volume() / 1000.0, 1), closed_solid=bool(closed), one_body=one,
                          fits_the_bed_with_12_mm_at_its_edge=bool(fits), plate_along_the_body_mm=list(PLATES[name]["x"]), foot_towards="the nose" if PLATES[name]["side"] > 0 else "the tail",
                          ribs_stand_to_mm_from_axis=[round(min(top, rib_top(name, y0)), 1) for y0, top in PLATES[name]["ribs"]],
                          holes=[dict(d_mm=round(2 * r, 1), y=round(y, 2), z=round(z, 2)) for r, y, z in holes(name)]))
        if not (closed and fits and one):
            wrong.append(f"stand_{name}.stl: closed {closed}, fits {fits}, one body {one}")
        print(f"stand_{name}: {size} mm, {files[-1]['volume_cm3']} cm3, closed {closed}, one body {one}", flush=True)
    rep["printed"] = files
    # ---- what is bought
    stack = M6["washer_h"] + M6["nut_h"]
    rod = (G.XC_BRACE[1] - G.XC_WALL[0]) + 2 * stack + 1.5
    rep["bought"] = [
        dict(item="plywood board, 18 mm", size_mm=[BOARD["x"][1] - BOARD["x"][0], BOARD["deep"], BOARD["t"]], count=1,
             note="any flat board 15 to 21 mm thick does; six 6.5 mm holes are drilled through it with the brackets as the pattern and countersunk from below"),
        dict(item="M6 threaded rod", length_mm=round(rod), count=2, note="the two tie rods between the wall and the brace brackets; flush with the nut at the brace's far face"),
        dict(item="M6 x 35 countersunk screw (ISO 10642)", count=6, note="two through the board from below into each bracket's flange; the head sits flush in the board"),
        dict(item="M6 x 20 hexagon head screw, threaded to the head (ISO 4017)", count=2, note="the abduction lock: each cuts its own thread in a 5.2 mm hole in the nose bracket"),
        dict(item="M6 nut", count=8 + 6 + 2, note="eight on the tie rods (two at each plate), six on the screws, one on each lock bolt as a spacer under its head"),
        dict(item="M6 washer", count=8 + 6 + 2, note="under every nut; one on each lock bolt"),
        dict(item="F-clamp, opening 100 mm or more, throat 80 mm or more", count=2, note="one at each end of the board where it crosses the bench's edge; not a one-handed bar clamp if the foot is to be pressed hard"),
        dict(item="30 x 42 x 7 bearing", count=3, note="the robot's own, one in each bracket: they go into the body afterwards"),
        dict(item="6 x 19 x 6 bearing (626)", count=1, note="the robot's own, in the brace bracket for the abduction drum's pin"),
    ]
    rep["board"] = dict(x=list(BOARD["x"]), y=[round(Y_EDGE - BOARD["deep"], 1), round(Y_EDGE, 1)], top_z=Z_TOP, outboard_edge_inboard_of_axis_mm=BOARD["edge"],
                        screw_holes_xy={name: [[round(x, 1), round(y, 1)] for x, y in bolt_xy(name)] for name in PLATES},
                        screw_holes_from_the_boards_tail_end_and_its_outboard_edge_mm={name: [[round(x - BOARD["x"][0], 1), round(Y_EDGE - y, 1)] for x, y in bolt_xy(name)] for name in PLATES})
    rep["tie_rods"] = [dict(y=round(YA + y, 1), z=round(ZA + z, 1), from_axis_mm=round(math.hypot(y, z), 1)) for y, z in TIES]
    # ---- checks
    rep["reach_check"] = reach_check()
    wrong += [f"{r['plate']}: {r['shape']} can be reached by the leg" for r in rep["reach_check"] if not r["ok"]]
    rep["seats"] = seat_check(dog, brackets, hw)
    wrong += [f"{r['part']} overlaps {r['stand']} by {r['overlap_mm3']} mm3" for r in rep["seats"] if r["overlap_mm3"] > D.CUT]
    # the robot's own running gaps are between the carriage (with its hubs and abduction sector) and the three plates
    slabs = {f"{n} plate": slab(n) for n in PLATES}
    extras = {f"{n} bracket's foot and ribs": brackets[n] - D.prism_x(outline(n).buffer(0.3), PLATES[n]["x"][0] - 0.01, PLATES[n]["x"][1] + 0.01) for n in PLATES}
    robot = {"wall plate": "core_wall", "brace plate": "core_brace", "nose plate": "end_plates"}           # the body's own plates, to hold the stand's against
    groups = dict(slabs, **extras, **{k.replace("_", " "): v for k, v in hw.items() if k not in ("bench", "lock_bolts")}, **{"bench closed below its top": bench_solid(OVERHANG)},
                  **{"robot's " + b: dog.body[b][0] for b in robot.values()})
    if old is not None:
        rep["sweep"], rep["reach_under_the_board"] = old["sweep"], old["reach_under_the_board"]
        own, rest, table = old["sweep"]["the_robots_own_running_gaps"], old["sweep"]["closest_ten"], old["reach_under_the_board"]["by_depth"]
        open_over = old["reach_under_the_board"]["overhang_for_an_open_table_with_a_top_up_to_50_mm_thick_mm"]
        wrong += [x for x in old["out_of_line"] if "comes within" in x or "overlaps the" in x or "reaches" in x]
    else:
        print("sweeping the leg ...", flush=True)
        rows, n, table = sweep(dog, groups, quick)
        on_robot = {(r["stand"][8:], r["link"]): r for r in rows if r["stand"].startswith("robot's ")}
        rows = [r for r in rows if not r["stand"].startswith("robot's ")]
        for r in rows:                                               # a plate may come as close to the leg as the robot's own plate does, and no closer
            twin = on_robot.get((robot.get(r["stand"]), r["link"]))
            if twin is not None:
                r["the_robots_own_plate_gap_mm"] = twin["gap_mm"]
        own = [r for r in rows if r["stand"].endswith(" plate") and (r["link"] == "scapula" or r["gap_mm"] >= r.get("the_robots_own_plate_gap_mm", -1.0) - 0.05)
               and r["gap_mm"] < GAP_ASKED]
        rest = [r for r in rows if r not in own]
        rep["sweep"] = dict(poses=n, links=["scapula (the carriage, its hubs and the abduction sector)", "thigh", "crank (the knee's sector)", "rod", "calf (the shank, spring and foot)"],
                            gap_asked_mm=GAP_ASKED, gaps_measured_up_to_mm=SEARCH,
                            running_gaps_note="gaps under what is asked that the robot has too: the carriage beside the three plates, and any link that passes a plate no closer than it passes the "
                                              "body's own plate at that station (the_robots_own_plate_gap_mm)",
                            the_robots_own_running_gaps=own, smallest_gap_to_anything_else_mm=min([r["gap_mm"] for r in rest] + [SEARCH]), closest_ten=rest[:10])
        wrong += [f"{r['link']} comes within {r['gap_mm']} mm of the {r['stand']} at {r['at_deg']}" for r in rest if r["gap_mm"] < GAP_ASKED]
        wrong += [f"the carriage overlaps the {r['stand']} by {r['overlap_mm3']} mm3 at {r['at_deg']}" for r in own if r["overlap_mm3"] > D.CUT]
        deepest = max(t["leg_reaches_inboard_of_the_boards_edge_mm"] for t in table)
        top_band = table[0]["leg_reaches_inboard_of_the_boards_edge_mm"]
        open_over = max(30.0, math.ceil((top_band + MARGIN) / 10.0) * 10.0)
        rep["reach_under_the_board"] = dict(
            note="how far inboard of the board's outboard edge any part of the leg comes, over the whole sweep, by depth below the bench's top. The bench's edge, and anything fixed "
                 f"under the bench, must stay {MARGIN:.0f} mm further in than this at its own depth.",
            by_depth=table, deepest_reach_mm=round(deepest, 1),
            overhang_for_a_bench_closed_below_its_top_mm=OVERHANG, overhang_for_an_open_table_with_a_top_up_to_50_mm_thick_mm=open_over,
            open_table_note="under an open table the leg swings in below the top: nothing may hang under the table within the reach given for its depth")
        if deepest + MARGIN > OVERHANG:
            wrong.append(f"the leg reaches {deepest:.0f} mm inboard of the board's edge: the drawn overhang of {OVERHANG:.0f} mm leaves less than {MARGIN:.0f} mm")
    rep["abduction_lock"] = lock_check(dog, hw["lock_bolts"])
    lk = rep["abduction_lock"]
    if not lk["nearest_parts_of_the_carriage"] or lk["nearest_parts_of_the_carriage"][0]["part"] != "end_plates":
        wrong.append("the lock bolts are nearest to something other than the end plate")
    wrong += [f"the lock bolts overlap the carriage's {r['part']} by {r['overlap_mm3']} mm3" for r in lk["nearest_parts_of_the_carriage"] if r["overlap_mm3"] > D.CUT]
    wrong += [f"the lock bolts come within {r['gap_mm']} mm of the carriage's {r['part']}" for r in lk["nearest_parts_of_the_carriage"][1:] if r["gap_mm"] < 1.0]
    wrong += [f"the lock does not stop the carriage turning with the {k.replace('_', ' ')} within 3 degrees" for k, v in lk["carriage_can_still_turn_deg"].items() if v is None]
    wrong += [f"the {k} comes within {v} mm of the lock bolts" for k, v in lk["nearest_moving_link_over_hip_and_knee_travel_mm"].items() if v < GAP_ASKED]
    if lk["loads"]["safety_factor"] < lk["loads"]["asked"] or lk["loads"]["bolt_safety_factor"] < 2.0:
        wrong.append(f"the lock: factor {lk['loads']['safety_factor']} in the plate, {lk['loads']['bolt_safety_factor']} in the bolt")
    L, row = loads()
    sag_closed = board_rows(L, row, OVERHANG, "bench closed below its top")
    sag_open = board_rows(L, row, open_over, "open table")
    L["taken"]["board_sags_at_its_edge_mm"] = dict(bench_closed_below_its_top=sag_closed, open_table=sag_open, note="E = 8000 MPa for plywood")
    del L["_board"]
    rep["loads"] = L
    weak = [r for r in L["checks"] if not r["ok"]]
    rep["loads"]["below_what_is_asked"] = [f"{r['part']}: {r['check']}: factor {r['safety_factor']} where {r['asked']} is asked" for r in weak]
    rep["not_drawn"] = ["the abduction motor's bolt circle in the wall bracket (the TYI 5008 is not measured; the same holes are missing in the robot's core wall)",
                        "the abduction driver board's mount and cover", "anything that stops the carriage sliding along its hubs: on the robot and here it is the 1.5 mm gap at each end plate",
                        "a lever: the thigh and the shank are the levers"]
    rep["swept_without"] = "the lock bolts: they are in only with abduction at 0, and are checked on their own (abduction_lock)"
    rep["out_of_line"] = wrong
    json.dump(rep, open(os.path.join(OUT, "stand.json"), "w", encoding="utf-8"), indent=1)
    print("own running gaps:", [(r["stand"], r["link"], r["gap_mm"], r.get("the_robots_own_plate_gap_mm"), r["overlap_mm3"]) for r in own])
    print("closest:", [(r["stand"], r["link"], r["gap_mm"], r["at_deg"]) for r in rest[:8]])
    print("reach under the board:", [(t["below_the_bench_top_mm"], t["leg_reaches_inboard_of_the_boards_edge_mm"]) for t in table], "open table overhang", open_over)
    print("seats:", [(r["part"], r["stand"], r["gap_mm"], r["overlap_mm3"]) for r in rep["seats"]])
    print("lock:", lk["nearest_parts_of_the_carriage"][:4], lk["carriage_can_still_turn_deg"], lk["nearest_moving_link_over_hip_and_knee_travel_mm"], lk["loads"])
    print("loads:", [(r["part"][:40], r["safety_factor"], r["ok"]) for r in L["checks"]])
    print("checks:", "all in line" if not wrong else wrong)
    return rep


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, keep_sweep="--keep-sweep" in sys.argv)
