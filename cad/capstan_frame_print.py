"""A leg's carriage as printed: the screws, inserts, tabs and bosses that join its frame.

    .venv/Scripts/python -X utf8 -W ignore cad/capstan_frame_print.py     # checks, then writes cad/stl/capstan_dog_knees_back/print_frame/

cad/capstan_dog.py draws the carriage's parts as plain solids that touch or overlap; nothing in it says how they are
held. This file takes those solids and adds what holds them, without moving or resizing any of them:

  standoffs      four stock 100 mm aluminium standoffs, 10 mm round (or 8 mm hexagon), tapped M4 at both ends, between the
                 inner plate and the outer plate. The plates stand 98.2 mm apart as drawn: each end of a standoff sits in a
                 pocket 0.9 mm deep, which also locates it. A countersunk M4 screw through the outer plate into each.
  end plates     the two end standoffs lie in the end plates (the model draws them there). Each end plate gains a boss round
                 its standoff, so the standoff ties it to the outer plate; at the inboard end the screw's hole lies partly in
                 the end plate and partly in the inner plate's end, and its countersunk head seats in both (flush, so that it
                 clears the board cover beside it).
  inner plate    two tabs at each end that sit in notches in the end plate (male and female), so the end plate cannot turn
                 about its standoff; a button head M4 into each of the two middle standoffs. Each end plate is printed in one
                 piece with its hub.
  outer skin     the outer plate gains a ledge 7 mm wide round its arms, 5 mm thick, under the skin; the skin's pieces are
                 screwed to it with M3 button heads in heat-set inserts, and stand 0.2 mm clear of the arms all round.
  lid            four M3 screws into inserts in the end plates' top edges, which are raised to meet the lid's underside.

Not here, because they need a measured part: the motors' bolt circle in the inner plate, the drums' fixing to the motors'
bells, the encoder magnets' holders, the boards' mounting and their covers. Also not here: the abduction sector's joint to
the long hub.

Frame: the carriage's (the scapula's), front left leg: x forward, y outboard, z up, origin on the abduction axis at the
hip's station. A right leg is the mirror image.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from manifold3d import Manifold
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402
import capstan_leg_print as P  # noqa: E402

D = G.D
OUT = os.path.join(HERE, "stl", "capstan_dog_knees_back", "print_frame")

Y_OUT = G.band_from(G.V_PLATE, G.V_AXIS)             # the outer plate, along y
Y_WALL = G.band_from(G.V_WALL, G.V_AXIS)             # the inner (wall) plate
STAND = [(x, z - G.ZA) for x, z in G.STANDOFFS]      # (x, z) of the four standoffs: two in the middle, one in each end plate
XE = G.X_CEND                                        # an end plate, along x
M4 = dict(clear_r=2.2, csk_r=4.3, csk_deep=2.1, head_r=3.8, head_h=2.2, thread=10.0)                # ISO 10642 countersunk, ISO 7380 button
M3 = dict(clear_r=1.7, head_r=2.85, head_h=1.65, insert_r=2.0)                                      # ISO 7380 button; a 4.0 mm hole for a heat-set insert
BOSS_R, BORE_R = 8.0, 5.15                           # round an end standoff; the standoff's bore and pockets
POCKET = 0.9                                         # each end of a 100 mm standoff sits this deep in its plate
TABS = ((2.0, 14.0), (22.0, 34.0))                   # z of the two tabs at each end of the inner plate
CLEAR = 0.30                                         # between a tab and its notch (cad/capstan_split.py's clearance)
LEDGE = dict(wide=7.0, v=(2.0, 7.0), off_cut=8.0)    # under the skin, round the outer plate's arms; mm from the outer face; left off this near the plate's cut
SKIN_GAP = 0.2                                       # between a skin piece and the arms
SKIN_PITCH = 60.0                                    # about one screw for this much ledge under a skin piece
CUT_X = 44.0                                         # where cad/capstan_split.py cuts the plates and the largest skin piece
LID_Y = (-8.0, 62.0)                                 # where the lid's screws are along each end plate's top edge
LID_INSERT, SKIN_INSERT = 6.5, 4.5                   # depth of the holes for the lid's inserts (5.7 mm long) and the skin's (4 mm long)
OWN = ("outer_plate", "outer_skin", "wall_plate", "standoffs", "end_plates", "lid", "hubs")


def cyl_z(r, z0, z1, x, y, seg=32):
    return Manifold.cylinder(z1 - z0, r, r, seg).translate([x, y, z0])


def cone_y(r0, r1, y0, y1, x, z, seg=48):
    """A cone along y: radius r0 at y0, r1 at y1."""
    return Manifold.cylinder(y1 - y0, r0, r1, seg).rotate([-90.0, 0.0, 0.0]).translate([x, y0, z])


def section_y(m, y):
    """A solid's outline at a given y, drawn in (x, z)."""
    from capstan_split import shape
    return shape(D.tf(m, D.rot_x(math.radians(-90.0))).slice(-y))


def filled(p, window=3000.0):
    """An outline without its small holes (bores); a hole larger than `window` mm2 is kept: it is a window between arms."""
    return unary_union([Polygon(g.exterior, [h for h in g.interiors if Polygon(h).area > window]) for g in (p.geoms if hasattr(p, "geoms") else [p])])


def by_lid(above):
    """The 40 mm under the lid's underside, or the 60 mm above it (the same surface the model's lid is drawn from)."""
    roll = lambda y: 5.0 * (max(0.0, y - (G.V_AXIS - 12.0)) / 12.0) ** 2           # noqa: E731
    xs = np.linspace(-XE[1], XE[1], 41)                                            # the model's own grid, so that the surfaces agree
    ys = np.concatenate([np.linspace(G.V_AXIS - G.LID["v"], G.V_AXIS - 12.0, 5), np.linspace(G.V_AXIS - 9.0, G.V_AXIS, 4)])
    up, t = (60.0, 60.0) if above else (0.0, 40.0)
    return G.sheet(xs, ys, lambda x, y: G.LID["z"] + G.hump(x) - roll(y) + up, t).translate([0.0, 0.0, -G.ZA])


def largest(m):
    """A print's main body, and the volume of the crumbs left off (cut off by a neighbour in the model)."""
    parts = sorted(m.decompose(), key=lambda q: -q.volume())
    return parts[0], float(sum(q.volume() for q in parts[1:]))


def lid_z(x, y):
    """The lid's underside at a point clear of its rolled edge."""
    return G.LID["z"] + G.hump(x) - G.ZA


def skin_screws(arms, skin_bodies):
    """Where the skin's screws go: on the middle of the ledge, spread along each piece."""
    edge = arms.buffer(LEDGE["wide"] / 2)
    pts = [ring.interpolate(s) for g in (edge.geoms if hasattr(edge, "geoms") else [edge]) for ring in [g.exterior] + list(g.interiors) for s in np.arange(0.0, ring.length, 2.0)]
    out = []
    for body in skin_bodies:
        ok = body.buffer(-(M3["head_r"] + 0.4))
        mine = [p for p in pts if ok.contains(p) and abs(p.x - CUT_X) > 12.0 and abs(p.x) < XE[0] - 8.0]
        if not mine:
            out.append([])
            continue
        chosen = []
        for side in ([q for q in mine if q.x < CUT_X], [q for q in mine if q.x > CUT_X]) if body.bounds[0] < CUT_X - 20.0 and body.bounds[2] > CUT_X + 20.0 else (mine,):
            if not side:
                continue
            n = max(2, int(math.ceil(len(side) * 2.0 / SKIN_PITCH)))
            some = [min(side, key=lambda p: (p.x, p.y))]
            while len(some) < n:
                far = max(side, key=lambda p: min(p.distance(c) for c in some))
                if min(far.distance(c) for c in some) < 25.0:
                    break
                some.append(far)
            chosen += some
        out.append([(round(p.x, 2), round(p.y, 2)) for p in chosen])
    return out


def build():
    """The carriage's prints (name -> solid), its hardware, where every fastener is, and the material that is new."""
    it = P.dog().leg_items("FL")
    outer0, skin0, wall0, stand0, ends0, lid0, hubs0 = (it[n][1] for n in OWN)
    under, above = by_lid(False), by_lid(True) + lid0
    y_skin = (Y_OUT[1] - G.T_SKIN, Y_OUT[1])
    arms = filled(section_y(outer0, (Y_OUT[0] + Y_OUT[1]) / 2))
    shroud = filled(section_y(outer0 + skin0, Y_OUT[1] - 0.5))
    ends_xz = [(x, z) for x, z in STAND if abs(x) > XE[0] - 5.0]
    # ---- the skin's pieces: clear of the arms, without the 1 mm rim round each end standoff (the outer plate takes that)
    rims = D.union([D.cyl_y(9.0, y_skin[0], y_skin[1], x, z, 64) for x, z in ends_xz]) ^ (outer0 + skin0)
    skin_all = skin0 - rims - above - D.prism_y(arms.buffer(SKIN_GAP), y_skin[0] - 1.0, y_skin[1] + 1.0)
    skin_bodies = sorted([q for q in skin_all.decompose() if q.volume() > 150.0], key=lambda q: -q.volume())
    left_off = skin_all.volume() - sum(q.volume() for q in skin_bodies)
    skin2 = [section_y(q, Y_OUT[1] - 0.5) for q in skin_bodies]
    where = dict(standoffs=[list(p) for p in STAND], lid=[[sx * (XE[0] + XE[1]) / 2, y] for sx in (1.0, -1.0) for y in LID_Y], skin=skin_screws(arms, skin2), tabs_z=[list(t) for t in TABS],
                 left_off_mm3=dict(skin_crumbs=round(left_off, 1), skin_above_the_lid=round(D.vol(skin0, above), 1)))

    # ---- the outer plate: ledge, rims, pockets, countersunk holes, the skin's inserts
    keep = sbox(-XE[0] + 0.2, -300.0, XE[0] - 0.2, 300.0).difference(sbox(CUT_X - LEDGE["off_cut"], -300.0, CUT_X + LEDGE["off_cut"], 300.0))
    ledge2 = arms.buffer(LEDGE["wide"]).intersection(shroud).difference(arms.buffer(-1.0)).intersection(keep)
    y_ledge = (Y_OUT[1] - LEDGE["v"][1], Y_OUT[1] - LEDGE["v"][0])
    ledge = D.prism_y(ledge2, *y_ledge) - above
    outer = outer0 + ledge + rims
    for x, z in STAND:
        outer = outer - D.cyl_y(M4["clear_r"], Y_OUT[0] - 1.0, Y_OUT[1] + 1.0, x, z, 32) - cone_y(M4["clear_r"], M4["csk_r"], Y_OUT[1] - M4["csk_deep"], Y_OUT[1], x, z) \
            - D.cyl_y(M4["csk_r"], Y_OUT[1] - 0.01, Y_OUT[1] + 1.0, x, z, 48) - D.cyl_y(BORE_R, Y_OUT[0] - 1.0, Y_OUT[0] + POCKET, x, z, 64)
    for pts in where["skin"]:
        for x, z in pts:
            outer -= D.cyl_y(M3["insert_r"], y_ledge[1] - SKIN_INSERT, y_ledge[1] + 1.0, x, z, 24)
    outer, where["left_off_mm3"]["outer_plate_above_the_lid"] = largest(outer - above)
    where["left_off_mm3"]["outer_plate_above_the_lid"] = round(where["left_off_mm3"]["outer_plate_above_the_lid"], 1)
    # ---- the skin's pieces, with their holes
    skins = []
    for q, pts in zip(skin_bodies, where["skin"]):
        for x, z in pts:
            q -= D.cyl_y(M3["clear_r"], Y_OUT[0], Y_OUT[1] + 1.0, x, z, 24)
        skins.append(q)
    # ---- the inner plate: tabs, pockets, holes for the two middle standoffs, part holes for the two end ones
    wall = wall0
    for sx in (1.0, -1.0):
        for z0, z1 in TABS:
            wall += G.box(*sorted((sx * (XE[0] - 1.0), sx * XE[1])), Y_WALL[0], Y_WALL[1], z0, z1)
    for x, z in STAND:
        wall = wall - D.cyl_y(M4["clear_r"], Y_WALL[0] - 1.0, Y_WALL[1] + 1.0, x, z, 32) - D.cyl_y(BORE_R, Y_WALL[1] - POCKET, Y_WALL[1] + 1.0, x, z, 64)
        if (x, z) in ends_xz:
            wall = wall - cone_y(M4["csk_r"], M4["clear_r"], Y_WALL[0], Y_WALL[0] + M4["csk_deep"], x, z) - D.cyl_y(M4["csk_r"], Y_WALL[0] - 1.0, Y_WALL[0] + 0.01, x, z, 48)
    # ---- the end plates, each with its boss, its notches, its hub and the lid's inserts
    ends, new = {}, [ledge, rims]
    for body in ends0.decompose():
        b = body.bounding_box()
        sx = 1.0 if b[0] > 0 else -1.0
        x0, x1 = sorted((sx * XE[0], sx * XE[1]))
        xs, zs = [(x, z) for x, z in ends_xz if x * sx > 0][0]
        up = G.box(x0, x1, Y_WALL[0], Y_OUT[1], b[5] - 2.0, b[5] + 30.0) ^ under                            # its top edge raised to the lid
        boss = D.cyl_y(BOSS_R, Y_WALL[1], Y_OUT[0], xs, zs, 64) ^ G.box(*sorted((sx * (XE[0] - BOSS_R - 1.0), sx * XE[1])), -100.0, 100.0, -100.0, 100.0)
        new += [up, boss]
        m = body + up + boss - outer0 - rims - skin0 - above
        m = m - D.cyl_y(BORE_R, Y_WALL[1] - POCKET, Y_OUT[0] + 1.0, xs, zs, 64) - D.cyl_y(M4["clear_r"], Y_WALL[0] - 1.0, Y_WALL[1] + 1.0, xs, zs, 32)
        m = m - cone_y(M4["csk_r"], M4["clear_r"], Y_WALL[0], Y_WALL[0] + M4["csk_deep"], xs, zs) - D.cyl_y(M4["csk_r"], Y_WALL[0] - 1.0, Y_WALL[0] + 0.01, xs, zs, 48)
        for z0, z1 in TABS:                                                                                    # open at the inboard edge: the tab drops in
            m -= G.box(x0 - 1.0, x1 + 1.0, Y_WALL[0] - 1.0, Y_WALL[1] + CLEAR, z0 - CLEAR, z1 + CLEAR)
        for y in LID_Y:
            top = lid_z((x0 + x1) / 2, y)
            m -= cyl_z(M3["insert_r"], top - LID_INSERT, top + 5.0, (x0 + x1) / 2, y, 24)
        hub = [h for h in hubs0.decompose() if (h.bounding_box()[0] + h.bounding_box()[3]) * sx > 0][0]
        hb = hub.bounding_box()
        root = D.cyl_x(G.R_HUB - 0.1, *sorted((sx * (XE[1] - 2.0), sx * (XE[1] + 1.0))), 0, 0, 96)             # the hub runs 2 mm into the plate: one print
        which = "long" if hb[3] - hb[0] > 40.0 else "short"
        ends[which], crumbs = largest(m + hub + root)
        where["left_off_mm3"][f"end_plate_{which}_hub_above_the_lid"] = round(crumbs, 1)
    # ---- the lid
    lid = lid0
    for x, y in where["lid"]:
        lid -= cyl_z(M3["clear_r"], 0.0, 200.0, x, y, 24)
    # ---- what is not printed: the standoffs, screw heads that stand proud, and the screws' shanks
    heads, shanks = [], []
    for x, z in STAND:
        if (x, z) not in ends_xz:
            heads.append(D.cyl_y(M4["head_r"], Y_WALL[0] - M4["head_h"], Y_WALL[0], x, z, 32))
        shanks.append(D.cyl_y(2.0, Y_WALL[0], Y_WALL[1] + M4["thread"] - 5.0, x, z, 24) + D.cyl_y(2.0, Y_OUT[0] - M4["thread"] + 5.0, Y_OUT[1], x, z, 24))
    for x, y in where["lid"]:
        top = lid_z(x, y) + G.LID["t"]
        heads.append(cyl_z(M3["head_r"], top, top + M3["head_h"], x, y, 24))
    for pts in where["skin"]:
        for x, z in pts:
            heads.append(D.cyl_y(M3["head_r"], Y_OUT[1], Y_OUT[1] + M3["head_h"], x, z, 24))
    standoffs = D.union([D.cyl_y(5.0, Y_WALL[1] - POCKET, Y_OUT[0] + POCKET, x, z, 32) for x, z in STAND])
    prints = dict(outer_plate=outer, inner_plate=wall, lid=lid, end_plate_long_hub=ends["long"], end_plate_short_hub=ends["short"])
    for i, q in enumerate(skins):
        prints[f"outer_skin_{i + 1}"] = q
    model = D.union([it[n][1] for n in OWN])
    return prints, dict(heads=D.union(heads), shanks=D.union(shanks), standoffs=standoffs, new=D.union(new) - model, model=model), where


def split_shapes():
    """For cad/capstan_split.py: the print shapes of the parts it cuts, by the model's names, and what its cuts must miss."""
    prints, hw, where = build()
    bores = [(f"skin screw {i + 1}", (x, 0.0, z), M3["insert_r"]) for i, (x, z) in enumerate(p for pts in where["skin"] for p in pts)]
    return dict(outer_plate=prints["outer_plate"], wall_plate=prints["inner_plate"], lid=prints["lid"], outer_skin=prints["outer_skin_1"]), bores


def strength(where):
    """Hand checks of the frame's joints, with sim/capstan/capstan_loads.py's allowables."""
    loads = json.load(open(os.path.join(os.path.dirname(HERE), "docs", "chase-dog", "capstan_loads.json"), encoding="utf-8"))["loads"]
    foot, pull = loads["foot_force_the_leg_motors_can_hold_N"], loads["rope_pull_on_each_drum_N"]
    peak, shear, fill = 30.0, 15.0, 0.70
    rows = []

    def row(what, check, value, allow, need, load):
        rows.append(dict(part=what, check=check, load=load, value_MPa=round(value, 1), allowable_MPa=allow, safety_factor=round(allow / value, 2), asked=need, ok=bool(allow / value >= need)))

    half = pull + foot                                        # the outer plate carries half the hip hub's load (half of both ropes' pull); the whole foot's load is added
    grip = Y_OUT[1] - Y_OUT[0] - POCKET - M4["csk_deep"]
    row("outer plate at its standoffs' screws", "bearing on the M4 screws: half of both ropes' pull and the whole foot's load, four screws sharing; the pockets and the screws' clamping left out",
        half / 4 / (4.0 * grip) / fill, peak, 2.0, f"{half:.0f} N")
    f = foot + 2 * pull                                       # more than the tabs at one end ever see
    row("inner plate's tabs", "shear: the two tabs at one end taking both ropes' pull and the foot's load", f / (2 * (TABS[0][1] - TABS[0][0]) * (Y_WALL[1] - Y_WALL[0])) / fill, shear, 2.0, f"{f:.0f} N")
    row("end plate's notches", "bearing under the tabs, the same load", f / (2 * (TABS[0][1] - TABS[0][0]) * (XE[1] - XE[0])) / fill, peak, 2.0, f"{f:.0f} N")
    row("end plate's boss round its standoff", "bearing on the standoff: one end plate taking the same load over the boss's length", f / (2 * BORE_R * (Y_OUT[0] - Y_WALL[1])) / fill, peak, 2.0, f"{f:.0f} N")
    arm = math.hypot(STAND[2][1], 20.0)                       # from the abduction axis to the end standoff
    f_abd = loads["motor_peak_Nm"]["collar"] * 1000.0 / arm
    row("end plate's boss round its standoff", "bearing: the abduction motor's peak taken at the long hub's end plate alone, on 30 mm of the boss", f_abd / (2 * BORE_R * 30.0) / fill, peak, 2.0, f"{f_abd:.0f} N")
    return dict(rows=rows, boss_wall_mm=round(BOSS_R - BORE_R, 2), note="hand estimates; the plates, hubs and standoffs themselves are in docs/chase-dog/capstan_loads.json")


def check(step=15.0):
    prints, hw, where = build()
    d = P.dog()
    it = d.leg_items("FL")
    rep = dict(where=where, counts_a_carriage=dict(standoffs=4, m4_countersunk=6, m4_button=2, lid_screws_and_inserts=len(where["lid"]),
                                                   skin_screws_and_inserts=sum(len(p) for p in where["skin"]), skin_screws_by_piece=[len(p) for p in where["skin"]]))
    names = list(prints)
    worst = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = D.vol(prints[a], prints[b])
            if v > 0.01:
                worst[f"{a} / {b}"] = round(v, 2)
        for h in ("shanks", "standoffs"):
            v = D.vol(prints[a], hw[h])
            if v > 0.01:
                worst[f"{a} / {h}"] = round(v, 2)
    rep["prints_cut_each_other_or_the_hardware_mm3"] = worst
    rep["every_print_one_body"] = {n: len([q for q in m.decompose() if q.volume() > 1.0]) for n, m in prints.items()}
    # how it goes together: the end plates drop onto the inner plate's tabs from the outboard side (with their standoffs in
    # them), the outer plate drops onto the standoffs and the end plates, the skins onto the outer plate, the lid from above
    steps = (0.3, 1.0, 2.0, 4.0, 7.0, 12.0, 25.0, 60.0, 120.0)
    skins = [n for n in prints if n.startswith("outer_skin")]
    order = [(n, [0.0, 1.0, 0.0], ["inner_plate"]) for n in ("end_plate_long_hub", "end_plate_short_hub")] \
        + [("outer_plate", [0.0, 1.0, 0.0], ["inner_plate", "end_plate_long_hub", "end_plate_short_hub", "standoffs"])] \
        + [(n, [0.0, 1.0, 0.0], ["outer_plate", "end_plate_long_hub", "end_plate_short_hub"] + [k for k in skins if k != n]) for n in skins] \
        + [("lid", [0.0, 0.0, 1.0], [k for k in prints if k != "lid"])]
    slide = {}
    for n, way, rest in order:
        there = D.union([prints[k] if k in prints else hw[k] for k in rest])
        slide[n] = round(max(D.vol(prints[n].translate([way[0] * s, way[1] * s, way[2] * s]), there) for s in steps), 3)
    rep["going_on_cuts_what_is_already_there_mm3"] = slide
    # what is new against every other solid of the leg and the body
    add = dict(printed=hw["new"], heads=hw["heads"])
    s_lo, s_hi = (math.degrees(v) for v in G.SHANK)
    hs = np.arange(math.degrees(G.RANGE["hip"][0]), math.degrees(G.RANGE["hip"][1]) + 0.1, step)
    ks = np.arange(math.degrees(G.RANGE["knee"][0]), math.degrees(G.RANGE["knee"][1]) + 0.1, step)
    poses = [(c, h, k) for c in (0.0, -30.0, 30.0) for h in hs for k in ks if s_lo - 1e-6 <= h + k <= s_hi + 1e-6]
    poses += [(c, math.degrees(G.STAND[1]), math.degrees(G.STAND[2])) for c in np.arange(-30.0, 30.1, 5.0)]
    touch, nearest = {}, {}
    for c, h, k in poses:
        T = G.Dog.frames("FL", tuple(math.radians(v) for v in (c, h, k)))
        placed = P.others(it, d.body, T, OWN)
        for name, m in add.items():
            pm = D.tf(m, T["scapula"])
            for other, v in P.hits(pm, placed).items():
                r = touch.setdefault(f"{name} / {other}", dict(poses=0, worst_mm3=0.0, first=[float(c), float(h), float(k)]))
                r["poses"] += 1
                r["worst_mm3"] = max(r["worst_mm3"], v)
            bb = pm.bounding_box()
            for other, om, ob in placed:
                if all(bb[i] - 5.0 < ob[i + 3] and ob[i] - 5.0 < bb[i + 3] for i in range(3)):
                    g = pm.min_gap(om, 5.0)
                    if g < nearest.get(name, (9.0, ""))[0]:
                        nearest[name] = (round(float(g), 2), other, [float(c), float(h), float(k)])
    rep["sweep"] = dict(poses=len(poses), new_material_mm3=round(add["printed"].volume(), 0), touches=touch,
                        nearest_other_part_mm={k: dict(gap=v[0], part=v[1], at_collar_hip_knee_deg=v[2]) for k, v in nearest.items()})
    dens = D.DENSITY_PLA * D.FILL_LEG
    printed = D.union(list(prints.values()))
    rep["mass_g"] = dict(added_print=round((printed - hw["model"]).volume() * dens, 1), removed_for_holes_pockets_and_overlaps=round((hw["model"] - it["standoffs"][1] - printed).volume() * dens, 1),
                         screws_and_inserts=round(8 * 1.6 + (len(where["lid"]) + rep["counts_a_carriage"]["skin_screws_and_inserts"]) * 0.9, 1),
                         standoffs_longer_by=round(4 * 2 * POCKET * math.pi * 25.0 * 2.70e-3, 1))
    rep["strength"] = strength(where)
    bad = [f"carriage: {k} overlap {v} mm3" for k, v in worst.items()]
    bad += [f"carriage: {n} comes out in {k} bodies" for n, k in rep["every_print_one_body"].items() if k != 1]
    bad += [f"carriage: {n} cuts what is already there as it goes on ({v} mm3)" for n, v in slide.items() if v > 0.01]
    bad += [f"carriage: {k} touch in {r['poses']} of {len(poses)} poses, worst {r['worst_mm3']} mm3" for k, r in touch.items()]
    bad += [f"carriage: {r['part']}, {r['check']}: factor {r['safety_factor']} against {r['asked']}" for r in rep["strength"]["rows"] if not r["ok"]]
    glued = [i + 1 for i, p in enumerate(where["skin"]) if len(p) < 2]
    rep["skin_pieces_glued_to_the_ledge"] = glued                      # too narrow for a screw
    bad += [f"carriage: skin piece {i} has no screw and is too large to glue" for i in glued if prints[f"outer_skin_{i}"].volume() > 1000.0]
    rep["out_of_line"] = bad
    return rep, prints, hw


def export(prints, rep):
    """The prints that cad/capstan_split.py does not cut (it cuts and writes the plates, the lid and the largest skin piece)."""
    import capstan_split as S
    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if old.endswith(".stl"):
            os.remove(os.path.join(OUT, old))
    rows = []
    for n, m in prints.items():
        if n in ("outer_plate", "inner_plate", "lid", "outer_skin_1"):
            continue
        if n.startswith("end_plate"):
            q = D.tf(m, D.rot_x(math.radians(90.0)))                          # standing on its inboard edge: the hub lies, the standoff's bore is upright
            way, hands = "standing on its inboard edge, the hub lying: supports under the hub only, and a brim", ("A", "B")
        else:
            q = D.tf(m, D.rot_x(math.radians(-90.0)))                         # the outer face down
            way, hands = "flat, the outer face down", ("L", "R")
        side, turn, height = S.smallest_square(q, [0.0, 0.0, 1.0])
        q = q.rotate([0.0, 0.0, turn])
        b = q.bounding_box()
        q = q.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
        fits = side <= S.BED - 2 * S.EDGE and height <= S.BED
        for hand in hands:
            f = f"{n}_{hand}.stl"
            closed = S.write_stl(q.mirror([1, 0, 0]) if hand in ("B", "R") else q, os.path.join(OUT, f))
            rows.append(dict(file=f, a_robot=2, on_the_bed=way, on_the_bed_mm=[round(float(b[3] - b[0]), 1), round(float(b[4] - b[1]), 1), round(float(height), 1)], square_needed_mm=round(float(side), 1),
                             fits_the_bed=bool(fits), closed_solid=bool(closed), volume_cm3=round(m.volume() / 1000.0, 2),
                             for_legs={"A": "front left and back right", "B": "front right and back left", "L": "left", "R": "right"}[hand]))
            if not fits or not closed:
                rep["out_of_line"].append(f"carriage: {f} " + ("does not fit the bed" if not fits else "is not a closed solid"))
    c = rep["counts_a_carriage"]
    rep["files"] = rows
    rep["cut_by_capstan_split"] = "the outer plate, the inner plate, the lid and the largest skin piece are cut for the bed and written, with these holes, tabs and ledges, by cad/capstan_split.py"
    rep["hardware_a_robot"] = {
        "aluminium standoff, 100 mm long, 10 mm round or 8 mm hexagon, M4 tapped at least 8 mm deep at both ends": 4 * c["standoffs"],
        "M4 x 12 countersunk screw (ISO 10642): outer plate to all four standoffs, and the inboard end of the two end standoffs": 4 * c["m4_countersunk"],
        "M4 x 12 button head screw (ISO 7380): inner plate to the two middle standoffs": 4 * c["m4_button"],
        "M3 heat-set insert, 5.7 mm long, 4.0 mm hole: lid": 4 * c["lid_screws_and_inserts"],
        "M3 x 6 button head screw (ISO 7380): lid": 4 * c["lid_screws_and_inserts"],
        "M3 heat-set insert, 4 mm long, 4.0 mm hole: outer skin": 4 * c["skin_screws_and_inserts"],
        "M3 x 5 button head screw (ISO 7380): outer skin": 4 * c["skin_screws_and_inserts"]}
    json.dump(rep, open(os.path.join(OUT, "frame.json"), "w", encoding="utf-8"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    rep, prints, hw = check()
    rows = export(prints, rep)
    print("fasteners a carriage:", rep["counts_a_carriage"])
    print("left off, mm3:", rep["where"]["left_off_mm3"], " glued skin pieces:", rep["skin_pieces_glued_to_the_ledge"])
    print("mass g:", rep["mass_g"], " going on:", rep["going_on_cuts_what_is_already_there_mm3"])
    print("sweep:", rep["sweep"]["poses"], "poses; nearest", rep["sweep"]["nearest_other_part_mm"])
    for r in rep["strength"]["rows"]:
        print(f"   {r['part']:38s} {r['check'][:70]:70s} {r['value_MPa']:5.1f} / {r['allowable_MPa']}  x{r['safety_factor']}")
    for r in rows:
        print(f"   {r['file']:30s} {r['on_the_bed_mm']} square {r['square_needed_mm']} {'' if r['fits_the_bed'] else 'DOES NOT FIT'}")
    print("checks:", "all in line" if not rep["out_of_line"] else "")
    for line in rep["out_of_line"]:
        print("   OUT OF LINE:", line)
