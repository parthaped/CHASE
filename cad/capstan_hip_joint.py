"""The joint between the hip's sector and the thigh, so that the two can be printed apart.

cad/capstan_dog.py draws the hip's sector as the top of the thigh: one part, 355 mm long, which no 220 mm bed takes.
Their only common ground is the 48 mm disc round the hub, and that disc is too small to be shared: the thigh needs all
16 mm of it for its sideways bending (factor 2.04 as one piece) and the sector's spokes need all 14 mm of theirs
(factor 2.41). So nothing is thinned. Instead:

  the thigh    keeps its whole head and hub, and gains two dovetail keys on the head, between the spokes, and a lip
               1 mm thick on its outboard face for the sector to stop against
  the sector   loses its hub disc and gains a ring round the head, 24.6 to 41 mm from the axis, with a socket for each
               key. It slides on along the hub from the inboard end until it meets the lip.
  a retainer   a printed plate on the head's inboard face, held by two M3 screws in heat-set inserts, keeps it there.

Each key has one seating flank, the one away from the middle spoke; each leans 35 degrees from the middle spoke's line, so they face it at 55 degrees, like the two sides of one wide dovetail with the middle spoke standing in it. The rope always
pulls the sector away from the head, and that pull seats the two flanks, which puts the rim where it was drawn and takes
out the play. The seating flanks touch as drawn (no clearance); the clearance is at the keys' other sides, at their
tips and at the ring's bore, where nothing is located. Two flanks, not four: with all four made to touch, a print that
comes out 0.05 mm proud would not go together at all (the first test fit of this joint showed it). Glue makes the seat
permanent.

The ring is new material, outside the envelope the clash sweeps were run on, so this file sweeps it itself. It replaces
the sector's hub disc, which the model counts twice (it lies inside the thigh's head).

Frame: the thigh's (y along the hub, outboard positive; the beam hangs towards -z). Angles are degrees from +z towards +x.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402

D = G.D

R_HEAD = 24.0                      # the thigh's round head, as the model draws it
Y_HEAD = (-8.0, 8.0)
R_RING = 41.0                      # the sector's ring, outer radius
BORE = 0.60                        # mm between the ring's bore and the head, all round: room for the ring to seat on the keys' flanks
TIP = 0.60                         # mm beyond a key's tip: as the bore, the ring comes this way when it seats on prints that came out proud
SIDE = 0.45                        # mm beside a key's other side: the ring moves that way a little when it seats on prints that came out proud
RING_Y = (-8.0, 7.0)               # the ring is 15 mm thick: the head's 16 less the lip
LIP_Y = (7.0, 8.0)
R_LIP = 27.0
KEY = dict(inner=16.0, outer=50.0, depth=9.0, seat=35.0)     # degrees either side of the middle spoke; mm out from the head; the seating flank's lean from the middle spoke's line
ROUND = 0.6
MOUTH = 1.2                        # the ring's outside corners are rounded to this, more than the fillet at a key's root
INSERT = dict(hole_d=4.0, deep=6.5, length=5.7, r=19.5)      # M3 heat-set insert, 5.7 mm long, in a 4.0 mm hole
PLATE = dict(r0=17.0, r1=34.0, t=2.4, hole_d=3.4, beyond=28.0)
SCREW = dict(d=3.0, length=8.0, head_d=5.7, head_h=1.65)     # M3 x 8 button head (ISO 7380)
PLA_PEAK, PLA_HELD, PLA_SHEAR, FILL = 30.0, 10.0, 15.0, 0.70  # as sim/capstan/capstan_loads.py
NEED_PEAK, NEED_HELD = 2.0, 1.5


def spokes():
    lo, hi = (math.degrees(v) for v in G.RANGE["hip"])
    a0, a1 = G.PHI_A - hi - G.ARC_MARGIN, G.PHI_A - lo + G.ARC_MARGIN
    e = math.degrees(6.0 / (G.R_LEG - 10.0))
    return a0 + e, (a0 + a1) / 2, a1 - e


SPOKES = spokes()
MID = SPOKES[1]                                                           # the keys stand either side of the middle spoke
KEY_AT = (MID - (KEY["inner"] + KEY["outer"]) / 2, MID + (KEY["inner"] + KEY["outer"]) / 2)
A_RING = (SPOKES[0] - 25.0, SPOKES[2] + 14.0)                             # the ring runs past the end spokes; the beam trims its lower end


def turned(p, a):
    """A shape drawn about +z, turned to the angle a."""
    return affinity.rotate(p, -a, origin=(0.0, 0.0))


def beam2():
    """The thigh's head and beam, seen along the hub."""
    return D.hull(D.circle(0, 0, R_HEAD), D.circle(0, -G.L_THIGH, 16.0))


def flank_end(r_tip):
    """Where a seating flank, drawn from the head's surface at KEY['outer'], reaches the radius r_tip (about +z, the +x key)."""
    a = np.array(at_r(R_HEAD, KEY["outer"]))
    f = np.array(at_r(1.0, KEY["seat"]))
    t = -(a @ f) + math.sqrt((a @ f) ** 2 - (a @ a - r_tip ** 2))
    return a, a + t * f, f


def key2(side, room=0.0):
    """One key about the middle spoke's line (+z here): side +1 or -1. room is the clearance left at its tip and at the side
    towards the middle spoke (0 for the key itself); the seating flank is the same for key and socket."""
    r_tip = R_HEAD + KEY["depth"] + room
    a, b, f = flank_end(r_tip)
    inner = KEY["inner"] - math.degrees((SIDE if room else 0.0) / R_HEAD)
    top = [at_r(r_tip, v) for v in np.linspace(math.degrees(math.atan2(b[0], b[1])), inner, 12)]
    p = Polygon([tuple(a - 3.0 * f), tuple(a)] + top + [at_r(R_HEAD - 3.0, inner)])
    return p if side > 0 else affinity.scale(p, -1.0, 1.0, origin=(0.0, 0.0))


def keys2(room=0.0):
    return [turned(key2(side, room), MID) for side in (-1.0, 1.0)]


def soften(p):
    """Round every outside corner and fill every inside one to ROUND."""
    return p.buffer(-ROUND, resolution=8).buffer(2 * ROUND, resolution=8).buffer(-ROUND, resolution=8)


def male2():
    """The head with its keys, seen along the hub."""
    return soften(unary_union([Point(0, 0).buffer(R_HEAD, resolution=96)] + keys2()))


def sockets2():
    """What is cut from the ring for the keys: the seating flanks as drawn, TIP beyond the tips, SIDE beside the other sides."""
    return unary_union(keys2(TIP))


def ring2():
    """The sector's ring, seen along the hub: round the head, clear of the beam, with its sockets."""
    body = G.ring_sector(R_HEAD + BORE, R_RING, A_RING[0], A_RING[1], 120)
    body = body.difference(beam2().buffer(BORE, resolution=32)).difference(sockets2())
    body = max(body.geoms, key=lambda g: g.area) if hasattr(body, "geoms") else body
    # every outside corner eased, the socket mouths among them: the flanks, not an edge, meet the keys' filleted roots
    return body.buffer(-MOUTH, resolution=8).buffer(MOUTH, resolution=8)


def lip2():
    return G.ring_sector(R_HEAD - 2.0, R_LIP, A_RING[0] + 2.0, A_RING[1] - 16.0, 96).union(unary_union(keys2()).buffer(1.5))


def at_r(r, a):
    return r * math.sin(math.radians(a)), r * math.cos(math.radians(a))


def sector_with_ring(sector):
    """The hip's sector as printed (cad/capstan_leg_print.py's, with its grooves and tensioners), its hub disc taken out
    and the ring put in."""
    m = sector - D.prism_y(beam2().buffer(BORE, resolution=32), -30.0, 30.0)
    m = m + D.prism_y(ring2(), *RING_Y) - D.prism_y(sockets2(), -30.0, 30.0)
    return D.union([q for q in m.decompose() if q.volume() > 1.0])


def thigh_with_keys(thigh):
    """The thigh as printed: the model's, with the keys, the lip, and the two holes for the retainer's inserts."""
    m = thigh + D.prism_y(male2(), *Y_HEAD) + D.prism_y(lip2(), *LIP_Y)
    for a in KEY_AT:
        x, z = at_r(INSERT["r"], a)
        m -= D.cyl_y(INSERT["hole_d"] / 2, Y_HEAD[0] - 1.0, Y_HEAD[0] + INSERT["deep"], x, z, 32)
    return m


def retainer():
    """The plate that keeps the sector on the head, and its two screws (for the clash sweep)."""
    plate = G.ring_sector(PLATE["r0"], PLATE["r1"], KEY_AT[0] - PLATE["beyond"], KEY_AT[1] + PLATE["beyond"], 96)
    plate = plate.buffer(-1.5).buffer(1.5)
    y1 = Y_HEAD[0]
    m = D.prism_y(plate, y1 - PLATE["t"], y1)
    screws = []
    for a in KEY_AT:
        x, z = at_r(INSERT["r"], a)
        m -= D.cyl_y(PLATE["hole_d"] / 2, y1 - PLATE["t"] - 1.0, y1 + 1.0, x, z, 32)
        screws.append(D.cyl_y(SCREW["head_d"] / 2, y1 - PLATE["t"] - SCREW["head_h"], y1 - PLATE["t"], x, z, 32)
                      + D.cyl_y(SCREW["d"] / 2, y1 - PLATE["t"], y1 - PLATE["t"] + SCREW["length"], x, z, 24))
    return m, D.union(screws)


# ================================================================== the test fit, seen along the hub
ERRORS = (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15)       # mm every printed surface stands out from where it was drawn
_HIP = [math.degrees(v) for v in G.RANGE["hip"]]
PULLS = (G.PHI_A - _HIP[1], G.PHI_A - (_HIP[0] + _HIP[1]) / 2, G.PHI_A - _HIP[0])     # where the motor's drum is, seen from the thigh: hip fully forward, mid travel, fully back


def seat(male, female, pull, reach=1.2, step=0.02):
    """Pull the ring along `pull` until it stops, letting it slip sideways as it will. Returns how far its centre ends up
    from the head's (along the pull, across it), or None when the ring does not go on at all."""
    pm = prep(male)
    u = np.array(at_r(1.0, pull))
    w = np.array(at_r(1.0, pull + 90.0))
    free = {}
    for t in np.arange(-0.6, 0.6 + 1e-9, step):
        col = [s for s in np.arange(-reach, reach + 1e-9, step) if not pm.intersects(affinity.translate(female, *(s * u + t * w)))]
        if col:
            free[round(float(t), 3)] = col
    if not free:
        return None
    # the ring goes on anywhere it is free; pulled, it ends where it can go no further along the pull
    t_best, s_best = max(((t, max(c)) for t, c in free.items() if max(c) < reach - 1e-6), key=lambda r: r[1], default=(None, None))
    if t_best is None:
        return dict(held=False)
    return dict(held=True, along=round(float(s_best), 2), across=round(float(t_best), 2), off_centre=round(float(math.hypot(s_best, t_best)), 2))


def swing(male, female, at, step=0.02):
    """How far the seated ring can still turn about the hub, each way, in degrees."""
    pm = prep(male.buffer(-0.004))
    f = affinity.translate(female, *at)
    out = []
    for sign in (1.0, -1.0):
        a = 0.0
        while a < 3.0 and not pm.intersects(affinity.rotate(f, sign * (a + step), origin=(0.0, 0.0))):
            a += step
        out.append(round(a, 2))
    return out


def test_fit():
    male, female = male2(), ring2()
    core = lambda p: p.buffer(-0.004)              # noqa: E731   touching is not cutting
    rows = {}
    for e in ERRORS:
        m, f = male.buffer(e, resolution=8) if e else male, female.buffer(e, resolution=8) if e else female
        row = dict(by_pull={})
        for pull in PULLS:
            r = seat(core(m), f, pull)
            if r is None:
                row["goes_on"] = False
                break
            row["goes_on"] = True
            if r["held"]:
                u, w = np.array(at_r(1.0, pull)), np.array(at_r(1.0, pull + 90.0))
                r["can_turn_deg"] = swing(m, f, tuple((r["along"] - 0.02) * u + r["across"] * w))
            row["by_pull"][f"{pull:+.0f}"] = r
        rows[f"{e:+.2f}"] = row
    return rows


# ================================================================== strength, by hand
def strength():
    peak = G.J["hip"]["output_peak_torque_Nm"] * 1000.0
    pull = float(G.J["hip"]["rope_pull_on_the_drum_N"])
    g = math.radians(90.0 - KEY["seat"])                      # a seating flank's normal, from the middle spoke's line
    w = RING_Y[1] - RING_Y[0]
    a, b, f = flank_end(R_HEAD + KEY["depth"])
    flank = float(np.linalg.norm(b - a)) - BORE - MOUTH - ROUND          # the flat of a seating flank that the ring bears on
    r_c = float(np.linalg.norm((a + b) / 2))
    mid = (a + b) / 2
    arm = abs(float(mid[0] * -f[0] - mid[1] * f[1]))           # the flank's push (square to it), about the hub
    neck = R_HEAD * math.radians(KEY["outer"] - KEY["inner"])
    rows = []

    def row(what, check, value, allow, need, load):
        rows.append(dict(part=what, check=check, load=load, value_MPa=round(value, 1), allowable_MPa=allow, safety_factor=round(allow / value, 2), asked=need, ok=bool(allow / value >= need)))

    f_t = peak / arm                                           # the whole drive on one flank: no glue, the other key not yet touching
    row("key on the thigh's head", "its seating flank in bearing, taking the hip motor's peak alone", f_t / (flank * w) / FILL, PLA_PEAK, NEED_PEAK, f"{f_t:.0f} N at {r_c:.0f} mm")
    row("key on the thigh's head", "shear across its neck, the same load", f_t / (neck * w) / FILL, PLA_SHEAR, NEED_PEAK, f"{f_t:.0f} N on {neck:.1f} x {w:.0f} mm")
    row("key on the thigh's head", "bending at its neck, the same load", f_t * KEY["depth"] / 2 / (w * neck ** 2 / 6) / FILL, PLA_PEAK, NEED_PEAK, f"{f_t:.0f} N at {KEY['depth'] / 2:.0f} mm")
    n_held = pull / (2 * math.cos(g))                          # each flank's share of the rope's steady pull
    row("key on the thigh's head", "its seating flank in bearing under the rope's pull, held", n_held / (flank * w) / FILL, PLA_HELD, NEED_HELD, f"{n_held:.0f} N a flank")
    row("key on the thigh's head", "the same with one flank taking the whole pull (ends of the hip's travel), held", pull / (flank * w) / FILL, PLA_HELD, NEED_HELD, f"{pull:.0f} N")
    row("key on the thigh's head", "shear across its neck under the rope's pull, one key taking all of it, held", pull / (neck * w) / FILL, PLA_HELD / 2, NEED_HELD, f"{pull:.0f} N")
    wall = R_RING - (R_HEAD + KEY["depth"] + TIP)
    row("sector's ring behind a socket", "tension, the whole rope pull through one side, held", pull / (wall * w) / FILL, PLA_HELD, NEED_HELD, f"{pull:.0f} N across {wall:.1f} x {w:.0f} mm")
    m_spoke = peak / G.R_LEG / 3 * (G.R_LEG - 10.0 - R_RING) / 2            # a spoke built in at both ends: its end moment
    row("sector's spokes, now from the ring", "bending at the ring, hip motor at its peak", m_spoke / (G.T_WEB * 12.0 ** 2 / 6) / FILL, PLA_PEAK, NEED_PEAK,
        f"{peak / G.R_LEG:.0f} N at the rim, spokes {G.R_LEG - 10.0 - R_RING:.0f} mm long")
    row("sector's ring behind a socket", "bending, if it took half a spoke's end moment alone (it lies on the head)", m_spoke / 2 / (w * wall ** 2 / 6) / FILL, PLA_PEAK, NEED_PEAK,
        f"{m_spoke / 2000:.2f} N m")
    hold = arm * pull / math.cos(g) / 1000.0                   # torque at which one seating flank comes unloaded (pull along the middle spoke, friction left out)
    c, r_sum = G.J["hip"]["centre_distance_mm"], G.J["hip"]["large_drum_radius_mm"] + (G.J["hip"]["small_drum_groove_mm"] + G.ROPE_D) / 2
    per_mm = 2 * math.sqrt(c * c - r_sum * r_sum) / c         # a crossed rope's length for each mm the two axes move apart
    return dict(rows=rows, rope_pull_N=pull, hip_peak_Nm=peak / 1000.0, seating_flank_mm=round(flank, 1), neck_mm=round(neck, 1), seated_without_glue_up_to_Nm=round(hold, 1),
                rim_off_centre_per_mm_of_print_error=round(2 / math.cos(g), 2), rope_path_changes_per_mm_off_centre=round(per_mm, 2),
                note="without glue, above that torque the sector can shift by the clearances and comes back when the torque drops; glued, it cannot")


# ================================================================== against everything else
def additions(sector_printed, thigh_model, sector_model):
    """What this joint adds outside the solids the model's clash sweeps used, in the thigh's frame."""
    new_sector = sector_with_ring(sector_printed)
    new_thigh = thigh_with_keys(thigh_model)
    plate, screws = retainer()
    old = thigh_model + sector_model
    near = D.cyl_y(R_RING + 10.0, -40.0, 40.0, 0, 0, 64)          # the rest of the two prints is the model's own, already swept
    return dict(ring=(new_sector - old) ^ near, keys_and_lip=(new_thigh - old) ^ near, retainer=plate, retainer_screws=screws), new_sector, new_thigh


def check(sector_printed, dog, others, hits, step=15.0):
    """others, hits: cad/capstan_leg_print.py's (every other solid placed; what a solid cuts)."""
    items = dog.leg_items("FL")
    thigh_model, sector_model = items["thigh_beam"][1], items["thigh_sector"][1]
    add, new_sector, new_thigh = additions(sector_printed, thigh_model, sector_model)
    plate, screws = retainer()
    rep = dict(keys_at_deg=[round(a, 1) for a in KEY_AT], spokes_at_deg=[round(a, 1) for a in SPOKES], ring_mm=dict(inner=R_HEAD + BORE, outer=R_RING, thick=RING_Y[1] - RING_Y[0]),
               key=dict(from_the_middle_spoke_deg=[KEY["inner"], KEY["outer"]], depth_mm=KEY["depth"], seating_flanks_lean_deg=KEY["seat"]),
               clearance_mm=dict(seating_flanks=0.0, key_tips=TIP, keys_other_sides=SIDE, bore=BORE))
    # 1. the two prints against each other, and what the pair is against the model's pair
    rep["sector_cuts_thigh_mm3"] = round(D.vol(new_sector, new_thigh), 3)
    rep["retainer_cuts_mm3"] = dict(thigh=round(D.vol(plate, new_thigh), 3), sector=round(D.vol(plate, new_sector), 3), screws_in_sector=round(D.vol(screws, new_sector), 3))
    rep["sector_rests_on_lip_mm2"] = round(float(ring2().intersection(lip2()).area), 1)
    rep["retainer_covers_ring_mm2"] = round(float(ring2().intersection(G.ring_sector(PLATE["r0"], PLATE["r1"], KEY_AT[0] - PLATE["beyond"], KEY_AT[1] + PLATE["beyond"], 96)).area), 1)
    slide = [round(D.vol(new_sector.translate([0.0, -s, 0.0]), new_thigh), 3) for s in (0.5, 2.0, 5.0, 10.0, 15.0, 20.0, 40.0, 60.0, 80.0)]
    rep["sliding_on_cuts_mm3"] = max(slide)
    dens = D.DENSITY_PLA * D.FILL_LEG
    rep["mass_g"] = dict(model_thigh_and_sector=round((thigh_model.volume() + sector_model.volume()) * dens, 1),
                         of_which_counted_twice=round(D.vol(thigh_model, sector_model) * dens, 1),
                         printed_thigh=round(new_thigh.volume() * dens, 1), printed_sector=round(new_sector.volume() * dens, 1), retainer=round(plate.volume() * dens, 1),
                         screws_and_inserts=round(2 * (0.6 + 0.5), 1))
    rep["mass_g"]["printed_pair_less_model"] = round(rep["mass_g"]["printed_thigh"] + rep["mass_g"]["printed_sector"] + rep["mass_g"]["retainer"] + rep["mass_g"]["screws_and_inserts"]
                                                     - rep["mass_g"]["model_thigh_and_sector"], 1)
    # 2. what is new, against every other solid over the leg's travel
    s_lo, s_hi = (math.degrees(v) for v in G.SHANK)
    hs = np.arange(math.degrees(G.RANGE["hip"][0]), math.degrees(G.RANGE["hip"][1]) + 0.1, step)
    ks = np.arange(math.degrees(G.RANGE["knee"][0]), math.degrees(G.RANGE["knee"][1]) + 0.1, step)
    poses = [(c, h, k) for c in (0.0, -30.0, 30.0) for h in hs for k in ks if s_lo - 1e-6 <= h + k <= s_hi + 1e-6]
    touch, nearest = {}, {}
    for c, h, k in poses:
        T = G.Dog.frames("FL", tuple(math.radians(v) for v in (c, h, k)))
        placed = others(items, dog.body, T, ("thigh_sector", "thigh_beam", "thigh_rope"))
        for name, m in add.items():
            pm = D.tf(m, T["thigh"])
            for other, v in hits(pm, placed).items():
                r = touch.setdefault(f"{name} / {other}", dict(poses=0, worst_mm3=0.0, first=[c, h, k]))
                r["poses"] += 1
                r["worst_mm3"] = max(r["worst_mm3"], v)
            bb = pm.bounding_box()
            for other, om, ob in placed:
                if all(bb[i] - 6.0 < ob[i + 3] and ob[i] - 6.0 < bb[i + 3] for i in range(3)):
                    g = pm.min_gap(om, 6.0)
                    if g < nearest.get(name, (9.0, ""))[0]:
                        nearest[name] = (round(float(g), 2), other, [float(c), float(h), float(k)])
    rep["sweep"] = dict(poses=len(poses), touches=touch, nearest_other_part_mm={k: dict(gap=v[0], part=v[1], at_collar_hip_knee_deg=v[2]) for k, v in nearest.items()})
    rep["test_fit_by_print_error"] = test_fit()
    rep["strength"] = strength()
    bad = []
    if rep["sector_cuts_thigh_mm3"] > 0.01 or rep["sliding_on_cuts_mm3"] > 0.01:
        bad.append("hip joint: the sector cuts the thigh, in place or sliding on")
    if max(rep["retainer_cuts_mm3"].values()) > 0.01:
        bad.append("hip joint: the retainer or its screws cut a print")
    for k, r in touch.items():
        bad.append(f"hip joint: {k} touch in {r['poses']} of {len(poses)} poses, worst {r['worst_mm3']} mm3")
    for e, r in rep["test_fit_by_print_error"].items():
        if float(e) <= 0.10 + 1e-9 and not r["goes_on"]:
            bad.append(f"hip joint: does not go together with every surface {e} mm proud")
    for r in rep["strength"]["rows"]:
        if not r["ok"]:
            bad.append(f"hip joint: {r['part']}, {r['check']}: factor {r['safety_factor']} against {r['asked']}")
    rep["out_of_line"] = bad
    return rep, new_sector, new_thigh
