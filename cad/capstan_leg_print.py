"""The rope-carrying parts of one leg as they are to be printed: the helical grooves cut into the three motor drums and
the three sectors, the rope laid in them, the rounded rim ends, the tensioners and their screws. And the thigh, because
the hip's sector is printed apart from it and keyed on (cad/capstan_hip_joint.py).

    .venv/Scripts/python cad/capstan_leg_print.py            # checks, then writes cad/stl/capstan_dog_knees_back/print/

cad/capstan_dog.py draws these parts as plain envelopes (a cylinder for a drum, a smooth rim for a sector) because the
simulation and the clash sweeps want simple solids. This file takes the same numbers and the same solids and adds what a
printer needs. It checks itself: the rope, drawn as a 1.3 mm tube along its whole path at the middle and both ends of
each joint's travel, must lie in its grooves without cutting into any part, and every detailed part must stay inside
the envelope the clash sweeps were run on.

How the rope lies (one rope; abduction has two, side by side, each the same):
  on the motor drum   WRAPS + 1 turns less the two short arcs where it leaves, in a helical groove. As the joint turns the
                      rope winds on at one side and off at the other, so the held turns walk along the drum.
  between the drums   the two free lengths cross (the inner tangent), each in a plane square to the axes.
  on the sector       two runs, one from each end of the rim, each in its own groove. Because the rope on the motor drum
                      walks, each run is a very shallow helix (ratio x the drum's pitch a turn) of the opposite hand to
                      the drum's, and the two runs are two parallel helices. Past the last point the rope ever leaves
                      from, each groove runs straight on to the rim's end.
  at each rim end     over a rounded nose and back under the rim to a tensioner.

Frames are those of cad/capstan_dog.py for the front left leg, which with all knees back is the leg as drawn. A right
leg is the mirror image (its helices have the other hand); a rear leg's abduction parts are mirrored fore and aft.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from manifold3d import Manifold, OpType

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402
import capstan_hip_joint as H  # noqa: E402

D = G.D
ROPE_R = G.ROPE_D / 2
GROOVE_R = G.GROOVE_W / 2                 # the groove is 10 percent wider than the rope (rope makers' rule for a round groove)
SPARE_TURNS = 0.5                         # groove cut beyond what the travel needs, at each end of a motor drum
LIP = (1.2, 1.2)                          # a raised ring at each open end of a drum's groove: height above the land, width
NOSE_R = 5.0                              # each rim end is rounded to half the rim's thickness: the rope turns back under the rim over it
RIM = 10.0


# ================================================================== the six rope joints' numbers
def joint(name):
    """Everything about one rope joint, in its sector's frame. Angles are degrees from +z towards the other in-plane
    axis (+x for hip and knee, whose axis is y; +y for abduction, whose axis is x); w is the coordinate along the axis."""
    j = G.J[name]
    r_s = (G.SMALL_ROOT + G.ROPE_D) / 2
    r_l = j["ratio"] * r_s
    c = j["centre_distance_mm"]
    alpha = j["rope_leaves_the_drums_deg"]
    pitch = j["groove_pitch_mm"]
    held = j["turns_held_on_motor_drum"]
    if name == "hip":
        lo, hi = (math.degrees(v) for v in G.RANGE["hip"])
        lam, margin, R = (G.PHI_A - hi, G.PHI_A - lo), G.ARC_MARGIN, G.R_LEG
        rim = G.band_from(G.V_BAND1, G.V_THIGH)
        frame, axis, drum_frame = "thigh", "y", "scapula"
        line = G.PHI_A                                              # where the motor is, seen from the joint's axis, in the drum's frame
        drum_c = (G.A_XZ[0], G.A_XZ[1] - G.ZA)                      # the drum's axis in its frame (x, z)
        axis_c = (0.0, -G.ZA)                                       # the joint's axis in the drum's frame
        w_off = float(G.HIP_OFF[1])                                 # the sector frame's origin along the axis, in the drum's frame
        drum_w = G.band_from(G.V_BAND1, G.V_AXIS)                   # the drum's band for this rope, in the drum's frame
    elif name == "knee":
        lo, hi = (math.degrees(v) for v in G.SHANK)
        lam, margin, R = (G.PHI_B - hi, G.PHI_B - lo), G.ARC_MARGIN, G.R_LEG
        rim = (-G.L_BAND / 2, G.L_BAND / 2)
        frame, axis, drum_frame = "crank", "y", "scapula"
        line = G.PHI_B
        drum_c = (G.B_XZ[0], G.B_XZ[1] - G.ZA)
        axis_c = (0.0, -G.ZA)
        w_off = float(G.HIP_OFF[1] + G.CRANK_OFF[1])
        drum_w = G.band_from(G.V_BAND2, G.V_AXIS)
    else:
        lo, hi = (math.degrees(v) for v in G.RANGE["collar"])
        a = math.degrees(math.atan2(G.M_YZ[0], G.M_YZ[1]))
        lam, margin, R = (a + lo, a + hi), G.COLLAR_MARGIN, G.R_ABD
        rim = (G.XC_BAND[0] - G.X_HIP, G.XC_BAND[1] - G.X_HIP)
        frame, axis, drum_frame = "scapula", "x", "base"
        line = a
        drum_c = (G.M_YZ[0] + G.YA, G.M_YZ[1] + G.ZA)               # (y, z) in the body's frame
        axis_c = (G.YA, G.ZA)
        w_off = float(G.X_HIP)
        drum_w = G.XC_BAND
    n = j["ropes"]
    travel = lam[1] - lam[0]
    turns = j["ratio"] * travel / 360.0
    lane = (held + turns) * pitch                                   # one rope's band on the motor drum, centre line to centre line
    aside = j["rim_groove_set_aside_mm"]                            # each run's groove on the rim is this far outside where the rope leaves the motor drum
    rim_in = (rim[0] + 0.5, rim[1] - 0.5)                           # the rim is 0.5 mm narrower than the band at each side
    spare = (rim_in[1] - rim_in[0]) - n * (lane + 2 * aside + 2 * GROOVE_R)
    between = spare / (n + 1) if n > 1 else 0.0                     # print between two ropes' lanes
    between = min(max(between, G.RIM_BETWEEN), 1.5) if n > 1 else 0.0
    edge = (spare - (n - 1) * between) / 2
    mids = [rim_in[0] + edge + GROOVE_R + aside + lane / 2 + k * (lane + 2 * aside + 2 * GROOVE_R + between) for k in range(n)]
    return dict(name=name, ratio=j["ratio"], r_s=r_s, r_l=r_l, c=c, alpha=alpha, pitch=pitch, held=held, turns=turns, lead=j["ratio"] * pitch,
                lam=lam, lam_mid=(lam[0] + lam[1]) / 2, margin=margin, a0=lam[0] - margin, a1=lam[1] + margin, R=R, root=R - G.LAND,
                rim=rim_in, band=rim, ropes=n, mids=mids, lane=lane, edge=edge, between=between, hand=+1.0, aside=aside, span=j["free_length_mm"],
                fleet=j["fleet_angle_deg"], frame=frame, axis=axis, drum_frame=drum_frame, line=line, drum_c=drum_c, axis_c=axis_c, w_off=w_off, drum_w=drum_w)


JOINTS = {n: joint(n) for n in ("hip", "knee", "collar")}


def at(axis, phi, r, w, centre=(0.0, 0.0)):
    """A point given by angle, radius and place along the axis, as (x, y, z)."""
    a = math.radians(phi)
    u, v = centre[0] + r * math.sin(a), centre[1] + r * math.cos(a)
    return (u, w, v) if axis == "y" else (w, u, v)


def w_leave(j, k, lam, run, on="drum"):
    """Where along the axis rope k leaves a drum at the joint angle lam, in the sector's frame: run 'A' is the one from the
    rim's a0 end. It leaves the rim `aside` further out than it leaves the motor drum, so the free length slants the way
    the grooves do."""
    w_a = j["mids"][k] - j["hand"] * j["held"] * j["pitch"] / 2 + j["hand"] * j["lead"] * (lam - j["lam_mid"]) / 360.0
    out = j["hand"] * j["aside"] if on == "rim" else 0.0
    return w_a - out if run == "A" else w_a + j["hand"] * j["held"] * j["pitch"] + out


RUN_OUT = 12.0        # degrees of groove past the last point a run ever leaves from, in the direction the rope leaves in, so the rope can rise out of it


def rim_run(j, k, run, step=1.0, upto=None, end_at=None):
    """One groove of the rim as (angle, w), from the rim's end inwards. upto: stop where the rope leaves at that joint angle
    (the rope); without it, the whole groove with its run-out (the cutter)."""
    lo, hi = j["lam"]
    drift = j["aside"] / j["span"] * math.radians(1.0) * j["r_l"]                        # mm of w a degree, along the free length's line
    if run == "A":
        first, last, end = lo - j["alpha"], hi - j["alpha"], j["a0"]
        w_of = lambda phi: (w_leave(j, k, min(max(phi + j["alpha"], lo), hi), "A", "rim")          # noqa: E731
                            + j["hand"] * drift * max(0.0, phi - last))
        stop = last + RUN_OUT if upto is None else upto - j["alpha"]
    else:
        first, last, end = hi + j["alpha"], lo + j["alpha"], j["a1"]
        w_of = lambda phi: (w_leave(j, k, min(max(phi - j["alpha"], lo), hi), "B", "rim")          # noqa: E731
                            - j["hand"] * drift * max(0.0, last - phi))
        stop = last - RUN_OUT if upto is None else upto + j["alpha"]
    end = end if end_at is None else end_at
    n = max(2, int(abs(stop - end) / step) + 1)
    return [(phi, w_of(phi)) for phi in np.linspace(end, stop, n)]


def drum_turns(j, k, lam=None, per_turn=48):
    """The rope's turns on the motor drum as (angle about the drum, w) in the drum's frame. With lam: only the turns held at
    that joint angle, as they lie in space. Without: the whole groove to cut, in the drum's own frame (which is the frame
    it is drawn in when the joint is at the middle of its travel)."""
    psi_a = j["line"] + 180.0 - j["alpha"]
    if lam is None:
        t0, t1, w0 = -j["turns"] / 2 - SPARE_TURNS, j["held"] + j["turns"] / 2 + SPARE_TURNS, w_leave(j, k, j["lam_mid"], "A")
    else:
        t0, t1, w0 = 0.0, j["held"], w_leave(j, k, lam, "A")
    n = max(2, int((t1 - t0) * per_turn) + 1)
    return [(psi_a - 360.0 * t, w0 + j["hand"] * j["pitch"] * t + j["w_off"]) for t in np.linspace(t0, t1, n)]


def drum_turned(j, lam):
    """How far the motor drum has turned from the middle of the travel when the joint is at lam (degrees, same sense as the angles)."""
    return j["ratio"] * (lam - j["lam_mid"])


# ================================================================== tubes and slots
def capsules(points, r, seg=10):
    balls = [Manifold.sphere(r, seg).translate(list(p)) for p in points]
    return Manifold.batch_boolean([Manifold.batch_hull([a, b]) for a, b in zip(balls, balls[1:])], OpType.Add)


def slot(points, outward, r, depth=4.0, seg=16):
    """A U-shaped cutter along a path: round at the bottom, open towards `outward` (one unit vector a point). The balls
    are made a little large so that their flat facets, not their corners, are at r: the groove is never under size."""
    r = r / math.cos(math.pi / seg)
    pairs = []
    for p, o in zip(points, outward):
        p, o = np.asarray(p, float), np.asarray(o, float)
        pairs.append(Manifold.batch_hull([Manifold.sphere(r, seg).translate(p.tolist()), Manifold.sphere(r, seg).translate((p + depth * o).tolist())]))
    return Manifold.batch_boolean([Manifold.batch_hull([a, b]) for a, b in zip(pairs, pairs[1:])], OpType.Add)


def radial(axis, phi):
    a = math.radians(phi)
    return (math.sin(a), 0.0, math.cos(a)) if axis == "y" else (0.0, math.sin(a), math.cos(a))


def groove_centre(root):
    return root + GROOVE_R                      # the cutter's centre: its bottom is on the groove's root


# ================================================================== the parts
def drum_groove_cutter(j, k):
    pts = drum_turns(j, k)
    r = groove_centre(G.SMALL_ROOT / 2)
    return slot([at(j["axis"], psi, r, w, j["drum_c"]) for psi, w in pts], [radial(j["axis"], psi) for psi, w in pts], GROOVE_R)


def rim_groove_cutter(j, k, run):
    pts = rim_run(j, k, run)
    r = groove_centre(j["root"])
    return slot([at(j["axis"], phi, r, w) for phi, w in pts], [radial(j["axis"], phi) for phi, w in pts], GROOVE_R)


def rope_solid(j, lam, r=ROPE_R, parts=("rim", "span", "drum", "tails"), slide=0.5):
    """The rope of one joint at joint angle lam, as tubes: on the sector (sector's frame), and the two free lengths and the
    turns on the drum (drum's frame). Returns {'sector': solid, 'drum': solid}."""
    ax = j["axis"]
    on_sector, on_drum = [], []
    for k in range(j["ropes"]):
        if "rim" in parts:
            for run in "AB":
                on_sector.append(capsules([at(ax, phi, j["r_l"], w) for phi, w in rim_run(j, k, run, upto=lam, end_at=nose(j, run)[0])], r))
        if "tails" in parts:
            on_sector += [tail_rope(j, t, slide, r) for t in tails(j) if t["rope"] == k]
        turns = drum_turns(j, k, lam)
        if "drum" in parts:
            on_drum.append(capsules([at(ax, psi, j["r_s"], w, j["drum_c"]) for psi, w in turns], r))
        if "span" in parts:                                         # drawn in the drum's frame: the sector's frame turns, the motor does not
            for run, (psi, w) in (("A", turns[0]), ("B", turns[-1])):
                sign = -1.0 if run == "A" else 1.0
                p_rim = at(ax, j["line"] + sign * j["alpha"], j["r_l"], w + sign * j["hand"] * j["aside"], j["axis_c"])
                on_drum.append(capsules([p_rim, at(ax, psi, j["r_s"], w, j["drum_c"])], r))
    return dict(sector=D.union(on_sector) if on_sector else None, drum=D.union(on_drum) if on_drum else None)


DOG = None


def dog():
    global DOG
    if DOG is None:
        DOG = G.Dog()
    return DOG


def envelope(j, what):
    """The plain solid cad/capstan_dog.py draws for a joint's drum or sector, in the frame this file uses for it."""
    d = dog()
    if j["name"] == "collar":
        return d.drive["abd_drum"][0].translate([0.0, G.YA, G.ZA]) if what == "drum" else d.core_end["abd_sector"][0]
    if what == "drum":
        return d.plane[j["name"] + "_drum"][0]
    return d.thigh["thigh_sector"][0] if j["name"] == "hip" else d.crank["knee_sector"][0]


def ring(axis, r0, r1, w0, w1, centre):
    f = G.ring_y if axis == "y" else G.ring_x
    return f(r0, r1, w0, w1, *centre)


def groove_span(j):
    """Along the axis, in the drum's frame: from the first groove's outer edge to the last one's, spare turns included."""
    ws = [w for k in range(j["ropes"]) for psi, w in drum_turns(j, k)]
    return min(ws) - GROOVE_R, max(ws) + GROOVE_R


def drum_part(j):
    """A motor drum as printed: flange, grooved body, a lip at each open end of the grooves, and the bore for its 6 mm steel pin."""
    m = envelope(j, "drum")
    for k in range(j["ropes"]):
        m -= drum_groove_cutter(j, k)
    g0, g1 = groove_span(j)
    lips = []
    for edge, sign in ((g0, -1.0), (g1, 1.0)):
        if sign < 0:                                               # the lip next to the flange: a plain ring
            lips.append(ring(j["axis"], G.R_PIN - 0.5, G.R_PIN + LIP[0], edge - 0.3 - LIP[1], edge - 0.3, j["drum_c"]))
            continue
        # the far lip is uppermost when the drum is printed flange down, so its underside rises at 45 degrees and needs no
        # support; it stops 0.3 mm short of the bearing beside the band
        stop = min(edge + 0.3 + LIP[1], max(j["drum_w"]) + 0.7)
        h = min(LIP[0], stop - edge - 0.3)
        cone = Manifold.cylinder(h, G.R_PIN - 0.01, G.R_PIN + h, circular_segments=64)
        cone += Manifold.cylinder(stop - edge - h, G.R_PIN + h, G.R_PIN + h, circular_segments=64).translate([0.0, 0.0, h])
        cx, cz = j["drum_c"]
        lips.append(cone.rotate([-90.0, 0.0, 0.0]).translate([cx, edge, cz]) if j["axis"] == "y" else cone.rotate([0.0, 90.0, 0.0]).translate([edge, cx, cz]))
    lips = D.union(lips)
    bore = (D.cyl_y if j["axis"] == "y" else D.cyl_x)(G.DRUM_PIN_R + 0.05, -400.0, 400.0, *j["drum_c"], 48)
    return m + lips - bore, lips - envelope(j, "drum")


def sector_part(j):
    """A sector as printed: the two grooves of each rope, rounded rim ends, and a pocket, bore, nut slot and rope way for each tensioner."""
    m = envelope(j, "sector")
    for k in range(j["ropes"]):
        for run in "AB":
            m -= rim_groove_cutter(j, k, run)
    for end in "AB":
        m -= nose(j, end)[2]
    for t in tails(j):
        m -= tensioner_cuts(j, t)
    m = D.union([q for q in m.decompose() if q.volume() > 1.0])           # without the specks the cuts leave
    return H.sector_with_ring(m) if j["name"] == "hip" else m             # the hip's sector is a print of its own: cad/capstan_hip_joint.py


def allowed(j):
    """Where a printed sector may be: the model's envelope, and for the hip the ring that joins it to the thigh."""
    env = envelope(j, "sector")
    return env + D.cyl_y(H.R_RING + 0.1, H.RING_Y[0] - 0.01, H.RING_Y[1] + 0.01, 0, 0, 96) if j["name"] == "hip" else env


def check_tensioners():
    rows = {}
    for n, j in JOINTS.items():
        sector = sector_part(j)
        r = dict(slider_travel_mm=travel(j), take_up_a_rope_mm=2 * travel(j), ends=[])
        for t in tails(j):
            row = dict(end="a0" if t["end"] == "A" else "a1", rope=t["rope"] + 1, leaves_rim_mm_from_its_side_face=round(abs(shoe(j, t)["face"] - t["w"]), 2),
                       opens_to="+" if t["side"] > 0 else "-", at=[])
            for slide in (0.0, 0.5, 1.0):
                body, screws = tensioner_parts(j, t, slide)
                rope = tail_rope(j, t, slide)
                tp = tail_path(j, t, slide)
                E, F = tp["straight"]
                wh = unit(j["axis"], 0.0, "axis")
                side = math.degrees(math.atan2(abs((F - E) @ wh), float(np.linalg.norm((F - E) - wh * ((F - E) @ wh)))))
                row["at"].append(dict(slide=slide, rope_cuts_sector_mm3=round(D.vol(rope, sector), 3), rope_cuts_slider_mm3=round(D.vol(rope, body), 3),
                                      rope_cuts_screws_mm3=round(D.vol(rope, screws), 3), slider_cuts_sector_mm3=round(D.vol(body, sector), 3),
                                      screws_cut_sector_mm3=round(D.vol(screws, sector), 3), screws_cut_slider_mm3=round(D.vol(screws, body), 3),
                                      slider_outside_envelope_mm3=round((body - envelope(j, "sector")).volume(), 2),
                                      screws_outside_envelope_mm3=round((screws - envelope(j, "sector")).volume(), 1),
                                      rope_turns_sideways_deg=round(side, 1), free_piece_mm=round(float(np.linalg.norm(F - E)), 1)))
            r["ends"].append(row)
        rows[n] = r
    return rows


def turn_about(j, m, deg):
    """Turn a solid about a drum's axis, in the same sense as the angles."""
    cx, cz = j["drum_c"]
    if j["axis"] == "y":
        T = D.trans([cx, 0.0, cz]) @ D.rot_y(math.radians(deg)) @ D.trans([-cx, 0.0, -cz])
    else:
        T = D.trans([0.0, cx, cz]) @ D.rot_x(-math.radians(deg)) @ D.trans([0.0, -cx, -cz])
    return D.tf(m, T)


def pose(j, lam):
    """Joint angles of the front left leg that put this joint at lam (the others standing)."""
    q = list(G.STAND)
    if j["name"] == "hip":
        q[1] = math.radians(G.PHI_A - lam)
    elif j["name"] == "knee":
        q[2] = math.radians(G.PHI_B - lam) - q[1]
    else:
        q[0] = math.radians(lam - j["line"])
    return q


# ================================================================== the rim's ends and the tensioners
# Each rope end comes off the rim over a rounded nose, turns back under the rim and is clamped to a slider. The slider sits in a
# pocket in the tensioner block. One M3 screw, put in from the rim's end through a bore, passes through the slider into a square
# nut in the block's far wall: turning it draws the slider away from the rim's end and tightens the rope.
SLIDER = dict(length=9.0, across=8.5, tall=10.9, top=-0.4)        # mm along the rim, along the axis, towards the hub; its top below the rim's underside
PULL_Z, CLAMP_Z = -8.0, -3.9                                      # the pull screw's and the clamp screw's axes, below the rim's underside
CLAMP_X = 3.5                                                     # the clamp screw, from the slider's front
OPEN = 5.0                                                        # the slider's open face, in from the rim's side face: room for the rope, a washer and a screw head
POCKET_Z = -11.5
WASHER = (3.0, 0.5)                                               # M3 small washer (DIN 433): radius, thickness
HEAD = (2.75, 3.0)                                                # M3 socket head (ISO 4762): radius, height
NUT_SQ, NUT_HEX = (5.5, 1.8), (5.5, 2.4)                          # M3 square nut (DIN 562) and hexagon nut (ISO 4032): across flats, thick
CLEAR = 1.7                                                       # radius of a clearance hole for M3 (3.4 mm, ISO 273 normal)


def travel(j):
    return (G.TENSIONER_COLLAR if j["name"] == "collar" else G.TENSIONER[0]) - SLIDER["length"] - (5.0 if j["name"] == "collar" else 6.0)


def unit(axis, phi, what):
    a = math.radians(phi)
    if what == "radial":
        return np.array([math.sin(a), 0.0, math.cos(a)] if axis == "y" else [0.0, math.sin(a), math.cos(a)])
    if what == "tangent":                         # towards increasing angle
        return np.array([math.cos(a), 0.0, -math.sin(a)] if axis == "y" else [0.0, math.cos(a), -math.sin(a)])
    return np.array([0.0, 1.0, 0.0] if axis == "y" else [1.0, 0.0, 0.0])


def tails(j):
    """Every rope end of a joint: which end of the rim, where it comes off the rim along the axis, and which side face of the
    rim its slider opens to (the nearer one; with two ropes the end nearer the middle takes the other face)."""
    out = []
    for end, run in (("A", "A"), ("B", "B")):
        ws = [(rim_run(j, k, run)[0][1], k) for k in range(j["ropes"])]
        faces = {}
        if len(ws) == 1:
            w, k = ws[0]
            faces[k] = 1.0 if j["rim"][1] - w < w - j["rim"][0] else -1.0
        else:
            near = min(ws, key=lambda t: min(j["rim"][1] - t[0], t[0] - j["rim"][0]))
            faces[near[1]] = 1.0 if j["rim"][1] - near[0] < near[0] - j["rim"][0] else -1.0
            for w, k in ws:
                if k != near[1]:
                    faces[k] = -faces[near[1]]
        for w, k in ws:
            out.append(dict(end=end, rope=k, w=w, side=faces[k]))
    return out


def shoe(j, tail, slide=0.5):
    """The local frame of one tensioner (X along the rim towards the middle of the sector, Y along the axis, Z towards the
    rim; the origin under the rim at the middle of the pocket), as a 4 x 4 matrix into the sector's frame, and its numbers."""
    sg = 1.0 if tail["end"] == "A" else -1.0
    a_end = j["a0"] if tail["end"] == "A" else j["a1"]
    r_ref = j["R"] - RIM
    length = G.TENSIONER_COLLAR if j["name"] == "collar" else G.TENSIONER[0]
    r_mid = r_ref - G.TENSIONER[1] / 2
    a_start = a_end + sg * (math.degrees(12.0 / r_ref) + 1.0)
    pocket = SLIDER["length"] + travel(j)
    a_c = a_start + sg * math.degrees(pocket / 2 / r_mid)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = sg * unit(j["axis"], a_c, "tangent"), unit(j["axis"], a_c, "axis"), unit(j["axis"], a_c, "radial")
    T[:3, 3] = np.array(at(j["axis"], a_c, r_ref, 0.0))
    face = j["rim"][1] if tail["side"] > 0 else j["rim"][0]
    d = tail["side"]
    y_open = face - d * OPEN
    xs = -pocket / 2 + slide * travel(j)                              # the slider's front
    return dict(T=T, sg=sg, a_end=a_end, a_c=a_c, r_ref=r_ref, pocket=pocket, wall=length - pocket, face=face, d=d, y_open=y_open,
                y_in=y_open - d * SLIDER["across"], y_pull=y_open - d * SLIDER["across"] / 2, xs=xs,
                y_rope=y_open + d * ROPE_R, clamp=(xs + CLAMP_X, CLAMP_Z))


def lbox(x0, x1, y0, y1, z0, z1):
    y0, y1 = sorted((y0, y1))
    return G.box(x0, x1, y0, y1, z0, z1)


def nose(j, end):
    """The rounded end of the rim: centre (angle, radius), and what to cut off the square end, as a solid."""
    sg = 1.0 if end == "A" else -1.0
    a_end = j["a0"] if end == "A" else j["a1"]
    r_c = j["R"] - NOSE_R
    a_n = a_end + sg * math.degrees(NOSE_R / r_c)
    lo, hi = sorted((a_end - sg * 0.5, a_n))
    wedge = G.ring_sector(j["R"] - RIM - 0.01, j["R"] + 1.0, lo, hi, 12)
    a = math.radians(a_n)
    disc = G.Point(r_c * math.sin(a), r_c * math.cos(a)).buffer(NOSE_R, resolution=32)
    cut = wedge.difference(disc)
    prism = D.prism_y if j["axis"] == "y" else D.prism_x
    return a_n, r_c, prism(cut, j["rim"][0] - 1.0, j["rim"][1] + 1.0)


def tail_path(j, tail, slide=0.5, step=10.0):
    """A rope end from where its groove meets the nose: round the nose, across to the clamp screw, and once round it.
    Returns the points on the nose, the straight piece, the points round the screw (all in the sector's frame) and the
    outward direction at each nose point."""
    sh = shoe(j, tail, slide)
    ax, sg = j["axis"], sh["sg"]
    a_n, r_c, _ = nose(j, tail["end"])
    N = np.array(at(ax, a_n, r_c, 0.0))
    ro, te, wh = unit(ax, a_n, "radial"), -sg * unit(ax, a_n, "tangent"), unit(ax, a_n, "axis")
    rho = j["r_l"] - r_c                                              # the rope's centre round the nose
    C = (sh["T"] @ np.array([sh["clamp"][0], 0.0, sh["clamp"][1], 1.0]))[:3]
    C = C - wh * (C @ wh)                                             # in the plane w = 0
    rc = 1.5 + ROPE_R
    Dv = C - N
    L = float(np.linalg.norm(Dv))
    dh = Dv / L
    perp = np.cross(wh, dh) if ax == "y" else np.cross(dh, wh)
    beta = math.acos((rho - rc) / L)
    best = None
    for sign in (1.0, -1.0):
        n = math.cos(beta) * dh + sign * math.sin(beta) * perp
        th = math.atan2(n @ te, n @ ro) % (2 * math.pi)
        d = -math.sin(th) * ro + math.cos(th) * te                    # the way the rope runs at that point of the nose
        if d @ dh > 0:
            best = (n, th, d)
    n, th_e, d = best
    w0, w1 = tail["w"], sh["y_rope"]
    ths = np.linspace(0.0, th_e, max(3, int(math.degrees(th_e) / step) + 1))
    on_nose = [N + rho * (math.cos(t) * ro + math.sin(t) * te) + wh * w0 for t in ths]
    outward = [math.cos(t) * ro + math.sin(t) * te for t in ths]
    E, F = N + rho * n + wh * w0, C + rc * n + wh * w1
    th_c = math.atan2(n @ te, n @ ro)
    round_screw = [C + rc * (math.cos(t) * ro + math.sin(t) * te) + wh * w1 for t in np.linspace(th_c, th_c + math.radians(330.0), 23)]
    return dict(nose=on_nose, outward=outward, straight=[E, F], screw=round_screw, a_n=a_n, shoe=sh)


def tensioner_cuts(j, tail):
    """What one tensioner takes out of its sector."""
    sh = shoe(j, tail)
    d, half = sh["d"], sh["pocket"] / 2
    beyond = sh["face"] + d * 2.0
    cuts = [lbox(-half - 0.8, half + 0.2, sh["y_in"] - d * 0.2, beyond, POCKET_Z, 0.3),                                   # the pocket, open to the side face
            D.cyl_x(3.1, -half - 40.0, -half + 0.5, sh["y_pull"], PULL_Z, 32),                                           # the bore the pull screw goes in through
            D.cyl_x(CLEAR, half - 0.5, half + sh["wall"] + 1.0, sh["y_pull"], PULL_Z, 24),                               # through the far wall
            lbox(half + 1.5, half + 1.5 + NUT_SQ[1] + 0.3, sh["y_pull"] - d * (NUT_SQ[0] / 2 + 0.15), beyond,
                 PULL_Z - NUT_SQ[0] / 2 - 0.15, PULL_Z + NUT_SQ[0] / 2 + 0.15)]                                          # the square nut's slot, open to the side face
    m = D.tf(D.union(cuts), sh["T"])
    # the rope's way: a channel round the nose, and a slot from the nose to the clamp screw at both ends of the slider's travel, open towards the hub
    tp = tail_path(j, tail)
    channel = slot([p - o * (ROPE_R - GROOVE_R) for p, o in zip(tp["nose"], tp["outward"])], tp["outward"], GROOVE_R)
    ways = []
    for slide in (0.0, 1.0):
        t = tail_path(j, tail, slide)
        ways.append(t["straight"])
    down = -unit(j["axis"], tp["shoe"]["a_c"], "radial")
    pts = [ways[0][0], ways[0][1], ways[1][1]]
    fan = Manifold.batch_hull([Manifold.sphere(1.0, 12).translate((q + k * down).tolist()) for q in pts for k in (0.0, 14.0)])
    return m + channel + fan


def tensioner_parts(j, tail, slide=0.5):
    """One tensioner's loose parts, in the sector's frame: the printed slider, and its screws, washers and nuts."""
    sh = shoe(j, tail, slide)
    d, xs = sh["d"], sh["xs"]
    L, A = SLIDER["length"], SLIDER["across"]
    z1, z0 = SLIDER["top"], SLIDER["top"] - SLIDER["tall"]
    cx, cz = sh["clamp"]
    body = lbox(xs, xs + L, sh["y_in"], sh["y_open"], z0, z1)
    body -= D.cyl_x(CLEAR, xs - 1.0, xs + L + 1.0, sh["y_pull"], PULL_Z, 24)
    body -= D.cyl_y(CLEAR, min(sh["y_in"], sh["y_open"]) - 1.0, max(sh["y_in"], sh["y_open"]) + 1.0, cx, cz, 24)
    hexagon = Manifold.cylinder(NUT_HEX[1] + 0.2, (NUT_HEX[0] + 0.2) / math.sqrt(3), circular_segments=6).rotate([90, 0, 0])      # along y, from y = 0 to -(thickness)
    y_nut = sh["y_in"] + (NUT_HEX[1] + 0.2 if d > 0 else 0.0)
    body -= hexagon.translate([cx, y_nut, cz])
    # the corner the rope comes in over is cut back, so the rope reaches the clamp screw without touching the slider; where
    # the rope comes from over the slider (the end nearer the middle of a rim with two ropes) the cut goes that much deeper
    over = max(0.0, (sh["y_open"] - tail["w"]) * d)
    body -= lbox(xs - 1.0, xs + 2.0, sh["y_open"] - d * 2.5, sh["y_open"] + d * 1.0, cz - 3.5, z1 + 1.0)
    if over > 0.5:
        inv = np.linalg.inv(sh["T"])
        for at_slide in (0.0, 0.5, 1.0):                                     # the rope's line wherever the slider stands, as the slider sees it
            pts = [(inv @ np.append(q, 1.0))[:3] + np.array([(slide - at_slide) * travel(j), 0.0, 0.0]) for q in tail_path(j, tail, at_slide)["straight"]]
            body -= Manifold.batch_hull([Manifold.sphere(ROPE_R + 0.35, 12).translate((q + np.array([0.0, 0.0, k])).tolist()) for q in pts for k in (0.0, 8.0)])
    y_w = sh["y_open"] + d * G.ROPE_D                                        # the clamp washer's inner face: one rope's thickness off the slider
    screws = [D.cyl_y(1.5, *sorted((sh["y_in"] + d * 0.3, y_w + d * WASHER[1])), cx, cz, 16),
              D.cyl_y(HEAD[0], *sorted((y_w + d * WASHER[1], y_w + d * (WASHER[1] + HEAD[1]))), cx, cz, 24),
              D.cyl_y(WASHER[0], *sorted((y_w, y_w + d * WASHER[1])), cx, cz, 24),
              hexagon.scale([0.97, 1.0, 0.97]).translate([cx, y_nut, cz]),
              D.cyl_x(1.5, xs - WASHER[1], xs - WASHER[1] + 25.0, sh["y_pull"], PULL_Z, 16),                             # the pull screw, M3 x 25 (x 20 on abduction)
              D.cyl_x(HEAD[0], xs - WASHER[1] - HEAD[1], xs - WASHER[1], sh["y_pull"], PULL_Z, 24),
              D.cyl_x(WASHER[0], xs - WASHER[1], xs, sh["y_pull"], PULL_Z, 24),
              lbox(sh["pocket"] / 2 + 1.6, sh["pocket"] / 2 + 1.6 + NUT_SQ[1], sh["y_pull"] - NUT_SQ[0] / 2, sh["y_pull"] + NUT_SQ[0] / 2, PULL_Z - NUT_SQ[0] / 2, PULL_Z + NUT_SQ[0] / 2)]
    if j["name"] == "collar":
        screws[4] = D.cyl_x(1.5, xs - WASHER[1], xs - WASHER[1] + 20.0, sh["y_pull"], PULL_Z, 16)
    return D.tf(body, sh["T"]), D.tf(D.union(screws), sh["T"])


def tail_rope(j, tail, slide=0.5, r=ROPE_R):
    tp = tail_path(j, tail, slide)
    return capsules(tp["nose"] + tp["straight"][1:] + tp["screw"][1:], r)


OWN = dict(hip=("thigh_sector", "hip_drum"), knee=("knee_sector", "knee_drum"), collar=("abd_sector", "abd_drum"))
KEY = (1.45, 60.0)        # the 2.5 mm hexagon key that turns a pull screw: radius over its corners, the length that must be free


def hardware(j):
    """What the tensioners add outside a sector's own print, at both ends of every slider's travel, in the sector's frame;
    the drum's lips in the drum's frame; and each pull screw's key (the screw fully slack), in the sector's frame."""
    loose, keys = [], []
    for t in tails(j):
        for slide in (0.0, 1.0):
            body, screws = tensioner_parts(j, t, slide)
            loose += [body, screws]
        sh = shoe(j, t, 0.0)
        x_head = sh["xs"] - WASHER[1] - HEAD[1]
        keys.append((t, D.tf(D.cyl_x(KEY[0], x_head - KEY[1], x_head, sh["y_pull"], PULL_Z, 12), sh["T"])))
    return D.union(loose), drum_part(j)[1], keys


def others(leg_items, body, T, skip):
    """Every solid of the leg and the body but the named ones, placed, with its bounding box."""
    out = []
    for n, (link, m, kind, tag) in leg_items.items():
        if n not in skip and kind != "sweep":
            pm = D.tf(m, T[link])
            out.append((n, pm, pm.bounding_box()))
    for bn, ms in body.items():
        for m in ms:
            out.append((bn, m, m.bounding_box()))
    return out


def hits(m, placed):
    bb = m.bounding_box()
    return {n: round(D.vol(m, pm), 2) for n, pm, pb in placed if D.bb_hit(bb, pb) and D.vol(m, pm) > 0.05}


def check_hardware(step=15.0):
    """The tensioner hardware and the drum lips against every other solid of the front left leg and the body: hip and knee
    over every pair of angles the two motors can reach together at three abduction angles, abduction over its range."""
    d = dog()
    items = d.leg_items("FL")
    s_lo, s_hi = (math.degrees(v) for v in G.SHANK)
    hs = np.arange(math.degrees(G.RANGE["hip"][0]), math.degrees(G.RANGE["hip"][1]) + 0.1, step)
    ks = np.arange(math.degrees(G.RANGE["knee"][0]), math.degrees(G.RANGE["knee"][1]) + 0.1, step)
    poses = [(c, h, k) for c in (0.0, -30.0, 30.0) for h in hs for k in ks if s_lo - 1e-6 <= h + k <= s_hi + 1e-6]
    poses += [(c, math.degrees(G.STAND[1]), math.degrees(G.STAND[2])) for c in np.arange(-30.0, 30.1, 5.0)]
    hw = {n: hardware(j) for n, j in JOINTS.items()}
    rep = {n: dict(poses=len(poses), tensioners_touch={}, lips_touch={}) for n in JOINTS}
    for c, h, k in poses:
        T = G.Dog.frames("FL", tuple(math.radians(v) for v in (c, h, k)))
        for n, j in JOINTS.items():
            loose, lips, keys = hw[n]
            placed = others(items, d.body, T, OWN[n] + (OWN[n][0].replace("sector", "rope") if n != "collar" else "abd_rope", n + "_drum_rope" if n != "collar" else "abd_drum_rope", n + "_drum_pin" if n != "collar" else "abd_drum_pin"))
            for what, m, frame in (("tensioners_touch", loose, j["frame"]), ("lips_touch", lips, j["drum_frame"])):
                for name, v in hits(D.tf(m, T[frame]), placed).items():
                    row = rep[n][what].setdefault(name, dict(poses=0, worst_mm3=0.0, first=None))
                    row["poses"] += 1
                    row["worst_mm3"] = max(row["worst_mm3"], v)
                    row["first"] = row["first"] or [float(c), float(h), float(k)]
    # the key: at which angles of its own joint (the others standing) each pull screw can be reached
    for n, j in JOINTS.items():
        sector = sector_part(j)
        rep[n]["key"] = []
        for t, key in hw[n][2]:
            free = []
            for lam in np.arange(j["lam"][0], j["lam"][1] + 0.1, 2.5):
                q = pose(j, float(lam))
                T = G.Dog.frames("FL", q)
                placed = others(items, d.body, T, (OWN[n][0],))
                if not hits(D.tf(key, T[j["frame"]]), placed):
                    free.append(round(math.degrees(q[("collar", "hip", "knee").index(n)]) + (math.degrees(q[1]) if n == "knee" else 0.0), 1))
            rep[n]["key"].append(dict(end="a0" if t["end"] == "A" else "a1", rope=t["rope"] + 1, key_cuts_own_sector_mm3=round(D.vol(key, sector), 2),
                                      reachable_at=[min(free), max(free)] if free else None, angles_free=len(free)))
    return rep


# ================================================================== print files
OUT = os.path.join(HERE, "stl", "capstan_dog_knees_back", "print")
FILE = dict(hip=("hip_drum", "hip_sector"), knee=("knee_drum", "knee_sector"), collar=("abduction_drum", "abduction_sector"))


def on_the_bed(m, axis, flip=False):
    """Turn a part so that its axis stands upright, set it on the bed and centre it."""
    m = D.tf(m, D.rot_x(math.radians(90.0)) if axis == "y" else D.rot_y(math.radians(-90.0)))
    if flip:
        m = m.rotate([180.0, 0.0, 0.0])
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])


def flat_side_down(m, axis):
    """A sector on the bed on whichever side face gives it the larger footing."""
    a, b = on_the_bed(m, axis), on_the_bed(m, axis, flip=True)
    return a if a.slice(0.05).area() >= b.slice(0.05).area() else b


def slider_shapes():
    """The sliders of one front left leg in a slider's own frame (open face down, front towards -x), sorted into the
    different shapes there are, each with the hand it has on the robot."""
    kinds = {}
    for n, j in JOINTS.items():
        for t in tails(j):
            sh = shoe(j, t, 0.0)
            body = D.tf(tensioner_parts(j, t, 0.0)[0], np.linalg.inv(sh["T"])).translate([-sh["xs"], -sh["y_open"], 0.0])
            if sh["d"] < 0:
                body = body.mirror([0, 1, 0])
            hand = "a" if sh["sg"] * sh["d"] < 0 else "b"
            kind = "slider_crossed" if (sh["y_open"] - t["w"]) * sh["d"] > 0.5 else "slider"
            kinds.setdefault((kind, hand), dict(solid=body, used=[]))["used"].append(f"{n} {'a0' if t['end'] == 'A' else 'a1'} rope {t['rope'] + 1}")
            assert (kinds[(kind, hand)]["solid"] - body).volume() + (body - kinds[(kind, hand)]["solid"]).volume() < 0.01, (kind, hand, n)
    return kinds


def export_print():
    """One STL for each different printed rope part, as it lies on the printer's bed, in millimetres; and parts.json."""
    import capstan_split as S                                              # for the bed's size
    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if old.endswith(".stl"):
            os.remove(os.path.join(OUT, old))
    parts = []

    def write(name, m, **row):
        pieces = sorted((round(q.volume(), 2) for q in m.decompose()), reverse=True)
        t = D.to_tm(m)
        t.export(os.path.join(OUT, name + ".stl"))
        assert max(S.smallest_square(m, [0.0, 0.0, 1.0])[0] - (S.BED - 2 * S.EDGE), m.bounding_box()[5] - S.BED) <= 0.0, (name, "does not fit the bed as it lies")
        b = m.bounding_box()
        row["footing_mm2"] = round(m.slice(0.05).area(), 1)
        parts.append(dict(file=name + ".stl", size_mm=[round(b[3] - b[0], 1), round(b[4] - b[1], 1), round(b[5] - b[2], 1)], volume_cm3=round(m.volume() / 1000.0, 2),
                          triangles=len(t.faces), one_piece=len(pieces) == 1, loose_bits_mm3=pieces[1:], **row))

    for n, j in JOINTS.items():
        drum, sector = on_the_bed(drum_part(j)[0], j["axis"]), flat_side_down(sector_part(j), j["axis"])
        leg = "abduction" if n == "collar" else n
        sides = (("front_left_and_back_right", "front_right_and_back_left") if n == "collar" else ("left_legs", "right_legs"))
        for side, mirrored in zip(sides, (False, True)):
            tag = ("A" if not mirrored else "B") if n == "collar" else ("L" if not mirrored else "R")
            write(f"{FILE[n][0]}_{tag}", drum.mirror([1, 0, 0]) if mirrored else drum, joint=leg, for_legs=side, a_robot=2, on_the_bed="axis upright, flange down",
                  print="solid (100 percent), 0.12 mm layers, no supports")
            write(f"{FILE[n][1]}_{tag}", sector.mirror([1, 0, 0]) if mirrored else sector, joint=leg, for_legs=side, a_robot=2, on_the_bed="flat on a side face, axis upright",
                  print="0.2 mm layers, 4 walls, 40 percent infill, no supports; the layers then run round the rim, along the rope")
    count = {("slider", "a"): 12, ("slider", "b"): 12, ("slider_crossed", "a"): 4, ("slider_crossed", "b"): 4}
    shapes = slider_shapes()
    for (kind, hand), row in shapes.items():
        for h in ("a", "b"):
            m = D.tf(row["solid"], D.rot_x(math.radians(90.0)))            # the nut's recess on the bed, the face the rope is clamped on uppermost
            if h != hand:
                m = m.mirror([1, 0, 0])
            b = m.bounding_box()
            m = m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
            used = row["used"] if h == hand else [u + " (mirrored legs)" for u in row["used"]]
            write(f"{kind}_{h}", m, joint="tensioner", for_legs="see used_at", used_at_on_front_left=used if h == hand else None, a_robot=count[(kind, h)],
                  on_the_bed="the nut's recess down, the face the rope is clamped on up", print="solid, 0.12 mm layers, no supports")
    thigh = H.thigh_with_keys(dog().leg_items("FL")["thigh_beam"][1])
    thigh = D.tf(thigh, D.rot_x(math.radians(90.0))).rotate([180.0, 0.0, 0.0])          # the outboard face (the lip's) down
    side, turn, height = S.smallest_square(thigh, [0.0, 0.0, 1.0])
    assert side <= S.BED - 2 * S.EDGE and height <= S.BED, ("the thigh does not fit the bed", side, height)
    thigh = thigh.rotate([0.0, 0.0, turn])
    b = thigh.bounding_box()
    thigh = thigh.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
    plate = on_the_bed(H.retainer()[0], "y")
    for tag, side_name, mirrored in (("L", "left_legs", False), ("R", "right_legs", True)):
        write(f"thigh_{tag}", thigh.mirror([1, 0, 0]) if mirrored else thigh, joint="hip", for_legs=side_name, a_robot=2,
              on_the_bed=f"lying, the hub upright, the outboard face (the one with the lip) down, turned {turn:.1f} degrees to fit: {side:.1f} mm square",
              print="0.2 mm layers, 4 walls, 40 percent infill; supports under the beam (44.5 mm) and the cheek; keys and hub need none")
        write(f"hip_sector_retainer_{tag}", plate.mirror([1, 0, 0]) if mirrored else plate, joint="hip", for_legs=side_name, a_robot=2, on_the_bed="flat",
              print="solid, 0.2 mm layers, no supports")
    hardware_a_robot = {
        "M3 heat-set insert, 5.7 mm long, for a 4.0 mm hole: hip sector's retainer, in the thigh's head": 8,
        "M3 x 8 button head screw (ISO 7380): hip sector's retainer": 8,
        "M3 x 25 socket head screw (ISO 4762): pull screw, hip and knee": 16, "M3 x 20 socket head screw: pull screw, abduction": 16,
        "M3 x 10 socket head screw: rope clamp": 32, "M3 small washer (DIN 433, 6 mm across)": 64, "M3 square nut (DIN 562)": 32, "M3 hexagon nut (ISO 4032)": 32}
    json.dump(dict(units="mm", note="the rope parts, and the thigh with the hip sector's joint; see cad/capstan_leg_print.py and cad/capstan_hip_joint.py. L is a left leg's part as drawn, R its mirror image. A is the front left and back right abduction, B its mirror image.",
                   parts=parts, tensioner_hardware_a_robot=hardware_a_robot), open(os.path.join(OUT, "parts.json"), "w", encoding="utf-8"), indent=1)
    return parts


def check_grooves():
    rows = {}
    for n, j in JOINTS.items():
        drum, lips = drum_part(j)
        sector = sector_part(j)
        r = dict(turns_held=round(j["held"], 2), motor_turns_over_travel=round(j["turns"], 2), groove_pitch_mm=j["pitch"], rim_thread_lead_mm=j["lead"],
                 one_ropes_band_mm=round(j["lane"] + 2 * GROOVE_R, 2), rim_width_mm=round(j["rim"][1] - j["rim"][0], 1), rim_beside_the_grooves_mm=round(j["edge"], 2), rim_grooves_set_aside_mm=round(j["aside"], 2), fleet_angle_deg=j["fleet"],
                 print_between_two_ropes_mm=round(j["between"], 2) if j["ropes"] > 1 else None,
                 groove_mm=dict(width=round(2 * GROOVE_R, 2), depth=G.LAND, print_between_turns=round(j["pitch"] - 2 * GROOVE_R, 2)), at=[])
        g0, g1 = groove_span(j)
        r["drum_groove_from_to_mm"] = [round(g0, 2), round(g1, 2)]
        r["drum_band_mm"] = [round(v, 2) for v in sorted(j["drum_w"])]
        for lam in (j["lam"][0], j["lam_mid"], j["lam"][1]):
            rope = rope_solid(j, lam)
            thin = rope_solid(j, lam, r=0.1)
            turned = turn_about(j, drum, drum_turned(j, lam))
            T = G.Dog.frames("FL", pose(j, lam))
            to_drum = np.linalg.inv(T[j["drum_frame"]]) @ T[j["frame"]]        # the sector, seen from the drum's frame
            sector_there = D.tf(sector, to_drum)
            on_rim = rope_solid(j, lam, parts=("rim",))["sector"]
            r["at"].append(dict(
                joint_deg=round(lam, 1),
                rope_cuts_sector_mm3=round(D.vol(rope["sector"], sector), 3), rope_cuts_drum_mm3=round(D.vol(rope["drum"], turned), 3),
                free_lengths_cut_sector_mm3=round(D.vol(rope["drum"], sector_there), 3),
                rope_centre_above_rim_groove_mm=round(thin["sector"].min_gap(sector, 3.0) + 0.1, 3),
                rope_centre_above_drum_groove_mm=round(rope_solid(j, lam, r=0.1, parts=("drum",))["drum"].min_gap(turned, 3.0) + 0.1, 3),
                rope_on_rim_mm=round(on_rim.volume() / (math.pi * ROPE_R ** 2), 1)))
        r["sector_inside_its_envelope"] = bool((sector - allowed(j)).volume() < 0.01)
        r["drum_outside_its_envelope_mm3"] = round((drum - envelope(j, "drum")).volume(), 1)
        r["of_which_lips_mm3"] = round(lips.volume(), 1)
        rows[n] = r
    return rows


def report():
    """Run every check, write print/checks.json, and return it with the list of anything out of line."""
    rep = dict(grooves=check_grooves(), tensioners=check_tensioners(), hardware=check_hardware())
    rep["hip_joint"] = H.check(sector_part(JOINTS["hip"]), dog(), others, hits)[0]
    bad = list(rep["hip_joint"].pop("out_of_line"))
    for n, r in rep["grooves"].items():
        if not r["sector_inside_its_envelope"]:
            bad.append(f"{n}: the grooved sector is outside the envelope the clash sweeps used")
        for a in r["at"]:
            if a["rope_cuts_sector_mm3"] > 0.01 or a["rope_cuts_drum_mm3"] > 0.01:
                bad.append(f"{n} at {a['joint_deg']} deg: the rope cuts into a groove")
    for n, r in rep["tensioners"].items():
        for e in r["ends"]:
            for a in e["at"]:
                for k in ("rope_cuts_sector_mm3", "rope_cuts_slider_mm3", "slider_cuts_sector_mm3", "screws_cut_sector_mm3", "screws_cut_slider_mm3"):
                    if a[k] > 0.01:
                        bad.append(f"{n} {e['end']} rope {e['rope']} at slide {a['slide']}: {k} = {a[k]}")
    for n, r in rep["hardware"].items():
        for what in ("tensioners_touch", "lips_touch"):
            for other, row in r[what].items():
                bad.append(f"{n}: {what.replace('_', ' ')} {other} in {row['poses']} of {r['poses']} poses, worst {row['worst_mm3']} mm3")
        for k in r["key"]:
            if not k["reachable_at"] or k["key_cuts_own_sector_mm3"] > 0.01:
                bad.append(f"{n} {k['end']} rope {k['rope']}: the key cannot reach the pull screw")
    rep["out_of_line"] = bad
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "checks.json"), "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    rep = report()
    for n, r in rep["grooves"].items():
        print(f"{n:7s} pitch {r['groove_pitch_mm']} mm, {r['turns_held']} turns held, rim thread {r['rim_thread_lead_mm']:.1f} mm a turn, fleet angle {r['fleet_angle_deg']} deg, "
              f"slider travel {rep['tensioners'][n]['slider_travel_mm']} mm")
    print("checks:", "all in line" if not rep["out_of_line"] else "")
    for line in rep["out_of_line"]:
        print("   OUT OF LINE:", line)
    for row in export_print():
        print(f"   {row['file']:26s} {row['size_mm']}  x{row['a_robot']} a robot  {'' if row['one_piece'] else 'NOT ONE PIECE'}")
    print("wrote", OUT)
