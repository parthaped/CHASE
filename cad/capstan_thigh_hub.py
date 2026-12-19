"""The thigh and its hub as two prints, the hub pushed through the thigh's head until a latch in the head clicks into it.

Why: as one print (cad/capstan_leg_print.py) the thigh lies with its hub upright, and the hub stands 44.5 mm out of the
outboard face, so the whole beam hangs that high over the bed on supports. That print kept failing (2026-12-16).

  the thigh   loses its hub and gets a 30 mm bore through the head. It gains a boss round the bore on its outboard
              face (the hub's seat is then 23.1 mm long, not 16) and a latch: a curved arm cut out of the bore's
              wall at the bottom of the bore, where the head runs into the beam, in the thigh's own plane, with a
              tooth at its free end on the inboard face. The latch is at the bottom because a slot anywhere else thins
              one of the head's two walls, and those walls carry the load when the leg is pushed sideways (see
              ring_stress below). Either side of the latch the head is made wider, which gives back the section the
              slot takes from the beam. It prints lying on its inboard face, the beam flat on the bed.
  the hub     is the model's 29.8 mm cylinder with a cone-shaped stop flange just outboard of the boss, a notch for the
              tooth, and a flat along its whole length, on the side where the latch is. It is pushed in from the
              outboard side. The flat is there so the hub can be printed lying down, its layers along the axis, which
              is the way the load check of the hub assumes (sim/capstan/capstan_loads.py); it also prints standing on
              its inboard end without supports. Beyond the flange a short shoulder stands 0.2 mm from the inner ring of
              the knee sector's bearing.

  the cheek   at the knee is a third print. As one piece it hung 48 mm above the bed on supports that ran past the
              bed's edge. The post behind the knee (the model's bridge) stays on the thigh and prints standing; its top
              is 1.2 mm smaller all round, and the cheek is a flat plate with a socket that goes down over it onto
              that step. One M3 screw through the cheek's end into an insert in the post locks it, and the joint is
              glued: it is not meant to come apart. The cheek is 13 mm thick (the model's is 10), outwards. The cord
              pin's hole is opened at the post's top, so the pin can be put in.

Going in, the hub's chamfered end lifts the tooth; the tooth rides along the hub and drops into the notch when the
flange's cone meets the boss. The cone stops the hub going further in, the tooth stops it coming back out, and the tooth
in its notch stops it turning. To take it out again, lift the arm with a small screwdriver in its slot.

One hub serves left and right legs: it has a notch either side of its flat, and each thigh uses one of them.

Pushed in dry, the joint is strong enough for standing and walking many times over, but not for the worst case the
load checks take (abduction motor and leg motors both at their peaks at once): the head's walls round the bore then
see more than the checks allow. Glued in (the latch holds it while the glue sets) the head and hub are one piece again.

Frame: the thigh's (y along the hub, outboard positive; the beam hangs towards -z). Angles are degrees from +z towards +x.

    .venv/Scripts/python -X utf8 -W ignore cad/capstan_thigh_hub.py

Writes cad/stl/capstan_dog_knees_back/print_thigh_hub/: thigh_no_hub_L.stl, thigh_no_hub_R.stl, thigh_hub.stl,
thigh_hub_fit_ring.stl (the head alone, to try the fit before the long print) and thigh_hub.json with every check.
The model (cad/capstan_dog.py) and the one-piece print files are not changed.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from manifold3d import Manifold
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402
import capstan_hip_joint as H  # noqa: E402

D = G.D
OUT = os.path.join(HERE, "stl", "capstan_dog_knees_back", "print_thigh_hub")

R_SHAFT = G.R_HUB - 0.1                                  # 14.9: the hub as the model draws it, for 30 mm bearings
Y_HUB = (G.band_from(G.V_WALL, G.V_THIGH)[0], G.band_from(G.V_PLATE, G.V_THIGH)[1])
Y_HEAD = H.Y_HEAD                                        # the head, -8 to 8
# ---- the latch: an arm cut from the bore's wall, from its root round to its free end, with the tooth on the free end
ARM_ROOT, ARM_FREE = 215.0, 140.0                        # at the bottom of the bore, either side of straight down (180)
TOOTH = (141.0, 163.0)
TOOTH_IN = (1.25, 0.85)                                  # how far the tooth stands into the bore at TOOTH[0] (the free end) and at TOOTH[1]: less nearer the root, which lifts less
ARM_T, SLOT_W, END_GAP = 2.2, 1.4, 3.2                   # from the bore to the slot, the slot behind the arm (mm), the gap beyond its free end (degrees)
ARM_RELIEF = 0.2                                         # taken off the arm's inner face, all but the tooth: the hub bears on the solid bore either side, never on the arm
TOOTH_Y = (Y_HEAD[0], -4.4, -3.0)                        # full from the inboard face to -4.4, then a 45 degree ramp out to nothing at -3.0
# ---- the hub
FLAT_AT, FLAT_DEPTH = 180.0, 1.0                         # the flat it lies on to print, in the middle of the latch's arc, and how far it stands in from the round
RELIEF, RELIEF_HALF = 0.25, 45.0                         # mm taken off the round within 45 degrees of the flat, at the bearings only: that part prints as a steep overhang when lying, and must not come out proud of a bearing's bore
RELIEF_NOT = (Y_HEAD[0] - 4.0, 16.6)                     # no relief through the head: there the tooth needs the full round to bite on
CONE_Y, R_FLANGE = 15.1, 17.2                            # the stop flange: a 45 degree cone from the shaft at CONE_Y out to R_FLANGE
SHOULDER = dict(r=16.6, end=18.3)                        # then a shoulder that only the inner ring of the knee sector's bearing (at 18.5) could meet
CHAMFER_IN, CHAMFER_OUT = 1.8, 0.8                       # at the hub's inboard end (it lifts the tooth) and its outboard end
NOTCH = dict(side=1.5, floor=R_SHAFT - 1.5, y=(Y_HEAD[0] - 0.2, -2.6))     # the hub's notches: degrees wider than the tooth each side, their floor, their length
# ---- the thigh's bore
R_BORE = 15.0                                            # the bearings' own bore: 0.1 mm clear of the hub as drawn, all round
BOSS_R, BOSS_TOP = 20.0, 16.6                            # the boss on the outboard face: 1 mm inside the knee sector's bore (21), so it can never meet the sector or its crank
LATCH_ARC = (ARM_FREE - END_GAP - 2.0, ARM_ROOT + 3.0)   # the boss is left out over the latch
FLANK = dict(r=38.5, spans=((115.5, 150.0), (210.0, 262.0)), blend=4.0)   # the head made wider either side of the latch, in its own plane, to give back what the slot takes from the beam;
#                                                                            the first span starts clear of the hip sector's ring (it ends at 112.5). Nothing can be added on the outboard face
#                                                                            instead: the knee's rod crosses it 1.5 mm away.
# ---- the cheek at the knee, as its own print
KNEE_Z = -G.L_THIGH
POST = dict(x=-26.0, z=(KNEE_Z + 34.0, KNEE_Z + 52.0), r=G.BRIDGE_R)      # the model's bridge behind the knee: it stays on the thigh, standing up from it
CHEEK_Y = (G.band_from((G.V_SHANK - 9.0 - G.CHEEK_T, G.V_SHANK - 9.0), G.V_THIGH)[0], G.band_from((G.V_SHANK - 9.0 - G.CHEEK_T, G.V_SHANK - 9.0), G.V_THIGH)[1] + 3.0)
#                                                                          the cheek's inner face where the model has it (1 mm outside the shank); 13 mm thick, not 10, outwards
TENON_STEP = 1.2                                         # the post's top is this much smaller all round where the cheek sits: the step is the cheek's seat
TENON_FIT = 0.30                                         # between the post's top and the cheek's socket, all round: capstan_split.py's CLEAR, the clearance the fit coupon is for
CHEEK_RING = 6.0                                         # the cheek's wall round its socket
LOCK = dict(y=(CHEEK_Y[0] + CHEEK_Y[1]) / 2, hole_d=H.INSERT["hole_d"], deep=H.INSERT["deep"], clear_d=3.4, head_d=6.5)    # one M3 screw through the cheek's wall into a heat-set insert in the post's top end
PLA_PEAK, PLA_HELD, PLA_SHEAR, FILL = 30.0, 10.0, 15.0, 0.70              # as sim/capstan/capstan_loads.py
NEED_PEAK, NEED_HELD = 2.0, 1.5
E_PLA = 3000.0
SNAP_STRAIN = 0.012                                      # the strain a PLA arm is allowed for one assembly (a design figure from snap-fit practice, not measured here)


def at(r, a):
    return r * math.sin(math.radians(a)), r * math.cos(math.radians(a))


def cone_y(r0, r1, y0, y1, seg=128):
    """A cone along y: radius r0 at y0, r1 at y1."""
    return Manifold.cylinder(y1 - y0, r1, r0, circular_segments=seg).rotate([90, 0, 0]).translate([0, y1, 0])


def halfplane(a, d, big=80.0):
    """Everything no further than d from the axis in the direction a."""
    x, z = at(1.0, a)
    p = Polygon([(-big, -big), (big, -big), (big, big), (-big, big)])
    cut = Polygon([(d * x - big * z, d * z + big * x), (d * x + big * z, d * z - big * x), (d * x + big * z + 2 * big * x, d * z - big * x + 2 * big * z),
                   (d * x - big * z + 2 * big * x, d * z + big * x + 2 * big * z)])
    return p.difference(cut)


# ================================================================== the hub
def shaft2(relief=True):
    """The hub's section: the round with the flat; at the bearings also relieved near the flat."""
    pts = []
    for a in np.linspace(0.0, 360.0, 361)[:-1]:
        off = abs((a - FLAT_AT + 180.0) % 360.0 - 180.0)
        pts.append(at(R_SHAFT - (RELIEF if relief and off < RELIEF_HALF else 0.0), a))
    return Polygon(pts).intersection(halfplane(FLAT_AT, R_SHAFT - FLAT_DEPTH))


def notch_spans():
    """The two notches, one either side of the flat: the left legs' thigh uses the first, the right legs' the second."""
    one = (TOOTH[0] - NOTCH["side"], TOOTH[1] + NOTCH["side"])
    return one, (2 * FLAT_AT - one[1], 2 * FLAT_AT - one[0])


def notch2():
    return unary_union([G.ring_sector(NOTCH["floor"], R_SHAFT + 2.0, a0, a1, 48) for a0, a1 in notch_spans()])


def hub():
    """The hub as printed, in the thigh's frame, in place."""
    y0, y1 = Y_HUB
    r0, r1 = RELIEF_NOT
    m = D.prism_y(shaft2(), y0, r0) + D.prism_y(shaft2(False), r0, r1) + D.prism_y(shaft2(), r1, y1)
    flange = cone_y(R_SHAFT, R_FLANGE, CONE_Y, CONE_Y + (R_FLANGE - R_SHAFT)) + D.cyl_y(SHOULDER["r"], CONE_Y + (R_FLANGE - R_SHAFT) - 0.01, SHOULDER["end"], 0, 0, 128)
    m += flange ^ D.prism_y(halfplane(FLAT_AT, R_SHAFT - FLAT_DEPTH), CONE_Y - 1.0, SHOULDER["end"] + 1.0)
    # the notches: square at the inboard end (the wall the tooth locks against), sloped 45 degrees at the other so that they print standing up
    n0, n1 = NOTCH["y"]
    depth = R_SHAFT - NOTCH["floor"]
    cut = D.prism_y(notch2(), n0, n1 + depth)
    keep = cone_y(NOTCH["floor"], R_SHAFT + 2.0, n1, n1 + depth + 2.0)             # under the slope, the hub stays
    m -= cut - (keep ^ D.prism_y(notch2(), n1, n1 + depth + 2.0))
    # chamfers at the two ends
    for y, c, sign in ((y0, CHAMFER_IN, 1.0), (y1, CHAMFER_OUT, -1.0)):
        ring = D.cyl_y(R_SHAFT + 1.0, min(y, y + sign * c), max(y, y + sign * c), 0, 0, 128)
        inside = cone_y(R_SHAFT - c, R_SHAFT, y, y + c) if sign > 0 else cone_y(R_SHAFT, R_SHAFT - c, y - c, y)
        m -= ring - inside
    return m


def hub_model():
    return D.cyl_y(R_SHAFT, *Y_HUB, 0, 0, G.seg)


# ================================================================== the thigh
def tooth2():
    """The tooth seen along the hub: it stands further into the bore at the arm's free end."""
    aa = np.linspace(TOOTH[0], TOOTH[1], 27)
    inner = [at(R_BORE - (TOOTH_IN[0] + (TOOTH_IN[1] - TOOTH_IN[0]) * (a - TOOTH[0]) / (TOOTH[1] - TOOTH[0])), a) for a in aa]
    return Polygon([at(R_BORE + 0.3, a) for a in aa] + inner[::-1])


def slot2():
    """What is cut out of the head to free the arm: the slot behind it, rounded at the root, and the gap beyond its free end."""
    r0, r1 = R_BORE + ARM_T, R_BORE + ARM_T + SLOT_W
    slot = G.ring_sector(r0, r1, ARM_FREE - END_GAP, ARM_ROOT, 96).union(Point(*at((r0 + r1) / 2, ARM_ROOT)).buffer(SLOT_W / 2, resolution=16))
    gap = G.ring_sector(R_BORE - 3.0, r1, ARM_FREE - END_GAP, ARM_FREE, 8)
    return slot.union(gap)


def wedge(a0, a1, r=80.0):
    return Polygon([(0.0, 0.0)] + [at(r, a) for a in np.linspace(a0, a1, 60)])


def flank2():
    """What is added to the head's outline either side of the latch (drawn in the thigh's plane), blended into the beam."""
    base = H.beam2()
    lobes = unary_union([Polygon([(0.0, 0.0)] + [at(FLANK["r"], a) for a in np.linspace(a0, a1, 40)]) for a0, a1 in FLANK["spans"]])
    b = FLANK["blend"]
    closed = base.union(lobes).buffer(b, resolution=32).buffer(-2 * b, resolution=32).buffer(b, resolution=32)
    room = unary_union([wedge(a0 - 1.0, a1 + 6.0) for a0, a1 in FLANK["spans"]])
    return closed.intersection(room).union(lobes).difference(base).buffer(0.02).buffer(-0.02)


def outline2():
    return H.beam2().union(flank2())


def boss2():
    return G.ring_sector(R_BORE, BOSS_R, LATCH_ARC[1] - 360.0, LATCH_ARC[0], 200)


def thigh(one_piece):
    """The thigh as printed without its hub: cad/capstan_hip_joint.py's thigh_with_keys, bored, with the wider head, the boss and the latch."""
    y0, y1 = Y_HEAD
    m = one_piece + D.prism_y(flank2().buffer(0.05), y0, y1)
    m -= D.cyl_y(R_BORE, Y_HUB[0] - 5.0, Y_HUB[1] + 5.0, 0, 0, 192)
    m += D.prism_y(boss2(), y1, BOSS_TOP)
    m -= cone_y(R_SHAFT, R_SHAFT + (BOSS_TOP + 1.0 - CONE_Y), CONE_Y, BOSS_TOP + 1.0)                 # the seat for the flange's cone
    m -= D.prism_y(slot2(), y0 - 1.0, BOSS_TOP + 1.0)
    m -= D.prism_y(G.ring_sector(R_BORE - 0.05, R_BORE + ARM_RELIEF, ARM_FREE - 0.5, ARM_ROOT, 96), y0 - 1.0, y1 + 1.0)
    t0, t1, t2 = TOOTH_Y
    tooth = D.prism_y(tooth2(), t0, t2) - cone_y(R_BORE - (t2 - t1), R_BORE, t1, t2)          # the ramp on its outboard end: nothing left of it at t2
    return m + tooth


def post2(grow=0.0):
    x, (z0, z1), r = POST["x"], POST["z"], POST["r"]
    return D.hull(G.c(x, z0, r + grow), G.c(x, z1, r + grow))


def cyl_z(r, z0, z1, x, y, seg=32):
    return Manifold.cylinder(z1 - z0, r, r, circular_segments=seg).translate([x, y, z0])


def split_cheek(th):
    """The thigh without its cheek, and the cheek: (body, cheek), both in the thigh's frame, in place.
    The post behind the knee stays on the thigh. Above the cheek's inner face its section is TENON_STEP smaller, and the
    cheek is a plate with a socket that goes down over it onto the step. One M3 screw through the cheek's wall into an
    insert in the post's upper end locks it; the joint is glued."""
    y0, y1 = CHEEK_Y
    tenon = post2(-TENON_STEP)
    knee = sbox(-70.0, KNEE_Z - 30.0, 50.0, KNEE_Z + 80.0)
    body = th - D.prism_y(knee.difference(tenon), y0, y1 + 10.0)                 # the cheek off, and the step round the post's top
    body += D.prism_y(tenon, y0 - 0.5, y1)                                       # the post's top, up to the cheek's outer face
    body -= D.prism_y(tenon.buffer(0.2).difference(tenon.buffer(-0.6)), y1 - 0.6, y1 + 1.0)  # a lead-in at its top edge
    px, pz = G.CORD_ANCHOR[0], G.CORD_ANCHOR[1] + KNEE_Z
    body -= D.cyl_y(G.CORD_PIN_R + 0.1, y0 - 1.0, y1 + 1.0, px, pz, 24)          # the cord's pin now goes in from the top of the post
    top = POST["z"][1] + POST["r"] - TENON_STEP                                  # the post's upper end, where the lock screw goes in
    body -= cyl_z(LOCK["hole_d"] / 2, top - LOCK["deep"], top + 1.0, POST["x"], LOCK["y"])
    outline = D.hull(G.c(0.0, KNEE_Z, 16.0), post2(CHEEK_RING - TENON_STEP))
    cheek = D.prism_y(outline.difference(tenon.buffer(TENON_FIT)), y0, y1)
    cheek -= D.cyl_y(5.0, y0 - 1.0, y1 + 1.0, 0.0, KNEE_Z, 32)                   # the knee's pin, as the model has it
    end = POST["z"][1] + POST["r"] + CHEEK_RING - TENON_STEP                     # the cheek's upper end
    cheek -= cyl_z(LOCK["clear_d"] / 2, top - 1.0, end + 1.0, POST["x"], LOCK["y"])
    cheek -= cyl_z(LOCK["head_d"] / 2, end - 1.2, end + 1.0, POST["x"], LOCK["y"])        # a flat seat for the screw's head
    return body, cheek


def latch_only(th):
    """The arm and its tooth, cut out of the printed thigh (for the checks)."""
    zone = G.ring_sector(R_BORE - 3.0, R_BORE + ARM_T + 0.01, ARM_FREE - 0.01, ARM_ROOT, 96)
    return th ^ D.prism_y(zone, Y_HEAD[0] - 1.0, Y_HEAD[1] + 1.0)


# ================================================================== on the bed
def lie(m, turn_fit=True):
    """The thigh lying on its inboard face, turned to fit the bed, centred."""
    import capstan_split as S
    m = D.tf(m, D.rot_x(math.radians(90.0)))
    side, turn, height = S.smallest_square(m, [0.0, 0.0, 1.0])
    if turn_fit:
        m = m.rotate([0.0, 0.0, turn])
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]]), side, turn, height


def hub_lying(m):
    """The hub lying on its flat."""
    m = m.rotate([0.0, 180.0 - FLAT_AT, 0.0])               # the flat's direction to -z
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])


# ================================================================== strength, by hand
def section(poly):
    """Area, and second moments about the centroid, of a section drawn in (x, z): (A, Ixx about the x axis, Izz, c_x, c_z)."""
    def one(ring):
        x, z = np.array(ring.coords)[:-1].T
        x1, z1 = np.roll(x, -1), np.roll(z, -1)
        cr = x * z1 - x1 * z
        a = cr.sum() / 2
        cx, cz = ((x + x1) * cr).sum() / (6 * a), ((z + z1) * cr).sum() / (6 * a)
        ixx, izz = ((z * z + z * z1 + z1 * z1) * cr).sum() / 12, ((x * x + x * x1 + x1 * x1) * cr).sum() / 12
        return a, cx, cz, ixx, izz
    parts = []
    for g in (poly.geoms if hasattr(poly, "geoms") else [poly]):
        a, cx, cz, ixx, izz = one(g.exterior)
        s = 1.0 if a > 0 else -1.0
        parts.append((s * a, cx, cz, s * ixx, s * izz))
        for h in g.interiors:
            a, cx, cz, ixx, izz = one(h)
            s = -1.0 if a > 0 else 1.0
            parts.append((s * a, cx, cz, s * ixx, s * izz))
    A = sum(p[0] for p in parts)
    cx, cz = sum(p[0] * p[1] for p in parts) / A, sum(p[0] * p[2] for p in parts) / A
    return A, sum(p[3] for p in parts) - A * cz * cz, sum(p[4] for p in parts) - A * cx * cx, cx, cz


def sideways_modulus(th, z, dy=0.25):
    """Section modulus of the thigh for bending sideways, at the height z: the section is cut square to the beam, in (x, y)."""
    cs = th.slice(z)                                         # the thigh's frame has the beam along z, so a slice at z is square to the beam
    polys = [Polygon(p) for p in cs.to_polygons() if len(p) >= 3]
    if not polys:
        return 0.0, 0.0
    shape = polys[0]
    for p in polys[1:]:
        shape = shape.symmetric_difference(p)
    A, ixx, izz, cx, cy = section(shape)                     # here the polygon is in (x, y): "ixx" is about the x axis through the centroid
    b = shape.bounds
    return ixx / max(b[3] - cy, cy - b[1]), A


def ring_stress(shape, centre, P, no_contact=(), t=16.0, E=E_PLA, nu=0.35, r_out=42.0, fix_below=-27.0):
    """The head round the bore as a flat plate of four-node elements on a polar grid (plane stress), held across the beam
    below the head, with the hub's force P pressed on the bore as a cosine about the direction centre, on the bore's
    surface only where there is some (not on the arcs no_contact). Returns the largest tension in MPa and where.
    It leaves out what helps (the hub inside the ring stops its sides coming in; the boss and the pad on the outboard
    face) and what it cannot see (the force is not the same along the hub)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from shapely.prepared import prep
    rr = np.unique(np.round(np.concatenate([np.arange(R_BORE, r_out + 1e-9, 0.45), [R_BORE + ARM_T, R_BORE + ARM_T + SLOT_W, H.R_HEAD]]), 4))
    th = np.radians(np.arange(0.0, 360.0, 1.0))
    nt = len(th)
    X, Z = np.outer(rr, np.sin(th)).ravel(), np.outer(rr, np.cos(th)).ravel()
    inside = prep(shape)
    elems = [(i, j) for i in range(len(rr) - 1) for j in range(nt)
             if inside.contains(Point(*at((rr[i] + rr[i + 1]) / 2, math.degrees(th[j]) + 0.5)))]
    C = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    g = 1 / math.sqrt(3)

    def B_at(xy, xi, eta):
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)], [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        J = dN @ xy
        d = np.linalg.solve(J, dN)
        B = np.zeros((3, 8))
        B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = d[0], d[1], d[1], d[0]
        return B, abs(np.linalg.det(J))

    rows, cols, vals, mid = [], [], [], []
    for i, j in elems:
        n = [i * nt + j, (i + 1) * nt + j, (i + 1) * nt + (j + 1) % nt, i * nt + (j + 1) % nt]
        xy = np.array([[X[k], Z[k]] for k in n])
        ke = np.zeros((8, 8))
        for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
            B, dj = B_at(xy, xi, eta)
            ke += B.T @ C @ B * dj * t
        dof = np.array([[2 * k, 2 * k + 1] for k in n]).ravel()
        rows += list(np.repeat(dof, 8))
        cols += list(np.tile(dof, 8))
        vals += list(ke.ravel())
        mid.append((dof, B_at(xy, 0.0, 0.0)[0]))
    N = 2 * len(rr) * nt
    K = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    used = set(np.unique(np.array(rows)).tolist())
    w = np.zeros(nt)
    for j in range(nt):
        a = math.degrees(th[j])
        off = (a - centre + 180.0) % 360.0 - 180.0
        if abs(off) < 90.0 and 2 * j in used and not any(lo <= a % 360.0 <= hi for lo, hi in no_contact):
            w[j] = math.cos(math.radians(off))
    along = sum(w[j] * math.cos(th[j] - math.radians(centre)) for j in range(nt))
    f = np.zeros(N)
    for j in range(nt):
        f[2 * j], f[2 * j + 1] = P * w[j] / along * math.sin(th[j]), P * w[j] / along * math.cos(th[j])
    fixed = {2 * k + c for k in range(len(X)) for c in (0, 1) if Z[k] < fix_below and 2 * k in used}
    free = np.array(sorted(used - fixed))
    u = np.zeros(N)
    u[free] = spsolve(K[free][:, free].tocsc(), f[free])
    worst = (0.0, 0.0, 0.0)
    for (i, j), (dof, B) in zip(elems, mid):
        r, a = (rr[i] + rr[i + 1]) / 2, math.degrees(th[j]) + 0.5
        if at(r, a)[1] < fix_below + 5.0:
            continue                                         # the held edge
        if i == 0 and w[j] + w[(j + 1) % nt] > 0:
            continue                                         # right under the load
        sx, sz, sxz = C @ B @ u[dof]
        s1 = (sx + sz) / 2 + math.hypot((sx - sz) / 2, sxz)
        if s1 > worst[0]:
            worst = (float(s1), float(r), float(a))
    return worst


def strength(th, one_piece):
    loads = json.load(open(os.path.join(REPO, "docs", "chase-dog", "capstan_loads.json"), encoding="utf-8"))["loads"]
    side, foot, pull = float(loads["sideways_foot_force_abduction_can_hold_N"]), float(loads["foot_force_the_leg_motors_can_hold_N"]), float(loads["rope_pull_on_each_drum_N"])
    stand = float(loads["standing_foot_force_N"])
    m_side = side * G.HIP_STANDING + foot * (G.V_THIGH - G.V_SHANK)               # N mm, as capstan_loads.py takes it at the hip
    m_abd = side * G.HIP_STANDING                                                # the abduction motor's peak alone: what the bench test of abduction puts through the joint
    m_walk = 2.0 * stand * (G.V_THIGH - G.V_SHANK)                               # a trot: two feet carry the dog, each 31 mm outboard of its thigh
    rows = []

    def row(part, check, value, allow, need, load, unit="MPa", note="", model=False):
        sf = allow / value if value > 0 else 99.0
        rows.append(dict(part=part, check=check, load=load, value=round(value, 2), unit=unit, allowable=allow, safety_factor=round(sf, 2), asked=need, ok=bool(sf >= need),
                         hub_not_glued_only=model, note=note))

    side_text = f"{side:.0f} N sideways at the foot together with a {foot:.0f} N foot {G.V_THIGH - G.V_SHANK:.0f} mm outboard: {m_side / 1000:.1f} N m, abduction and leg motors at their peaks at once"
    # 1. the hub's seat in the head: a pin in a hole. The moment is carried by pressure that runs from one end of the seat to the other;
    #    round the bore the pressure is taken as a cosine, so its peak is 4/pi times the mean over the pin's width
    L = CONE_Y - Y_HEAD[0]
    d = 2 * R_SHAFT
    seat = lambda m, length: 4.0 / math.pi * 6.0 * m / (d * length ** 2) / FILL          # noqa: E731
    row("hub's seat in the thigh's head", "bearing pressure at the seat's ends from the sideways moment", seat(m_side, L), PLA_PEAK, NEED_PEAK, side_text,
        note=f"seat {L:.1f} mm long; through the head's 16 mm alone it would be {seat(m_side, 16.0):.1f} MPa (factor {PLA_PEAK / seat(m_side, 16.0):.2f})")
    half = math.radians((LATCH_ARC[1] - LATCH_ARC[0]) / 2)
    row("hub's seat in the thigh's head", "bearing under the hip rope's pull, held all the time, on the bore either side of the latch", pull / (2 * math.cos(half) * 8.0 * L) / FILL,
        PLA_HELD, NEED_HELD, f"{pull:.0f} N", note="taken on an 8 mm wide strip of bore at each edge of the latch, the pull aimed between them (the arm itself is relieved and carries none of it)")
    # 2. the head as a ring. The moment reaches the hub as two forces: at the top of the bore at the seat's inboard end, at the bottom at its outboard end
    p_end = 1.5 * m_side / L                                                     # the resultant of the triangular pressure on half the seat
    bored = H.beam2().union(unary_union(H.keys2())).difference(Point(0, 0).buffer(R_BORE, resolution=180))
    drawn = bored.union(flank2().buffer(0.05)).difference(Point(0, 0).buffer(R_BORE, resolution=180)).difference(slot2())
    with_ring = drawn.union(G.ring_sector(H.R_HEAD - 0.1, H.R_RING, H.A_RING[0], H.A_RING[1], 120))
    gap = [(LATCH_ARC[0], LATCH_ARC[1])]
    cases = [("top of the bore, at the seat's inboard end", 0.0, (), drawn, bored, with_ring),
             ("bottom of the bore, at the seat's outboard end, on the bore either side of the latch", 180.0, gap, drawn, bored, None)]
    ring = {}
    for name, centre, no, a_shape, b_shape, c_shape in cases:
        s_new, r_new, a_new = ring_stress(a_shape, centre, p_end, no)
        s_old = ring_stress(b_shape, centre, p_end)[0]
        s_ring = ring_stress(c_shape, centre, p_end, no)[0] if c_shape is not None else None
        f = lambda m, sig=s_new: PLA_PEAK / (sig / FILL * m / m_side)          # noqa: E731
        ring[name] = dict(tension_MPa=round(s_new, 1), at_radius_mm=round(r_new, 1), at_deg=round(a_new), the_same_head_with_no_latch_MPa=round(s_old, 1),
                          with_the_hip_sector_glued_on_MPa=None if s_ring is None else round(s_ring, 1),
                          factor=dict(motors_all_at_peak=round(f(m_side), 2), abduction_alone_at_its_peak=round(f(m_abd), 2), trotting=round(f(m_walk), 1)))
        row("thigh's head round the bore, hub pushed in dry", f"largest tension in the head as a flat plate, the hub's force at the {name}", s_new / FILL, PLA_PEAK, NEED_PEAK,
            f"{p_end:.0f} N from {side_text}", model=True,
            note=f"{s_new:.1f} MPa at radius {r_new:.1f}, {a_new:.0f} degrees; the same head bored with no latch {s_old:.1f} MPa"
                 + (f"; with the hip sector's ring glued round the head, as the build guide asks, {s_ring:.1f} MPa (factor {PLA_PEAK / (s_ring / FILL):.2f})" if s_ring is not None else "")
                 + f". Factor with abduction alone at its peak ({m_abd / 1000:.1f} N m) {f(m_abd):.2f}, trotting ({m_walk / 1000:.1f} N m) {f(m_walk):.1f}. "
                   "Only when the hub is not glued in: glued, the hub fills the ring and the head is loaded as the one-piece thigh's was")
    # 3. the thigh sideways below the bore, against the one-piece thigh at the same heights. The arm is not counted: it is cut free.
    carrying = th - latch_only(th)
    head_only = carrying ^ D.prism_y(sbox(-80.0, -80.0, 80.0, 80.0), *Y_HEAD)       # a sliver of boss moves the outer fibre without adding anything: the 16 mm slab alone is then the better measure
    zs = [float(z) for z in np.arange(-40.0, -(R_BORE + 0.2) + 0.01, 0.4)]
    new = {z: max(sideways_modulus(carrying, z)[0], sideways_modulus(head_only, z)[0]) for z in zs}
    old = {z: sideways_modulus(one_piece, z)[0] for z in zs}
    z_new, z_old = min(new, key=new.get), min(old, key=old.get)
    row("thigh beam below the bore", "bending sideways at its weakest section from just under the bore to 40 mm below the hub's axis, against the one-piece thigh's weakest there",
        m_side / new[z_new] / FILL, m_side / old[z_old] / FILL, 1.0, side_text,
        note=f"section modulus {new[z_new]:.0f} mm3 at {-z_new:.1f} mm below the axis (the latch's arm not counted); the one-piece thigh's weakest is {old[z_old]:.0f} mm3 at {-z_old:.1f} mm. "
             f"Against {PLA_PEAK:g} MPa that is factor {PLA_PEAK / (m_side / new[z_new] / FILL):.2f} here and {PLA_PEAK / (m_side / old[z_old] / FILL):.2f} in the one-piece thigh; "
             f"sim/capstan/capstan_loads.py takes the beam as 48 x 16 mm at the hip and gets 2.04")
    # 4. in the leg's plane: the hip motor's peak passing from the keys down the head's two walls
    peak = float(G.J["hip"]["output_peak_torque_Nm"]) * 1000.0
    wall = H.R_HEAD - R_BORE
    r_ring = (R_BORE + H.R_HEAD) / 2
    row("thigh's head round the bore", "tension in a wall as the hip motor's peak passes from the keys down the head's two walls", peak / (2 * r_ring) / (wall * 16.0) / FILL, PLA_PEAK, NEED_PEAK,
        f"hip motor peak {peak / 1000:.1f} N m, {peak / (2 * r_ring):.0f} N a wall", note=f"walls {wall:.1f} mm by 16 mm; the latch is below them, in the beam")
    # 5. the hub: bending between the plates, as capstan_loads.py, with the flat and the notches taken out and the sideways moment added
    v = lambda band: (band[0] + band[1]) / 2          # noqa: E731
    span = v(G.V_WALL) - v(G.V_PLATE)
    p1, a1 = pull, v(G.V_BAND2) - v(G.V_PLATE)
    p2, a2 = pull + foot, G.V_THIGH - v(G.V_PLATE)
    r_wall = (p1 * a1 + p2 * a2) / span
    at_notch = v(G.V_WALL) - (G.V_THIGH + 8.0)                                   # from the inner plate's bearing to the head's inboard face
    m_hub = r_wall * at_notch + m_side * at_notch / span
    sec = shaft2(False).difference(notch2())
    A, ixx, izz, cx, cz = section(sec)
    b = sec.bounds
    z_min = min(ixx / max(b[3] - cz, cz - b[1]), izz / max(b[2] - cx, cx - b[0]))
    full = math.pi * (2 * G.R_HUB) ** 3 / 32.0
    row("hub, at the notches", "bending between the plates, with rope pull, foot and sideways moment all taken in the hub's weakest direction; printed lying, layers along the axis", m_hub / z_min / FILL, PLA_PEAK, NEED_PEAK,
        f"both sectors' rope pull, a {foot:.0f} N foot and the sideways moment: {m_hub / 1000:.1f} N m", note=f"section modulus {z_min:.0f} mm3 against {full:.0f} for the full 30 mm round. "
        f"Printed standing instead, the layers lie across the axis, as the one-piece thigh's hub did; with the allowable halved as a guess for strength between layers the factor is {PLA_PEAK / 2 / (m_hub / z_min / FILL):.2f}")
    # 6. the latch
    t_arm = ARM_T - ARM_RELIEF
    r_mid = R_BORE + ARM_RELIEF + t_arm / 2
    length = math.radians(ARM_ROOT - TOOTH[0]) * r_mid
    lift = TOOTH_IN[0] - (R_BORE - R_SHAFT) + 0.05                               # the tooth's tip has to come out to the hub's surface
    strain = 1.5 * t_arm * lift / length ** 2
    row("latch arm", "strain at its root as the hub goes in, the arm taken as a straight cantilever loaded at its tip", strain * 100.0, SNAP_STRAIN * 100.0, 1.0, f"tip lifted {lift:.2f} mm on a {length:.1f} mm arm", unit="percent",
        note="the allowable is a design figure from snap-fit practice for PLA, not measured here")
    force = 3.0 * E_PLA * (16.0 * t_arm ** 3 / 12.0) * lift / length ** 3
    over = np.linspace(TOOTH[0], TOOTH[1], 27)
    bite = [max(0.0, R_SHAFT - (R_BORE - (TOOTH_IN[0] + (TOOTH_IN[1] - TOOTH_IN[0]) * (a - TOOTH[0]) / (TOOTH[1] - TOOTH[0])))) for a in over]
    area = float(sum((bite[i] + bite[i + 1]) / 2 for i in range(len(bite) - 1)) * math.radians(over[1] - over[0]) * (R_SHAFT - 0.4))
    row("latch tooth", "bearing on the notch's end wall when the thigh is pushed inboard along the hub", side / area / FILL, PLA_PEAK, NEED_PEAK, f"{side:.0f} N, the most abduction can hold at the foot",
        note=f"{area:.1f} mm2 in contact")
    t0, t1, t2 = TOOTH_Y
    root = math.radians(TOOTH[1] - TOOTH[0]) * R_BORE * (t1 - t0)
    row("latch tooth", "shear between layers where it joins the arm, the same load", side / root / FILL, PLA_SHEAR / 2, NEED_PEAK, f"{side:.0f} N", note="allowable halved for shear between layers, a guess")
    lever = math.radians(ARM_ROOT - (TOOTH[0] + TOOTH[1]) / 2) * r_mid
    row("latch arm", "bending along the hub at its root, the same load on the tooth", side * lever / (t_arm * 16.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK, f"{side:.0f} N at {lever:.1f} mm")
    r_top = R_SHAFT + BOSS_TOP - CONE_Y                                          # the cone seat runs from the shaft out to here, where the boss is
    cone = math.pi * (r_top ** 2 - R_SHAFT ** 2) * (360.0 - (LATCH_ARC[1] - LATCH_ARC[0])) / 360.0
    row("hub's stop flange", "bearing on the boss's cone seat when the thigh is pushed outboard along the hub (area seen along the hub)", side / cone / FILL, PLA_PEAK, NEED_PEAK, f"{side:.0f} N")
    # 7. the cheek's joint at the knee. The cheek's share of the knee pin's force, as sim/capstan/capstan_loads.py takes it, acts along the leg at the pin,
    #    which stands POST['x'] to one side of the post: the joint has to carry that force and its twist about the post
    pin_force = float(loads["knee_pin_force_N"])
    shank_at, cheek_at = G.V_THIGH - G.V_SHANK, G.V_THIGH - (G.V_SHANK - 9.0 - G.CHEEK_T / 2)
    f_cheek = pin_force * shank_at / cheek_at
    twist = f_cheek * abs(POST["x"])                                             # N mm about the post's axis
    tall = CHEEK_Y[1] - CHEEK_Y[0]
    t_w, t_l = 2 * (POST["r"] - TENON_STEP), POST["z"][1] - POST["z"][0] + 2 * (POST["r"] - TENON_STEP)       # the post's top: width and length
    arm = t_l - 8.0                                                              # the twist is carried by two patches of the socket's long sides, near its two ends
    patch = 7.5 * tall
    knee_text = f"{f_cheek:.0f} N on the cheek: its share of the {pin_force:.0f} N knee pin force, the knee motor at its peak at an end of the knee's travel"
    row("cheek's joint to the post", "bearing of the post's top on the socket's long sides under the twist about the post, the glue not counted", twist / arm / patch / FILL, PLA_PEAK, NEED_PEAK,
        f"{knee_text}; {twist / 1000:.1f} N m about the post", note=f"post's top {t_w:.1f} x {t_l:.1f} mm, {tall:.0f} mm tall in the socket; contact taken on 7.5 mm of each long side, near the two ends")
    row("cheek's joint to the post", "bearing of the post's top on the socket's end under the force along the leg, the glue not counted", f_cheek / (t_w * tall) / FILL, PLA_PEAK, NEED_PEAK, knee_text,
        note="the force is along the socket's long sides, so it bears on an end and not on the sides that carry the twist")
    row("cheek's joint to the post", "tension in the cheek's wall round the socket, the same load", (twist / arm + f_cheek / 2) / (2 * CHEEK_RING * tall) / FILL, PLA_PEAK, NEED_PEAK, knee_text)
    depth = 2 * (POST["r"] + CHEEK_RING - TENON_STEP) + POST["z"][1] - POST["z"][0]
    row("cheek", "bending in its own plane where it meets its socket", f_cheek * (abs(POST["x"]) - t_w / 2 - CHEEK_RING) / (tall * 30.0 ** 2 / 6.0) / FILL, PLA_PEAK, NEED_PEAK, knee_text,
        note=f"section taken as {tall:.0f} x 30 mm; it is {depth:.0f} mm deep at the socket")
    row("cheek", "bearing under the knee's pin", f_cheek / (10.0 * 10.0) / FILL, PLA_PEAK, NEED_PEAK, knee_text, note="as the one-piece thigh's cheek: the pin ends 10.5 mm into it")
    row("cheek's lock screw", "shear, the cheek pushed off the post by the most abduction can hold at the foot", side / (math.pi * 2.4 ** 2 / 4.0), 400.0 * 0.6, NEED_PEAK, f"{side:.0f} N", note="M3, taken at its thread's root; the glue not counted")
    # what the joint replaces and what it stands on, for comparison: the same load on the one-piece thigh as drawn. These are not this split's doing.
    was = []
    d_old = 16.0                                                                 # the cheek met the bridge over a round of this diameter (the cheek's 8 mm end)
    tau_old = twist * (d_old / 2) / (math.pi * d_old ** 4 / 32.0) + f_cheek / (math.pi * d_old ** 2 / 4.0)
    was.append(dict(where="one-piece thigh: where the cheek met the bridge (a 16 mm round, between layers as it printed)", shear_MPa=round(tau_old / FILL, 1), factor_against_15_MPa=round(PLA_SHEAR / (tau_old / FILL), 2)))
    b_post, t_post = t_l + 2 * TENON_STEP, t_w + 2 * TENON_STEP
    tau_post = twist / (0.246 * b_post * t_post ** 2)
    was.append(dict(where="the post itself in twist (18 x 36 mm, standing as it prints, then and now)", shear_MPa=round(tau_post / FILL, 1), factor_against_15_MPa=round(PLA_SHEAR / (tau_post / FILL), 2)))
    seam = 32.0                                                                  # the post meets the beam's edge along about 32 mm, 16 mm thick
    tau_seam = f_cheek * cheek_at / (0.246 * seam * 16.0 ** 2) + f_cheek / (seam * 16.0)
    was.append(dict(where="where the post joins the beam's edge (a seam 32 x 16 mm, then and now)", shear_MPa=round(tau_seam / FILL, 1), factor_against_15_MPa=round(PLA_SHEAR / (tau_seam / FILL), 2)))
    knee = dict(cheek_load_N=round(f_cheek), twist_about_the_post_Nm=round(twist / 1000, 1), as_drawn_for_comparison=was,
                note="the three figures for comparison are hand estimates of the thigh as drawn, under the same load; the post and its seam to the beam are unchanged by the split")
    return dict(knee_cheek=knee, loads=dict(sideways_moment_at_the_hip_Nm=round(m_side / 1000, 2), from_abduction_alone_at_its_peak_Nm=round(m_abd / 1000, 2), trotting_Nm=round(m_walk / 1000, 2),
                           sideways_at_foot_N=side, foot_N=foot, rope_pull_N=pull, force_at_each_end_of_the_seat_N=round(p_end)), rows=rows, head_as_a_ring=ring,
                latch=dict(arm_length_mm=round(length, 1), arm_thickness_mm=round(t_arm, 2), tip_lift_mm=round(lift, 2), push_on_the_arm_N=round(force, 1),
                           tooth_contact_mm2=round(area, 1), holds_before_the_tooth_crushes_N=round(area * PLA_PEAK * FILL)),
                not_checked=["the head round the bore in three dimensions: the plate model above is flat, and takes each end's force on the head's full 16 mm",
                             "the glue line between hub and bore",
                             "strength between layers: no measured figure in this project",
                             "how tight the bore prints: the fit ring is there to try before the long print",
                             "the latch's click on a real print",
                             "the cheek's joint by anything better than the hand figures above; how the cheek's socket fits the post on a real print (the fit post is there to try)"])


# ================================================================== checks
def report():
    import capstan_leg_print as LP
    dog = LP.dog()
    items = dog.leg_items("FL")
    model = items["thigh_beam"][1]
    one_piece = H.thigh_with_keys(model)
    th, hb = thigh(one_piece), hub()
    body, cheek = split_cheek(th)
    sector_printed = LP.sector_part(LP.JOINTS["hip"])
    new_sector = H.sector_with_ring(sector_printed)
    plate, screws = H.retainer()
    rep = dict(units="mm", note="the thigh and its hub as two prints; see cad/capstan_thigh_hub.py. Frame: the thigh's, y along the hub, outboard positive; degrees from +z (away from the knee) towards +x.")
    rep["hub"] = dict(diameter=2 * R_SHAFT, length=round(Y_HUB[1] - Y_HUB[0], 1), from_to_y=[round(v, 1) for v in Y_HUB], flat_at_deg=FLAT_AT, flat_depth=FLAT_DEPTH,
                      flat_width=round(2 * math.sqrt(R_SHAFT ** 2 - (R_SHAFT - FLAT_DEPTH) ** 2), 1), relief_near_the_flat=RELIEF,
                      stop_flange=dict(cone_from_y=CONE_Y, radius=R_FLANGE, shoulder_radius=SHOULDER["r"], shoulder_ends_at_y=SHOULDER["end"]),
                      notches=dict(at_deg=[list(a) for a in notch_spans()], deep=round(R_SHAFT - NOTCH["floor"], 2), y=list(NOTCH["y"]), note="the left legs' thigh uses the first, the right legs' the second"),
                      one_piece=len(hb.decompose()) == 1)
    rep["thigh"] = dict(bore_radius=R_BORE, clearance_to_the_hub=round(R_BORE - R_SHAFT, 2),
                        boss=dict(radius=BOSS_R, top_y=BOSS_TOP, left_out_from_to_deg=[round(v, 1) for v in LATCH_ARC]), seat_length=round(CONE_Y - Y_HEAD[0], 1),
                        head_made_wider=dict(to_radius=FLANK["r"], from_to_deg=[list(a) for a in FLANK["spans"]],
                                             nearest_the_hip_sector_mm=round(float(D.prism_y(flank2(), *Y_HEAD).min_gap(new_sector, 10.0)), 2)),
                        latch=dict(arm_root_deg=ARM_ROOT, arm_free_end_deg=ARM_FREE, tooth_from_to_deg=list(TOOTH), tooth_stands_in=list(TOOTH_IN), slot=SLOT_W, arm_thickness=round(ARM_T - ARM_RELIEF, 2)),
                        one_piece=len(th.decompose()) == 1)
    rep["cheek"] = dict(from_to_y=list(CHEEK_Y), thick=CHEEK_Y[1] - CHEEK_Y[0], post_top=dict(width=round(2 * (POST["r"] - TENON_STEP), 1), length=round(POST["z"][1] - POST["z"][0] + 2 * (POST["r"] - TENON_STEP), 1),
                                                                                              step_it_sits_on=TENON_STEP, clearance_all_round=TENON_FIT),
                        wall_round_the_socket=CHEEK_RING, lock="one M3 x 10 screw through the cheek's upper end into an M3 heat-set insert (4.0 mm hole, 6.5 deep) in the post's upper end; the joint glued with slow epoxy",
                        cord_pin="the 6 mm cord pin's hole is open at the post's top: the pin drops in from there, with a drop of glue over it (the cord pulls across it, not along it). In the one-piece thigh the hole was closed at both ends",
                        one_piece=len(cheek.decompose()) == 1, thigh_one_piece=len(body.decompose()) == 1,
                        in_place_cheek_cuts_thigh_mm3=round(D.vol(cheek, body), 3),
                        going_on_cheek_lifted_cuts_thigh_mm3={f"{s:g}": round(D.vol(cheek.translate([0.0, s, 0.0]), body), 3) for s in (1.0, 5.0, 14.0)},
                        pushed_0p5_further_on_cuts_the_step_mm3=round(D.vol(cheek.translate([0.0, -0.5, 0.0]), body), 3),
                        knee_pin_hole_in_line=bool(D.vol(D.cyl_y(4.9, -8.0, CHEEK_Y[1], 0.0, KNEE_Z, 32), body + cheek) < 0.01))
    # 1. in place: nothing cuts anything
    latch = latch_only(th)
    rigid = th - latch
    rep["in_place_mm3"] = dict(hub_cuts_thigh=round(D.vol(hb, th), 3), thigh_cuts_sector=round(D.vol(th, new_sector), 3), thigh_cuts_retainer=round(D.vol(th, plate) + D.vol(th, screws), 3),
                               hub_cuts_sector=round(D.vol(hb, new_sector), 3), hub_cuts_retainer=round(D.vol(hb, plate) + D.vol(hb, screws), 3))
    # 2. going in: the hub drawn back outboard by s; only the tooth may be in its way
    going = {}
    for s in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0):
        moved = hb.translate([0.0, s, 0.0])
        going[f"{s:g}"] = dict(cuts_thigh_but_the_latch=round(D.vol(moved, rigid), 3), cuts_the_latch=round(D.vol(moved, latch), 3))
    rep["going_in_hub_drawn_back_mm"] = going
    rep["stops"] = dict(pushed_0p5_further_in_cuts_the_cone_seat_mm3=round(D.vol(hb.translate([0.0, -0.5, 0.0]), rigid), 3),
                        end_play_before_the_tooth_meets_the_notch_wall_mm=round(Y_HEAD[0] - NOTCH["y"][0], 2),
                        turned_3_deg_cuts_the_latch_mm3=[round(D.vol(hb.rotate([0.0, a, 0.0]), latch), 3) for a in (-3.0, 3.0)])
    # 3. what is new outside the one-piece print, against every other solid over the leg's travel
    near = D.cyl_y(60.0, -70.0, 70.0, 0, 0, 48)
    at_knee = D.prism_y(sbox(-80.0, KNEE_Z - 40.0, 60.0, KNEE_Z + 90.0), -20.0, 70.0)
    head_at = POST["z"][1] + POST["r"] + CHEEK_RING - TENON_STEP               # the lock screw's head: a socket cap, 1.8 mm proud of the cheek's upper end
    add = dict(cheek_and_post_top=((body + cheek) - one_piece) ^ at_knee, lock_screw_head=cyl_z(2.75, head_at - 1.2, head_at + 1.8, POST["x"], LOCK["y"]), boss_and_wider_head=(th - one_piece) ^ near, flange=hb - D.cyl_y(R_SHAFT + 0.05, Y_HUB[0] - 1.0, Y_HUB[1] + 1.0, 0, 0, 128))
    s_lo, s_hi = (math.degrees(v) for v in G.SHANK)
    hs = np.arange(math.degrees(G.RANGE["hip"][0]), math.degrees(G.RANGE["hip"][1]) + 0.1, 15.0)
    ks = np.arange(math.degrees(G.RANGE["knee"][0]), math.degrees(G.RANGE["knee"][1]) + 0.1, 15.0)
    poses = [(c, h, k) for c in (0.0, -30.0, 30.0) for h in hs for k in ks if s_lo - 1e-6 <= h + k <= s_hi + 1e-6]
    touch, nearest = {}, {}
    for c, h, k in poses:
        T = G.Dog.frames("FL", tuple(math.radians(v) for v in (c, h, k)))
        placed = LP.others(items, dog.body, T, ("thigh_sector", "thigh_beam", "thigh_rope"))
        for name, m in add.items():
            pm = D.tf(m, T["thigh"])
            for other, vol in LP.hits(pm, placed).items():
                r = touch.setdefault(f"{name} / {other}", dict(poses=0, worst_mm3=0.0, first=[c, h, k]))
                r["poses"] += 1
                r["worst_mm3"] = max(r["worst_mm3"], vol)
            bb = pm.bounding_box()
            for other, om, ob in placed:
                if other in ("knee_pin", "cord_anchor_pin", "spring_cord"):      # these sit in the thigh's own holes, drawn size for size
                    continue
                if all(bb[i] - 6.0 < ob[i + 3] and ob[i] - 6.0 < bb[i + 3] for i in range(3)):
                    g = pm.min_gap(om, 6.0)
                    if g < nearest.get(name, (9.0, ""))[0]:
                        nearest[name] = (round(float(g), 2), other, [float(c), float(h), float(k)])
    rep["sweep"] = dict(poses=len(poses), new_material_mm3={k: round(m.volume(), 1) for k, m in add.items()}, touches=touch,
                        nearest_other_part_mm={k: dict(gap=v[0], part=v[1], at_collar_hip_knee_deg=v[2]) for k, v in nearest.items()})
    rep["strength"] = strength(th, one_piece)
    dens = D.DENSITY_PLA * D.FILL_LEG
    rep["mass_g"] = dict(one_piece_thigh=round(one_piece.volume() * dens, 1), thigh_body=round(body.volume() * dens, 1), cheek=round(cheek.volume() * dens, 1), hub=round(hb.volume() * dens, 1),
                         three_prints_less_one_piece=round((body.volume() + cheek.volume() + hb.volume() - one_piece.volume()) * dens, 1))
    bad = []
    if max(rep["in_place_mm3"].values()) > 0.01:
        bad.append(f"in place something cuts something: {rep['in_place_mm3']}")
    if max(g["cuts_thigh_but_the_latch"] for g in going.values()) > 0.01:
        bad.append("going in, the hub cuts the thigh somewhere other than the latch")
    if rep["stops"]["pushed_0p5_further_in_cuts_the_cone_seat_mm3"] < 1.0:
        bad.append("the cone does not stop the hub")
    if going["1"]["cuts_the_latch"] < 0.5:
        bad.append("the tooth does not hold the hub")
    if min(rep["stops"]["turned_3_deg_cuts_the_latch_mm3"]) < 0.05:
        bad.append("the tooth does not stop the hub turning")
    for k, r in touch.items():
        bad.append(f"{k} touch in {r['poses']} of {len(poses)} poses, worst {r['worst_mm3']} mm3")
    for r in rep["strength"]["rows"]:
        if not r["ok"] and not r["hub_not_glued_only"]:
            bad.append(f"{r['part']}, {r['check']}: factor {r['safety_factor']} against {r['asked']}")
    ck = rep["cheek"]
    if ck["in_place_cheek_cuts_thigh_mm3"] > 0.01 or max(ck["going_on_cheek_lifted_cuts_thigh_mm3"].values()) > 0.01:
        bad.append("the cheek cuts the thigh in place or going on")
    if ck["pushed_0p5_further_on_cuts_the_step_mm3"] < 1.0:
        bad.append("the step does not stop the cheek")
    if not (ck["knee_pin_hole_in_line"] and ck["one_piece"] and ck["thigh_one_piece"]):
        bad.append("the cheek or the thigh without it is out of line (pin hole, or not one piece)")
    if not (rep["hub"]["one_piece"] and rep["thigh"]["one_piece"]):
        bad.append("a print is not one piece")
    rep["out_of_line"] = bad
    return rep, (th, body, cheek), hb


def export(rep, th, hb):
    import capstan_split as S
    os.makedirs(OUT, exist_ok=True)
    parts = []

    def write(name, m, **row):
        D.to_tm(m).export(os.path.join(OUT, name + ".stl"))
        b = m.bounding_box()
        square = S.smallest_square(m, [0.0, 0.0, 1.0])[0]
        fits = bool(max(b[3] - b[0], b[4] - b[1]) <= S.BED - 2 * S.EDGE and b[5] <= S.BED)
        parts.append(dict(file=name + ".stl", size_mm=[round(b[3] - b[0], 1), round(b[4] - b[1], 1), round(b[5] - b[2], 1)], smallest_square_mm=round(square, 1), fits_the_bed_as_it_lies=fits,
                          footing_mm2=round(m.slice(0.05).area(), 1), volume_cm3=round(m.volume() / 1000.0, 2), **row))
        return fits

    th, body, cheek = th
    for old in ("thigh_no_hub_L.stl", "thigh_no_hub_R.stl"):                    # the earlier names, when the cheek was still on the thigh
        if os.path.exists(os.path.join(OUT, old)):
            os.remove(os.path.join(OUT, old))
    lying, side, turn, height = lie(body)
    ok = True
    for tag, legs, mirrored in (("L", "left_legs", False), ("R", "right_legs", True)):
        ok &= write(f"thigh_body_{tag}", lying.mirror([1, 0, 0]) if mirrored else lying, for_legs=legs, a_robot=2,
                    on_the_bed=f"lying on its inboard face, the beam flat on the bed, the post behind the knee standing up, turned {turn:.1f} degrees to fit",
                    print="0.2 mm layers, 5 walls, 40 percent infill; supports only under the 1 mm lip round the head, which the hip sector seats against: ordinary supports, which stand under the lip, 15 mm tall. Nothing at the knee end needs any")
        flat = lie(cheek, turn_fit=False)[0]
        ok &= write(f"thigh_cheek_{tag}", flat.mirror([1, 0, 0]) if mirrored else flat, for_legs=legs, a_robot=2, on_the_bed="flat, its inner face down",
                    print="0.2 mm layers, 5 walls, 40 percent infill, no supports")
    ok &= write("thigh_hub", hub_lying(hb), for_legs="all four", a_robot=4, on_the_bed="lying on its flat",
                print="0.2 mm layers, 5 walls, 40 percent infill, a 5 mm brim, no supports. It also prints standing on its plain (inboard) end without supports, rounder but weaker.")
    # the head alone, with a stub of beam: the bore, the boss, the cone seat and the latch, to try the hub in
    ring = th ^ D.prism_y(Point(0, 0).buffer(H.R_HEAD + 2.0, resolution=64), Y_HEAD[0] - 1.0, BOSS_TOP + 1.0)
    ring = max(ring.decompose(), key=lambda q: q.volume())
    ok &= write("thigh_hub_fit_ring", lie(ring, turn_fit=False)[0], for_legs="a test piece", a_robot=0, on_the_bed="inboard face down, as the thigh",
                print="as the thigh, no supports: print it and the hub first and try the fit before the long print")
    # the top of the post alone, to try the cheek on: 12 mm of post below the step, on a 2 mm foot
    stub = (body ^ D.prism_y(post2(0.5), CHEEK_Y[0] - 12.0, CHEEK_Y[1] + 1.0)) + D.prism_y(post2(4.0), CHEEK_Y[0] - 14.0, CHEEK_Y[0] - 12.0)
    ok &= write("thigh_cheek_fit_post", lie(stub, turn_fit=False)[0], for_legs="a test piece", a_robot=0, on_the_bed="standing, as the post stands on the thigh",
                print="as the thigh, no supports: print it and a cheek first and try the fit before the long print")
    rep["print_files"] = parts
    if not ok:
        rep["out_of_line"].append("a print file does not fit the bed as it lies")
    json.dump(rep, open(os.path.join(OUT, "thigh_hub.json"), "w", encoding="utf-8"), indent=1)
    return parts


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rep, th, hb = report()
    for row in export(rep, th, hb):
        print(f"   {row['file']:26s} {row['size_mm']}  footing {row['footing_mm2']} mm2  {'fits' if row['fits_the_bed_as_it_lies'] else 'DOES NOT FIT'}")
    for r in rep["strength"]["rows"]:
        print(f"   {'ok ' if r['ok'] else 'LOW'} {r['safety_factor']:6.2f} (asked {r['asked']}){' (dry only)' if r['hub_not_glued_only'] else ''}  {r['part']}: {r['check']}")
    print("in place:", rep["in_place_mm3"])
    print("sweep:", rep["sweep"]["touches"] or "nothing touches", rep["sweep"]["nearest_other_part_mm"])
    print("latch:", rep["strength"]["latch"])
    for k, r in rep["strength"]["head_as_a_ring"].items():
        print("ring:", k, r)
    print("going in:", {k: (g["cuts_thigh_but_the_latch"], g["cuts_the_latch"]) for k, g in rep["going_in_hub_drawn_back_mm"].items()})
    print("stops:", rep["stops"])
    print("cheek:", {k: v for k, v in rep["cheek"].items() if k not in ("lock", "cord_pin")})
    print("knee:", rep["strength"]["knee_cheek"])
    print("mass:", rep["mass_g"])
    print("checks:", "all in line" if not rep["out_of_line"] else "")
    for line in rep["out_of_line"]:
        print("   OUT OF LINE:", line)
