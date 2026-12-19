"""Printed parts of the capstan dog (cad/capstan_dog.py) that are too large for the printer's bed, split into pieces
that fit, with male and female connectors, and a test fit of every joint.

The printer is a Flashforge Adventurer 5M: 220 x 220 x 220 mm. A part is cut by a plane across its long direction.
One piece (the male) keeps dovetail keys that stand out of the cut face; the other (the female) has the sockets.
A key is a flat shape drawn in the cut's own plane and pushed straight through the part along one direction (its
"slide" direction), so the two pieces always go together by sliding along that direction and, once together, cannot
move in any direction across it. The two cut faces touch (no gap is drawn between them): they set the part's length.
Only the keys have a clearance.

Nothing in the robot changes: the pieces of a part, put together, are the part as drawn, less the keys' clearance.

    .venv/Scripts/python -X utf8 -W ignore cad/capstan_split.py            checks, test fit, print files
    .venv/Scripts/python -X utf8 -W ignore cad/capstan_split.py --quick    checks and test fit only

Writes cad/stl/capstan_dog_knees_back/print_split/: one STL a different piece, lying as it should on the bed, a fit
coupon to choose the clearance on the real printer, and split.json with every check.
"""
import json, math, os, sys

import numpy as np
from manifold3d import CrossSection, Manifold
from scipy.spatial import ConvexHull
from shapely import affinity
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
from shapely.prepared import prep

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_dog as G  # noqa: E402

D = G.D
OUT = os.path.join(HERE, "stl", "capstan_dog_knees_back", "print_split")

BED = 220.0                     # mm, each way (Flashforge Adventurer 5M)
EDGE = 3.0                      # mm kept clear at each edge of the bed
CLEAR = 0.30                    # mm between a key and its socket, all round (chosen by the test fit below; see choose())
FLANK = math.radians(25.0)      # a key's sides lean out by this much from the slide-apart direction
KEY_HEAD, KEY_DEPTH, KEY_PITCH = 16.0, 8.0, 26.0      # largest head width and depth of a key; about one key every 26 mm
NECK_MIN = 2.0                  # mm: a member too narrow for a key with at least this neck gets no key
ROUND = 0.6                     # mm radius on every corner of a key
AX = dict(x=np.array([1.0, 0.0, 0.0]), y=np.array([0.0, 1.0, 0.0]), z=np.array([0.0, 0.0, 1.0]))

# what must stay clear of a joint, in a part's own axes: (name, point, radius)
_A, _B, _Z = G.A_XZ, G.B_XZ, -G.ZA
CARRIAGE_BORES = [("hip bearing", (0.0, 0.0, _Z), G.R_BRG), ("hip drum bearing", (_A[0], 0.0, _A[1] + _Z), G.R_PBO), ("knee drum bearing", (_B[0], 0.0, _B[1] + _Z), G.R_PBO)] \
    + [(f"standoff {i + 1}", (x, 0.0, z + _Z), 5.0) for i, (x, z) in enumerate(G.STANDOFFS)]
WALL_BORES = CARRIAGE_BORES[:1] + [("hip motor", (_A[0], 0.0, _A[1] + _Z), G.R_MOTOR), ("knee motor", (_B[0], 0.0, _B[1] + _Z), G.R_MOTOR), ("cable hole", (0.0, 0.0, 52.0 + _Z), 14.0)] \
    + CARRIAGE_BORES[3:5]
_MY, _MZ = G.YA + G.M_YZ[0], G.ZA + G.M_YZ[1]
CORE_BORES = [(f"abduction bearing {s:+d}", (0.0, s * G.YA, G.ZA), G.R_BRG) for s in (1, -1)] \
    + [(f"abduction motor's centre and screws {s:+d} (screw circle assumed 32 mm across)", (0.0, s * _MY, _MZ), 16.0) for s in (1, -1)] \
    + [(f"tie rod {s:+d}", (0.0, s * G.POST[0], G.POST[1]), 4.0) for s in (1, -1)]
_BAY = (G.XC_BRACE[1] + G.X_ENDP[0]) / 2

# name, where the solid comes from, the cuts (axis the cut is across, where, slide direction, which side keeps the keys),
# the way up on the bed, how many a robot, what it does
SPECS = [
    dict(name="carriage_outer_plate", src=("leg", "outer_plate"), cuts=[dict(axis="x", at=44.0, slide="y", male="+")], up="y", hands=True, each=2, load=True, bores=CARRIAGE_BORES,
         what="carriage's outer plate: holds the hip bearing and the two drums' outer bearings"),
    dict(name="carriage_inner_plate", src=("leg", "wall_plate"), cuts=[dict(axis="x", at=44.0, slide="y", male="+")], up="y", hands=True, each=2, load=True, bores=WALL_BORES,
         what="carriage's inner plate: holds the hip bearing, both leg motors and their boards"),
    dict(name="carriage_outer_skin", src=("leg", "outer_skin"), cuts=[dict(axis="x", at=44.0, slide="y", male="+")], up="y", hands=True, each=2, load=False, bores=CARRIAGE_BORES,
         what="thin skin over the carriage's outer plate (its largest piece; the four small ones fit as drawn)"),
    dict(name="carriage_lid", src=("leg", "lid"), cuts=[dict(axis="x", at=0.0, slide="z", male="-")], up="z", hands=True, each=2, load=False, bores=[],
         what="carriage's lid"),
    dict(name="shank", src=("leg", "calf_beam"), cuts=[dict(axis="z", at=-236.0, slide="y", male="+")], up="y", hands=True, each=2, load=True,
         bores=[("spring pin", (G.spring_line()[0][0], 0.0, G.spring_line()[0][1]), G.SPRING_PIN_R)],
         what="shank: the foot's ball and a short stub become their own piece"),
    dict(name="core_wall", src=("body", "core_wall"), cuts=[dict(axis="y", at=24.0, slide="x", male="+")], up="x", hands=False, each=2, load=True, bores=CORE_BORES,
         what="body core wall: holds two abduction bearings and two abduction motors"),
    dict(name="core_brace", src=("body", "core_brace"), cuts=[dict(axis="y", at=24.0, slide="x", male="+")], up="x", hands=False, each=2, load=True, bores=CORE_BORES,
         what="body core brace: holds two abduction bearings and two abduction drums' outer bearings"),
    dict(name="spine_front", src=("body", "bay_front"), cuts=[dict(axis="x", at=_BAY, slide="y", male="-", ends=8.0)], up="x", hands=False, each=1, load=True, bores=[],
         what="front half of the spine: a closed box beam from the core to the nose plate"),
    dict(name="spine_rear", src=("body", "bay_rear"), cuts=[dict(axis="x", at=-_BAY, slide="y", male="+", ends=8.0)], up="x", hands=False, each=1, load=True, bores=[],
         what="rear half of the spine: a closed box beam from the core to the rump plate"),
    dict(name="back_front", src=("body", "back_front"), cuts=[dict(axis="x", at=_BAY, slide="z", male="-")], up="z", hands=False, each=1, load=False, bores=[],
         what="front back shell"),
    dict(name="back_rear", src=("body", "back_rear"), cuts=[dict(axis="x", at=-_BAY, slide="z", male="+")], up="z", hands=False, each=1, load=False, bores=[],
         what="rear back shell"),
    dict(name="core_skin", src=("body", "core_skin"), cuts=[dict(axis="y", at=0.0, slide="z", male="-"), dict(axis="x", at=0.0, slide="z", male="-")], up="z", hands=False, each=1, load=False, bores=[],
         what="skin over the body's core, in four quarters"),
]


# ================================================================== small tools
def frame(cut):
    """A cut's own axes: a across the cut (the keys point towards +a), w along the cut face, d the slide direction."""
    e_a = AX[cut["axis"]] * (1.0 if cut["male"] == "-" else -1.0)
    e_d = AX[cut["slide"]]
    e_w = np.cross(e_d, e_a)
    R = np.eye(4)
    R[:3, :3] = np.array([e_a, e_w, e_d])
    return R, cut["at"] * (1.0 if cut["male"] == "-" else -1.0)


def section(m, a):
    """The polygons where the plane (local x = a) cuts a solid, in (w, d)."""
    return m.transform([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]).slice(a)


def spans(m, a):
    out = sorted((float(np.min(np.asarray(p)[:, 0])), float(np.max(np.asarray(p)[:, 0]))) for p in section(m, a).to_polygons())
    merged = []
    for lo, hi in out:
        if merged and lo <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def both(p, q):
    out = []
    for a0, a1 in p:
        for b0, b1 in q:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi - lo > 1e-6:
                out.append([lo, hi])
    return out


def extrude(poly, d0, d1):
    return CrossSection(D.rings(poly)).extrude(d1 - d0).translate([0.0, 0.0, d0])


def shape(cs):
    """A manifold cross-section as a shapely shape."""
    outer, holes = [], []
    for c in cs.to_polygons():
        c = np.asarray(c)
        if len(c) < 3:
            continue
        area = 0.5 * float(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
        (outer if area > 0 else holes).append(Polygon(c).buffer(0))
    g = unary_union(outer)
    return g.difference(unary_union(holes)) if holes else g


def bodies(m):
    return [q for q in m.decompose() if q.volume() > 1.0]


def smallest_square(m, up):
    """The side of the smallest square a part's footprint fits in when it stands with `up` upright, and the turn."""
    v = np.asarray(D.to_tm(m).vertices)
    u = np.asarray(up, float)
    e1 = np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    p = np.c_[v @ e1, v @ e2]
    h = p[ConvexHull(p).vertices]
    best = (1e9, 0.0)
    for a in np.arange(0.0, 90.0, 0.5):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        r = h @ np.array([[c, s], [-s, c]])
        best = min(best, (float(max(np.ptp(r[:, 0]), np.ptp(r[:, 1]))), float(a)))
    return best[0], best[1], float(np.ptp(v @ u))


# ================================================================== the keys
def plan_keys(m, at, ends=None):
    """Where the keys go along a cut: the stretches of the cut face that have material right through the key's depth,
    and in each one or more keys. Returns the keys (centre, head width, depth, neck width) and the stretches left without."""
    face = spans(m, at + 0.01)
    solid = face
    for a in (at - 3.0, at - 0.5, at + KEY_DEPTH / 2, at + KEY_DEPTH + 3.0):
        solid = both(solid, spans(m, a))
    keys, bare = [], []
    for lo, hi in solid:
        length = hi - lo
        margin = ends if ends is not None else max(1.5, min(4.0, 0.12 * length))
        room = length - 2 * margin
        n = max(1, int(round(room / KEY_PITCH)))
        cell = room / n
        head = min(KEY_HEAD, 0.6 * cell)
        depth = min(KEY_DEPTH, 0.55 * head)
        neck = head - 2 * depth * math.tan(FLANK)
        if room <= 0 or neck < NECK_MIN:
            bare.append([round(lo, 2), round(hi, 2)])
            continue
        keys += [dict(w=lo + margin + (i + 0.5) * cell, head=head, depth=depth, neck=neck, member=[round(lo, 2), round(hi, 2)]) for i in range(n)]
    covered = [k["member"] for k in keys]
    bare += [[round(lo, 2), round(hi, 2)] for lo, hi in face if not any(lo <= c[1] and c[0] <= hi for c in covered) and [round(lo, 2), round(hi, 2)] not in bare
             and not any(lo <= b[1] and b[0] <= hi for b in bare)]
    return keys, bare, face


def key_shapes(keys, at, a_min, w_min, w_max):
    """The male side's outline in (a, w): everything behind the cut face, and the keys standing out of it, with every
    corner rounded. Returns that outline, and the keys alone."""
    behind = sbox(a_min - 5.0, w_min - 5.0, at, w_max + 5.0)
    traps = [Polygon([(at - 1.0, k["w"] - k["neck"] / 2), (at + k["depth"], k["w"] - k["head"] / 2), (at + k["depth"], k["w"] + k["head"] / 2), (at - 1.0, k["w"] + k["neck"] / 2)])
             for k in keys]
    male = unary_union([behind] + traps)
    r = ROUND
    male = male.buffer(r, resolution=8).buffer(-2 * r, resolution=8).buffer(r, resolution=8)          # fills the inside corners at a key's root, rounds the outside ones at its head
    male = unary_union([male, sbox(a_min - 5.0, w_min - 5.0, at - 2.0, w_max + 5.0)])                   # the rounding must not touch the block's own far corners
    alone = male.intersection(sbox(at, w_min - 5.0, at + KEY_DEPTH + 5.0, w_max + 5.0))
    alone = alone.buffer(-1e-3, join_style=2).buffer(1e-3, join_style=2)               # the keys only: not the line or sliver the cut face leaves
    alone = unary_union([g for g in getattr(alone, "geoms", [alone]) if g.geom_type == "Polygon" and g.area > 1e-3])
    assert len(getattr(alone, "geoms", [alone])) == len(keys) or not keys, "the keys are not separate shapes"
    return male, alone, behind


def split(m, cut, clear=None):
    """Cut one solid in two. Returns the male and the female piece in the solid's own axes, and what was done."""
    clear = CLEAR if clear is None else clear
    R, at = frame(cut)
    back = np.linalg.inv(R)
    loc = D.tf(m, R)
    b = loc.bounding_box()
    keys, bare, face = plan_keys(loc, at, cut.get("ends"))
    male2, alone, behind = key_shapes(keys, at, b[0], b[1], b[4])
    female2 = unary_union([behind, alone.buffer(clear, resolution=8)]) if keys else behind
    male = loc ^ extrude(male2, b[2] - 1.0, b[5] + 1.0)
    female = loc - extrude(female2, b[2] - 1.0, b[5] + 1.0)
    info = dict(cut=cut, R=R, at=at, keys=keys, bare=bare, face=face, alone=alone, loc=loc, male=male, female=female, clear=clear)
    return D.tf(male, back), D.tf(female, back), info


# ================================================================== the checks in three dimensions
def check_joint(info, bores):
    """One joint, in the cut's own axes: do the pieces make the part, do they slide together, are they held, what is left of the section."""
    loc, male, female, at = info["loc"], info["male"], info["female"], info["at"]
    b = loc.bounding_box()
    whole = male + female
    wb = whole.bounding_box()
    height = b[5] - b[2] + 2.0
    slide = max(float((male.translate([0.0, 0.0, s * t * height]) ^ female).volume()) for s in (1.0, -1.0) for t in (1.0, 0.75, 0.5, 0.25, 0.1, 0.02))
    held = dict(pulled_apart=float((male.translate([-1.0, 0.0, 0.0]) ^ female).volume()), sideways_plus=float((male.translate([0.0, 1.0, 0.0]) ^ female).volume()),
                sideways_minus=float((male.translate([0.0, -1.0, 0.0]) ^ female).volume()))
    full = section(loc, at - 0.01).area()
    touch = float((male.translate([0.02, 0.0, 0.0]) ^ female).volume())                 # pushed 0.02 mm further in, the cut faces must already be into each other
    necks = section(male, at + ROUND + 0.3).area()
    edge = None
    if bores:
        Rm = info["R"][:3, :3]
        line = unary_union([sbox(at - 0.01, lo, at + 0.01, hi) for lo, hi in info["face"]] + ([info["alone"].buffer(info["clear"])] if info["keys"] else []))
        from shapely.geometry import Point
        gaps = []
        for name, p, r in bores:
            q = Rm @ np.asarray(p, float)
            gaps.append((round(float(line.distance(Point(q[0], q[1]))) - r, 2), name))
        edge = min(gaps)
    return dict(overlap_mm3=round(float((male ^ female).volume()), 4), missing_from_the_part_mm3=round(float((loc - whole).volume()), 2), added_to_the_part_mm3=round(float((whole - loc).volume()), 4),
                size_as_drawn_mm=[round(b[i + 3] - b[i], 3) for i in range(3)], size_put_together_mm=[round(wb[i + 3] - wb[i], 3) for i in range(3)],
                same_size=bool(max(abs(wb[i] - b[i]) for i in range(6)) < 1e-6), cut_faces_touch=bool(touch > 0.004 * full),
                gap_between_cut_faces_as_drawn_mm=round(0.02 - touch / max(full - section(male, at + 0.01).area(), 1e-9), 3), worst_overlap_while_sliding_in_mm3=round(slide, 4),
                held_against_1mm_moves_mm3={k: round(v, 2) for k, v in held.items()}, held=bool(all(v > 0.05 for v in held.values())) if info["keys"] else False,
                keys=len(info["keys"]), key_necks_mm=[round(k["neck"], 2) for k in info["keys"]], key_heads_mm=[round(k["head"], 2) for k in info["keys"]],
                stretches_without_a_key=info["bare"], section_at_the_cut_mm2=round(full, 1), section_through_the_keys_necks_mm2=round(necks, 1),
                share_left_in_tension=round(necks / full, 3) if full else None, nearest_bore=dict(clear_mm=edge[0], which=edge[1]) if edge else None)


# ================================================================== the test fit over print errors, in the keys' own plane
ERRORS = (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15)       # mm every printed surface stands out from where it was drawn (minus: stands back)
CLEARS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
STEP = 0.01


def flat(info):
    """A joint seen along its slide direction: the male piece, the female piece without sockets, the keys."""
    at = info["at"]
    b = info["loc"].bounding_box()
    win = sbox(at - 25.0, b[1] - 5.0, at + 25.0, b[4] + 5.0)
    male = shape(info["male"].project()).intersection(win)
    blank = shape(info["loc"].trim_by_plane([1.0, 0.0, 0.0], at).project()).intersection(win)
    return male, blank, ((at, (b[1] + b[4]) / 2))


def try_fit(male, female, lo=-0.40, hi=1.60):
    """Put a printed male piece to a printed female piece. Returns whether they go together, the gap left between the
    cut faces when pushed home, how far they can then be pulled apart, and how far they can shift sideways."""
    pf = prep(female)
    core = male.buffer(-0.002)

    def ok(g, t):
        return not pf.intersects(affinity.translate(core, -g, t))

    def home(t):
        fits = [g for g in np.arange(lo, hi + 1e-9, STEP) if ok(g, t)]
        return (fits[0], fits[-1]) if fits else None

    side = 0.0
    h = home(0.0)
    if h is None:
        for t in (0.05, -0.05, 0.1, -0.1, 0.15, -0.15, 0.2, -0.2, 0.3, -0.3):
            h = home(t)
            if h is not None:
                side = t
                break
    if h is None:
        return None
    seat = min(h[0] + STEP, h[1])
    ts = [t for t in np.arange(side - 0.9, side + 0.9 + 1e-9, STEP) if ok(seat, t)]
    return dict(gap_between_cut_faces_mm=round(float(h[0]), 2), can_be_pulled_apart_by_mm=round(float(h[1] - h[0]), 2), sideways_play_mm=round(float(max(ts) - min(ts)), 2) if ts else 0.0,
                centred_off_by_mm=round(float(side), 2))


def printed(p, error, shrink=0.0, about=(0.0, 0.0)):
    q = p.buffer(error, resolution=8) if error else p
    return affinity.scale(q, 1.0 - shrink, 1.0 - shrink, origin=about) if shrink else q


def to_file_off(male, blank, alone, clear, error, about):
    """How much must come off every surface before the two go together (0 when they do)."""
    for r in np.arange(0.0, 0.41, 0.01):
        f = blank.difference(alone.buffer(clear, resolution=8))
        if try_fit(printed(male, error - r, about=about), printed(f, error - r, about=about)) is not None:
            return round(float(r), 2)
    return None


def test_fit(info, clears=CLEARS, errors=ERRORS):
    male, blank, about = flat(info)
    alone = info["alone"]
    drawn = float(male.intersection(blank.difference(alone.buffer(info["clear"], resolution=8))).area)
    grid = {}
    for c in clears:
        female = blank.difference(alone.buffer(c, resolution=8))
        row = {}
        for e in errors:
            r = try_fit(printed(male, e, about=about), printed(female, e, about=about))
            row[f"{e:+.2f}"] = r if r is not None else dict(goes_together=False, to_file_off_each_surface_mm=to_file_off(male, blank, alone, c, e, about))
        grid[f"{c:.2f}"] = row
    return dict(overlap_as_drawn_seen_along_the_slide_mm2=round(drawn, 5), by_clearance_then_print_error=grid), (male, blank, about)


def extra_cases(shapes, alone, clear):
    """At the chosen clearance: the two pieces printed at different sizes, and a first layer that spreads on the bed."""
    male, blank, about = shapes
    female = blank.difference(alone.buffer(clear, resolution=8))
    out = {}
    for name, sm, sf in (("male 0.3 percent smaller than the female", 0.003, 0.0), ("male 0.3 percent larger than the female", -0.003, 0.0)):
        r = try_fit(printed(male, 0.0, sm, about), printed(female, 0.0, sf, about))
        out[name] = r if r is not None else dict(goes_together=False)
    r = try_fit(printed(male, 0.20, about=about), printed(female, 0.20, about=about))
    out["first layer spread 0.2 mm on both pieces (no elephant's foot correction)"] = r if r is not None else dict(
        goes_together=False, to_file_off_each_surface_mm=to_file_off(male, blank, alone, clear, 0.20, about))
    return out


def choose(fits, worst=0.10):
    """The smallest clearance at which every joint goes together by hand with every surface up to `worst` mm proud."""
    for c in CLEARS:
        if all(isinstance(f["by_clearance_then_print_error"][f"{c:.2f}"][f"{e:+.2f}"].get("gap_between_cut_faces_mm"), float)
               for f in fits for e in ERRORS if e <= worst + 1e-9):
            return c
    return None


# ================================================================== the parts
_FRAME = {}


def frame_prints():
    """The carriage's plates, lid and skin as printed (cad/capstan_frame_print.py: screw holes, tabs, ledge, pockets), and
    the screw holes a cut must miss. They are what is cut here, not the model's plain solids."""
    if not _FRAME:
        import capstan_frame_print as F
        shapes, bores = F.split_shapes()
        _FRAME.update(shapes=shapes, bores=bores)
        for spec in SPECS:
            if spec["src"] in (("leg", "outer_plate"), ("leg", "outer_skin")) and bores[0] not in spec["bores"]:
                spec["bores"] = spec["bores"] + bores
    return _FRAME["shapes"]


def source(dog, spec):
    where, name = spec["src"]
    if where == "leg" and name in ("outer_plate", "wall_plate", "outer_skin", "lid"):
        return frame_prints()[name]
    m = dog.leg_items("FL")[name][1] if where == "leg" else dog.body[name][0]
    parts = bodies(m)
    if spec["name"] in ("core_wall", "core_brace"):
        parts = [p for p in parts if (p.bounding_box()[0] + p.bounding_box()[3]) > 0]         # the two plates are the same: take the front one
    return max(parts, key=lambda p: max(p.bounding_box()[i + 3] - p.bounding_box()[i] for i in range(3)))


def cut_up(m, spec, clear=None):
    """Apply a part's cuts in turn. Returns the pieces (name -> solid) and each joint made."""
    pieces, joints = {"": m}, []
    for n, cut in enumerate(spec["cuts"]):
        nxt = {}
        for tag, piece in pieces.items():
            male, female, info = split(piece, cut, clear)
            info["of"] = spec["name"] + (f" piece {tag}" if tag else "") + (f", cut {n + 1}" if len(spec["cuts"]) > 1 else "")
            joints.append(info)
            nxt[tag + "m"], nxt[tag + "f"] = male, female
        pieces = nxt
    return pieces, joints


def on_bed(m, up):
    """A piece as it lies on the bed: `up` upright, the larger footing down, turned to fit, centred."""
    best = None
    for sign in (1.0, -1.0):
        u = AX[up] * sign
        e1 = np.cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.cross(u, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        R = np.eye(4)
        R[:3, :3] = np.array([e1, np.cross(u, e1), u])
        q = D.tf(m, R)
        side, turn, height = smallest_square(q, [0.0, 0.0, 1.0])
        q = q.rotate([0.0, 0.0, turn])
        b = q.bounding_box()
        assert max(b[3] - b[0], b[4] - b[1]) <= side + 0.01, "the piece is not turned the way its fit was measured"
        q = q.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
        foot = q.slice(0.05).area()
        if best is None or foot > best[1] + 1.0:
            best = (q, foot, side, height)
    return best


def write_stl(m, path):
    """A solid as an STL file that is closed (every edge shared by two faces) after the file's rounding."""
    import trimesh
    for tol in (0.0, 1e-3, 3e-3, 1e-2):
        t = D.to_tm(m.simplify(tol) if tol else m)
        t = trimesh.Trimesh(np.asarray(t.vertices, np.float32).astype(float), t.faces, process=True)
        t.update_faces(t.nondegenerate_faces())
        t.remove_unreferenced_vertices()
        if t.is_watertight and abs(abs(t.volume) - m.volume()) < 1e-4 * m.volume() + 0.5:
            t.export(path)
            return True
    D.to_tm(m).export(path)
    return False


def coupon():
    """A fit coupon: one male block with one full-size key, and a bar with six sockets at the six clearances tried.
    The sockets are marked by one to six small notches in the bar's far edge."""
    key = dict(w=0.0, head=KEY_HEAD, depth=KEY_DEPTH, neck=KEY_HEAD - 2 * KEY_DEPTH * math.tan(FLANK))
    male2, alone, behind = key_shapes([key], 0.0, -22.0, -13.0, 13.0)
    male = extrude(male2.intersection(sbox(-22.0, -13.0, KEY_DEPTH + 5.0, 13.0)), 0.0, 7.0)
    pitch = 26.0
    bar = sbox(0.0, -pitch * len(CLEARS) / 2, 22.0, pitch * len(CLEARS) / 2)
    for i, c in enumerate(CLEARS):
        w = (i - (len(CLEARS) - 1) / 2) * pitch
        bar = bar.difference(affinity.translate(alone, 0.0, w).buffer(c, resolution=8))
        for n in range(i + 1):
            bar = bar.difference(sbox(20.6, w - 1.75 * i + 3.5 * n - 0.8, 22.1, w - 1.75 * i + 3.5 * n + 0.8))
    return male, extrude(bar, 0.0, 7.0)


def run(quick=False):
    dog = G.Dog()
    report = dict(printer="Flashforge Adventurer 5M", bed_mm=[BED, BED, BED], kept_clear_at_each_edge_mm=EDGE, key=dict(flank_deg=round(math.degrees(FLANK), 1), largest_head_mm=KEY_HEAD,
                  largest_depth_mm=KEY_DEPTH, corner_radius_mm=ROUND), parts=[])
    built, fits = [], []
    for spec in SPECS:
        m = source(dog, spec)
        pieces, joints = cut_up(m, spec, CLEARS[2])
        tests = [test_fit(j) for j in joints]
        fits += [t[0] for t in tests]
        built.append((spec, m, tests))
        print("test fit", spec["name"], flush=True)
    clear = choose(fits)
    report["clearance_tried_mm"], report["print_errors_tried_mm"] = list(CLEARS), list(ERRORS)
    report["clearance_chosen_mm"] = clear
    report["clearance_rule"] = "the smallest at which every joint goes together by hand with every printed surface up to 0.10 mm proud of the drawing"
    if clear is None:
        raise SystemExit("no clearance tried lets every joint go together")
    if not quick:
        os.makedirs(OUT, exist_ok=True)
        for old in os.listdir(OUT):
            if old.endswith(".stl"):
                os.remove(os.path.join(OUT, old))
    wrong = []
    for spec, m, tests in built:
        pieces, joints = cut_up(m, spec, clear)
        whole = D.union(list(pieces.values()))
        mb, wb = m.bounding_box(), whole.bounding_box()
        row = dict(part=spec["name"], what=spec["what"], carries_load=spec["load"], a_robot=spec["each"] * (2 if spec["hands"] else 1),
                   size_as_drawn_mm=[round(mb[i + 3] - mb[i], 2) for i in range(3)], pieces=[], joints=[],
                   put_together=dict(same_size_as_drawn=bool(max(abs(wb[i] - mb[i]) for i in range(6)) < 1e-6), missing_mm3=round(float((m - whole).volume()), 2),
                                     added_mm3=round(float((whole - m).volume()), 4), share_of_the_part_missing=round(float((m - whole).volume() / m.volume()), 5),
                                     worst_overlap_between_pieces_mm3=round(max(float((p ^ q).volume()) for i, p in enumerate(pieces.values()) for q in list(pieces.values())[i + 1:]), 4)))
        if len(pieces) > 2:                      # more than one joint: every piece must still drop in with all the others in place
            d = AX[spec["cuts"][0]["slide"]]
            h = float(np.ptp(np.asarray(D.to_tm(m).vertices) @ d)) + 2.0
            worst = 0.0
            for tag, p in pieces.items():
                rest = D.union([q for t, q in pieces.items() if t != tag])
                worst = max([worst] + [float((p.translate((d * s * t * h).tolist()) ^ rest).volume()) for s in (1.0, -1.0) for t in (1.0, 0.5, 0.25, 0.05)])
            row["put_together"]["worst_overlap_dropping_any_piece_in_last_mm3"] = round(worst, 4)
        for (j, t) in zip(joints, tests):
            c = check_joint(j, spec["bores"])
            c["joint"] = j["of"]
            c["cut"] = dict(across=j["cut"]["axis"], at_mm=j["cut"]["at"], slides_together_along=j["cut"]["slide"])
            c["test_fit"] = t[0]
            c["test_fit_more"] = extra_cases(t[1], j["alone"], clear)
            row["joints"].append(c)
            ok = (c["cut_faces_touch"] and c["overlap_mm3"] < 0.01 and c["added_to_the_part_mm3"] < 0.01 and c["same_size"] and c["worst_overlap_while_sliding_in_mm3"] < 0.01 and c["held"]
                  and (c["nearest_bore"] is None or c["nearest_bore"]["clear_mm"] >= 3.0) and t[0]["overlap_as_drawn_seen_along_the_slide_mm2"] < 1e-3)
            if not ok:
                wrong.append(f"{j['of']}: joint check")
            if c["stretches_without_a_key"]:
                row.setdefault("notes", []).append(f"{j['of']}: no key on the stretch(es) {c['stretches_without_a_key']} of the cut face (too narrow); they only butt")
        for tag, p in pieces.items():
            q, foot, side, height = on_bed(p, spec["up"])
            one = len(bodies(p)) == 1
            fit = side <= BED - 2 * EDGE and height <= BED
            name = f"{spec['name']}_{tag}"
            for hand in (("L", "R") if spec["hands"] else ("",)):
                fname = name + (f"_{hand}" if hand else "") + ".stl"
                if not quick and not write_stl(q.mirror([1, 0, 0]) if hand == "R" else q, os.path.join(OUT, fname)):
                    wrong.append(f"{fname}: the file is not a closed solid")
                row["pieces"].append(dict(file=fname, kind="male (keys)" if tag.endswith("m") else "female (sockets)", a_robot=spec["each"],
                                          for_legs={"L": "left", "R": "right"}.get(hand), on_the_bed_mm=[round(float(v), 1) for v in (q.bounding_box()[3] - q.bounding_box()[0],
                                          q.bounding_box()[4] - q.bounding_box()[1], height)], square_needed_mm=round(side, 1), spare_at_each_edge_mm=round((BED - side) / 2, 1),
                                          fits_the_bed=bool(fit), one_body=one, footing_mm2=round(float(foot), 1), volume_cm3=round(float(p.volume()) / 1000.0, 2)))
            if not fit:
                wrong.append(f"{name}: does not fit the bed ({side:.1f} mm square, {height:.1f} mm high)")
            if not one:
                wrong.append(f"{name}: comes out in {len(bodies(p))} bodies")
        if not (row["put_together"]["same_size_as_drawn"] and row["put_together"]["added_mm3"] < 0.01 and row["put_together"]["worst_overlap_between_pieces_mm3"] < 0.01
                and row["put_together"].get("worst_overlap_dropping_any_piece_in_last_mm3", 0.0) < 0.01):
            wrong.append(f"{spec['name']}: the pieces put together are not the part")
        report["parts"].append(row)
        print("checked", spec["name"], [p["square_needed_mm"] for p in row["pieces"]], flush=True)
    # everything else that is printed, as drawn
    rest = []
    cutnames = {s["src"] for s in SPECS}
    for where, items in (("leg", {n: (m, k) for n, (l, m, k, t) in dog.leg_items("FL").items()}), ("body", {n: (ms[0], dog.body_kind[n]) for n, ms in dog.body.items()})):
        for n, (m, kind) in items.items():
            if kind not in G.PRINTED:
                continue
            for i, p in enumerate(sorted(bodies(m), key=lambda p: -p.volume())):
                if (where, n) in cutnames and i == 0 and n != "core_wall" and n != "core_brace":
                    continue
                if (where, n) in cutnames and n in ("core_wall", "core_brace"):
                    continue
                best = min((smallest_square(p, AX[u]) + (u,) for u in "xyz"), key=lambda r: (r[2] > BED, r[0]))
                flat_way = min((smallest_square(p, AX[u]) + (u,) for u in "xyz"), key=lambda r: r[2])          # lying on its largest face
                rest.append(dict(part=f"{where} {n}" + (f" (body {i + 1})" if i else ""), lying_flat_square_mm=round(flat_way[0], 1), lying_flat_height_mm=round(flat_way[2], 1),
                                 fits_lying_flat=bool(flat_way[0] <= BED - 2 * EDGE and flat_way[2] <= BED), best_square_mm=round(best[0], 1), best_height_mm=round(best[2], 1), best_up=best[3],
                                 fits=bool(best[0] <= BED - 2 * EDGE and best[2] <= BED)))
    report["printed_parts_not_cut"] = rest
    wrong += [f"{r['part']}: not cut and does not fit the bed" for r in rest if not r["fits"]]
    it = dog.leg_items("FL")
    sq = smallest_square(it["thigh_beam"][1] + it["thigh_sector"][1], AX["y"])
    report["thigh_and_hip_sector_as_one_print"] = dict(square_needed_mm=round(sq[0], 1), fits=bool(sq[0] <= BED - 2 * EDGE),
                                                       note="it does not fit: the hip sector and the thigh are two prints, joined by the keyed ring of cad/capstan_hip_joint.py (files in ../print/)")
    report["print_shapes"] = ("the carriage's plates, lid and largest skin piece are cut here with their screw holes, tabs, pockets and ledge (cad/capstan_frame_print.py); "
                              "its end plates and small skin pieces are in ../print_frame/, the leg's other prints in ../print/. printed_parts_not_cut lists the model's plain solids.")
    if not quick:
        male, bar = coupon()
        write_stl(male, os.path.join(OUT, "fit_coupon_male.stl"))
        write_stl(bar, os.path.join(OUT, "fit_coupon_sockets.stl"))
        report["fit_coupon"] = dict(files=["fit_coupon_male.stl", "fit_coupon_sockets.stl"], sockets_clearance_mm=list(CLEARS),
                                    marked="one to six notches in the bar's far edge, in the order of the clearances",
                                    use="print both flat with the settings and filament meant for the robot; the tightest socket the key pushes into by hand is the clearance to use")
    report["out_of_line"] = wrong
    os.makedirs(OUT, exist_ok=True)
    json.dump(report, open(os.path.join(OUT, "split.json"), "w", encoding="utf-8"), indent=1, default=float)
    return report


if __name__ == "__main__":
    rep = run(quick="--quick" in sys.argv)
    print("clearance chosen:", rep["clearance_chosen_mm"])
    print("checks:", "all in line" if not rep["out_of_line"] else rep["out_of_line"])
