"""Build plates for every printed part of the dog and of its arm, as OrcaSlicer projects for the Flashforge Adventurer 5M.

    .venv/Scripts/python -X utf8 -W ignore cad/capstan_plates.py            everything
    .venv/Scripts/python -X utf8 -W ignore cad/capstan_plates.py --quick    skip the as-drawn export (keeps the files already there)
    .venv/Scripts/python -X utf8 -W ignore cad/capstan_plates.py --quick --only 13_thigh    write only the projects whose name holds that text; the others stay as they are

What it does

  1. Writes the printed parts that have no print file yet (the body's uncut parts and the board covers) as they are drawn,
     lying on their largest face: stl/capstan_dog_knees_back/print_as_drawn/. They carry no screw holes: the body's screws
     and the covers are not designed yet, so those plates are for planning, not for printing.
  2. Lays every print on 220 mm plates. A part is never scaled and never tipped: it keeps the way up its file gives it and is
     only turned in quarter turns about the upright axis. Parts stand GAP mm apart and EDGE mm from the bed's edge (EDGE_MIN for
     the few that nearly fill the bed), so that tree supports have room and no part's supports run into its neighbour.
  3. Writes one OrcaSlicer project (.3mf) per group of parts that share a material colour and print settings, with the
     Adventurer 5M 0.4 mm nozzle machine, Flashforge Generic PLA and tree (auto) supports switched on.
  4. Checks its own layout (inside the bed, nothing overlapping, nothing over 220 mm tall, every copy placed once) and writes
     print_plates/plates.json and a picture of every project's plates.

OrcaSlicer's own arranger is not used: from the command line it re-orients parts and cannot place the ones that nearly fill
the bed. The command line of OrcaSlicer 1.8.1 also crashes when it writes G-code on this computer, so the slicing check is done
in OrcaSlicer's window; its result is kept in print_plates/sliced.json (written by hand from that check, see the README).
"""
import glob
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import shapely
from shapely import affinity

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STL = os.path.join(HERE, "stl", "capstan_dog_knees_back")
ARM = os.path.join(ROOT, "sim", "chase", "assets", "so101_print")
OUT = os.path.join(HERE, "print_plates")
DRAWN = os.path.join(STL, "print_as_drawn")
ORCA = r"C:\Program Files\OrcaSlicer\orca-slicer.exe"
PROFILES = r"C:\Program Files\OrcaSlicer\resources\profiles\Flashforge"
MACHINE, PROCESS, FILAMENT = "Flashforge Adventurer 5M 0.4 Nozzle", "0.20mm Standard @Flashforge AD5M 0.4 Nozzle", "Flashforge Generic PLA"

BED = 220.0            # mm each way, and tall
GAP = 10.0             # mm between two parts on a plate
EDGES = (12.0, 8.0, 3.0)   # mm kept clear at the bed's edge: the largest of these a part's size allows (3 is the split tool's figure)
EDGE_MIN = EDGES[-1]
EDGE_TREE = 12.0       # a part with supports that stands nearer the edge than this gets SLIM supports
STRIDE_X = BED * 1.2   # OrcaSlicer's window lays its plates out on this pitch across ...
STRIDE_Y = 283.2       # ... and on this one down (measured in OrcaSlicer 1.8.1 from where sliced parts came out; its command line uses 264)
N = 512                # cells (1 mm) of the packing grid; the bed sits at OFF
OFF = 32

SAND, CHARCOAL, RED = "#E3C28F", "#2B2E33", "#C8102E"
SUPPORT = dict(enable_support="1", support_type="tree(auto)")
COMMON = dict(skirt_loops="0", brim_type="no_brim", **SUPPORT)
STRUCTURE = dict(COMMON, wall_loops="4", sparse_infill_density="40%")
FINE = dict(COMMON, layer_height="0.12", wall_loops="4", sparse_infill_density="100%")
SKIN = dict(COMMON, wall_loops="3", sparse_infill_density="15%")
ARM_SET = dict(COMMON, wall_loops="2", sparse_infill_density="15%")
BRIM = dict(brim_type="outer_only", brim_width="5")
NO_SUPPORT = dict(enable_support="0")                 # parts drawn to print without supports: none even when tree supports are on for the plate
# A tree support's trunk widens towards the bed and gets a brim; beside a part at the bed's edge that reaches up to 7 mm past the edge.
# Parts that cannot stand EDGE_TREE from the edge get trunks of one width and no support brim.
SLIM = dict(tree_support_branch_diameter_angle="0", tree_support_brim_width="0", tree_support_auto_brim="0")
# The thigh and the shank lie corner to corner and their ends stand 4 to 5 mm from the bed's edge. Tree supports stand beside a part,
# and beside those ends they printed up to 3 mm past the bed, slim or not (sliced and measured on 5 December). They carry tree (auto)
# supports with slim trunks again (LONG): the team slices these plates and moves the parts in OrcaSlicer's window. NORMAL (ordinary
# supports, which stand under the part) is the setting that sliced inside the bed, kept here in case tree supports cannot be made to.
NORMAL = dict(support_type="normal(auto)")
LONG = dict(SLIM)

LEGS = (("front left", "L", "A"), ("front right", "R", "B"), ("back left", "L", "B"), ("back right", "R", "A"))


# ================================================================== the parts that have no print file yet
def as_drawn():
    """The body's uncut printed parts and the board covers, as drawn, lying on their largest face."""
    sys.path.insert(0, HERE)
    import capstan_dog as G
    import capstan_split as S
    os.makedirs(DRAWN, exist_ok=True)
    dog = G.Dog()
    rows = []

    def put(name, solid, what, a_robot, kind):
        up = min("xyz", key=lambda u: S.smallest_square(solid, S.AX[u])[2])
        piece, foot, side, height = S.on_bed(solid, up)
        closed = S.write_stl(piece, os.path.join(DRAWN, name + ".stl"))
        b = piece.bounding_box()
        rows.append(dict(file=name + ".stl", what=what, a_robot=a_robot, colour=G.COLOUR[kind], on_the_bed_mm=[round(b[3] - b[0], 1), round(b[4] - b[1], 1), round(b[5] - b[2], 1)],
                         footing_mm2=round(foot, 1), volume_cm3=round(piece.volume() / 1000.0, 2), closed_solid=bool(closed), fits_the_bed=bool(side <= BED - 2 * EDGE_MIN and height <= BED)))

    body = {n: ms[0] for n, ms in dog.body.items()}
    plates = sorted(S.bodies(body["end_plates"]), key=lambda p: -p.bounding_box()[0])
    for name, solid, what in (("deck", body["deck"], "deck: the plate the arm's plinth and the e-stop stand on"), ("battery_tray", body["battery_tray"], "battery tray"),
                              ("arm_plinth", body["arm_plinth"], "arm plinth: the tub the SO-101's base sits in"), ("nose_plate", plates[0], "nose plate: holds the front legs' short hubs"),
                              ("rump_plate", plates[1], "rump plate: holds the back legs' short hubs"), ("head", body["head"], "head pod"), ("visor", body["visor"], "visor"),
                              ("collar", body["collar"], "collar"), ("rump", body["rump"], "rump shell"), ("tail", body["tail"], "tail (drawn as a soft part)")):
        key = dict(nose_plate="end_plates", rump_plate="end_plates").get(name, name)
        put(name, solid, what, 1, dog.body_kind[key])
    for leg, word in (("FL", "front_left"), ("FR", "front_right"), ("BL", "back_left"), ("BR", "back_right")):
        items = dog.leg_items(leg)
        for joint in ("abd", "hip", "knee"):
            put(f"cover_{joint}_{word}", items[f"{joint}_cover"][1], f"board cover, {dict(abd='abduction', hip='hip', knee='knee')[joint]} drive, {word.replace('_', ' ')} leg", 1, "cover")
    note = ("as drawn in cad/capstan_dog.py, lying on the largest face: no screw holes, no inserts, no cable holes. The body's screws and the board covers are not designed yet, "
            "so these files show that every part fits the bed and let the prints be planned; they are not ready to print.")
    json.dump(dict(note=note, files=rows), open(os.path.join(DRAWN, "as_drawn.json"), "w", encoding="utf-8"), indent=1)
    print("as drawn:", len(rows), "files", flush=True)
    return rows


# ================================================================== reading a print file
def read_stl(path):
    """Triangles (n, 3, 3) of a binary STL file, as float64."""
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n, f"{path}: not a binary STL file"
    return np.frombuffer(raw, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)["v"].reshape(-1, 3, 3).astype(float)


def footprint(tri):
    """What the part covers of the bed, seen from above."""
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    flat = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-6
    return shapely.union_all(shapely.polygons(tri[flat][:, :, :2])).buffer(0.05).simplify(0.1)


_PART = {}


def part(path):
    if path not in _PART:
        tri = read_stl(path)
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        vol = float(np.abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0)
        _PART[path] = dict(tri=tri, foot=footprint(tri), size=hi - lo, lo=lo, volume_cm3=vol / 1000.0)
    return _PART[path]


def turned(path, quarter):
    """A part's footprint after `quarter` quarter turns, moved so its bounding box starts at (0, 0); with the box's size."""
    p = affinity.rotate(part(path)["foot"], 90.0 * quarter, origin=(0.0, 0.0))
    x0, y0, x1, y1 = p.bounds
    return affinity.translate(p, -x0, -y0), x1 - x0, y1 - y0


def raster(poly, pad):
    """Cells of 1 mm the padded footprint touches; cell (i, j) spans x in [j - P, j - P + 1], y in [i - P, i - P + 1]."""
    P = int(math.ceil(pad)) + 1
    x0, y0, x1, y1 = poly.bounds
    w, h = int(math.ceil(x1)) + 2 * P, int(math.ceil(y1)) + 2 * P
    jj, ii = np.meshgrid(np.arange(w) - P + 0.5, np.arange(h) - P + 0.5)
    return shapely.contains_xy(poly.buffer(pad + 0.75), jj, ii), P


# ================================================================== laying parts on plates
def lay(items):
    """First fit, largest first, lowest and then leftmost free place. items: dicts with path, label, pad. Returns the plates."""
    plates = []
    for it in sorted(items, key=lambda it: -part(it["path"])["foot"].area):
        size = part(it["path"])["size"]
        assert size[2] <= BED, f"{it['path']} is taller than the printer"
        ways = []
        for q in range(4):
            poly, w, h = turned(it["path"], q)
            if any(abs(w - w0) < 0.01 and abs(h - h0) < 0.01 and poly.symmetric_difference(p0).area < 0.5 for p0, w0, h0, *_ in ways):
                continue
            fit = [e for e in EDGES if e >= it["edge"] - 1e-9 and max(w, h) <= BED - 2 * e + 1e-6] or [e for e in EDGES if max(w, h) <= BED - 2 * e + 1e-6]
            assert fit, f"{it['path']} does not fit the bed"
            edge = max(it["edge"], fit[0]) if max(w, h) <= BED - 2 * it["edge"] + 1e-6 else fit[0]
            mask, P = raster(poly, it["pad"])
            ways.append((poly, w, h, q, edge, np.fft.rfft2(mask, (N, N)).conj(), P))
        done = False
        for plate in plates + [None]:
            if plate is None:
                plate = dict(occ=np.zeros((N, N)), parts=[])
                plates.append(plate)
            focc = np.fft.rfft2(plate["occ"])
            best = None
            for poly, w, h, q, edge, fmask, P in ways:
                hit = np.fft.irfft2(focc * fmask, (N, N))
                ox0, ox1 = int(math.ceil(edge)), int(math.floor(BED - edge - w))
                oy0, oy1 = int(math.ceil(edge)), int(math.floor(BED - edge - h))
                free = hit[oy0 - P + OFF:oy1 - P + OFF + 1, ox0 - P + OFF:ox1 - P + OFF + 1] < 0.5
                if free.any():
                    i, j = np.argwhere(free)[0]
                    if best is None or (oy0 + i, ox0 + j) < best[0]:
                        best = ((oy0 + i, ox0 + j), poly, w, h, q, P, edge)
            if best is not None:
                (oy, ox), poly, w, h, q, P, edge = best
                mask, P = raster(poly, it["pad"])
                plate["occ"][oy - P + OFF:oy - P + OFF + mask.shape[0], ox - P + OFF:ox - P + OFF + mask.shape[1]] += mask
                own = dict(it["own"])
                if edge < EDGE_TREE and own.get("enable_support") != "0" and "support_type" not in own:
                    own.update(SLIM)
                plate["parts"].append(dict(it, own=own, quarter=q, x=float(ox), y=float(oy), w=w, h=h, edge=edge, outline=affinity.translate(poly, ox, oy)))
                done = True
                break
        assert done, f"no place for {it['path']}"
    for plate in plates:                                   # centre what is on the plate
        x0 = min(p["x"] for p in plate["parts"])
        y0 = min(p["y"] for p in plate["parts"])
        x1 = max(p["x"] + p["w"] for p in plate["parts"])
        y1 = max(p["y"] + p["h"] for p in plate["parts"])
        dx, dy = round((BED - x1 - x0) / 2), round((BED - y1 - y0) / 2)
        if any(not (p["edge"] <= p["x"] + dx and p["x"] + dx + p["w"] <= BED - p["edge"]) for p in plate["parts"]):
            dx = 0
        if any(not (p["edge"] <= p["y"] + dy and p["y"] + dy + p["h"] <= BED - p["edge"]) for p in plate["parts"]):
            dy = 0
        for p in plate["parts"]:
            p["x"], p["y"], p["outline"] = p["x"] + dx, p["y"] + dy, affinity.translate(p["outline"], dx, dy)
        del plate["occ"]
    return plates


# Rooms tried for a whole group on one plate, widest first: (mm between two parts, mm from the bed's edge).
ROOMS = ((10.0, 12.0), (8.0, 12.0), (8.0, 8.0), (6.0, 8.0), (5.0, 8.0), (6.0, 5.0), (5.0, 5.0), (4.0, 5.0), (4.0, 4.0), (4.0, 3.0), (3.0, 3.0))


def lay_one(items, tries=400, seed=7):
    """Every item on ONE plate, with the widest room of ROOMS for which a search finds a place for all of them.

    Each try takes the parts in a shuffled largest-first order and sets each at the lowest, then leftmost, free place over its quarter turns,
    on a 1 mm grid as lay does. Here a part takes up its convex hull, not its true outline: OrcaSlicer 1.8.1 warns "... is too close to
    others" as soon as two parts' hulls overlap, so no part may sit in another's hollow. Returns [plate], or None when no try fits the
    parts at the tightest room."""
    rng = np.random.default_rng(seed)
    for it in items:
        assert part(it["path"])["size"][2] <= BED, f"{it['path']} is taller than the printer"
    for gap, edge in ROOMS:
        pad = gap / 2
        ways = []
        for it in items:
            w_it = []
            for q in range(4):
                poly, w, h = turned(it["path"], q)
                if max(w, h) > BED - 2 * edge + 1e-6:
                    continue
                if any(abs(w - w0) < 0.01 and abs(h - h0) < 0.01 and poly.symmetric_difference(p0).area < 0.5 for p0, w0, h0, *_ in w_it):
                    continue
                mask, P = raster(poly.convex_hull, pad)
                w_it.append((poly, w, h, q, np.fft.rfft2(mask, (N, N)).conj(), P, mask))
            ways.append(w_it)
        if not all(ways):
            continue
        area = np.array([part(it["path"])["foot"].convex_hull.area for it in items])
        for t in range(tries):
            order = np.argsort(-area * (1.0 if t == 0 else rng.uniform(0.45, 1.55, len(items))))
            occ, placed = np.zeros((N, N)), []
            for i in order:
                focc = np.fft.rfft2(occ)
                best = None
                for poly, w, h, q, fmask, P, mask in (ways[i] if t == 0 else [ways[i][k] for k in rng.permutation(len(ways[i]))][:max(1, int(rng.integers(1, len(ways[i]) + 1)))]):
                    hit = np.fft.irfft2(focc * fmask, (N, N))
                    ox0, ox1 = int(math.ceil(edge)), int(math.floor(BED - edge - w))
                    oy0, oy1 = int(math.ceil(edge)), int(math.floor(BED - edge - h))
                    free = hit[oy0 - P + OFF:oy1 - P + OFF + 1, ox0 - P + OFF:ox1 - P + OFF + 1] < 0.5
                    if free.any():
                        a, b = np.argwhere(free)[0]
                        if best is None or (oy0 + a, ox0 + b) < best[0]:
                            best = ((oy0 + a, ox0 + b), poly, w, h, q, P, mask)
                if best is None:
                    break
                (oy, ox), poly, w, h, q, P, mask = best
                occ[oy - P + OFF:oy - P + OFF + mask.shape[0], ox - P + OFF:ox - P + OFF + mask.shape[1]] += mask
                it = items[i]
                own = dict(it["own"])
                if edge < EDGE_TREE and own.get("enable_support") != "0" and "support_type" not in own:
                    own.update(SLIM)
                placed.append(dict(it, pad=pad, own=own, quarter=q, x=float(ox), y=float(oy), w=w, h=h, edge=edge, outline=affinity.translate(poly, ox, oy)))
            if len(placed) == len(items):
                x0, y0 = min(p["x"] for p in placed), min(p["y"] for p in placed)
                x1, y1 = max(p["x"] + p["w"] for p in placed), max(p["y"] + p["h"] for p in placed)
                dx, dy = round((BED - x1 - x0) / 2), round((BED - y1 - y0) / 2)
                for p in placed:
                    p["x"], p["y"], p["outline"] = p["x"] + dx, p["y"] + dy, affinity.translate(p["outline"], dx, dy)
                return [dict(parts=placed, room=dict(between_parts_mm=gap, from_the_bed_edge_mm=edge, found_on_try=t + 1))]
    return None


def check(plates):
    """Faults of a project's layout, measured on the parts' true outlines."""
    wrong = []
    for k, plate in enumerate(plates):
        ps = plate["parts"]
        for p in ps:
            x0, y0, x1, y1 = p["outline"].bounds
            if min(x0, y0, BED - x1, BED - y1) < p["edge"] - 0.6:
                wrong.append(f"plate {k + 1}: {p['label']} is {min(x0, y0, BED - x1, BED - y1):.1f} mm from the bed's edge")
        for i in range(len(ps)):
            for j in range(i):
                d = ps[i]["outline"].distance(ps[j]["outline"])
                need = ps[i]["pad"] + ps[j]["pad"]
                if d < need - 0.6:
                    wrong.append(f"plate {k + 1}: {ps[i]['label']} and {ps[j]['label']} are {d:.1f} mm apart, {need:g} asked")
    return wrong


# ================================================================== OrcaSlicer's settings
def preset(kind, name):
    d = json.load(open(os.path.join(PROFILES, kind, name + ".json"), encoding="utf-8"))
    if d.get("inherits"):
        d = dict(preset(kind, d["inherits"]), **d)
    return d


_BASE = {}


def base_config():
    """A whole project configuration for this machine and filament, as OrcaSlicer itself writes it, and the 3MF's fixed files."""
    if not _BASE:
        with tempfile.TemporaryDirectory() as tmp:
            for kind, name in (("machine", MACHINE), ("process", PROCESS), ("filament", FILAMENT)):
                d = preset(kind, name)
                d.pop("inherits", None)
                json.dump(d, open(os.path.join(tmp, kind + ".json"), "w", encoding="utf-8"))
            from manifold3d import Manifold
            import trimesh
            m = Manifold.cube([10.0, 10.0, 2.0]).to_mesh()
            trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(os.path.join(tmp, "blank.stl"))
            r = subprocess.run([ORCA, "--debug", "1", "--load-settings", "machine.json;process.json", "--load-filaments", "filament.json", "--export-3mf", "blank.3mf", "--outputdir", ".", "blank.stl"],
                               cwd=tmp, capture_output=True, text=True, timeout=300)
            assert os.path.exists(os.path.join(tmp, "blank.3mf")), "OrcaSlicer did not write its blank project:\n" + r.stdout[-2000:] + r.stderr[-2000:]
            z = zipfile.ZipFile(os.path.join(tmp, "blank.3mf"))
            _BASE.update(config=json.loads(z.read("Metadata/project_settings.config")), types=z.read("[Content_Types].xml").decode("utf-8"),
                         info=z.read("Metadata/slice_info.config").decode("utf-8"))
            z.close()
    return _BASE


def project_config(changes):
    base = base_config()["config"]
    system = {k: v for k, v in preset("process", PROCESS).items() if k in base}
    cfg = dict(base, **system)
    cfg.update(changes)
    cfg["print_settings_id"] = PROCESS
    differ = sorted(k for k, v in changes.items() if system.get(k, base.get(k)) != v)
    cfg["different_settings_to_system"] = [";".join(differ), "", ""]
    assert cfg["printer_settings_id"] == MACHINE and cfg["printable_height"] == "220", "the machine in OrcaSlicer's blank project is not the Adventurer 5M"
    assert cfg["printable_area"] == ["-110x-110", "110x-110", "110x110", "-110x110"], "the bed in OrcaSlicer's blank project is not 220 mm square about its centre"
    return cfg


# ================================================================== writing a project
HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">\n')


def mesh_xml(tri, k):
    v, inv = np.unique(np.round(tri.reshape(-1, 3), 5), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    out = [HEAD, ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n <resources>\n', f'  <object id="{2 * k + 1}" p:UUID="{k + 1:08x}-81cb-4c03-9d28-80fed5dfa1dc" type="model">\n   <mesh>\n    <vertices>\n']
    out.append("".join(f'     <vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>\n' for x, y, z in v))
    out.append("    </vertices>\n    <triangles>\n")
    out.append("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in f))
    out.append("    </triangles>\n   </mesh>\n  </object>\n </resources>\n</model>\n")
    return "".join(out)


def write_project(path, title, plates, changes):
    """One OrcaSlicer project: the plates in order, each part where lay() put it."""
    n = len(plates)
    cols = int(math.ceil(math.sqrt(n) - 1e-9))
    objects, rels, items, settings, plate_xml = [], [], [], [], []
    files = {}
    k = 0
    for i, plate in enumerate(plates):
        px, py = (i % cols) * STRIDE_X, -(i // cols) * STRIDE_Y
        inst = []
        for p in plate["parts"]:
            pt = part(p["path"])
            c, s = round(math.cos(math.radians(90.0 * p["quarter"]))), round(math.sin(math.radians(90.0 * p["quarter"])))
            tri = pt["tri"] @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
            assert abs(hi[0] - lo[0] - p["w"]) < 0.3 and abs(hi[1] - lo[1] - p["h"]) < 0.3, "a part is not turned the way it was placed"
            tri = tri - (lo + hi) / 2
            hz = (hi[2] - lo[2]) / 2
            name = f"{p['label']} [{os.path.basename(p['path'])}]"
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in os.path.basename(p["path"]))
            sub = f"3D/Objects/{safe}_{k + 1}.model"
            files[sub] = mesh_xml(tri, k)
            oid = 2 * k + 2
            objects.append(f'  <object id="{oid}" p:UUID="{k + 1:08x}-61cb-4c03-9d28-80fed5dfa1dc" type="model">\n   <components>\n    <component p:path="/{sub}" objectid="{oid - 1}" '
                           f'p:UUID="{k + 1:08x}-b206-40ff-9872-83e8017abed1" transform="1 0 0 0 1 0 0 0 1 0 0 {hz:.9g}"/>\n   </components>\n  </object>\n')
            rels.append(f' <Relationship Target="/{sub}" Id="rel-{k + 1}" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n')
            wx, wy = px + p["x"] + p["w"] / 2 - BED / 2, py + p["y"] + p["h"] / 2 - BED / 2
            items.append(f'  <item objectid="{oid}" p:UUID="{oid:08x}-b1ec-4553-aec9-835e5b724bb4" transform="1 0 0 0 1 0 0 0 1 {wx:.9g} {wy:.9g} 0" printable="1"/>\n')
            own = "".join(f'    <metadata key="{a}" value="{b}"/>\n' for a, b in p.get("own", {}).items())
            settings.append(f'  <object id="{oid}">\n    <metadata key="name" value="{name}"/>\n    <metadata key="extruder" value="1"/>\n{own}'
                            f'    <part id="{oid - 1}" subtype="normal_part">\n      <metadata key="name" value="{name}"/>\n      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 {hz:.9g} 0 0 0 1"/>\n'
                            f'      <metadata key="source_file" value="{os.path.basename(p["path"])}"/>\n      <metadata key="source_object_id" value="0"/>\n      <metadata key="source_volume_id" value="0"/>\n'
                            f'      <metadata key="source_offset_x" value="0"/>\n      <metadata key="source_offset_y" value="0"/>\n      <metadata key="source_offset_z" value="{hz:.9g}"/>\n'
                            '      <mesh_stat edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n    </part>\n  </object>\n')
            inst.append(f'    <model_instance>\n      <metadata key="object_id" value="{oid}"/>\n      <metadata key="instance_id" value="0"/>\n      <metadata key="identify_id" value="{100 + 10 * k}"/>\n    </model_instance>\n')
            k += 1
        plate_xml.append(f'  <plate>\n    <metadata key="plater_id" value="{i + 1}"/>\n    <metadata key="plater_name" value="{plate["name"]}"/>\n    <metadata key="locked" value="false"/>\n'
                         '    <metadata key="gcode_file" value=""/>\n' + "".join(inst) + "  </plate>\n")
    model = (HEAD + ' <metadata name="Application">BambuStudio-01.07.07.89</metadata>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
             f' <metadata name="Title">{title}</metadata>\n <resources>\n' + "".join(objects) + ' </resources>\n <build p:UUID="2c7c17d8-22b5-4d84-8835-1976022ea369">\n' + "".join(items) + " </build>\n</model>\n")
    base = base_config()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", base["types"])
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                                  ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>\n')
        z.writestr("3D/3dmodel.model", model)
        z.writestr("3D/_rels/3dmodel.model.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n' + "".join(rels) + "</Relationships>\n")
        for name, text in files.items():
            z.writestr(name, text)
        z.writestr("Metadata/project_settings.config", json.dumps(project_config(changes), indent=4))
        z.writestr("Metadata/model_settings.config", '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "".join(settings) + "".join(plate_xml) + "  <assemble>\n  </assemble>\n</config>\n")
        z.writestr("Metadata/slice_info.config", base["info"])


# ================================================================== what goes where
def P(folder, name):
    return os.path.join(STL, folder, name)


def one(path, label, copies=1, pad=GAP / 2, own=None, edge=0.0):
    assert os.path.exists(path), path
    return [dict(path=path, label=label if copies == 1 else f"{label} ({i + 1} of {copies})", pad=pad + (5.0 if own and "brim_width" in own else 0.0), own=own or {}, edge=edge) for i in range(copies)]


def projects():
    """Every project: its file, what it is, its colour, its settings, and its plates as groups of parts that belong together."""
    out = []
    out.append(dict(file="01_fit_coupon", what="The fit coupon: print this first, with the filament and settings meant for the robot", colour=CHARCOAL, settings=STRUCTURE, ready="ready to print",
                    groups=[("fit coupon", one(P("print_split", "fit_coupon_male.stl"), "coupon key", own=NO_SUPPORT) + one(P("print_split", "fit_coupon_sockets.stl"), "coupon sockets", own=NO_SUPPORT))]))
    # the rope parts: fine layers, solid
    def rope(side, hand, sliders):
        g = one(P("print", f"hip_drum_{side}.stl"), "hip drum", own=NO_SUPPORT) + one(P("print", f"knee_drum_{side}.stl"), "knee drum", own=NO_SUPPORT) \
            + one(P("print", f"abduction_drum_{hand}.stl"), "abduction drum", own=NO_SUPPORT) + one(P("print", f"hip_sector_retainer_{side}.stl"), "hip sector retainer", own=NO_SUPPORT)
        for name, count in sliders:
            g += one(P("print", f"slider_{name}.stl"), f"slider {name.replace('_', ' ')}", count, own=NO_SUPPORT)
        return g
    first = rope("L", "A", (("a", 6), ("crossed_b", 2)))
    rest = rope("R", "B", (("b", 6), ("crossed_a", 2))) + rope("L", "B", (("b", 6), ("crossed_a", 2))) + rope("R", "A", (("a", 6), ("crossed_b", 2)))
    out.append(dict(file="02_rope_parts", what="Drums, tensioner sliders and hip sector retainers: 0.12 mm layers, solid", colour=CHARCOAL, settings=FINE, ready="ready to print",
                    groups=[("front left leg", first), ("other three legs", rest)]))
    # one leg's structure
    for i, (leg, side, hand) in enumerate(LEGS):
        g = (one(P("print", f"thigh_{side}.stl"), "thigh", own=dict(LONG, wall_loops="5")) + one(P("print", f"hip_sector_{side}.stl"), "hip sector") + one(P("print", f"knee_sector_{side}.stl"), "knee sector")
             + one(P("print", f"abduction_sector_{hand}.stl"), "abduction sector") + one(P("print_split", f"shank_m_{side}.stl"), "shank", own=dict(LONG)) + one(P("print_split", f"shank_f_{side}.stl"), "shank, foot end")
             + one(P("print_split", f"carriage_outer_plate_m_{side}.stl"), "outer plate, key half") + one(P("print_split", f"carriage_outer_plate_f_{side}.stl"), "outer plate, socket half")
             + one(P("print_split", f"carriage_inner_plate_m_{side}.stl"), "inner plate, key half") + one(P("print_split", f"carriage_inner_plate_f_{side}.stl"), "inner plate, socket half")
             + one(P("print_frame", f"end_plate_long_hub_{hand}.stl"), "end plate, long hub", own=BRIM, edge=20.0) + one(P("print_frame", f"end_plate_short_hub_{hand}.stl"), "end plate, short hub", own=BRIM, edge=20.0))
        out.append(dict(file=f"{3 + i:02d}_leg_{leg.replace(' ', '_')}", what=f"The {leg} leg's structure: thigh, shank, sectors, carriage plates and end plates", colour=CHARCOAL, settings=STRUCTURE,
                        ready="ready to print; the inner plate has no motor screw holes yet", groups=[(f"{leg} leg", g)]))
    groups = []
    for leg, side, hand in LEGS:
        g = (one(P("print_split", f"carriage_lid_m_{side}.stl"), "lid, key half") + one(P("print_split", f"carriage_lid_f_{side}.stl"), "lid, socket half")
             + one(P("print_split", f"carriage_outer_skin_m_{side}.stl"), "skin 1, key half") + one(P("print_split", f"carriage_outer_skin_f_{side}.stl"), "skin 1, socket half"))
        for n in (2, 3, 4, 5):
            g += one(P("print_frame", f"outer_skin_{n}_{side}.stl"), f"skin {n}")
        groups.append((f"{leg} leg", g))
    out.append(dict(file="07_leg_skins_and_lids", what="The four carriages' lids and outer skins", colour=SAND, settings=SKIN, ready="ready to print", groups=groups))
    g = []
    for name in ("core_wall", "core_brace"):
        g += one(P("print_split", f"{name}_m.stl"), f"{name.replace('_', ' ')}, key half", 2) + one(P("print_split", f"{name}_f.stl"), f"{name.replace('_', ' ')}, socket half", 2)
    for name in ("spine_front", "spine_rear"):
        g += one(P("print_split", f"{name}_m.stl"), f"{name.replace('_', ' ')}, key half", own=BRIM) + one(P("print_split", f"{name}_f.stl"), f"{name.replace('_', ' ')}, socket half", own=BRIM)
    for name in ("deck", "arm_plinth", "nose_plate", "rump_plate", "visor", "tail"):
        g += one(os.path.join(DRAWN, name + ".stl"), name.replace("_", " "))
    out.append(dict(file="08_body_structure", what="The body's frame: core walls and braces, spine, nose and rump plates, deck, arm plinth, visor, tail", colour=CHARCOAL, settings=STRUCTURE,
                    ready="for planning: the body's screws are not designed, so these parts have no screw holes", groups=[("body frame", g)]))
    g = []
    for name in ("back_front", "back_rear"):
        g += one(P("print_split", f"{name}_m.stl"), f"{name.replace('_', ' ')}, key half") + one(P("print_split", f"{name}_f.stl"), f"{name.replace('_', ' ')}, socket half")
    for q in ("mm", "mf", "fm", "ff"):
        g += one(P("print_split", f"core_skin_{q}.stl"), f"core skin, quarter {q}")
    for name in ("head", "rump", "battery_tray"):
        g += one(os.path.join(DRAWN, name + ".stl"), name.replace("_", " "))
    out.append(dict(file="09_body_shells", what="The body's shells: back shells, core skin, head, rump, battery tray", colour=SAND, settings=SKIN,
                    ready="for planning: the body's screws are not designed, so these parts have no screw holes", groups=[("body shells", g)]))
    g = one(os.path.join(DRAWN, "collar.stl"), "collar")
    for word in ("front_left", "front_right", "back_left", "back_right"):
        for joint in ("abd", "hip", "knee"):
            g += one(os.path.join(DRAWN, f"cover_{joint}_{word}.stl"), f"{joint} board cover, {word.replace('_', ' ')}")
    out.append(dict(file="10_red_parts", what="The red parts: collar and the twelve board covers", colour=RED, settings=SKIN,
                    ready="for planning: the covers wait on a driver board in the hand and have no fixings yet", groups=[("red parts", g)]))
    arm = [("Base_SO101", "base"), ("Base_motor_holder_SO101", "base motor holder"), ("Rotation_Pitch_SO101", "shoulder"), ("Motor_holder_SO101_Base", "motor holder, shoulder"),
           ("Upper_arm_SO101", "upper arm"), ("Under_arm_SO101", "forearm"), ("Motor_holder_SO101_Wrist", "motor holder, wrist"), ("Wrist_Roll_Pitch_SO101", "wrist"),
           ("Wrist_Roll_Follower_SO101", "gripper body"), ("Moving_Jaw_SO101", "moving jaw"), ("WaveShare_Mounting_Plate_SO101", "controller board plate")]
    g = []
    for name, label in arm:
        g += one(os.path.join(ARM, name + ".stl"), label)
    out.append(dict(file="11_arm_so101", what="The SO-101 arm's eleven parts on one plate, each lying as its maker's file has it", colour=CHARCOAL, settings=ARM_SET, one_plate=True,
                    ready="ready to print in one go (the maker's files and settings: 0.2 mm layers, 15 percent infill, supports)", groups=[("SO-101 arm", g)]))
    # the bench test stand of one leg (cad/capstan_test_stand.py): each bracket lies on its bearing seat face, foot and ribs up
    g = (one(P("test_stand", "stand_wall.stl"), "stand, wall bracket", own=NO_SUPPORT) + one(P("test_stand", "stand_brace.stl"), "stand, brace bracket", own=NO_SUPPORT)
         + one(P("test_stand", "stand_nose.stl"), "stand, nose bracket", own=NO_SUPPORT))
    out.append(dict(file="12_test_stand", what="The bench test stand for one leg: three brackets that screw to a board", colour=SAND, settings=STRUCTURE,
                    ready="ready to print; the abduction motor's bolt circle in the wall bracket is not drawn yet", groups=[("test stand", g)]))
    # the thigh as three prints (cad/capstan_thigh_hub.py): the thigh without its hub and without its cheek lies flat on its inboard face,
    # the hub lies on its flat, the cheek lies flat. They take the place of thigh_L.stl and thigh_R.stl in projects 03 to 06, which are left as they were.
    # The thigh's only overhang is the 1 mm lip round its head: ordinary supports, which stand under the lip and so inside the bed.
    hub = dict(BRIM, **NO_SUPPORT, wall_loops="5")
    plain = dict(NO_SUPPORT, wall_loops="5")
    body = dict(NORMAL, wall_loops="5")
    T = lambda name: P("print_thigh_hub", name)          # noqa: E731
    first = one(T("thigh_hub.stl"), "thigh hub", own=hub) + one(T("thigh_hub_fit_ring.stl"), "hub fit ring", own=plain) \
        + one(T("thigh_cheek_L.stl"), "thigh cheek", own=plain) + one(T("thigh_cheek_fit_post.stl"), "cheek fit post", own=plain)
    out.append(dict(file="13_thigh_two_piece", what="The thigh as three prints: the thigh, the hub that pushes in and latches, and the cheek at the knee", colour=CHARCOAL, settings=STRUCTURE,
                    ready="ready to print; print plate 1 first (a hub, a cheek and the two test pieces) and try both fits. A robot needs four hubs, and two thighs and two cheeks of each hand",
                    groups=[("hub, cheek and the two fit pieces, print first", first), ("thigh, left legs", one(T("thigh_body_L.stl"), "thigh", own=body)),
                            ("thigh and cheek, right legs", one(T("thigh_body_R.stl"), "thigh", own=body) + one(T("thigh_cheek_R.stl"), "thigh cheek", own=plain))]))
    return out


# ================================================================== pictures
def picture(proj, plates, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(plates)
    cols = min(n, 4)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.95 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, plate in enumerate(plates):
        ax = axes[k // cols][k % cols]
        ax.add_patch(plt.Rectangle((0, 0), BED, BED, fc="#F4F4F2", ec="#5a5e66", lw=1.0))
        for p in plate["parts"]:
            for gm in (p["outline"].geoms if hasattr(p["outline"], "geoms") else [p["outline"]]):
                ax.fill(*gm.exterior.xy, fc=proj["colour"], ec="#1e2024", lw=0.5, alpha=0.9)
                for hole in gm.interiors:
                    ax.fill(*hole.xy, fc="#F4F4F2", ec="#1e2024", lw=0.4)
            c = p["outline"].representative_point()
            if p["w"] * p["h"] > 900.0:
                ax.text(c.x, c.y, p["label"].split(" (")[0], fontsize=5.6, ha="center", va="center", color="#1e2024", bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
        ax.set_xlim(-4, BED + 4)
        ax.set_ylim(-4, BED + 4)
        ax.set_aspect("equal")
        ax.set_title(f"Plate {k + 1}: {plate['name']}", fontsize=8.0, color="#1e2024", loc="left")
    fig.suptitle(f"{proj['file']}.3mf   {proj['what']}", fontsize=10.5, color="#1e2024", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ================================================================== run
def run(quick=False, only=None):
    """only: write just the projects whose file name holds this text, and keep every other project's entry in plates.json as it is."""
    os.makedirs(OUT, exist_ok=True)
    drawn = json.load(open(os.path.join(DRAWN, "as_drawn.json"), encoding="utf-8"))["files"] if quick and os.path.exists(os.path.join(DRAWN, "as_drawn.json")) else as_drawn()
    report = dict(printer="Flashforge Adventurer 5M, 0.4 mm nozzle", bed_mm=[BED, BED, BED], machine_preset=MACHINE, process_preset=PROCESS, filament_preset=FILAMENT,
                  between_parts_mm=GAP, from_the_bed_edge_mm=list(EDGES), from_the_bed_edge_rule="the largest of these that the part's size allows; 20 mm for the end plates, whose supports stand beside them",
                  plate_pitch_in_orcaslicer_mm=[STRIDE_X, STRIDE_Y],
                  rule="a part keeps its size and the way up its file gives it; it is only turned in quarter turns about the upright axis",
                  supports="tree (auto) is switched on in every project. Parts drawn to print without supports (drums, sliders, retainers, sectors, coupon) carry their own setting 'supports off'. "
                           "A supported part nearer the bed's edge than 12 mm carries its own setting for tree trunks of one width and no support brim, which otherwise reach past the bed. "
                           "The thigh and the shank, which lie corner to corner with their ends 4 to 5 mm from the bed's edge, carry tree (auto) with those slim trunks too: "
                           "when last sliced, tree supports beside their ends ran up to 3 mm past the bed, so these two plates are to be checked in OrcaSlicer's window before printing.",
                  projects=[], out_of_line=[])
    wrong = [f"{r['file']}: as drawn it does not fit the bed" for r in drawn if not r["fits_the_bed"]]
    for proj in projects():
        if only and only not in proj["file"]:
            continue
        plates = []
        for name, items in proj["groups"]:
            got = (lay_one(items) if proj.get("one_plate") else None) or lay(items)
            for k, plate in enumerate(got):
                plate["name"] = name if len(got) == 1 else f"{name} {k + 1} of {len(got)}"
            plates += got
        wrong += [f"{proj['file']}: {w}" for w in check(plates)]
        asked = sum(len(items) for _, items in proj["groups"])
        placed = sum(len(p["parts"]) for p in plates)
        if asked != placed:
            wrong.append(f"{proj['file']}: {asked} parts asked, {placed} placed")
        path = os.path.join(OUT, proj["file"] + ".3mf")
        write_project(path, f"CHASE {proj['file']}", plates, proj["settings"])
        picture(proj, plates, os.path.join(OUT, proj["file"] + ".png"))
        rows = []
        for k, plate in enumerate(plates):
            rows.append(dict(plate=k + 1, name=plate["name"], **plate.get("room", {}), tallest_mm=round(max(part(p["path"])["size"][2] for p in plate["parts"]), 1),
                             solid_volume_cm3=round(sum(part(p["path"])["volume_cm3"] for p in plate["parts"]), 1),
                             parts=[dict(part=p["label"], file=os.path.relpath(p["path"], ROOT).replace("\\", "/"), quarter_turns=p["quarter"],
                                         centre_on_bed_mm=[round(p["x"] + p["w"] / 2, 1), round(p["y"] + p["h"] / 2, 1)], size_on_bed_mm=[round(p["w"], 1), round(p["h"], 1)],
                                         own_settings=p["own"]) for p in plate["parts"]]))
        report["projects"].append(dict(file=proj["file"] + ".3mf", picture=proj["file"] + ".png", what=proj["what"], colour=proj["colour"], state=proj["ready"],
                                       settings_changed_from_the_preset=proj["settings"], plates=len(plates), parts=placed, megabytes=round(os.path.getsize(path) / 1e6, 2), plate_list=rows))
        print(f"{proj['file']}: {placed} parts on {len(plates)} plates, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)
    old = os.path.join(OUT, "plates.json")
    if only and os.path.exists(old):                         # the other projects stay as they were written
        before = json.load(open(old, encoding="utf-8"))
        done = {p["file"] for p in report["projects"]}
        report["projects"] = sorted([p for p in before["projects"] if p["file"] not in done] + report["projects"], key=lambda p: p["file"])
        wrong = [w for w in before.get("out_of_line", []) if not any(w.startswith(f[:-4]) for f in done)] + [w for w in wrong if any(w.startswith(f[:-4]) for f in done)]
    report["plates_in_all"] = sum(p["plates"] for p in report["projects"])
    report["out_of_line"] = wrong
    json.dump(report, open(os.path.join(OUT, "plates.json"), "w", encoding="utf-8"), indent=1)
    print("plates in all:", report["plates_in_all"])
    print("checks:", "all in line" if not wrong else wrong)
    return report


# ================================================================== what OrcaSlicer made of the plates
def scan(gcode):
    """Where a plate's extrusions run, by kind of line: {kind: [x0, y0, x1, y1]}, in bed coordinates with (0, 0) at the bed's centre."""
    import re
    kind, x, y, started, box = "start", 0.0, 0.0, False, {}
    num = re.compile(r"([XYE])(-?\d*\.?\d+)")
    for line in gcode.splitlines():
        if line.startswith(";TYPE:"):
            kind, started = line[6:].strip(), True
            continue
        if not (line.startswith("G1") or line.startswith("G0")):
            continue
        m = dict(num.findall(line.split(";")[0]))
        nx, ny = float(m.get("X", x)), float(m.get("Y", y))
        if started and float(m.get("E", 0.0)) > 0 and ("X" in m or "Y" in m):
            b = box.setdefault(kind, [1e9, 1e9, -1e9, -1e9])
            b[0], b[1], b[2], b[3] = min(b[0], x, nx), min(b[1], y, ny), max(b[2], x, nx), max(b[3], y, ny)
        x, y = nx, ny
    return box


def sliced(folder):
    """Read the files OrcaSlicer wrote after 'Slice all' (File > Export > Export all plate sliced file, saved as <project>.gcode.3mf in
    `folder`) and hold each plate against the layout: every part sliced, where it was laid, no line past the bed, no warning."""
    import re
    report = json.load(open(os.path.join(OUT, "plates.json"), encoding="utf-8"))
    out = dict(sliced_with="OrcaSlicer 1.8.1, in its window: Slice all, then File > Export > Export all plate sliced file", supports=report["supports"],
               bed_half_mm=BED / 2, projects=[], out_of_line=[])
    wrong = out["out_of_line"]
    for proj in report["projects"]:
        path = os.path.join(folder, proj["file"].replace(".3mf", ".gcode.3mf"))
        if not os.path.exists(path):
            wrong.append(f"{proj['file']}: not sliced yet")
            continue
        z = zipfile.ZipFile(path)
        info = z.read("Metadata/slice_info.config").decode("utf-8")
        cfg = json.loads(z.read("Metadata/project_settings.config"))
        blocks = re.findall(r"<plate>(.*?)</plate>", info, re.S)
        rows = []
        if len(blocks) != proj["plates"]:
            wrong.append(f"{proj['file']}: {len(blocks)} plates sliced of {proj['plates']}")
        for block, plate in zip(blocks, proj["plate_list"]):
            meta = dict(re.findall(r'<metadata key="([^"]+)" value="([^"]*)"', block))
            k = int(meta["index"])
            warnings = re.findall(r'<warning[^>]*msg="([^"]*)"', block)
            done = {o["name"] for o in json.loads(z.read(f"Metadata/plate_{k}.json"))["bbox_objects"]}
            asked = {f"{p['part']} [{os.path.basename(p['file'])}]" for p in plate["parts"]}
            box = scan(z.read(f"Metadata/plate_{k}.gcode").decode("utf-8", errors="replace"))
            lines = [b for kind, b in box.items() if kind != "Custom"]
            past = max([0.0] + [max(-b[0], -b[1], b[2], b[3]) - BED / 2 for b in lines])
            part_lines = [b for kind, b in box.items() if kind not in ("Custom", "Support", "Support interface", "Brim", "Skirt", "Support transition")]
            walls = [min(b[0] for b in part_lines), min(b[1] for b in part_lines), max(b[2] for b in part_lines), max(b[3] for b in part_lines)] if part_lines else None
            x0 = min(p["centre_on_bed_mm"][0] - p["size_on_bed_mm"][0] / 2 for p in plate["parts"]) - BED / 2
            x1 = max(p["centre_on_bed_mm"][0] + p["size_on_bed_mm"][0] / 2 for p in plate["parts"]) - BED / 2
            y0 = min(p["centre_on_bed_mm"][1] - p["size_on_bed_mm"][1] / 2 for p in plate["parts"]) - BED / 2
            y1 = max(p["centre_on_bed_mm"][1] + p["size_on_bed_mm"][1] / 2 for p in plate["parts"]) - BED / 2
            off = max(abs(walls[0] - x0), abs(walls[1] - y0), abs(walls[2] - x1), abs(walls[3] - y1)) if walls else 999.0
            row = dict(plate=k, name=plate["name"], hours=round(int(meta["prediction"]) / 3600.0, 2), grams=float(meta["weight"]), supports_used=meta.get("support_used") == "true",
                       orcaslicer_says_outside=meta.get("outside") == "true", warnings=warnings, parts_left_out=sorted(asked - done),
                       walls_off_from_layout_mm=round(off, 2), furthest_line_past_the_bed_mm=round(max(past, 0.0), 2),
                       support_lines_reach_mm=[round(v, 1) for v in box["Support"]] if "Support" in box else None)
            rows.append(row)
            if row["parts_left_out"]:
                wrong.append(f"{proj['file']} plate {k}: left out {row['parts_left_out']}")
            if row["orcaslicer_says_outside"] or warnings:
                wrong.append(f"{proj['file']} plate {k}: OrcaSlicer warns {warnings or 'outside'}")
            if off > 1.5:
                wrong.append(f"{proj['file']} plate {k}: walls are {off:.1f} mm from where the parts were laid")
            if past > 0.0:
                wrong.append(f"{proj['file']} plate {k}: a line runs {past:.1f} mm past the bed")
        out["projects"].append(dict(file=proj["file"], settings={a: cfg.get(a) for a in ("layer_height", "wall_loops", "sparse_infill_density", "enable_support", "support_type", "brim_type", "skirt_loops")},
                                    hours=round(sum(r["hours"] for r in rows), 1), grams=round(sum(r["grams"] for r in rows), 1), plates=rows))
        z.close()
        print(f"{proj['file']}: {len(rows)} plates, {out['projects'][-1]['hours']} h, {out['projects'][-1]['grams']} g", flush=True)
    out["hours_in_all"] = round(sum(p["hours"] for p in out["projects"]), 1)
    out["grams_in_all"] = round(sum(p["grams"] for p in out["projects"]), 1)
    json.dump(out, open(os.path.join(OUT, "sliced.json"), "w", encoding="utf-8"), indent=1)
    print("sliced:", "all in line" if not wrong else wrong)
    return out


if __name__ == "__main__":
    if "--sliced" in sys.argv:
        sliced(sys.argv[sys.argv.index("--sliced") + 1])
    else:
        run(quick="--quick" in sys.argv, only=sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None)
