"""Pictures for the SO-101 follower arm assembly guide (arm_assembly_guide.html beside this file).

Every picture is rendered in MuJoCo from the maker's own geometry: the step pictures from the arm model
(sim/chase/assets/so101/so101_new_calib.xml, TheRobotStudio SO-ARM100, Simulation/SO101, Apache-2.0) and the parts
sheet from the print files (STL/SO101/Individual of the same repository). The model draws the printed parts and the
servos with their horns. It draws no screws, cables or controller board, so the pictures show none.

    .venv/Scripts/python docs/arm-assembly/make_arm_guide.py [--only overview,parts,steps]
"""
import argparse, os, struct
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ARM = os.path.join(ROOT, "sim", "chase", "assets", "so101")
PRINT = os.path.join(ROOT, "sim", "chase", "assets", "so101_print")
IMG = os.path.join(HERE, "img")
W, H = 1400, 1050

NEW = (0.93, 0.62, 0.16, 1.0)            # the part added in this step
PRINTED = (0.82, 0.83, 0.85, 1.0)        # printed parts already fitted
SERVO = (0.36, 0.38, 0.42, 1.0)          # servos already fitted
INK, PAPER = (43, 46, 51), (255, 255, 255)

# visual geoms of the model, by the order they appear in it
G = {"base_holder": 0, "base": 1, "m1": 2, "board_plate": 3, "m2": 4, "shoulder_holder": 6, "shoulder": 8, "m3": 10,
     "upper_arm": 12, "forearm": 14, "wrist_holder": 16, "m4": 18, "m5": 20, "wrist": 22, "m6": 24, "gripper": 26,
     "jaw": 28}
NAME = {"base": "Base_SO101", "base_holder": "Base_motor_holder_SO101", "shoulder": "Rotation_Pitch_SO101",
        "shoulder_holder": "Motor_holder_SO101_Base", "upper_arm": "Upper_arm_SO101", "forearm": "Under_arm_SO101",
        "wrist_holder": "Motor_holder_SO101_Wrist", "wrist": "Wrist_Roll_Pitch_SO101",
        "gripper": "Wrist_Roll_Follower_SO101", "jaw": "Moving_Jaw_SO101", "board_plate": "WaveShare_Mounting_Plate_SO101",
        "m1": "Motor 1", "m2": "Motor 2", "m3": "Motor 3", "m4": "Motor 4", "m5": "Motor 5", "m6": "Motor 6"}
SHORT = {"base": "Base", "base_holder": "Base motor holder", "shoulder": "Shoulder", "shoulder_holder": "Shoulder motor holder",
         "upper_arm": "Upper arm", "forearm": "Forearm", "wrist_holder": "Wrist motor holder", "wrist": "Wrist",
         "gripper": "Gripper body", "jaw": "Moving jaw", "board_plate": "Board plate"}
JOINT = {"m1": "shoulder pan", "m2": "shoulder lift", "m3": "elbow flex", "m4": "wrist flex", "m5": "wrist roll",
         "m6": "gripper"}

# one picture a step: file, parts added, parts shown for the first time but not added in this step,
# camera (azimuth, elevation, distance or None for automatic)
STEPS = [
    ("s01", ["m1"], ["base"], (140, -30, 0.36)),
    ("s02", ["base_holder"], [], (140, -30, 0.36)),
    ("s03", ["shoulder"], [], (150, -22, 0.38)),
    ("s04", ["shoulder_holder"], [], (150, -24, 0.36)),
    ("s05", ["m2"], [], (150, -24, 0.34)),
    ("s06", ["upper_arm"], [], (125, -12, 0.44)),
    ("s07", ["m3"], [], (125, -14, 0.34)),
    ("s08", ["forearm"], [], (115, -16, 0.44)),
    ("s09", ["wrist_holder"], [], (125, -18, 0.32)),
    ("s10", ["m4"], [], (125, -18, 0.32)),
    ("s11", ["wrist", "m5"], [], (125, -22, 0.32)),
    ("s12", ["gripper"], [], (125, -22, 0.36)),
    ("s13", ["m6"], [], (125, -22, 0.34)),
    ("s14", ["jaw"], [], (125, -22, 0.36)),
    ("s15", ["board_plate"], [], (235, -26, 0.42)),
]


def font(size, bold=False):
    for f in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(os.path.join("C:/Windows/Fonts", f), size)
        except OSError:
            pass
    return ImageFont.load_default()


def trim(im, pad=36, shape=None):
    """cut the empty paper round a picture"""
    ink = np.asarray(im.convert("RGB")).min(axis=2) < 250
    ys, xs = np.nonzero(ink)
    im = im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))
    if shape and im.width < shape * im.height:            # the same shape for every step picture
        wide = Image.new("RGB", (int(shape * im.height), im.height), PAPER)
        wide.paste(im, ((wide.width - im.width) // 2, 0))
        im = wide
    return im


def load_arm():
    xml = open(os.path.join(ARM, "so101_new_calib.xml"), encoding="utf-8").read()
    assert xml.count('meshdir="assets"') == 1
    xml = xml.replace('meshdir="assets"', 'meshdir="%s"' % ARM.replace("\\", "/"))
    m = mujoco.MjModel.from_xml_string(xml)
    return m


def dress(m):
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.62
    m.vis.headlight.specular[:] = 0.08
    m.geom_matid[:] = -1
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H


def world_box(m, d, gids):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for g in gids:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return lo, hi


class Shots:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)
        self.r = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[2] = 1                      # group 2: shown; group 5: parked out of sight

    def show(self, colours):
        """colours: geom id -> rgba; every other geom is hidden."""
        m = self.m
        m.geom_group[:] = 5
        for g, c in colours.items():
            m.geom_group[g] = 2
            m.geom_rgba[g] = c

    def shot(self, cam, seg=False):
        if seg:
            self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, cam, scene_option=self.opt)
        out = self.r.render().copy()
        if seg:
            self.r.disable_segmentation_rendering()
        return out

    def layers(self, colours, cam, new=(), find=()):
        """the picture on white, with any part of `new` that sits behind something drawn through it, paler;
        also returns where each part of `new` and `find` is in the picture"""
        self.show(colours)
        ids = self.shot(cam, seg=True)[:, :, 0]
        rgb = self.shot(cam).astype(np.float32)
        rgb[ids < 0] = PAPER
        masks = {}
        for g in list(new) + [g for g in find if g not in new]:
            self.show({g: NEW})                           # alone, so nothing in front hides where it is
            alone_ids = self.shot(cam, seg=True)[:, :, 0]
            masks[g] = alone_ids == g
            if g in new:
                alone = self.shot(cam).astype(np.float32)
                behind = masks[g] & (ids != g)
                rgb[behind] = 0.5 * alone[behind] + 0.5 * rgb[behind]
        return Image.fromarray(rgb.astype(np.uint8)), masks

    def picture(self, colours, cam, labels, new=(), margins=False, keep_clear=None):
        """labels: list of (geom id, text lines), each drawn with a leader to its part"""
        im, masks = self.layers(colours, cam, new, [g for g, _ in labels])
        dr = ImageDraw.Draw(im)
        f1, f2 = font(32, True), font(25)
        boxes = []
        for g, lines in labels:
            ys, xs = np.nonzero(masks[g])
            if len(xs) == 0:
                continue
            wid = max([dr.textlength(lines[0], font=f1)] + [dr.textlength(t, font=f2) for t in lines[1:]]) + 30
            hei = 48 + 33 * (len(lines) - 1) + 12
            boxes.append([float(xs.mean()), float(ys.mean()), wid, hei, lines])
        if margins:                                       # two columns at the picture's sides, in the parts' order
            boxes.sort(key=lambda b: b[0])
            half = (len(boxes) + 1) // 2
            for side, group in (("left", boxes[:half]), ("right", boxes[half:])):
                group.sort(key=lambda b: b[1] if side == "left" else -b[0])    # so that no two leaders cross
                for k, b in enumerate(group):
                    b += [40 if side == "left" else W - b[2] - 40, H * (k + 0.6) / (len(group) + 0.4) - b[3] / 2]
        else:
            placed = [keep_clear] if keep_clear else []
            for b in boxes:
                cx, cy, wid, hei = b[:4]
                bx = cx + 170 if cx < W * 0.5 else cx - 170 - wid
                by = cy - 230 if cy > H * 0.42 else cy + 170
                bx = min(max(bx, 20), W - wid - 20)
                by = min(max(by, 20), H - hei - 20)
                for (px, py, pw, ph) in placed:           # keep clear of the inset and of other labels
                    if bx < px + pw + 12 and px < bx + wid + 12 and by < py + ph + 12 and py < by + hei + 12:
                        by = py - hei - 16 if py - hei - 16 > 20 else py + ph + 16
                placed.append((bx, by, wid, hei))
                b += [bx, by]
        for cx, cy, wid, hei, lines, bx, by in boxes:
            ax = bx if bx > cx else (bx + wid if bx + wid < cx else bx + wid / 2)
            ay = by + hei / 2 if ax != bx + wid / 2 else (by + hei if by + hei < cy else by)
            dr.line([(cx, cy), (ax, ay)], fill=INK, width=3)
            dr.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=INK, outline=PAPER, width=2)
            dr.rounded_rectangle([bx, by, bx + wid, by + hei], 10, fill=PAPER, outline=INK, width=2)
            dr.text((bx + 15, by + 6), lines[0], font=f1, fill=INK)
            for k, t in enumerate(lines[1:]):
                dr.text((bx + 15, by + 48 + 33 * k), t, font=f2, fill=INK)
        return im

    def camera(self, lookat, az, el, dist):
        c = mujoco.MjvCamera()
        c.lookat[:] = lookat
        c.azimuth, c.elevation, c.distance = az, el, dist
        return c


def tone(key, new):
    if new:
        return NEW
    return SERVO if key.startswith("m") and key[1:].isdigit() else PRINTED


def overview(s):
    m, d = s.m, s.d
    lo, hi = world_box(m, d, list(G.values()))
    cam = s.camera((lo + hi) / 2, 120, -14, 0.50)
    colours = {G[k]: tone(k, False) for k in G}
    labels = [(G[k], [NAME[k], JOINT[k]]) for k in ("m1", "m2", "m3", "m4", "m5", "m6")]
    trim(s.picture(colours, cam, labels, margins=True)).save(os.path.join(IMG, "overview.png"))
    print("overview.png")


def steps(s):
    m, d = s.m, s.d
    flo, fhi = world_box(m, d, list(G.values()))
    whole = s.camera((flo + fhi) / 2, 120, -14, 0.56)      # the same view of the whole arm in every inset
    _, mk = s.layers({G[k]: PRINTED for k in G}, whole, find=list(G.values()))
    ys, xs = np.nonzero(np.any(list(mk.values()), axis=0))
    crop = (xs.min() - 30, ys.min() - 50, xs.max() + 30, ys.max() + 30)
    ih = 230
    iw = int(ih * (crop[2] - crop[0]) / (crop[3] - crop[1]))
    fitted = []
    for fn, new, also, (az, el, dist) in STEPS:
        lo, hi = world_box(m, d, [G[k] for k in new])
        cam = s.camera((lo + hi) / 2, az, el, dist or max(0.21, 2.3 * np.linalg.norm(hi - lo)))
        colours = {G[k]: tone(k, False) for k in fitted + also}
        colours.update({G[k]: NEW for k in new})
        labels = [(G[k], [NAME[k]] + ([JOINT[k]] if k in JOINT else [])) for k in new + also]
        plain, _ = s.layers(colours, cam, [G[k] for k in new])
        ink = np.asarray(plain).min(axis=2) < 250
        corners = [(24, H - ih - 24), (W - iw - 24, H - ih - 24), (24, 24), (W - iw - 24, 24)]
        x0, y0 = min(corners, key=lambda c: ink[c[1] - 20: c[1] + ih + 20, max(c[0] - 20, 0): c[0] + iw + 20].sum())
        box = (x0, y0, iw, ih)
        im = s.picture(colours, cam, labels, new=[G[k] for k in new], keep_clear=box)
        inset, _ = s.layers(colours, whole, [G[k] for k in new])
        inset = inset.crop(crop).resize((iw, ih), Image.LANCZOS)
        im.paste(inset, box[:2])
        dr = ImageDraw.Draw(im)
        dr.rectangle([box[0], box[1], box[0] + iw, box[1] + ih], outline=(150, 153, 160), width=2)
        dr.text((box[0] + 10, box[1] + 6), "the arm so far", font=font(21), fill=(90, 94, 102))
        trim(im, 24, 1.5).save(os.path.join(IMG, fn + ".png"))
        print(fn, new)
        fitted = fitted + also + new


def parts():
    """the eleven print files as they lie on the bed, from the print files themselves"""
    order = ["base", "base_holder", "shoulder", "shoulder_holder", "upper_arm", "forearm", "wrist_holder", "wrist",
             "gripper", "jaw", "board_plate"]
    cols, cell = 4, (0.185, 0.165)
    spec = mujoco.MjSpec()
    info = []
    for i, k in enumerate(order):
        b = open(os.path.join(PRINT, NAME[k] + ".stl"), "rb").read()
        n = struct.unpack("<I", b[80:84])[0]
        a = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        v = a["v"].reshape(-1, 3).astype(np.float64) / 1000.0
        lo, hi = v.min(0), v.max(0)
        x = (i % cols) * cell[0]
        y = -(i // cols) * cell[1]
        v = v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
        mesh = spec.add_mesh()
        mesh.name = k
        mesh.uservert = v.astype(np.float32).ravel()
        mesh.userface = np.arange(3 * n, dtype=np.int32)
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = k
        g.pos = [x, y, 0]
        g.rgba = PRINTED
        g.group = 2
        info.append((k, 1000 * (hi - lo)))
    m = spec.compile()
    dress(m)
    s = Shots(m)
    # MuJoCo re-centres a mesh on its own frame; put every part back where its vertices were given
    lo, hi = world_box(m, s.d, range(m.ngeom))
    cam = s.camera(((lo + hi) / 2) + [0, -0.012, 0], 90, -55, 0.70)
    im, masks = s.layers({i: PRINTED for i in range(m.ngeom)}, cam, list(range(m.ngeom)))
    dr = ImageDraw.Draw(im)
    f1, f2 = font(27, True), font(25)
    for i, (k, e) in enumerate(info):
        ys, xs = np.nonzero(masks[i])
        cx, y = float(xs.mean()), float(ys.max()) + 14
        t = SHORT[k]
        wid = 44 + dr.textlength(t, font=f2)
        x = cx - wid / 2
        dr.ellipse([x, y, x + 36, y + 36], fill=INK)
        n = str(i + 1)
        dr.text((x + 18 - dr.textlength(n, font=f1) / 2, y - 1), n, font=f1, fill=PAPER)
        dr.text((x + 44, y + 1), t, font=f2, fill=INK)
    trim(im).save(os.path.join(IMG, "parts.png"))
    print("parts.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="overview,parts,steps")
    a = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    if "parts" in a.only:
        parts()
    if "overview" in a.only or "steps" in a.only:
        m = load_arm()
        dress(m)
        s = Shots(m)
        if "overview" in a.only:
            overview(s)
        if "steps" in a.only:
            steps(s)
