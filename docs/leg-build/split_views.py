"""Pictures of the parts that are split to fit the printer's bed (cad/capstan_split.py): each one with its male piece
(orange) lifted out along the direction it slides in, and put together.

    img/split_legs.png    the five leg parts
    img/split_body.png    the seven body parts
    img/split_key.png     one joint close up, together, and the fit coupon

    .venv/Scripts/python -X utf8 -W ignore docs/leg-build/split_views.py
"""
import os, sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, os.path.join(ROOT, "docs", "arm-assembly"))
import capstan_split as S  # noqa: E402
import make_arm_guide as AG  # noqa: E402

D = S.D
IMG = os.path.join(HERE, "img")
GREY, ORANGE = (0.80, 0.81, 0.84, 1), (0.95, 0.55, 0.15, 1)
NAMES = dict(carriage_outer_plate="Carriage outer plate", carriage_inner_plate="Carriage inner plate", carriage_outer_skin="Carriage outer skin", carriage_lid="Carriage lid",
             shank="Shank and foot ball", core_wall="Body core wall", core_brace="Body core brace", spine_front="Spine, front box beam", spine_rear="Spine, rear box beam",
             back_front="Back shell, front", back_rear="Back shell, rear", core_skin="Body core skin (four pieces)")


def shoot(solids, az, el, dist, look):
    """solids: name -> (solid in mm, colour). Returns the picture."""
    spec = mujoco.MjSpec()
    ids = {}
    for i, (n, (m, c)) in enumerate(solids.items()):
        tm = D.to_tm(m)
        mesh = spec.add_mesh()
        mesh.name = n
        mesh.uservert = (np.asarray(tm.vertices) / 1000.0).astype(np.float32).ravel()
        mesh.userface = np.asarray(tm.faces, dtype=np.int32).ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = spec.worldbody.add_geom()
        g.type, g.meshname, g.group, g.contype, g.conaffinity = mujoco.mjtGeom.mjGEOM_MESH, n, 2, 0, 0
        ids[n] = i
    m = spec.compile()
    AG.dress(m)
    s = AG.Shots(m)
    im, _ = s.layers({ids[n]: c for n, (mm, c) in solids.items()}, s.camera(np.asarray(look, float) / 1000.0, az, el, dist))
    return im.convert("RGB") if hasattr(im, "convert") else Image.fromarray(np.asarray(im))


def scene(spec, dog, clear, lifted):
    m = S.source(dog, spec)
    pieces, joints = S.cut_up(m, spec, clear)
    R = joints[0]["R"]
    height = D.tf(m, R).bounding_box()
    lift = 0.6 * (height[5] - height[2]) + 14.0
    out = {}
    for tag, p in pieces.items():
        q = D.tf(p, R)
        if lifted:
            q = q.translate([0.0, 0.0, lift * tag.count("m") / max(1, len(tag)) * (1.0 if len(tag) == 1 else 1.4)])
        out[tag] = (q, ORANGE if tag.endswith("m") else GREY)
    return out


def frame_of(sol):
    v = np.concatenate([np.asarray(D.to_tm(m).vertices) for m, c in sol.values()])
    return (v.min(0) + v.max(0)) / 2, float(np.linalg.norm(v.max(0) - v.min(0)))


def font(size):
    for f in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(names, out, dog, clear, rep):
    tw, th = 760, 520
    rows = []
    for n in names:
        spec = [s for s in S.SPECS if s["name"] == n][0]
        row = [r for r in rep["parts"] if r["part"] == n][0]
        tiles = []
        for lifted in (True, False):
            sol = scene(spec, dog, clear, lifted)
            if lifted:
                look, size = frame_of(sol)
            tiles.append(shoot(sol, 58.0, -38.0, 1.05 * size / 1000.0, look).resize((tw, th), Image.LANCZOS))
        strip = Image.new("RGB", (2 * tw, th + 64), "white")
        strip.paste(tiles[0], (0, 64))
        strip.paste(tiles[1], (tw, 64))
        d = ImageDraw.Draw(strip)
        d.text((16, 8), NAMES[n], fill=(30, 32, 36), font=font(26))
        sizes = ", ".join(sorted({f"{p['on_the_bed_mm'][0]:.0f} x {p['on_the_bed_mm'][1]:.0f} x {p['on_the_bed_mm'][2]:.0f}" for p in row["pieces"]}))
        keys = sum(j["keys"] for j in row["joints"])
        d.text((16, 40), f"as drawn {' x '.join(f'{v:.0f}' for v in sorted(row['size_as_drawn_mm'], reverse=True))} mm; pieces on the bed {sizes} mm; {keys} key{'' if keys == 1 else 's'}; the orange piece slides in the way it is shown lifted",
               fill=(90, 94, 102), font=font(15))
        d.text((tw - 150, 70), "sliding in", fill=(90, 94, 102), font=font(15))
        d.text((2 * tw - 130, 70), "together", fill=(90, 94, 102), font=font(15))
        rows.append(strip)
        print(n, flush=True)
    full = Image.new("RGB", (2 * tw, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        full.paste(r, (0, y))
        y += r.height
    full.save(os.path.join(IMG, out))
    print(out)


def close_up(dog, clear):
    spec = [s for s in S.SPECS if s["name"] == "carriage_inner_plate"][0]
    sol = scene(spec, dog, clear, False)
    j = S.cut_up(S.source(dog, spec), spec, clear)[1][0]
    k = j["keys"][0]
    look = np.array([j["at"] + 3.0, (j["keys"][0]["w"] + j["keys"][-1]["w"]) / 2, 3.5])
    a = shoot(sol, 90.0, -89.0, 0.085, look).resize((760, 520), Image.LANCZOS)
    male, bar = S.coupon()
    b = shoot(dict(m=(male.translate([-14.0, 0.0, 0.0]), ORANGE), f=(bar, GREY)), 60.0, -45.0, 0.26, (5.0, 0.0, 3.0)).resize((760, 520), Image.LANCZOS)
    full = Image.new("RGB", (1520, 520 + 70), "white")
    full.paste(a, (0, 70))
    full.paste(b, (760, 70))
    d = ImageDraw.Draw(full)
    d.text((16, 8), "Two keys of the carriage inner plate, together, seen along the slide", fill=(30, 32, 36), font=font(20))
    d.text((16, 38), f"{clear:g} mm clearance all round each key; head {k['head']:g} mm, neck {k['neck']:.1f} mm, {k['depth']:g} mm deep; the cut faces touch", fill=(90, 94, 102), font=font(15))
    d.text((776, 8), "Fit coupon", fill=(30, 32, 36), font=font(20))
    d.text((776, 38), "one key, six sockets with 0.10 to 0.35 mm clearance, marked by 1 to 6 notches in the far edge", fill=(90, 94, 102), font=font(15))
    full.save(os.path.join(IMG, "split_key.png"))
    print("split_key.png")


if __name__ == "__main__":
    import json
    rep = json.load(open(os.path.join(S.OUT, "split.json"), encoding="utf-8"))
    dog = S.G.Dog()
    clear = rep["clearance_chosen_mm"]
    os.makedirs(IMG, exist_ok=True)
    close_up(dog, clear)
    sheet(["carriage_outer_plate", "carriage_inner_plate", "carriage_outer_skin", "carriage_lid", "shank"], "split_legs.png", dog, clear, rep)
    sheet(["core_wall", "core_brace", "spine_front", "spine_rear", "back_front", "back_rear", "core_skin"], "split_body.png", dog, clear, rep)
