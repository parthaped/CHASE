"""Step pictures for the leg build guide, rendered in MuJoCo from the solids of the dog as it is drawn
(cad/capstan_dog.py): the rear left leg, standing, each part where the model puts it. The model has no screws,
inserts, cables or rope grooves, and its tensioners are plain blocks, so the pictures show none of those.

    .venv/Scripts/python docs/leg-build/leg_renders.py [--only s04,s05]
"""
import argparse, os, sys
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, os.path.join(ROOT, "docs", "arm-assembly"))
import capstan_dog as G  # noqa: E402
import solids as D  # noqa: E402
import make_arm_guide as AG  # noqa: E402

IMG = os.path.join(HERE, "img")
LEG = "BL"
NEW = AG.NEW
TONE = dict(printed=(0.82, 0.83, 0.85, 1), frame=(0.82, 0.83, 0.85, 1), skin=(0.89, 0.86, 0.78, 1), sector=(0.74, 0.76, 0.80, 1),
            drum=(0.74, 0.76, 0.80, 1), motor=(0.36, 0.38, 0.42, 1), board=(0.20, 0.42, 0.30, 1), cover=(0.60, 0.62, 0.66, 1),
            steel=(0.55, 0.57, 0.62, 1), aluminium=(0.66, 0.68, 0.72, 1), bearing=(0.55, 0.57, 0.62, 1), rope=(0.11, 0.44, 0.82, 1),
            spring=(0.30, 0.32, 0.36, 1), silicone=(0.30, 0.32, 0.36, 1))

# what the model calls each part -> what the guide calls it
SAY = {"wall_plate": "Inner plate", "hip_bearing_in": "30 x 42 x 7 bearing", "hip_bearing_out": "30 x 42 x 7 bearing", "hip_motor": "Hip motor",
       "knee_motor": "Knee motor", "hip_drum": "Hip motor's drum", "knee_drum": "Knee motor's drum", "hip_board": "Hip driver board",
       "knee_board": "Knee driver board", "hip_cover": "Board cover", "knee_cover": "Board cover", "thigh_beam": "Thigh", "thigh_sector": "Hip sector",
       "knee_sector": "Knee sector", "crank_bearings": "Two 30 x 42 x 7 bearings", "crank_pin": "Crank pin", "calf_beam": "Shank", "knee_pin": "Knee pin",
       "rod": "Rod", "rod_pin": "Rod's lower pin", "standoffs": "Four standoffs", "outer_plate": "Outer plate", "hip_drum_bearing": "6 x 19 x 6 bearing",
       "knee_drum_bearing": "6 x 19 x 6 bearing", "thigh_rope": "Hip rope", "knee_rope": "Knee rope", "hip_drum_rope": "its turns on the drum",
       "knee_drum_rope": "its turns on the drum", "outer_skin": "Outer skin", "end_plates": "End plates", "lid": "Lid", "hubs": "Abduction hubs",
       "abd_sector": "Abduction sector", "abd_rope": "Abduction ropes", "knee_spring": "Knee spring", "spring_cord": "Cord", "spring_pin": "Spring pin",
       "cord_anchor_pin": "Cord's pin", "foot": "Foot", "abd_motor": "Abduction motor", "abd_drum": "its drum", "abd_cover": "Board cover"}

# file, parts added, parts labelled, camera (azimuth, elevation, distance), what the camera looks at (None: the new parts)
OUT, IN = 262, 82                      # seen from outside the dog, and from the body's side
STEPS = [
    ("s01", ["wall_plate", "hip_bearing_in"], ["wall_plate", "hip_bearing_in"], (OUT, -14, 0.62), None),
    ("s02", ["hip_motor", "knee_motor", "hip_drum", "knee_drum", "hip_drum_pin", "knee_drum_pin"], ["hip_motor", "knee_motor", "hip_drum", "knee_drum"], (OUT - 22, -16, 0.60), None),
    ("s03", ["hip_board", "knee_board", "hip_cover", "knee_cover"], ["hip_board", "knee_board", "hip_cover"], (IN, -14, 0.62), None),
    ("s04", ["thigh_beam", "thigh_sector", "cord_anchor_pin"], ["thigh_beam", "thigh_sector"], (OUT - 14, -10, 0.86), None),
    ("s05", ["thigh_rope", "hip_drum_rope"], ["thigh_rope", "hip_drum_rope"], (OUT - 24, -20, 0.52), "upper"),
    ("s06", ["knee_sector", "crank_bearings", "crank_pin", "crank_bush"], ["knee_sector", "crank_bearings", "crank_pin"], (OUT - 14, -12, 0.70), "upper"),
    ("s07", ["calf_beam", "knee_pin", "rod", "rod_pin", "rod_bush"], ["calf_beam", "knee_pin", "rod", "rod_pin"], (OUT - 14, -8, 1.10), "all"),
    ("s08", ["knee_rope", "knee_drum_rope"], ["knee_rope", "knee_drum_rope"], (OUT + 24, -20, 0.66), "upper"),
    ("s09", ["standoffs", "outer_plate", "hip_bearing_out", "hip_drum_bearing", "knee_drum_bearing"], ["standoffs", "outer_plate", "hip_bearing_out", "hip_drum_bearing"], (OUT - 26, -12, 0.74), "upper"),
    ("s10", ["end_plates", "lid", "outer_skin", "hubs", "abd_sector"], ["end_plates", "lid", "outer_skin", "hubs", "abd_sector"], (OUT - 40, -18, 0.92), "upper"),
    ("s11", ["knee_spring", "spring_cord", "spring_pin", "foot"], ["knee_spring", "spring_cord", "spring_pin", "foot"], (OUT - 60, -6, 0.86), None),
    ("s12", ["abd_motor", "abd_drum", "abd_drum_pin", "abd_board", "abd_cover", "abd_rope", "abd_drum_rope"], ["abd_motor", "abd_drum", "abd_cover", "abd_rope"], (IN + 40, -22, 0.80), "upper"),
]
UPPER = ["wall_plate", "outer_plate", "hip_motor", "knee_motor", "thigh_sector", "knee_sector"]


def build():
    """one mesh a part of the leg, where the model puts it when the dog stands; the hip axis' middle at the origin"""
    dog = G.Dog()
    T = dog.frames(LEG, G.STAND)
    items = dict(dog.leg_items(LEG))
    link, m, kind, tag = items.pop("hip_bearings")              # the model keeps the two hip bearings as one solid
    items["hip_bearing_out"] = (link, m.trim_by_plane([0, 1, 0], 30.0), kind, tag)
    items["hip_bearing_in"] = (link, m.trim_by_plane([0, -1, 0], -30.0), kind, tag)
    for n in ("spring_reach", "abd_bearings"):                 # a swept envelope, and bearings that sit in the body
        items.pop(n)
    origin = (T["thigh"] @ np.array([0, 0, 0, 1.0]))[:3]
    spec = mujoco.MjSpec()
    ids, kinds = {}, {}
    for i, (n, (link, m, kind, tag)) in enumerate(items.items()):
        tm = D.to_tm(D.tf(m, T[link]))
        mesh = spec.add_mesh()
        mesh.name = n
        mesh.uservert = ((np.asarray(tm.vertices) - origin) / 1000.0).astype(np.float32).ravel()
        mesh.userface = np.asarray(tm.faces, dtype=np.int32).ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = n
        g.group = 2
        g.contype = g.conaffinity = 0
        ids[n], kinds[n] = i, kind
    m = spec.compile()
    AG.dress(m)
    return m, ids, kinds


def main(only):
    m, ids, kinds = build()
    s = AG.Shots(m)
    tone = lambda n: TONE[kinds[n]]                              # noqa: E731
    box = lambda names: AG.world_box(m, s.d, [ids[n] for n in names])    # noqa: E731
    fitted = []
    for fn, new, say, (az, el, dist), look in STEPS:
        if not only or fn in only:
            lo, hi = box(new if look is None else (UPPER if look == "upper" else list(ids)))
            if look == "all":
                lo, hi = box(fitted + new)
            cam = s.camera((lo + hi) / 2, az, el, dist)
            colours = {ids[n]: tone(n) for n in fitted}
            colours.update({ids[n]: (tone(n) if kinds[n] == "rope" else NEW) for n in new})
            labels = [(ids[n], [SAY[n]]) for n in say]
            im = s.picture(colours, cam, labels, new=[ids[n] for n in new], margins=len(labels) > 1)
            AG.trim(im, 24, 1.5).save(os.path.join(IMG, fn + ".png"))
            print(fn, new)
        fitted += new
    if not only or "whole" in only:
        lo, hi = box(list(ids))
        closed = [n for n in ids if not n.startswith("abd_") or n in ("abd_sector", "abd_rope")]
        for fn, names, cam in (("whole", closed, s.camera((lo + hi) / 2, OUT - 30, -10, 1.15)),
                               ("open", [n for n in closed if n not in ("outer_plate", "outer_skin", "lid", "end_plates", "hip_bearing_out", "hip_drum_bearing", "knee_drum_bearing")],
                                s.camera((lo + hi) / 2, OUT - 14, -10, 1.15))):
            colours = {ids[n]: tone(n) for n in names}
            say = (["outer_skin", "lid", "thigh_beam", "calf_beam", "knee_spring", "foot", "abd_sector"] if fn == "whole" else
                   ["hip_motor", "knee_motor", "knee_sector", "thigh_sector", "rod", "standoffs", "thigh_beam", "calf_beam"])
            im = s.picture(colours, cam, [(ids[n], [SAY[n]]) for n in say], margins=True)
            AG.trim(im, 24).save(os.path.join(IMG, fn + ".png"))
            print(fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    main([x for x in a.only.split(",") if x])
