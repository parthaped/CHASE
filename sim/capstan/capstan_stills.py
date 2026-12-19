"""Still images of the capstan dog's twin for the Round I deck: the robot cut out on a clear background with its own
shadow, a see-through view of what is inside, a close view of one leg's rope drives with the skin off, and the pixel
positions the deck's callouts point at. sim/chase/stills.py does the lighting and the cut-out; this file gives it the
capstan dog and its own callout points.

    .venv/Scripts/python sim/capstan/capstan_stills.py        # writes docs/assignments/round1/media/robot_*.png and callouts.json
"""
import json
import os
import sys

import mujoco
import numpy as np
from PIL import Image

from capstan_gait import cm  # noqa: F401
import stills as st

st.cm = cm
OUT = st.OUT
W, H = st.W, st.H
SKINS = ["body_base_skin", "body_base_shell"] + [f"{leg}_scapula_skin" for leg in cm.LEGS]

# where the callouts point, in the base_link frame (metres): centres of the carried parts as cad/capstan_dog.py places them
POINTS = {
    "oakd": (0.486, 0.0, 0.064), "mic": (0.384, 0.0, 0.061), "speaker": (0.428, 0.0, 0.058), "estop": (-0.400, 0.0, 0.135),
    "arm_base": (0.390, -0.040, 0.158), "jetson": (0.203, 0.0, 0.055), "battery": (0.0, 0.0, -0.033),
    "safety_mcu": (-0.203, 0.0, 0.055), "body": (-0.06, -0.143, 0.05),
}
GEOMS = {"abduction": "FR_base_drum", "sector": "FR_thigh_sector", "knee_sector": "FR_crank_sector", "spring": "FR_calf_spring",
         "motors": "FR_scapula_motor", "foot": "FR_foot_link", "rod": "FR_rod_aluminium",
         "fl_sector": "FL_thigh_sector", "fl_knee_sector": "FL_crank_sector", "fl_motors": "FL_scapula_motor", "fl_drum": "FL_scapula_drum",
         "fl_cover": "FL_scapula_cover", "fl_abduction": "FL_scapula_sector"}


def see_through(m, alpha, names=None):
    for n in names or SKINS:
        g = m.geom(n).id
        rgba = m.mat_rgba[m.geom_matid[g]].copy() if m.geom_matid[g] >= 0 else m.geom_rgba[g].copy()
        rgba[3] = alpha
        m.geom_matid[g] = -1
        m.geom_rgba[g] = rgba


def points(r, m, d, box):
    base = m.body("base_link").id
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    pts = {k: st.project(r, m, pb + Rb @ np.array(v)) for k, v in POINTS.items()}
    pts.update({k: st.project(r, m, d.geom_xpos[m.geom(g).id]) for k, g in GEOMS.items()})
    pts["gripper"] = st.project(r, m, d.site_xpos[m.site("arm_gripperframe").id])
    pts["knee"] = st.project(r, m, d.xanchor[m.joint("FR_knee_joint").id])
    pts["hip"] = st.project(r, m, d.xanchor[m.joint("FR_hip_joint").id])
    return dict(size=[int(box[2] - box[0]), int(box[3] - box[1])],
                points={k: [round((x - box[0]) / (box[2] - box[0]), 4), round((y - box[1]) / (box[3] - box[1]), 4)] for k, (x, y) in pts.items()})


def shoot(m, d, r, cam, opt, view, name):
    cam.lookat[:] = view[0]
    cam.distance, cam.azimuth, cam.elevation = view[1:]
    im = st.cutout(m, d, r, cam, opt)
    if name == "side":
        # seen almost edge-on the floor darkens with distance, which the cut-out reads as a faint shadow over the whole picture:
        # keep only the real shadow under the robot
        a = np.asarray(im).copy()
        al = a[:, :, 3].astype(np.float32)
        soft = al < 250
        al[soft] *= np.clip((al[soft] - 100.0) / 40.0, 0.0, 1.0)
        a[:, :, 3] = al.astype(np.uint8)
        im = Image.fromarray(a, "RGBA")
    box = st.crop_box(im)
    im.crop(box).save(os.path.join(OUT, f"robot_{name}.png"))
    info = points(r, m, d, box)
    print("wrote", name, info["size"])
    return info


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    views = {"hero": ([0.06, 0.0, 0.36], 2.05, 146, -13), "callout": ([0.06, 0.0, 0.38], 1.85, 128, -24), "side": ([0.04, 0, 0.34], 2.2, 90, -3)}
    info = {}
    m, d = st.build()
    r = mujoco.Renderer(m, H, W)
    for name, view in views.items():
        info[name] = shoot(m, d, r, cam, opt, view, name)
    r.close()
    # the same callout view with the skin see-through and the carried parts shown
    m, d = st.build()
    see_through(m, 0.16)
    see_through(m, 0.30, ["body_base_frame"])            # the printed frame too, or it hides the computer and the boards in its bays
    r = mujoco.Renderer(m, H, W)
    opt.geomgroup[4] = 1
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
    info["xray"] = shoot(m, d, r, cam, opt, views["callout"], "xray")
    r.close()
    # one carriage's drives, its skin and lid off: the front left one from above and outside
    m, d = st.build()
    see_through(m, 0.0, [f"{leg}_scapula_skin" for leg in cm.LEGS])
    m.vis.headlight.ambient[:] = [0.46, 0.46, 0.47]
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
    hip = d.xanchor[m.joint("FL_hip_joint").id]
    cam.lookat[:] = [hip[0] - 0.01, hip[1] + 0.0, hip[2] - 0.02]
    cam.distance, cam.azimuth, cam.elevation = 0.60, 262, -52
    r.update_scene(d, camera=cam, scene_option=opt)
    box = (int(W * 0.17), int(H * 0.05), int(W * 0.83), int(H * 0.80))          # a plain picture on the white floor, not a cut-out: the floor fills the view
    Image.fromarray(r.render().copy()).crop(box).save(os.path.join(OUT, "robot_drive.png"))
    info["drive"] = points(r, m, d, box)
    print("wrote drive", info["drive"]["size"])
    # the same leg from outside, skin off: both rope sectors on the hip axis, the rod to the shank, the spring behind it
    cam.lookat[:] = [hip[0] - 0.035, hip[1] + 0.03, hip[2] - 0.17]
    cam.distance, cam.azimuth, cam.elevation = 1.0, 240, -8
    r.update_scene(d, camera=cam, scene_option=opt)
    box = (int(W * 0.30), int(H * 0.13), int(W * 0.70), int(H * 0.90))
    Image.fromarray(r.render().copy()).crop(box).save(os.path.join(OUT, "robot_leg.png"))
    info["leg"] = points(r, m, d, box)
    print("wrote leg", info["leg"]["size"])
    r.close()
    with open(os.path.join(OUT, "callouts.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print("wrote callouts.json")


if __name__ == "__main__":
    main()
