"""Pictures of the joint between the hip's sector and the thigh (cad/capstan_hip_joint.py).

    img/hip_joint_drawing.png    the joint seen along the hub, to scale, with its clearances
    img/hip_joint_parts.png      the three prints: apart, the sector sliding on, together with the retainer

    .venv/Scripts/python -X utf8 -W ignore docs/leg-build/hip_joint_views.py
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, HERE)
import capstan_hip_joint as H  # noqa: E402
import capstan_leg_print as P  # noqa: E402
import split_views as V  # noqa: E402

D = P.D
IMG = os.path.join(HERE, "img")
INK, SOFT = "#1e2024", "#5a5e66"
GREY, ORANGE, DARK = "#c9cdd3", "#f08c2a", "#8d939b"


def fill(ax, p, **kw):
    for g in (p.geoms if hasattr(p, "geoms") else [p]):
        ax.fill(*g.exterior.xy, **kw)


def note(ax, text, xy, at, ha="left"):
    ax.annotate(text, xy=xy, xytext=at, fontsize=9.5, color=INK, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8, shrinkB=2))


def drawing():
    fig, ax = plt.subplots(figsize=(11.5, 8.6))
    for a in H.SPOKES:                                   # the spokes, 12 mm wide, from the ring outwards
        p0, p1 = np.array(H.at_r(H.R_RING - 1.0, a)), np.array(H.at_r(78.0, a))
        n = np.array(H.at_r(6.0, a + 90.0))
        ax.fill(*zip(p0 + n, p1 + n, p1 - n, p0 - n), color=ORANGE, alpha=0.55, lw=0)
    fill(ax, H.beam2(), color=GREY)
    fill(ax, H.male2(), color=DARK)
    fill(ax, H.ring2(), color=ORANGE)
    lip = H.lip2().difference(H.male2())
    for g in (lip.geoms if hasattr(lip, "geoms") else [lip]):
        ax.plot(*g.exterior.xy, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.add_patch(plt.Circle((0, 0), G_R_HUB, color="#55585e"))
    for a in H.KEY_AT:
        ax.add_patch(plt.Circle(H.at_r(H.INSERT["r"], a), H.INSERT["hole_d"] / 2, color="white", ec=INK, lw=0.8))
    # the seating flanks, drawn heavy
    a0, b0, f = H.flank_end(H.R_HEAD + H.KEY["depth"])
    for side in (-1.0, 1.0):
        pts = [H.turned(__import__("shapely.geometry", fromlist=["Point"]).Point(side * q[0], q[1]), H.MID) for q in (a0, b0)]
        ax.plot([p.x for p in pts], [p.y for p in pts], color="#0b5fa5", lw=3.2, solid_capstyle="round")
    mid = np.array(H.at_r(1.0, H.MID))
    ax.annotate("", xy=tuple(mid * 74.0), xytext=tuple(mid * 52.0), arrowprops=dict(arrowstyle="-|>", color="#0b5fa5", lw=2.0))
    ax.text(*(mid * 77.0 + np.array([2.0, 0.0])), "the rope pulls the sector this way\n(mid travel) and seats both flanks", fontsize=9.5, color="#0b5fa5", va="center")
    s1 = H.turned(__import__("shapely.geometry", fromlist=["Point"]).Point(*((a0 + b0) / 2)), H.MID)
    note(ax, "seating flank (blue): touches as drawn,\nno clearance; one on each key", (s1.x, s1.y), (52.0, 6.0))
    t1 = np.array(H.at_r(H.R_HEAD + H.KEY["depth"] + H.TIP / 2, H.KEY_AT[0]))
    note(ax, f"{H.TIP:.2f} mm beyond each key's tip", tuple(t1), (-70.0, 52.0), ha="left")
    i1 = np.array(H.at_r(H.R_HEAD + 5.0, H.MID - H.KEY["inner"] + 0.6))
    note(ax, f"{H.SIDE:.2f} mm beside each key's other side", tuple(i1), (-70.0, 68.0), ha="left")
    b1 = np.array(H.at_r(H.R_HEAD + H.BORE / 2, H.SPOKES[0] - 8.0))
    note(ax, f"{H.BORE:.2f} mm between the ring's bore and the head", tuple(b1), (-70.0, 4.0), ha="left")
    note(ax, "key, on the thigh's head", H.at_r(H.R_HEAD + 4.5, H.KEY_AT[0] - 6.0), (-70.0, 44.0), ha="left")
    note(ax, "ring, on the sector", H.at_r(H.R_RING - 3.0, H.SPOKES[0] - 14.0), (-70.0, 20.0), ha="left")
    note(ax, "lip on the thigh's outboard face (dashed):\nthe sector stops against it", H.at_r(H.R_LIP - 0.3, H.SPOKES[0] - 17.0), (-70.0, 12.0 - 22.0), ha="left")
    note(ax, "M3 insert for the retainer plate (two)", H.at_r(H.INSERT["r"], H.KEY_AT[1]), (52.0, 22.0))
    note(ax, "hub, 30 mm", (10.0, -8.0), (52.0, -22.0))
    note(ax, "thigh", (12.0, -36.0), (52.0, -34.0))
    note(ax, "spoke", H.at_r(60.0, H.SPOKES[0]), (-70.0, 34.0), ha="left")
    ax.plot([-20.0, 0.0], [-52.0, -52.0], color=INK, lw=2.0)
    ax.text(-10.0, -55.0, "20 mm", ha="center", va="top", fontsize=9, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-74.0, 112.0)
    ax.set_ylim(-60.0, 82.0)
    ax.axis("off")
    ax.set_title("The hip sector's joint to the thigh, seen along the hub from the inboard end", fontsize=13, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "hip_joint_drawing.png"), dpi=130)
    plt.close(fig)
    print("hip_joint_drawing.png")


G_R_HUB = P.G.R_HUB - 0.1


def parts():
    d = P.dog()
    thigh = H.thigh_with_keys(d.leg_items("FL")["thigh_beam"][1])
    sector = P.sector_part(P.JOINTS["hip"])
    plate, screws = H.retainer()
    top = D.cyl_y(400.0, -80.0, 80.0, 0, 0, 8) ^ P.G.box(-200.0, 200.0, -80.0, 80.0, -78.0, 200.0)       # the thigh's top only: the joint is what matters here
    thigh = thigh ^ top
    grey, orange, dark = (0.80, 0.81, 0.84, 1), (0.95, 0.55, 0.15, 1), (0.30, 0.32, 0.35, 1)
    tiles = []
    for title, sol in (
        ("the three prints", dict(t=(thigh, grey), s=(sector.translate([0.0, -120.0, 0.0]), orange), p=(plate.translate([0.0, -185.0, 0.0]), dark))),
        ("the sector slides on along the hub, from the inboard end", dict(t=(thigh, grey), s=(sector.translate([0.0, -34.0, 0.0]), orange))),
        ("home against the lip; the retainer plate and its two M3 screws", dict(t=(thigh, grey), s=(sector, orange), p=(plate, dark), w=(screws, (0.75, 0.76, 0.78, 1)))),
    ):
        look, size = V.frame_of(sol)
        im = V.shoot(sol, 152.0, -18.0, 1.0 * size / 1000.0, look).resize((760, 560), Image.LANCZOS)
        tile = Image.new("RGB", (760, 600), "white")
        tile.paste(im, (0, 40))
        ImageDraw.Draw(tile).text((14, 8), title, fill=(30, 32, 36), font=V.font(19))
        tiles.append(tile)
    full = Image.new("RGB", (760 * 3, 600), "white")
    for i, t in enumerate(tiles):
        full.paste(t, (760 * i, 0))
    full.save(os.path.join(IMG, "hip_joint_parts.png"))
    print("hip_joint_parts.png")


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    drawing()
    parts()
