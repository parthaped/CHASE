"""Pictures of how a leg's carriage is held together (cad/capstan_frame_print.py).

    img/frame_screws.png    where every screw of the carriage's frame goes: the outer face, and cuts through the standoffs
    img/frame_parts.png     the frame's prints apart, together, and one end plate with its standoff

    .venv/Scripts/python -X utf8 -W ignore docs/leg-build/frame_views.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.ops import nearest_points  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, HERE)
import capstan_frame_print as F  # noqa: E402
import split_views as V  # noqa: E402
from capstan_split import shape  # noqa: E402

D = F.D
IMG = os.path.join(HERE, "img")
INK, SOFT, BLUE = "#1e2024", "#5a5e66", "#0b5fa5"
GREY, ORANGE, DARK, SAND, METAL = "#c9cdd3", "#f08c2a", "#8d939b", "#ead9b8", "#aeb4bd"


def fill(ax, p, **kw):
    """A shape with its holes left open."""
    for g in (p.geoms if hasattr(p, "geoms") else [p]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        verts, codes = [], []
        for ring in [g.exterior] + list(g.interiors):
            c = list(ring.coords)
            verts += c
            codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), **kw))


def cut_z(m, z):
    """A solid's outline at a given z, in (x, y)."""
    return shape(m.slice(z))


def note(ax, text, xy, at, ha="left"):
    ax.annotate(text, xy=xy, xytext=at, fontsize=9, color=INK, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8, shrinkB=2))


def drawing(prints, hw, where):
    fig = plt.figure(figsize=(13.5, 10.6))
    ax = fig.add_axes([0.03, 0.44, 0.94, 0.52])
    y_face, y_ledge = F.Y_OUT[1] - 0.5, F.Y_OUT[1] - 4.0
    plate = F.section_y(prints["outer_plate"], y_face)
    under = F.section_y(prints["outer_plate"], y_ledge)
    fill(ax, plate, color=GREY, lw=0)
    fill(ax, under.difference(plate.buffer(0.05)), color="#f3b672", lw=0)          # the ledge: where the plate is wider under the skin than at its face
    for n in ("end_plate_long_hub", "end_plate_short_hub"):
        fill(ax, F.section_y(prints[n], 40.0), color=DARK, lw=0)
    k = 1
    while f"outer_skin_{k}" in prints:
        sk = F.section_y(prints[f"outer_skin_{k}"], y_face)
        for g in (sk.geoms if hasattr(sk, "geoms") else [sk]):
            ax.plot(*g.exterior.xy, color=SOFT, lw=0.9, ls=(0, (5, 3)))
        c = sk.representative_point()
        ax.text(c.x, c.y if k != 1 else -80.0, f"skin {k}", fontsize=9, color=SOFT, ha="center", va="center")
        k += 1
    for x, z in where["standoffs"]:
        ax.add_patch(plt.Circle((x, z), F.M4["csk_r"], fc="white", ec=INK, lw=1.2, zorder=3))
        ax.add_patch(plt.Circle((x, z), 1.6, fc=INK, ec=INK, zorder=3))
    for pts in where["skin"]:
        for x, z in pts:
            ax.add_patch(plt.Circle((x, z), F.M3["head_r"], fc=BLUE, ec=BLUE, zorder=3))
    for x, y in where["lid"]:
        ax.plot([x], [F.lid_z(x, y) + 1.0], marker="v", color=BLUE, ms=7)
    ax.plot([F.CUT_X, F.CUT_X], [-140.0, 98.0], color=SOFT, lw=0.9, ls=":")
    ax.text(F.CUT_X - 3.0, -138.0, "the plates and skin 1 are cut here to fit the bed (keyed joint)", fontsize=8.5, color=SOFT, va="bottom", ha="left")
    s0 = max(where["standoffs"], key=lambda q: q[0])
    note(ax, "M4 x 12 countersunk into a standoff's end (4 on this face)", tuple(s0), (212.0, 96.0))
    q = max((v for v in where["skin"][0] if v[1] < 0.0), key=lambda v: v[0])
    note(ax, f"M3 x 5 button head into a heat-set insert in the ledge ({sum(len(v) for v in where['skin'])} a carriage)", q, (212.0, -40.0))
    lx = min(where["lid"], key=lambda q: q[0])
    note(ax, "lid: M3 x 6 into an insert in each end plate's top edge (2 an end)", (lx[0], F.lid_z(*lx) + 1.0), (20.0, 112.0))
    lg = under.difference(plate.buffer(0.3))
    lp = nearest_points(lg, Point(112.0, -8.0))[0]
    note(ax, "ledge under the skin, 7 mm wide, 5 mm thick (part of the outer plate)", (lp.x, lp.y - 1.5), (212.0, -66.0))
    note(ax, "end plate", (-F.XE[0] - 3.5, 28.0), (-168.0, 2.0))
    ax.plot([205.0, 155.0], [-128.0, -128.0], color=INK, lw=2.0)
    ax.text(180.0, -131.0, "50 mm", ha="center", va="top", fontsize=9, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(215.0, -215.0)                                # seen from outside the dog: a left leg's forward end is on the left
    ax.set_ylim(-142.0, 122.0)
    ax.axis("off")
    fig.text(0.03, 0.975, "A carriage's outer face, seen from outside the dog (front left leg; forward is to the left): the outer plate, its ledge, the skin's pieces (dashed) and their screws",
             fontsize=11.5, color=INK, va="top")

    # ---- cuts through the standoffs, seen from above: inboard at the bottom, outboard at the top
    colours = dict(inner_plate=GREY, outer_plate=GREY, end_plate_long_hub=ORANGE, end_plate_short_hub=ORANGE)
    for i, (xz, title, xr) in enumerate(((where["standoffs"][2], "Cut through an end standoff", (118.0, 166.0)), (where["standoffs"][0], "Cut through a middle standoff", (40.0, 88.0)))):
        a = fig.add_axes([0.05 + 0.48 * i, 0.03, 0.43, 0.36])
        z = xz[1] + 0.3
        for n, c in colours.items():
            fill(a, cut_z(prints[n], z), color=c, lw=0)
        k = 1
        while f"outer_skin_{k}" in prints:
            fill(a, cut_z(prints[f"outer_skin_{k}"], z), color=SAND, lw=0)
            k += 1
        fill(a, cut_z(hw["standoffs"], z), color=METAL, lw=0)
        fill(a, cut_z(hw["shanks"], z), color="#4a4e55", lw=0)
        fill(a, cut_z(hw["heads"], z), color="#4a4e55", lw=0)
        x = xz[0]
        note(a, "100 mm aluminium standoff,\nM4 thread in each end", (x - 2.5, 30.0), (xr[0] + 1.0, 30.0))
        note(a, "outer plate; countersunk M4 x 12", (x, F.Y_OUT[1] - 1.0), (xr[0] + 1.0, F.Y_OUT[1] + 9.0))
        note(a, f"each end sits in a pocket {F.POCKET:g} mm deep", (x + 4.6, F.Y_OUT[0] + 0.4), (xr[0] + 1.0, F.Y_OUT[0] - 12.0))
        if i == 0:
            note(a, "end plate: its boss wraps the standoff", (x + 6.5, 55.0), (xr[0] + 1.0, 62.0))
            note(a, "inner plate's end", (x - 4.0, F.Y_WALL[0] + 3.5), (xr[0] + 1.0, F.Y_WALL[0] - 9.0))
            note(a, "countersunk M4 x 12: its head seats\nin both prints and sits flush", (x, F.Y_WALL[0] + 0.6), (x - 2.0, F.Y_WALL[0] - 16.0), ha="left")
        else:
            note(a, "inner plate; button head M4 x 12", (x, F.Y_WALL[0] - 1.0), (xr[0] + 1.0, F.Y_WALL[0] - 10.0))
            sx = min((q for v in where["skin"] for q in v), key=lambda q: abs(q[0] - x - 15.0) + abs(q[1] - xz[1]))
            note(a, "a skin screw in the ledge", (sx[0], F.Y_OUT[1] - 3.0), (sx[0] - 4.0, F.Y_OUT[0] - 26.0))
        a.set_aspect("equal")
        a.set_xlim(*xr)
        a.set_ylim(F.Y_WALL[0] - 22.0, F.Y_OUT[1] + 14.0)
        a.axis("off")
        a.set_title(title + ", from above (outboard is up)", fontsize=11, color=INK, loc="left")
    fig.savefig(os.path.join(IMG, "frame_screws.png"), dpi=120)
    plt.close(fig)
    print("frame_screws.png")


def parts(prints, hw, where):
    grey, orange, dark, sand, metal = (0.80, 0.81, 0.84, 1), (0.95, 0.55, 0.15, 1), (0.30, 0.32, 0.35, 1), (0.89, 0.76, 0.56, 1), (0.72, 0.74, 0.78, 1)
    skins = [n for n in prints if n.startswith("outer_skin")]

    def scene(dy_end, dy_outer, dy_skin, dz_lid, heads):
        sol = dict(inner=(prints["inner_plate"], grey), so=(hw["standoffs"], metal))
        for n in ("end_plate_long_hub", "end_plate_short_hub"):
            sol[n] = (prints[n].translate([0.0, dy_end, 0.0]), orange)
        sol["outer"] = (prints["outer_plate"].translate([0.0, dy_outer, 0.0]), grey)
        sol["skin"] = (D.union([prints[n] for n in skins]).translate([0.0, dy_skin, 0.0]), sand)
        sol["lid"] = (prints["lid"].translate([0.0, 0.0, dz_lid]), dark)
        if heads:
            sol["heads"] = (hw["heads"], dark)
        return sol

    tiles = []
    for title, sol, az, el, zoom in (
        ("the frame's prints, apart: end plates (orange) drop on to the inner plate's tabs, then the outer plate, the skin and the lid", scene(70.0, 150.0, 215.0, 90.0, False), -62.0, -22.0, 0.92),
        ("together", scene(0.0, 0.0, 0.0, 0.0, True), -62.0, -22.0, 1.0),
    ):
        look, size = V.frame_of(sol)
        im = V.shoot(sol, az, el, zoom * size / 1000.0, look).resize((1000, 700), Image.LANCZOS)
        tile = Image.new("RGB", (1000, 740), "white")
        tile.paste(im, (0, 40))
        ImageDraw.Draw(tile).text((14, 8), title, fill=(30, 32, 36), font=V.font(18))
        tiles.append(tile)
    # one end plate with its standoff, seen from inside the carriage
    end = prints["end_plate_short_hub"]
    xs = [p for p in where["standoffs"] if p[0] > F.XE[0] - 5.0][0]
    so = D.cyl_y(5.0, F.Y_WALL[1] - F.POCKET, F.Y_OUT[0] + F.POCKET, xs[0], xs[1], 32)
    sol = dict(end=(end, orange), so=(so.translate([0.0, 45.0, 0.0]), metal), wall=(prints["inner_plate"] ^ F.G.box(60.0, 400.0, -100.0, 100.0, -100.0, 200.0), grey))
    look, size = V.frame_of(sol)
    im = V.shoot(sol, -28.0, -22.0, 1.0 * size / 1000.0, look).resize((1000, 700), Image.LANCZOS)
    tile = Image.new("RGB", (1000, 740), "white")
    tile.paste(im, (0, 40))
    ImageDraw.Draw(tile).text((14, 8), "an end plate from inside the carriage: its boss, with the standoff part way in; the inner plate is grey", fill=(30, 32, 36), font=V.font(18))
    tiles.append(tile)
    full = Image.new("RGB", (1000 * 3, 740), "white")
    for i, t in enumerate(tiles):
        full.paste(t, (1000 * i, 0))
    full.save(os.path.join(IMG, "frame_parts.png"))
    print("frame_parts.png")


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    built = F.build()
    drawing(*built)
    parts(*built)
