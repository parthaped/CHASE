"""Pictures of the rope parts as they are to be printed (cad/capstan_leg_print.py), for the leg build guide:

    img/groove_drum.png      the hip motor's drum, the hip sector's rim and the rope in their grooves (rendered)
    img/tensioner_view.png   one tensioner of the knee sector, seen from its open side (rendered)
    img/tensioner.png        the same tensioner cut through its pull screw, to scale, with its parts named (drawn)
    img/tensioner_abd.png    the abduction sector with its four tensioners (rendered)

    .venv/Scripts/python docs/leg-build/leg_print_views.py
"""
import math, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, os.path.join(ROOT, "docs", "arm-assembly"))
sys.path.insert(0, HERE)
import capstan_leg_print as P  # noqa: E402
import make_arm_guide as AG  # noqa: E402
import leg_figures as F  # noqa: E402

G, D = P.G, P.D
IMG = os.path.join(HERE, "img")
GREY, MID, DARK, BLUE, ORANGE = (0.80, 0.81, 0.84, 1), (0.66, 0.68, 0.72, 1), (0.42, 0.44, 0.49, 1), (0.11, 0.44, 0.82, 1), (0.95, 0.55, 0.15, 1)


def shoot(solids, view, out):
    """solids: name -> (solid in mm, colour). view: (azimuth, elevation, distance in m, what to look at in mm)."""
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
    az, el, dist, look = view
    im, _ = s.layers({ids[n]: c for n, (mm, c) in solids.items()}, s.camera(np.asarray(look, float) / 1000.0, az, el, dist))
    im.save(os.path.join(IMG, out))
    print(out)


def groove_drum():
    j = P.JOINTS["hip"]
    lam = j["lam_mid"]
    drum, _ = P.drum_part(j)
    T = G.Dog.frames("FL", P.pose(j, lam))
    to_drum = np.linalg.inv(T[j["drum_frame"]]) @ T[j["frame"]]
    rope = P.rope_solid(j, lam)
    sol = dict(sector=(D.tf(P.sector_part(j), to_drum), GREY), drum=(P.turn_about(j, drum, P.drum_turned(j, lam)), MID),
               rope_s=(D.tf(rope["sector"], to_drum), BLUE), rope_d=(rope["drum"], BLUE))
    c = np.array([j["drum_c"][0] - 4.0, (j["drum_w"][0] + j["drum_w"][1]) / 2, j["drum_c"][1] - 4.0])
    shoot(sol, (200.0, -22.0, 0.085, c), "groove_drum.png")


def tensioner_scene(name):
    j = P.JOINTS[name]
    sol = dict(sector=(P.sector_part(j), GREY), rope=(P.rope_solid(j, j["lam_mid"], parts=("rim", "tails"))["sector"], BLUE))
    bodies, screws = zip(*[P.tensioner_parts(j, t) for t in P.tails(j)])
    sol["sliders"], sol["screws"] = (D.union(list(bodies)), ORANGE), (D.union(list(screws)), DARK)
    return j, sol


def tensioner_view():
    j, sol = tensioner_scene("knee")
    t = [t for t in P.tails(j) if t["end"] == "A"][0]
    sh = P.shoe(j, t)
    c = (sh["T"] @ np.array([-8.0, sh["y_pull"], -5.0, 1.0]))[:3]
    shoot(sol, (90 + (140 if sh["d"] > 0 else 320), 25.0, 0.115, c), "tensioner_view.png")
    j, sol = tensioner_scene("collar")
    v = np.concatenate([np.asarray(D.to_tm(m).vertices) for m, c in sol.values()])
    shoot(sol, (205.0, 12.0, 0.30, (v.min(0) + v.max(0)) / 2), "tensioner_abd.png")


def cut(m, T, y):
    """The outline of a solid where the plane (local y = y) of a tensioner's frame cuts it, as a matplotlib path in local (x, z)."""
    local = D.tf(D.tf(m, np.linalg.inv(T)), D.rot_x(math.radians(-90.0)))        # sends local (x, y, z) to (x, z, -y)
    verts, codes = [], []
    for q in local.slice(-y).to_polygons():
        q = np.asarray(q)
        verts += [tuple(v) for v in q] + [tuple(q[0])]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
    return Path(verts, codes) if verts else None


def tensioner_drawing():
    j = P.JOINTS["knee"]
    t = [t for t in P.tails(j) if t["end"] == "A"][0]
    sector = P.sector_part(j)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=170)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.01, wspace=0.03)
    for ax, slide, title in ((axes[0], 0.0, "Slack: the slider at the front of its pocket"), (axes[1], 1.0, f"Tight: the slider drawn back {P.travel(j):g} mm")):
        sh = P.shoe(j, t, slide)
        body, screws = P.tensioner_parts(j, t, slide)
        for m, face, z in ((sector, F.PART2, 1), (body, "#F2A65A", 2), (screws, "#6B7078", 3)):
            path = cut(m, sh["T"], sh["y_pull"])
            if path is not None:
                ax.add_patch(PathPatch(path, facecolor=face, edgecolor=F.INK, lw=0.8, zorder=z))
        inv = np.linalg.inv(sh["T"])
        tp = P.tail_path(j, t, slide)
        pts = np.array([(inv @ np.append(q, 1.0))[:3] for q in tp["nose"] + tp["straight"][1:] + tp["screw"][1:]])
        rim = np.array([(inv @ np.append(np.array(P.at(j["axis"], phi, j["r_l"], 0.0)), 1.0))[:3] for phi in np.linspace(tp["a_n"], tp["a_n"] + 22.0, 40)])
        for line in (pts, rim):
            ax.plot(line[:, 0], line[:, 2], color=F.ROPE, lw=2.4, solid_capstyle="round", zorder=5)
        cx, cz = sh["clamp"]
        ax.add_patch(plt.Circle((cx, cz), P.WASHER[0], facecolor="none", edgecolor=F.INK, lw=0.9, ls=(0, (3, 2)), zorder=6))
        ax.add_patch(plt.Circle((cx, cz), 1.5, facecolor="#6B7078", edgecolor=F.INK, lw=0.8, zorder=6))
        half = sh["pocket"] / 2
        xl = -half - 44
        ax.set_xlim(xl, half + 36)
        ax.set_ylim(-31, 22)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(xl + 1, 21.5, title, fontsize=12, fontweight="bold", color=F.INK, va="top")
        nose_mid = pts[len(tp["nose"]) // 2]
        if slide == 0.0:
            F.note(ax, "rope in its groove on the rim", (rim[12][0], rim[12][2]), (-half + 6, 16.0), ha="left")
            F.note(ax, "rim, cut through", (half + 12, 2.5), (half + 20, 13.5), ha="left")
            F.note(ax, "rounded end of the rim:\nthe rope turns back over it", (nose_mid[0], nose_mid[2]), (xl + 1, 13.0), ha="left")
            F.note(ax, "bore for the pull screw's head\nand the 2.5 mm hexagon key", (-half - 10, P.PULL_Z), (xl + 1, -11.0), ha="left")
            F.note(ax, "printed slider", (sh["xs"] + 7.8, -10.3), (xl + 1, -21.0), ha="left")
            F.note(ax, "M3 square nut\nin the far wall", (half + 2.5, P.PULL_Z - 2.4), (half - 6, -27.5), ha="left")
            F.note(ax, "M3 x 10 clamp screw and\nwasher, seen end on: the\nrope goes once round the\nscrew, under the washer", (cx + 2.6, cz - 1.5), (half + 7, -18.0), ha="left")
        else:
            F.note(ax, "M3 x 25 pull screw: its head\nand washer push the slider", (sh["xs"] - 2.2, P.PULL_Z), (xl + 1, -11.0), ha="left")
            F.note(ax, "the screw's end comes\nout past the nut", (half + 13.0, P.PULL_Z - 1.6), (half + 6, -22.0), ha="left")
            ax.text(xl + 1, 18.3, f"Each turn of the screw takes up 0.5 mm. The whole travel takes up {P.travel(j):g} mm\nat this end, {2 * P.travel(j):g} mm on the rope with both ends.", fontsize=10.5, color=F.INK, va="top", linespacing=1.3)
    F.head(fig, "A tensioner, cut through its pull screw (knee sector shown; the hip's are the same)",
           "To scale, seen along the joint's axis. The rope lies in front of this cut and is drawn over it. The pocket is open to the rim's side face, so the slider, "
           "the rope and the clamp screw go in from the side.", y=0.955, dy=0.04)
    fig.savefig(os.path.join(IMG, "tensioner.png"), facecolor="white")
    plt.close(fig)
    print("tensioner.png")


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    tensioner_drawing()
    groove_drum()
    tensioner_view()
