"""Pictures of the bench stand for the leg test guide, rendered in MuJoCo from the solids as they are drawn:
the stand from cad/capstan_test_stand.py and the front left leg from cad/capstan_dog.py, each part where the model
puts it. The model has no screws inside the leg, no cables and no rope grooves, so the pictures show none.

    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/stand_views.py [--only stand,leg,lock,travel,drill,pulls]

Writes docs/leg-test/img/: stand.png (the stand alone), stand_leg.png (the leg on it, standing on a scale),
stand_lock.png (the abduction lock close up), stand_travel.png (the leg at the ends of each joint's travel), stand_drill.png (the board's holes) and
pulls.png (where the scale pulls for each torque test).
"""
import argparse, math, os, sys
import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "cad"))
sys.path.insert(0, os.path.join(ROOT, "docs", "arm-assembly"))
sys.path.insert(0, os.path.join(ROOT, "docs", "leg-build"))
import capstan_dog as G  # noqa: E402
import capstan_test_stand as TS  # noqa: E402
import solids as D  # noqa: E402
import make_arm_guide as AG  # noqa: E402
import leg_renders as LR  # noqa: E402

IMG = os.path.join(HERE, "img")
LEG = TS.LEG
TONE = dict(LR.TONE, stand=AG.NEW, wood=(0.86, 0.76, 0.56, 1), bench=(0.90, 0.90, 0.89, 1), clamp=(0.36, 0.38, 0.42, 1), scale=(0.60, 0.62, 0.66, 1), box=(0.86, 0.76, 0.56, 1))
SAY = dict(stand_wall=["Wall bracket", "hub's end bearing, abduction motor"], stand_brace=["Brace bracket", "hub bearing, drum's pin bearing"], stand_nose=["Nose bracket", "short hub's bearing"],
           tie_rods=["Two M6 tie rods"], board=["Board, 18 mm plywood", "520 x 450 mm"], clamp_1=["Clamp", "one at each end"], clamp_2=["Clamp", "one at each end"], bench=["Bench"], scale=["Scale"], box=["Box or stool"],
           lock_bolts=["Abduction lock", "two M6 x 20 bolts"], end_plates=["Carriage's end plate"], wall_plate=["Carriage's inner plate"], abd_motor=["Abduction motor"], abd_sector=["Abduction sector"], outer_skin=["Carriage"], thigh_beam=["Thigh"], calf_beam=["Shank"], foot=["Foot"])
OUTSIDE, NOSE = 262, 180                 # camera: from outboard of the leg, and from ahead of the nose


def scene(q=None, leg=True, scale=False):
    """One model: the stand, and the leg at joint angles q (radians); every solid in the body's frame, in metres."""
    dog, brackets, hw = TS.build()
    solids = {f"stand_{n}": (m, "stand") for n, m in brackets.items()}
    solids.update(tie_rods=(hw["tie_rods"], "steel"), tie_nuts=(hw["tie_nuts"], "steel"), screws=(hw["screws"], "steel"), board=(hw["board"], "wood"), bench=(hw["bench"], "bench"))
    for k, c in enumerate(sorted(hw["clamps"].decompose(), key=lambda c: c.bounding_box()[0])):          # the tail end's clamp, then the nose end's
        solids[f"clamp_{k + 1}"] = (c, "clamp")
    q = G.STAND if q is None else q
    if not leg or abs(q[0]) < 1e-9:                          # the abduction lock is in only with abduction at 0
        solids["lock_bolts"] = (hw["lock_bolts"], "steel")
    if leg:
        T = dog.frames(LEG, q)
        for n, (link, m, kind, tag) in dog.leg_items(LEG).items():
            if n not in ("spring_reach", "abd_bearings"):
                solids[n] = (D.tf(m, T[link]), kind)
        if scale:                                             # a scale under the foot where it stands, on a box
            foot = (T["calf"] @ np.array([*G.FOOT, 1.0]))[:3]
            top = foot[2] - D.FOOT_R
            solids["scale"] = (G.box(foot[0] - 120, foot[0] + 120, foot[1] - 110, foot[1] + 110, top - 35, top), "scale")
            solids["box"] = (G.box(foot[0] - 170, foot[0] + 170, foot[1] - 150, foot[1] + 150, top - 35 - 260, top - 35), "box")
    spec = mujoco.MjSpec()
    ids, kinds = {}, {}
    for i, (n, (m, kind)) in enumerate(solids.items()):
        tm = D.to_tm(m)
        mesh = spec.add_mesh()
        mesh.name = n
        mesh.uservert = (np.asarray(tm.vertices) / 1000.0).astype(np.float32).ravel()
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


def shot(q, az, el, dist, say, leg=True, scale=False, look=None, hide=(), margins=True):
    m, ids, kinds = scene(q, leg, scale)
    s = AG.Shots(m)
    names = [n for n in ids if n not in hide]
    lo, hi = AG.world_box(m, s.d, [ids[n] for n in (look or names)])
    cam = s.camera((lo + hi) / 2, az, el, dist)
    colours = {ids[n]: TONE[kinds[n]] for n in names}
    labels = [(ids[n], SAY[n]) for n in say if n in ids]
    im = s.picture(colours, cam, labels, margins=margins)
    s.r.close()
    return im


def stand():
    im = shot(None, OUTSIDE - 40, -26, 1.12, ["stand_wall", "stand_brace", "stand_nose", "tie_rods", "lock_bolts", "board", "clamp_2"], leg=False, look=["stand_wall", "stand_nose", "board"])
    AG.trim(im, 24).save(os.path.join(IMG, "stand.png"))


def stand_leg():
    im = shot(G.STAND, OUTSIDE + 30, -14, 2.05, ["stand_brace", "board", "clamp_1", "outer_skin", "abd_motor", "thigh_beam", "calf_beam", "scale", "box"], scale=True)
    AG.trim(im, 24).save(os.path.join(IMG, "stand_leg.png"))
    im = shot(G.STAND, OUTSIDE - 52, -16, 1.25, ["stand_nose", "board", "clamp_2", "outer_skin", "thigh_beam"], look=["stand_nose", "outer_skin", "board"])
    AG.trim(im, 24).save(os.path.join(IMG, "stand_leg_nose.png"))


def lock():
    """The abduction lock: the two bolts in the nose bracket, seen from ahead and inboard; and how they hold the end plate, as a drawing."""
    im = shot(G.STAND, 118, -22, 0.5, ["lock_bolts", "stand_nose", "wall_plate"], look=["lock_bolts"], hide=("clamp_1", "clamp_2", "bench"))
    AG.trim(im, 24).save(os.path.join(IMG, "stand_lock.png"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly, Circle, Rectangle
    dog, _, _ = TS.build()
    b = D.tf(dog.leg_items(LEG)["end_plates"][1], dog.frames(LEG, (0.0, 0.0, 0.0))["scapula"]).bounding_box()
    y0, y1, z0, z1 = b[1] - TS.YA, b[4] - TS.YA, b[2] - TS.ZA, b[5] - TS.ZA
    ink, red, grey = "#2B2E33", "#C8102E", "#8a8e96"
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    o = np.array(TS.outline("nose").exterior.coords) - [TS.YA, TS.ZA]
    ax.add_patch(MPoly(o, closed=True, fc="#f3b35c", ec="#b9801f", lw=1.2, alpha=0.75))
    ax.add_patch(Rectangle((y0, z0), y1 - y0, z1 - z0, fc="#e9e1cf", ec=ink, lw=1.4, alpha=0.9))
    ax.add_patch(Circle((0, 0), G.R_BRG, fc="white", ec=ink, lw=1.2))
    ax.plot(0, 0, "+", color=red, ms=12, mew=1.6)
    ax.text(3, 4, "abduction axis", color=red, fontsize=9)
    for z in TS.LOCK["z"]:
        ax.add_patch(Circle((TS.Y_LOCK, z), TS.M6["rod_r"], fc=ink, ec=ink))
    zu, zl = max(TS.LOCK["z"]), min(TS.LOCK["z"])
    ax.annotate("upper bolt: stops the foot\nswinging outboard", (TS.Y_LOCK - 3.5, zu), (-150, 62), fontsize=9.5, va="center", arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
    ax.annotate("lower bolt: stops the foot\nswinging inboard", (TS.Y_LOCK, zl - 3.5), (-36, -92), fontsize=9.5, va="center", ha="center", arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
    ax.text((y0 + y1) / 2 + 12, z1 - 14, "carriage's nose end plate", fontsize=10, ha="center", color=ink)
    ax.text(-128, -44, "nose bracket\n(ribs and foot left out)", fontsize=9.5, ha="center", color="#8a5a10")
    ax.annotate("", (y1 + 8, 0), (y1 + 8, zu), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.8))
    ax.text(y1 + 11, zu / 2, f"{zu:.0f}", fontsize=9, va="center")
    ax.annotate("", (y1 + 8, 0), (y1 + 8, zl), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.8))
    ax.text(y1 + 11, zl / 2, f"{-zl:.0f}", fontsize=9, va="center")
    for z in (zu, zl, 0.0):
        ax.plot([TS.Y_LOCK if z else 0, y1 + 12], [z, z], color=grey, lw=0.6, ls=":")
    ax.text(y0 - 1.5, z1 + 5, f"{TS.LOCK['clear']:g} mm between each bolt and the plate's inboard edge", fontsize=9, ha="left", color=ink)
    ax.text(y1 - 2, z0 + 4, "outboard", fontsize=9, color=grey, ha="right")
    ax.text(-158, z0 + 4, "inboard", fontsize=9, color=grey, ha="left")
    ax.set_title("The abduction lock, seen from the nose: two M6 bolts beside the end plate's inboard edge", fontsize=10.5, loc="left")
    ax.set_xlim(-165, y1 + 30)
    ax.set_ylim(-100, z1 + 16)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "stand_lock_plan.png"), dpi=150)
    plt.close(fig)


def travel():
    """The leg at the ends of each joint's travel: two rows of three, each with its angles."""
    r = math.radians
    lo_h, hi_h = G.RANGE["hip"]
    lo_k, hi_k = G.RANGE["knee"]
    s_lo, s_hi = G.SHANK
    views = [("Abduction -30°: the foot swung in, under the board", (r(-30), *G.STAND[1:]), NOSE, -8, 2.1),
             ("Abduction +30°: the foot swung out", (r(30), *G.STAND[1:]), NOSE, -8, 2.1),
             ("Abduction -30° with the leg at its longest", (r(-30), lo_h, hi_k), NOSE, -8, 2.1),
             (f"Hip {math.degrees(hi_h):.0f}°, knee {math.degrees(lo_k):.0f}°: thigh level, folded", (0.0, hi_h, lo_k), OUTSIDE, -10, 2.1),
             (f"Hip {math.degrees(hi_h):.0f}°, shank at {math.degrees(s_hi):.0f}°: the knee furthest back", (0.0, hi_h, s_hi - hi_h), OUTSIDE, -10, 2.1),
             (f"Hip {math.degrees(lo_h):.0f}°, knee {math.degrees(hi_k):.0f}°: the leg at its longest, forward", (0.0, lo_h, hi_k), OUTSIDE, -10, 2.1)]
    tiles = []
    for text, q, az, el, dist in views:
        im = shot(q, az, el, 1.5 if az == NOSE else 1.42, [], hide=("bench", "clamp_1", "clamp_2") if az == OUTSIDE else (),
                  look=["stand_nose", "stand_wall", "outer_skin", "thigh_beam", "calf_beam", "foot"])
        tiles.append((text, im.resize((AG.W // 2, AG.H // 2), Image.LANCZOS)))
    w, h, cap = AG.W // 2, AG.H // 2, 46
    sheet = Image.new("RGB", (3 * w, 2 * (h + cap)), AG.PAPER)
    dr = ImageDraw.Draw(sheet)
    for k, (text, im) in enumerate(tiles):
        x, y = (k % 3) * w, (k // 3) * (h + cap)
        sheet.paste(im, (x, y + cap))
        dr.text((x + 16, y + 8), text, font=AG.font(24, True), fill=AG.INK)
    sheet.save(os.path.join(IMG, "stand_travel.png"))


# ------------------------------------------------------------------ drawings
def drill():
    """The board from above: its edges, the bench's edge, the three feet and the six holes, with their places."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, x1 = TS.BOARD["x"]
    ye = TS.Y_EDGE
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    ax.add_patch(plt.Rectangle((x0 - 60, ye - TS.BOARD["deep"] - 40), x1 - x0 + 120, TS.BOARD["deep"] + 40 - TS.OVERHANG, fc="#e9e9e6", ec="none"))
    ax.plot([x0 - 60, x1 + 60], [TS.Y_BENCH, TS.Y_BENCH], color="#5a5e66", lw=1.6)
    ax.text(x1 + 55, TS.Y_BENCH - 14, "bench", ha="right", va="top", fontsize=10, color="#5a5e66")
    ax.text(x1 + 55, TS.Y_BENCH + 8, "bench's edge", ha="right", va="bottom", fontsize=9, color="#5a5e66")
    ax.add_patch(plt.Rectangle((x0, ye - TS.BOARD["deep"]), x1 - x0, TS.BOARD["deep"], fc="#dcc28f", ec="#2B2E33", lw=1.2, alpha=0.85))
    for name, p in TS.PLATES.items():
        xa, xb = (p["x"][0] - TS.FOOT["long"], p["x"][1]) if p["side"] < 0 else (p["x"][0], p["x"][1] + TS.FOOT["long"])
        ax.add_patch(plt.Rectangle((xa, TS.YA + TS.FOOT["y"][0]), xb - xa, TS.FOOT["y"][1] - TS.FOOT["y"][0], fc="#ed9e29", ec="#2B2E33", lw=0.9))
        ax.add_patch(plt.Rectangle((p["x"][0], TS.YA + TS.FOOT["y"][0]), p["x"][1] - p["x"][0], TS.YA + G.R_BOSS - (TS.YA + TS.FOOT["y"][0]), fc="#c9831c", ec="#2B2E33", lw=0.9))
        ax.text((xa + xb) / 2, TS.YA + TS.FOOT["y"][0] - 10, f"{name} bracket", ha="center", va="top", fontsize=9.5, color="#2B2E33")
        for x, y in TS.bolt_xy(name):
            ax.plot(x, y, "o", ms=7, mfc="white", mec="#2B2E33", mew=1.3)
            left = name != "brace"                             # the label goes on the side away from the plate
            ax.text(x - 12 if left else x + 36, y, f"{x - x0:.1f} , {ye - y:.0f}", fontsize=8.5, color="#2B2E33", ha="right" if left else "left", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))
    ax.plot([x0 - 40, x1 + 40], [TS.YA, TS.YA], color="#C8102E", lw=1.0, ls=(0, (8, 3, 2, 3)))
    ax.text(x1 + 40, TS.YA + 5, "abduction axis, 70 mm above the board", ha="right", va="bottom", fontsize=9, color="#C8102E")
    ax.annotate("", (x0, ye - TS.BOARD["deep"] - 22), (x1, ye - TS.BOARD["deep"] - 22), arrowprops=dict(arrowstyle="<->", color="#2B2E33", lw=0.9))
    ax.text((x0 + x1) / 2, ye - TS.BOARD["deep"] - 27, f"{x1 - x0:.0f}", ha="center", va="top", fontsize=9.5)
    ax.annotate("", (x0 - 30, ye - TS.BOARD["deep"]), (x0 - 30, ye), arrowprops=dict(arrowstyle="<->", color="#2B2E33", lw=0.9))
    ax.text(x0 - 35, ye - TS.BOARD["deep"] / 2, f"{TS.BOARD['deep']:.0f}", ha="right", va="center", fontsize=9.5, rotation=90)
    ax.annotate("", (x1 + 20, TS.Y_BENCH), (x1 + 20, ye), arrowprops=dict(arrowstyle="<->", color="#2B2E33", lw=0.9))
    ax.text(x1 + 26, (TS.Y_BENCH + ye) / 2, f"{TS.OVERHANG:.0f} past a closed bench\n(less past an open table)", ha="left", va="center", fontsize=9)
    gap = TS.PLATES["brace"]["x"][0] - TS.PLATES["wall"]["x"][1]
    ax.annotate("", (TS.PLATES["wall"]["x"][1], ye + 12), (TS.PLATES["brace"]["x"][0], ye + 12), arrowprops=dict(arrowstyle="<->", color="#2B2E33", lw=0.9))
    ax.text((TS.PLATES["wall"]["x"][1] + TS.PLATES["brace"]["x"][0]) / 2, ye + 16, f"{gap:.1f}", ha="center", va="bottom", fontsize=9)
    span = TS.PLATES["nose"]["x"][0] - TS.PLATES["brace"]["x"][1]
    ax.annotate("", (TS.PLATES["brace"]["x"][1], ye + 12), (TS.PLATES["nose"]["x"][0], ye + 12), arrowprops=dict(arrowstyle="<->", color="#2B2E33", lw=0.9))
    ax.text((TS.PLATES["brace"]["x"][1] + TS.PLATES["nose"]["x"][0]) / 2, ye + 16, f"{span:.1f} between plates: the carriage with 1.5 mm at each end", ha="center", va="bottom", fontsize=9)
    ax.text(x0 + 8, ye - TS.BOARD["deep"] + 10, "Holes: 6.5 mm, countersunk from below.\nEach is given as: mm from the board's tail end , mm from its outboard edge.\n"
            "Seen from above; the leg hangs beyond the top edge.", fontsize=9.5, va="bottom", color="#2B2E33")
    ax.text(x0 + 6, ye - 150, "tail end", fontsize=9, color="#5a5e66", rotation=90, va="top")
    ax.text(x1 - 6, ye - 150, "nose end", fontsize=9, color="#5a5e66", rotation=90, va="top", ha="right")
    ax.set_xlim(x0 - 75, x1 + 175)
    ax.set_ylim(ye - TS.BOARD["deep"] - 55, TS.YA + 45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "stand_drill.png"), dpi=150)
    plt.close(fig)


def chain(q):
    """Hip, knee and foot centres at joint angles q, in the body's frame (mm)."""
    T = G.Dog.frames(LEG, q)
    hip = (T["thigh"] @ np.array([0, 0, 0, 1.0]))[:3]
    knee = (T["calf"] @ np.array([0, 0, 0, 1.0]))[:3]
    foot = (T["calf"] @ np.array([*G.FOOT, 1.0]))[:3]
    return hip, knee, foot


# The knee motor sits in the carriage and sets the shank's angle to the carriage through the crank and rod, so a push
# straight down on the foot loads each motor by the level length of its own link: the hip motor by the thigh's, the knee
# motor by the shank's. Thigh hanging and shank level loads the knee motor alone; thigh level and shank hanging the hip's.
KNEE_POSE = (0.0, 0.0, math.radians(-90.0))
HIP_POSE = (0.0, math.radians(90.0), math.radians(-90.0))


def pulls():
    """Where the scale stands or pulls in each torque test: the leg as a stick figure, the force as an arrow, the lever as a dimension."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = math.radians
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.9))
    ink, red, grey, wood = "#2B2E33", "#C8102E", "#8a8e96", "#dcc28f"
    R = D.FOOT_R

    def stick(ax, pts, a, b):
        ax.plot([p[a] for p in pts], [p[b] for p in pts], "-", color=ink, lw=5, solid_capstyle="round", zorder=3)
        for p in pts[:-1]:
            ax.plot(p[a], p[b], "o", ms=10, mfc="white", mec=ink, mew=1.8, zorder=4)
        ax.add_patch(plt.Circle((pts[-1][a], pts[-1][b]), R, fc=grey, ec=ink, lw=1.0, zorder=4))

    def side(ax, q, title, lever_from, lever_to, lever_z):
        hip, knee, foot = chain(q)
        ax.plot([hip[0] - 154, hip[0] + 154], [hip[2] + 60, hip[2] + 60], color=grey, lw=7, solid_capstyle="butt")
        ax.text(hip[0] + 154, hip[2] + 72, "carriage, held by the stand", fontsize=9, color=grey, ha="right")
        ax.text(hip[0] + 154, hip[2] + 40, "nose", fontsize=8.5, color=grey, ha="right", va="top")
        ax.text(hip[0] - 154, hip[2] + 40, "tail", fontsize=8.5, color=grey, ha="left", va="top")
        stick(ax, [hip, knee, foot], 0, 2)
        ax.text(hip[0] + 16, hip[2] + 10, "hip", fontsize=9, color=ink)
        ax.text(knee[0] - 16, knee[2] - 6, "knee", fontsize=9, color=ink, ha="right", va="top")
        top = foot[2] - R
        ax.add_patch(plt.Rectangle((foot[0] - 95, top - 22), 190, 22, fc="#b9bcc2", ec=ink, lw=0.9))
        ax.add_patch(plt.Rectangle((foot[0] - 125, top - 22 - 70), 250, 70, fc=wood, ec=ink, lw=0.9))
        ax.text(foot[0] + 100, top - 11, "scale", fontsize=9, color=ink, va="center")
        ax.text(foot[0], top - 57, "box", fontsize=9, color=ink, ha="center", va="center")
        ax.annotate("", (foot[0], top + 2), (foot[0], top + 118), arrowprops=dict(arrowstyle="-|>", color=red, lw=2.4), zorder=6)
        ax.text(foot[0] + 12, top + 122, "foot presses\ndown: F", color=red, fontsize=10, va="bottom")
        ax.annotate("", (lever_from[0], lever_z), (lever_to[0], lever_z), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9))
        ax.text((lever_from[0] + lever_to[0]) / 2, lever_z + 6, f"lever {abs(lever_from[0] - lever_to[0]):.0f} mm", ha="center", fontsize=10)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlim(min(hip[0] - 170, knee[0] - 80, foot[0] - 140), max(hip[0] + 170, foot[0] + 190))
        ax.set_ylim(top - 105, hip[2] + 100)

    q = KNEE_POSE
    hip, knee, foot = chain(q)
    side(axes[0], q, "Knee motor alone: thigh hanging, shank level", knee, foot, knee[2] + 22)
    q = HIP_POSE
    hip, knee, foot = chain(q)
    side(axes[1], q, "Hip motor alone: thigh level, shank hanging", knee, hip, hip[2] - 40)
    # abduction: seen from the nose, leg standing, a hanging scale pulls level on the foot
    hip, knee, foot = chain(G.STAND)
    ax = axes[2]
    ax.plot([TS.Y_EDGE - 150, TS.Y_EDGE], [TS.Z_TOP - 9, TS.Z_TOP - 9], color=wood, lw=9, solid_capstyle="butt")
    ax.text(TS.Y_EDGE - 150, TS.Z_TOP + 6, "board", fontsize=9, color=grey)
    stick(ax, [np.array([0, TS.YA, TS.ZA]), hip, knee, foot], 1, 2)
    ax.plot(TS.YA, TS.ZA, "o", ms=12, mfc="white", mec=red, mew=2.0, zorder=5)
    ax.text(TS.YA - 4, TS.ZA + 20, "abduction axis", fontsize=9, color=red, ha="center")
    ax.annotate("", (foot[1] + 150, foot[2]), (foot[1] + R + 2, foot[2]), arrowprops=dict(arrowstyle="-|>", color=red, lw=2.4), zorder=6)
    ax.text(foot[1] + 40, foot[2] - 16, "hanging scale pulls\nlevel, outboard: F", color=red, fontsize=10, va="top")
    ax.annotate("", (foot[1] + 185, TS.ZA), (foot[1] + 185, foot[2]), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9))
    ax.text(foot[1] + 192, (TS.ZA + foot[2]) / 2, f"lever {TS.ZA - foot[2]:.0f} mm", fontsize=10, va="center", rotation=90)
    ax.plot([TS.YA, foot[1] + 195], [TS.ZA, TS.ZA], color=grey, lw=0.7, ls=":")
    ax.plot([foot[1], foot[1] + 195], [foot[2], foot[2]], color=grey, lw=0.7, ls=":")
    ax.set_title("Abduction: seen from the nose, leg standing", fontsize=11, loc="left")
    ax.set_xlim(TS.Y_EDGE - 170, foot[1] + 240)
    ax.set_ylim(foot[2] - 95, TS.ZA + 60)
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "pulls.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    only = [x for x in ap.parse_args().only.split(",") if x]
    os.makedirs(IMG, exist_ok=True)
    for name, fn in (("stand", stand), ("leg", stand_leg), ("lock", lock), ("travel", travel), ("drill", drill), ("pulls", pulls)):
        if not only or name in only:
            fn()
            print(name, flush=True)
