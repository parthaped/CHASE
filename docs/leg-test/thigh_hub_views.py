"""Pictures of the thigh printed without its hub, and of the hub (cad/capstan_thigh_hub.py).

    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/thigh_hub_views.py

Writes docs/leg-test/thigh_hub/*.png: the two prints as they lie on the bed, the two going together, the pair in
place, and a drawing of the latch seen along the hub.
"""
import math, os, sys
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(ROOT, "cad"), os.path.join(ROOT, "docs", "arm-assembly"), os.path.join(ROOT, "docs", "leg-build")):
    sys.path.insert(0, p)
import capstan_thigh_hub as TH  # noqa: E402
import capstan_leg_print as LP  # noqa: E402
import solids as D  # noqa: E402
import make_arm_guide as AG  # noqa: E402

OUT = os.path.join(HERE, "thigh_hub")
SAND, CHAR, RED = (0.80, 0.72, 0.58, 1.0), (0.22, 0.23, 0.25, 1.0), (0.78, 0.16, 0.13, 1.0)


def parts():
    dog = LP.dog()
    one = TH.H.thigh_with_keys(dog.leg_items("FL")["thigh_beam"][1])
    th, hb = TH.thigh(one), TH.hub()
    body, cheek = TH.split_cheek(th)
    return body, cheek, hb, TH.latch_only(th)


def picture(solids, az, el, dist, say=(), look=None, margins=True):
    """solids: name -> (manifold in mm, colour, label lines or None)."""
    spec = mujoco.MjSpec()
    ids = {}
    for i, (n, (m, colour, label)) in enumerate(solids.items()):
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
        ids[n] = i
    m = spec.compile()
    AG.dress(m)
    s = AG.Shots(m)
    lo, hi = AG.world_box(m, s.d, [ids[n] for n in (look or ids)])
    cam = s.camera((lo + hi) / 2, az, el, dist)
    im = s.picture({ids[n]: solids[n][1] for n in ids}, cam, [(ids[n], solids[n][2]) for n in say], margins=margins)
    s.r.close()
    return im


def drawing(path):
    """The latch seen along the hub from the inboard side (the side the tooth is on): the beam down."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import Point
    from shapely.ops import unary_union
    H = TH.H
    head = TH.outline2().union(unary_union(H.keys2())).difference(Point(0, 0).buffer(TH.R_BORE, resolution=128)).difference(TH.slot2())
    head = head.difference(TH.G.ring_sector(TH.R_BORE - 0.05, TH.R_BORE + TH.ARM_RELIEF, TH.ARM_FREE - 0.5, TH.ARM_ROOT, 96)).union(TH.tooth2())
    head = head.intersection(Point(0, 0).buffer(46.0))
    shaft = TH.shaft2(False).difference(TH.notch2())
    fig, ax = plt.subplots(figsize=(8.6, 8.0), dpi=150)
    def fill(poly, **kw):
        for g in (poly.geoms if hasattr(poly, "geoms") else [poly]):
            xs, zs = g.exterior.xy
            ax.fill(xs, zs, **kw)
            for h in g.interiors:
                ax.fill(*h.xy, color="white", zorder=kw.get("zorder", 1) + 0.1)
    fill(head, color="#ccb894", ec="#3a3b40", lw=1.0, zorder=1)
    fill(shaft, color="#3a3b40", ec="#3a3b40", lw=0.6, zorder=3)
    fill(TH.tooth2(), color="#c72921", ec="#c72921", lw=0.5, zorder=4)
    def note(text, xy, to, ha="left"):
        ax.annotate(text, xy=xy, xytext=to, fontsize=10, ha=ha, va="center", color="#222", arrowprops=dict(arrowstyle="-", color="#555", lw=0.8), zorder=6)
    at = TH.at
    note("tooth (red): drops into\nthe hub's notch", at(14.2, 150), (30, -40))
    note("latch arm, cut free\nby the slot behind it", at(16.2, 195), (-47, -33), ha="right")
    note("arm's root", at(16.5, TH.ARM_ROOT), (-47, -22), ha="right")
    note("hub (dark), seen\nwhere the notches are", at(8, 40), (26, 36))
    note("flat the hub lies on\nto print", at(13.6, 180), (-47, -45), ha="right")
    note("second notch: the right\nlegs' thigh uses it", at(13.8, 208), (-47, -8), ha="right")
    note("head made wider\neach side of the latch", at(34, 240), (-47, 6), ha="right")
    note("key for the hip sector", at(26.5, 57.4), (30, 22))
    ax.text(0, 12.5, "top of the bore", ha="center", fontsize=9, color="#eee", zorder=7)
    ax.text(0, -30, "thigh's beam, to the knee", ha="center", fontsize=9, color="#333", zorder=7)
    ax.set_aspect("equal")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-48, 42)
    ax.axis("off")
    ax.set_title("The latch, seen along the hub from the inboard side (left legs' thigh)", fontsize=11)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    th, cheek, hb, latch = parts()
    body = th - latch
    # 1. the two prints as they lie on the bed
    lying = TH.lie(th)[0]
    bed = TH.G.box(-110, 110, -110, 110, -1.0, 0.0)
    hub_bed = TH.hub_lying(hb)
    im = picture(dict(bed=(bed, CHAR, None), thigh=(lying, SAND, ["Thigh", "lies on its inboard face, the post standing"])), 215, -38, 0.44, say=["thigh"], look=["bed"])
    im.save(os.path.join(OUT, "thigh_on_bed.png"))
    bed2 = TH.G.box(-45, 45, -75, 75, -1.0, 0.0)
    im = picture(dict(bed=(bed2, CHAR, None), hub=(hub_bed, SAND, ["Hub", "lies on its flat"])), 215, -30, 0.24, say=["hub"], look=["bed"])
    im.save(os.path.join(OUT, "hub_on_bed.png"))
    # 2. going together: the thigh's frame turned so that the hub's axis is level and the beam hangs down; y (outboard) towards the camera's right
    out = hb.translate([0.0, 62.0, 0.0])
    up = cheek.translate([0.0, 30.0, 0.0])
    solids = dict(thigh=(body, SAND, ["Thigh"]), latch=(latch, RED, ["Latch", "arm and tooth"]), hub=(out, CHAR, ["Hub", "pushed in from the outboard side"]),
                  cheek=(up, CHAR, ["Cheek", "goes down over the post"]))
    im = picture(solids, 305, -18, 0.52, say=["thigh", "latch", "hub", "cheek"])
    im.save(os.path.join(OUT, "going_in.png"))
    solids = dict(thigh=(body, SAND, ["Thigh"]), latch=(latch, RED, None), hub=(hb, CHAR, ["Hub, home", "the cone meets the boss"]), cheek=(cheek, CHAR, ["Cheek, home", "on the post's step"]))
    im = picture(solids, 305, -18, 0.50, say=["thigh", "hub", "cheek"])
    im.save(os.path.join(OUT, "in_place_outboard.png"))
    near = D.cyl_y(48.0, -70.0, 70.0, 0, 0, 48)
    solids = dict(thigh=(body ^ near, SAND, ["Thigh's head", "inboard face"]), latch=(latch, RED, ["Latch", "arm, with the tooth at its free end"]))
    im = picture(solids, 118, -22, 0.21, say=["thigh", "latch"])
    im.save(os.path.join(OUT, "head_inboard.png"))
    # 3. the knee end: the post standing on the thigh, the cheek above it, and the two together
    knee = D.prism_y(TH.sbox(-60.0, TH.KNEE_Z - 30.0, 40.0, TH.KNEE_Z + 85.0), -20.0, 80.0)
    end = body ^ knee
    solids = dict(thigh=(end, SAND, ["Thigh's knee end", "the post stands on it"]), cheek=(cheek.translate([0.0, 24.0, 0.0]), CHAR, ["Cheek", "its socket goes over the post's top"]))
    im = picture(solids, 250, -24, 0.30, say=["thigh", "cheek"])
    im.save(os.path.join(OUT, "cheek_going_on.png"))
    solids = dict(thigh=(end, SAND, ["Thigh's knee end"]), cheek=(cheek, CHAR, ["Cheek, home", "one M3 screw in its end, and glue"]))
    im = picture(solids, 250, -24, 0.30, say=["thigh", "cheek"])
    im.save(os.path.join(OUT, "cheek_in_place.png"))
    solids = dict(thigh=(end, SAND, ["Thigh's knee end"]), cheek=(cheek, CHAR, ["Cheek", "screw hole in its upper end"]))
    im = picture(solids, 20, -30, 0.30, say=["thigh", "cheek"])
    im.save(os.path.join(OUT, "cheek_lock_end.png"))
    drawing(os.path.join(OUT, "latch_drawing.png"))
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
