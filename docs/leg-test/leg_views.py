"""Pictures of the front left leg put together, standing, from the solids its print files are written from.

    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/leg_views.py

The print files lie as they print, so the parts are taken where the model puts them: the sectors, drums and sliders from
cad/capstan_leg_print.py, the hip sector's retainer from cad/capstan_hip_joint.py, the thigh as its three prints from
cad/capstan_thigh_hub.py, the carriage's plates, the end plates and the shank from cad/capstan_dog.py (the plates and the
shank print in two keyed halves; they are shown joined). The carriage's outer skin and lid are left off.

Writes docs/leg-test/leg/: printed_*.png (the printed pieces alone), complete_*.png (with the motors, bearings, pins, rod,
ropes, spring and foot), front_left_leg_printed.stl (the printed pieces as one file, to turn about in a viewer) and
front_left_leg_complete.stl (the same with every bought part in its place).
"""
import os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thigh_hub_views as V  # noqa: E402
TH, LP, D, AG = V.TH, V.LP, V.D, V.AG
G, H = TH.G, TH.H

OUT = os.path.join(HERE, "leg")
SAND, CHAR = V.SAND, V.CHAR
LEG = "FL"
SKIP = ("outer_skin", "lid", "spring_reach", "abd_bearings")
FRAME = dict(outer_plate=["Carriage outer plate", "two keyed halves"], wall_plate=["Carriage inner plate", "two keyed halves"], end_plates=["End plates"], hubs=None, calf_beam=["Shank", "two keyed halves"])


def leg(q=None):
    """name -> (solid in the body's frame, printed or bought, label)."""
    dog = LP.dog()
    items = dog.leg_items(LEG)
    T = dog.frames(LEG, G.STAND if q is None else q)
    out = {}
    put = lambda name, m, link, printed, label=None: out.__setitem__(name, (D.tf(m, T[link]), printed, label))      # noqa: E731
    for n, label in FRAME.items():
        put(n, items[n][1], items[n][0], True, label)
    says = dict(hip=(["Hip sector"], ["Hip drum"]), knee=(["Knee sector"], ["Knee drum"]), collar=(["Abduction sector"], ["Abduction drum"]))
    for jn, (sector, drum) in LP.OWN.items():
        j = LP.JOINTS[jn]
        put(sector, LP.sector_part(j), items[sector][0], True, says[jn][0])
        put(drum, LP.drum_part(j)[0], items[drum][0], True, says[jn][1])
        for i, t in enumerate(LP.tails(j)):
            put(f"{jn}_slider_{i + 1}", LP.tensioner_parts(j, t, 0.5)[0], items[sector][0], True, ["Tensioner slider"])
    one = H.thigh_with_keys(items["thigh_beam"][1])
    body, cheek = TH.split_cheek(TH.thigh(one))
    put("thigh_body", body, "thigh", True, ["Thigh"])
    put("thigh_hub", TH.hub(), "thigh", True, ["Thigh hub"])
    put("thigh_cheek", cheek, "thigh", True, ["Thigh cheek"])
    put("retainer", H.retainer()[0], "thigh", True, ["Hip sector retainer"])
    done = set(FRAME) | {n for pair in LP.OWN.values() for n in pair} | {"thigh_beam"}
    for n, (link, m, kind, tag) in items.items():
        if n not in done and n not in SKIP and kind != "sweep":
            put(n, m, link, False)
    return out


def shot(parts, az, el, dist, say, two_tone):
    dark = ("sector", "drum", "slider", "retainer", "hub", "cheek")
    solids = {}
    for n, (m, printed, label) in parts.items():
        colour = (CHAR if any(k in n for k in dark) else SAND) if two_tone else (SAND if printed else CHAR)
        solids[n] = (m, colour, label)
    return V.picture(solids, az, el, dist, say=[n for n in say if n in solids])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    everything = leg()
    printed = {n: v for n, v in everything.items() if v[1]}
    print(len(printed), "printed solids:", sorted(printed))
    views = dict(outboard=(262, -12, 1.05, ["thigh_body", "thigh_cheek", "calf_beam", "outer_plate", "knee_sector", "thigh_hub"]),
                 front=(215, -18, 1.05, ["thigh_body", "calf_beam", "end_plates", "abd_sector", "outer_plate", "thigh_cheek"]),
                 inboard=(70, -14, 1.05, ["wall_plate", "thigh_sector", "retainer", "abd_drum", "calf_beam"]))
    for name, (az, el, dist, say) in views.items():
        AG.trim(shot(printed, az, el, dist, say, True), 24).save(os.path.join(OUT, f"printed_{name}.png"))
    for name in ("outboard", "inboard"):
        az, el, dist, say = views[name]
        AG.trim(shot(everything, az, el, dist, [], False), 24).save(os.path.join(OUT, f"complete_{name}.png"))
    for file, group in (("front_left_leg_printed.stl", printed), ("front_left_leg_complete.stl", everything)):
        meshes = []
        for n, (m, _, _) in group.items():
            tm = D.to_tm(m)
            meshes.append(trimesh.Trimesh(np.asarray(tm.vertices), np.asarray(tm.faces), process=False))
        both = trimesh.util.concatenate(meshes)
        lo, hi = both.bounds
        both.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])       # standing on z = 0, centred
        both.export(os.path.join(OUT, file))
    print("size mm", [round(float(v), 1) for v in both.extents], "wrote", sorted(os.listdir(OUT)))
