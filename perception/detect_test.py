"""How far away each detector still finds the object, on images rendered from the simulated OAK-D Lite, and how long a frame takes.

The simulated dog is stood at set distances from the bottle on its table, square on and 30 degrees to either side,
turned a little so the bottle is not always mid-image. Each view is given to each detector three ways:

    whole    the whole frame, scaled down to the detector's 640 pixel input (what a detector on the camera's own processor gets)
    tiles    the frame cut into overlapping 640 pixel tiles at full size, plus the whole frame: for searching
    crop     one 640 pixel tile at full size where the object is expected (here: round where it really is, shifted at
             random by up to 150 pixels): what the robot does once it has seen the object and is tracking it

A detection counts if its box overlaps the true box (from the simulator) by a third of the smaller of the two. Any
other box given for the object is a false one. Rendered images are cleaner than a camera's and the bottle is a plain
orange cylinder with a white cap: this measures size and distance limits, not how the detector copes with a real room.

    ~/perception-env/Scripts/python perception/detect_test.py
    ~/perception-env/Scripts/python perception/detect_test.py --photos some/folder      # real pictures instead: name each <thing>_<anything>.jpg
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

DISTANCES = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
SIDES = (-30.0, 0.0, 30.0)
SIZES = ((1024, 768), (2048, 1536))


def views(size):
    """(distance, colour image, true box) for every stand point."""
    import sim_fetch as sf
    from sim_camera import SimCamera
    rng = np.random.default_rng(5)
    lay = sf.Layout()
    out = []
    f = sf.Fetch(lay, verbose=False)
    cam = SimCamera(f.m, f.d, size[0], size[1], seed=1)
    ahead = float(cam.T_body_cam[0, 3])
    for dist in DISTANCES:
        for side in SIDES:
            a = np.radians(side)
            cam_xy = np.array(lay.bottle) + dist * np.array([np.sin(a), -np.cos(a)])
            yaw = np.arctan2(lay.bottle[1] - cam_xy[1], lay.bottle[0] - cam_xy[0]) + np.radians(rng.uniform(-18, 18))
            body = cam_xy - ahead * np.array([np.cos(yaw), np.sin(yaw)])
            f.r.reset(xy=body, yaw=yaw)
            for _ in range(160):
                f.r.step()
            box = cam.box_of("bottle")
            if box is not None:
                out.append((dist, cam.colour(), box[:4]))
    cam.close()
    f.close()
    return out


def hit(box, truth):
    w = min(box[2], truth[2]) - max(box[0], truth[0])
    h = min(box[3], truth[3]) - max(box[1], truth[1])
    small = min((box[2] - box[0]) * (box[3] - box[1]), (truth[2] - truth[0]) * (truth[3] - truth[1]))
    return w > 0 and h > 0 and w * h >= small / 3.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kinds", nargs="+", default=["open", "coco"])
    ap.add_argument("--photos", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "perception", "results_detect_sim.json"))
    a = ap.parse_args()
    from detect import Detector
    if a.photos:
        import cv2
        rows = []
        for kind in a.kinds:
            det = Detector(kind)
            for path in sorted(glob.glob(os.path.join(a.photos, "*.jpg")) + glob.glob(os.path.join(a.photos, "*.png"))):
                thing = os.path.basename(path).split("_")[0]
                rgb = cv2.imread(path)[:, :, ::-1]
                found = det.detect(rgb, thing)
                rows.append(dict(kind=kind, file=os.path.basename(path), thing=thing, found=len(found), best=round(found[0]["score"], 2) if found else None, ms=round(det.last_ms)))
                print(rows[-1])
        return 0
    rng = np.random.default_rng(9)
    rows = []
    for size in SIZES:
        vs = views(size)
        print(f"{size[0]} x {size[1]}: {len(vs)} views")
        for kind in a.kinds:
            dets = dict(whole=Detector(kind), tiles=Detector(kind, tiles=True))
            for way in ("whole", "tiles", "crop"):
                det = dets["tiles" if way == "tiles" else "whole"]
                by = {d: dict(n=0, found=0, false=0, px=[]) for d in DISTANCES}
                ms = []
                for dist, rgb, truth in vs:
                    t = truth
                    if way == "crop":
                        c = [(truth[0] + truth[2]) / 2 + rng.uniform(-150, 150), (truth[1] + truth[3]) / 2 + rng.uniform(-150, 150)]
                        found = det.detect(rgb, "bottle", roi=c)
                    else:
                        found = det.detect(rgb, "bottle")
                    ms.append(det.last_ms)
                    b = by[dist]
                    b["n"] += 1
                    b["found"] += any(hit(d["box"], t) for d in found)
                    b["false"] += sum(not hit(d["box"], t) for d in found)
                    b["px"].append(truth[3] - truth[1])
                ms = ms[1:]                                         # the first call warms the model up
                row = dict(detector=kind, image=f"{size[0]}x{size[1]}", way=way, ms_per_frame=round(float(np.median(ms))),
                           by_distance={str(d): dict(views=b["n"], found=b["found"], false_boxes=b["false"], bottle_height_px=round(float(np.mean(b["px"])))) for d, b in by.items() if b["n"]})
                far = [d for d, b in by.items() if b["n"] and b["found"] == b["n"]]
                row["found_in_every_view_out_to_m"] = max([d for d in far if all(by[e]["found"] == by[e]["n"] for e in DISTANCES if e <= d and by[e]["n"])], default=None)
                row["false_boxes"] = sum(b["false"] for b in by.values())
                rows.append(row)
                print(f"  {kind:5s} {way:6s} {row['ms_per_frame']:5d} ms   found: " + "  ".join(f"{d}m {b['found']}/{b['n']}" for d, b in by.items() if b["n"]) + f"   false boxes {row['false_boxes']}", flush=True)
    import platform
    out = dict(what="perception/detect_test.py: detectors on rendered views of the fetch scene's bottle (40 mm across, 90 mm tall) from the simulated OAK-D Lite",
               computer=f"{platform.processor()}, CPU only (PyTorch)", date=time.strftime("%Y-%m-%d"), results=rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
