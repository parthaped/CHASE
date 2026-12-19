"""What the real OAK-D Lite sees: every known object in view and where it is, in metres, in the camera's own frame.

The first check with real hardware and the tool for the tape-measure test: put an object at a measured distance in
front of the lens and compare. The camera's frame: x to the right, y down, z out of the lens, from the colour lens.

    ~/perception-env/Scripts/python perception/see.py                         # both detectors, 10 frames, a marked picture in perception/out
    ~/perception-env/Scripts/python perception/see.py --thing bottle --truth 0.60 --out docs/perception/results_see.json
                                                                              # the bottle's front is 0.60 m from the lens by tape measure
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import locate  # noqa: E402
from objects import BY_NAME  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kinds", nargs="+", default=["open", "coco"], help="open: open vocabulary (YOLOE-26s); coco: fixed classes (YOLO11n)")
    ap.add_argument("--thing", default=None, help="report only this object: " + ", ".join(BY_NAME))
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--truth", type=float, default=None, help="m from the front of the lens to the nearest face of the object, by tape measure (with --thing)")
    ap.add_argument("--extended", action="store_true", help="extended disparity: depth from about 0.2 m instead of 0.35 m")
    ap.add_argument("--save", default=os.path.join(HERE, "out", "see"), help="write <this>_<kind>.jpg with the boxes drawn (shows whatever is in view: not for the repository)")
    ap.add_argument("--out", default=None, help="add this run's figures to this JSON file")
    a = ap.parse_args()
    from detect import Detector, draw
    from oak import OakCamera
    dets = {k: Detector(k) for k in a.kinds}
    rows = []
    with OakCamera(extended=a.extended) as cam:
        for _ in range(15):                                              # let the exposure settle
            rgb, depth = cam.frame()
        for kind, det in dets.items():
            det.detect_all(rgb)                                          # warm the model up
            seen, ms, last = {}, [], []
            for _ in range(a.frames):
                rgb, depth = cam.frame()
                found = det.detect_all(rgb) if a.thing is None else det.detect(rgb, a.thing)
                ms.append(det.last_ms)
                best = {}
                for d in found:
                    best.setdefault(d["thing"], d)                       # best first: one of each thing a frame
                for name, d in best.items():
                    got = locate.locate(depth, (*d["box"], d["score"]), cam.K, BY_NAME[name].thick_m)
                    if got is not None:
                        d["xyz"] = [float(v) for v in got[0]]
                    seen.setdefault(name, []).append(d)
                last = list(best.values())
            os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
            draw(rgb, last, f"{a.save}_{kind}.jpg")
            print(f"{det.name}: {np.median(ms):.0f} ms a frame on this computer's processor, {a.frames} frames at {rgb.shape[1]} x {rgb.shape[0]}")
            if not seen:
                print("   nothing known in view")
            for name, ds in seen.items():
                pts = np.array([d["xyz"] for d in ds if "xyz" in d])
                row = dict(detector=kind, thing=name, frames=a.frames, found_in=len(ds), with_depth=len(pts), score=round(float(np.median([d["score"] for d in ds])), 2),
                           label=ds[0]["label"], ms_per_frame=round(float(np.median(ms))))
                line = f"   {name:8s} in {len(ds)}/{a.frames} frames, score {row['score']:.2f} (as \"{ds[0]['label']}\")"
                if len(pts):
                    mid, spread = np.median(pts, axis=0), pts.std(axis=0)
                    row.update(xyz_m=[round(float(v), 3) for v in mid], spread_mm=[round(1000 * float(v), 1) for v in spread])
                    line += f"   at x {mid[0]:+.3f}  y {mid[1]:+.3f}  z {mid[2]:.3f} m   (frame to frame +-{1000 * spread[2]:.0f} mm in z)"
                    if a.truth is not None and name == a.thing:
                        front = mid[2] - BY_NAME[name].thick_m / 2
                        row.update(tape_m=a.truth, front_face_m=round(float(front), 3), error_mm=round(1000 * float(front - a.truth), 1))
                        line += f"   front face {front:.3f} m against the tape's {a.truth:.3f}: {1000 * (front - a.truth):+.0f} mm"
                else:
                    line += "   no depth there (nearer than the stereo pair's nearest depth, or a plain or shiny surface)"
                print(line)
                rows.append(row)
        facts = cam.facts()
    if a.out:
        old = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else dict(
            what="perception/see.py: objects found by the real OAK-D Lite and their positions in the camera's frame", runs=[])
        old["runs"].append(dict(date=time.strftime("%Y-%m-%d %H:%M"), usb=facts["usb"], rows=rows))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(old, fh, indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
