"""Many simulated runs of sim_fetch.py in rooms drawn at random: how often the dog arrives at the object, and how far off.

Each run draws the table's place along the wall, the bottle's place along the table's near edge, and where the dog
starts and which way it faces (sim_fetch.random_layout), on the typical non-ideal drive or the one named. The dog is
given the request as text and its camera's images; the simulator's truth is used for the score only.

    arrived     it stood, within 50 mm along and across of the ideal standing point and 10 degrees of square, and
                touched nothing but the floor with its feet
    picked      the arm, sent to where the robot believed the object was, lifted it more than 40 mm

    .venv/Scripts/python perception/sim_trials.py --n 30                               # the true box from the simulator as the detector
    ~/perception-env/Scripts/python perception/sim_trials.py --n 30 --detector model
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


_DETECTOR = None


def the_detector():
    """One detector for each worker process, kept between its runs."""
    global _DETECTOR
    if _DETECTOR is None:
        import torch
        torch.set_num_threads(2)                                     # several workers share the processor
        import detect
        _DETECTOR = detect.Detector()
    return _DETECTOR


def one(job):
    seed, detector, world, pick, request, scale = job
    import warnings
    warnings.filterwarnings("ignore")
    import sim_fetch as sf
    sf.DETECT_SCALE = scale or sf.DETECT_SCALE
    layout = sf.random_layout(np.random.default_rng(seed))
    det = the_detector() if detector == "model" else "oracle"
    t0 = time.time()
    try:
        f = sf.Fetch(layout, detector=det, world=world, seed=seed, verbose=False)
        try:
            res = f.run(request, pick=pick)
        finally:
            f.close()
    except Exception as e:                                           # a run that breaks is a run that did not arrive
        res = dict(outcome=f"error: {type(e).__name__}: {e}", arrived=False)
    res.update(seed=seed, wall_s=round(time.time() - t0, 1))
    return res


def summary(runs):
    n = len(runs)
    arrived = [r for r in runs if r.get("arrived")]
    stood = [r for r in runs if r.get("outcome") == "stood"]

    def stat(key, rows, f=abs):
        v = np.array([f(r[key]) for r in rows if key in r], float)
        return dict(median=round(float(np.median(v)), 4), p90=round(float(np.percentile(v, 90)), 4), worst=round(float(v.max()), 4)) if v.size else None

    outcomes = {}
    for r in runs:
        outcomes[r.get("outcome")] = outcomes.get(r.get("outcome"), 0) + 1
    return dict(runs=n, arrived=len(arrived), arrived_share=round(len(arrived) / n, 3), outcomes=outcomes,
                stood=len(stood), picked=sum(bool(r.get("picked")) for r in runs),
                touched_something=sum(bool(r.get("touched")) for r in runs),
                of_those_that_stood=dict(along_m=stat("along_m", stood), across_m=stat("across_m", stood), heading_deg=stat("heading_deg", stood),
                                         estimate_error_floor_mm=stat("estimate_error_floor_mm", stood), time_s=stat("time_s", stood),
                                         object_from_pan_axis_m=stat("object_from_pan_axis_m", stood)),
                camera=dict(frames=sum(r.get("camera", {}).get("frames", 0) for r in runs),
                            detections=sum(r.get("camera", {}).get("detections", 0) for r in runs),
                            wrong_detections=sum(r.get("camera", {}).get("wrong", 0) for r in runs),
                            frames_searched_in_tiles=sum(r.get("camera", {}).get("tiled_frames", 0) for r in runs),
                            detector_passes=sum(r.get("camera", {}).get("detector_passes", 0) for r in runs),
                            object_left_view_at_m=stat("lost", [dict(lost=r["camera"]["lost_at_m"]) for r in runs if r.get("camera", {}).get("lost_at_m") is not None])))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--first", type=int, default=1, help="the first seed")
    ap.add_argument("--detector", default="oracle", choices=("oracle", "model"))
    ap.add_argument("--world", default="typical")
    ap.add_argument("--no-pick", action="store_true")
    ap.add_argument("--request", default="bring me my medicine")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=int, default=None, help="with --detector model: the colour image given to the detector, as a multiple of the working size (default: sim_fetch.DETECT_SCALE)")
    a = ap.parse_args()
    jobs = [(s, a.detector, a.world, not a.no_pick, a.request, a.scale) for s in range(a.first, a.first + a.n)]
    runs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one, jobs):
            runs.append(r)
            print(f"seed {r['seed']:3d}  {str(r.get('outcome')):10s} arrived {str(r.get('arrived')):5s} picked {str(r.get('picked', '-')):5s} "
                  f"along {r.get('along_m', float('nan')):+.3f} across {r.get('across_m', float('nan')):+.3f} heading {r.get('heading_deg', float('nan')):+6.1f} "
                  f"touched {r.get('touched', [])}  {r.get('time_s', 0):.1f} s", flush=True)
    import sim_fetch as sf
    sf.DETECT_SCALE = a.scale or sf.DETECT_SCALE
    how = "the true box from the simulator's segmentation (tests everything but the detector)" if a.detector == "oracle" else \
        (f"pretrained open-vocabulary YOLOE-26s on the rendered colour image at {sf.DETECT_SCALE} x the working size; whole image and tiles "
         f"until the object is seen ({sf.TILE_LATENCY} s late, {10 // sf.TILE_EVERY} frames a second), then one 640 pixel tile where it is believed to be")
    out = dict(what="perception/sim_trials.py: the simulated dog walking to a bottle from its camera's images", detector=a.detector, detector_how=how, world=a.world,
               arrived_means=sf.ARRIVED, date=time.strftime("%Y-%m-%d"),
               request=a.request, summary=summary(runs), runs=runs)
    path = a.out or os.path.join(ROOT, "docs", "perception", f"results_sim_{a.detector}_{a.world}{'_scale%d' % a.scale if a.scale else ''}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out["summary"], indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
