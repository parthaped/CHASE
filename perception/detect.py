"""Find a named everyday object in a colour image with a pretrained detector. No training here.

Two detectors behind one call, so they can be compared on the same pictures:

    open     YOLOE (Ultralytics), open vocabulary: it is told in words what to look for ("a bunch of keys") and needs
             no class list. The words are turned into the model's own numbers once, when it is loaded; after that it
             runs like any fixed detector. Knows all six objects in objects.py by name.
    coco     YOLO11n trained on the 80 COCO classes: small and fast, and the kind that runs on the OAK-D Lite's own
             processor. Knows bottle, cup, remote and cell phone; has no class for keys or a wrench.

    from detect import Detector
    det = Detector("open")                      # loads once; weights are read from MODELS, outside the repo
    det.detect(rgb, "bottle")                   # -> [{"box": (x0, y0, x1, y1), "score": 0.71, "label": "a water bottle"}, ...] best first

Images are RGB, height x width x 3, uint8. Small objects far away are a handful of pixels in a whole frame, so with
tiles=True the frame is also cut into overlapping tiles, each run at the model's input size, and the boxes merged:
slower by the number of tiles, and the only way a 40 mm bottle 3 m away is found.

Weights are downloaded by Ultralytics on first use into MODELS (~/perception-env/models unless the
environment variable CHASE_MODELS says otherwise). Ultralytics and its weights are AGPL-3.0.

    ~/perception-env/Scripts/python perception/detect.py picture.jpg bottle --kind open --show out.jpg
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from objects import BY_NAME, THINGS  # noqa: E402

MODELS = os.environ.get("CHASE_MODELS", os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "models"))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(MODELS, "ultralytics-config"))      # Ultralytics' own settings file goes beside the weights, not in the user's profile
WEIGHTS = {"open": "yoloe-26s-seg.pt", "coco": "yolo11n.pt"}


class Detector:
    def __init__(self, kind="open", weights=None, conf=0.15, imgsz=640, tiles=False, device="cpu"):
        from ultralytics import YOLO
        os.makedirs(MODELS, exist_ok=True)
        self.kind, self.conf, self.imgsz, self.tiles, self.device = kind, conf, imgsz, tiles, device
        here = os.getcwd()
        os.chdir(MODELS)                                 # Ultralytics drops helper downloads (the text model) in the working folder
        try:
            path = weights or os.path.join(MODELS, WEIGHTS[kind])
            if kind == "open":
                from ultralytics import YOLOE
                self.model = YOLOE(path)
                self.prompts = [(p, t.name) for t in THINGS for p in t.prompts]
                words = [p for p, _ in self.prompts]
                self.model.set_classes(words, self.model.get_text_pe(words))
                self.label_thing = {i: name for i, (_, name) in enumerate(self.prompts)}
                self.label_text = {i: p for i, (p, _) in enumerate(self.prompts)}
            else:
                self.model = YOLO(path)
                names = self.model.names
                self.label_thing = {i: BY_NAME_COCO[n] for i, n in names.items() if n in BY_NAME_COCO}
                self.label_text = dict(names)
        finally:
            os.chdir(here)
        self.last_ms, self.passes = 0.0, 0
        self.name = {"open": "open vocabulary (YOLOE-26s)", "coco": "fixed classes (YOLO11n, COCO)"}.get(kind, kind)

    def knows(self, thing):
        return thing in set(self.label_thing.values())

    def _run(self, rgb):
        """Every box for every known object in one image: rows of x0, y0, x1, y1, score, class."""
        res = self.model.predict(rgb[:, :, ::-1], conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]      # Ultralytics takes BGR arrays
        b = res.boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 6))
        return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], axis=1)

    def detect_all(self, rgb, tiles=None, roi=None):
        """Every known object in the image: [{"thing", "box", "score", "label"}], best first.
        tiles: cut the frame into tiles as well (default: as the detector was made). roi=(x, y): look only at one
        tile of the model's input size round that pixel, at full size (for an object already being followed)."""
        t0 = time.perf_counter()
        H, W = rgb.shape[:2]
        size = self.imgsz
        if roi is not None:
            x = int(np.clip(roi[0] - size / 2, 0, max(0, W - size)))
            y = int(np.clip(roi[1] - size / 2, 0, max(0, H - size)))
            r = self._run(np.ascontiguousarray(rgb[y:y + size, x:x + size]))
            r[:, [0, 2]] += x
            r[:, [1, 3]] += y
            rows = [r]
        else:
            rows = [self._run(rgb)]
            if self.tiles if tiles is None else tiles:
                xs, ys = _starts(W, size), _starts(H, size)
                if len(xs) * len(ys) > 1:
                    for y in ys:
                        for x in xs:
                            r = self._run(np.ascontiguousarray(rgb[y:y + size, x:x + size]))
                            edge = (r[:, 0] < 2) & (x > 0) | (r[:, 1] < 2) & (y > 0) | (r[:, 2] > size - 2) & (x + size < W) | (r[:, 3] > size - 2) & (y + size < H)
                            r = r[~edge]                     # a box cut by a tile's side is whole in the next tile or in the full frame
                            r[:, [0, 2]] += x
                            r[:, [1, 3]] += y
                            rows.append(r)
        self.passes = len(rows)
        rows = _merge(np.concatenate(rows))
        self.last_ms = 1000 * (time.perf_counter() - t0)
        out = [dict(thing=self.label_thing[int(c)], box=(float(x0), float(y0), float(x1), float(y1)), score=float(s), label=self.label_text[int(c)])
               for x0, y0, x1, y1, s, c in rows if int(c) in self.label_thing]
        return sorted(out, key=lambda d: -d["score"])

    def detect(self, rgb, thing, tiles=None, roi=None):
        """The boxes for one object, best first."""
        return [d for d in self.detect_all(rgb, tiles, roi) if d["thing"] == thing]


BY_NAME_COCO = {t.coco: t.name for t in THINGS if t.coco}


def _starts(length, size, overlap=0.25):
    """Where tiles of `size` start along `length`, overlapping by at least `overlap` of a tile, the last one flush with the end."""
    if length <= size:
        return [0]
    n = int(np.ceil((length - size) / (size * (1 - overlap)))) + 1
    return [int(round(i * (length - size) / (n - 1))) for i in range(n)]


def _merge(rows, iou=0.5):
    """Drop a box that overlaps a better one of the same object (the same thing seen in the full frame and in a tile)."""
    keep = []
    for r in rows[np.argsort(-rows[:, 4])]:
        for k in keep:
            w = min(r[2], k[2]) - max(r[0], k[0])
            h = min(r[3], k[3]) - max(r[1], k[1])
            if w > 0 and h > 0:
                inter = w * h
                small = min((r[2] - r[0]) * (r[3] - r[1]), (k[2] - k[0]) * (k[3] - k[1]))
                union = (r[2] - r[0]) * (r[3] - r[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
                if inter / union > iou or inter / small > 0.8:
                    break
        else:
            keep.append(r)
    return np.array(keep).reshape(-1, 6)


def draw(rgb, found, path):
    """Save the image with its boxes drawn, for looking at."""
    import cv2
    img = np.ascontiguousarray(rgb[:, :, ::-1])
    for d in found:
        x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 230), 2)
        text = f"{d['thing']} {d['score']:.2f}" + (f"  {d['xyz'][0]:+.2f} {d['xyz'][1]:+.2f} {d['xyz'][2]:.2f} m" if "xyz" in d else "")
        cv2.putText(img, text, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    import argparse
    import cv2
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image")
    ap.add_argument("thing", nargs="?", default=None, help="one of: " + ", ".join(BY_NAME) + " (default: all)")
    ap.add_argument("--kind", default="open", choices=tuple(WEIGHTS))
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--show", default=None, help="write the picture with its boxes here")
    a = ap.parse_args()
    rgb = cv2.imread(a.image)[:, :, ::-1]
    det = Detector(a.kind, conf=a.conf, tiles=a.tiles)
    found = det.detect_all(rgb) if a.thing is None else det.detect(rgb, a.thing)
    found = det.detect_all(rgb) if a.thing is None else det.detect(rgb, a.thing)        # the second call's time is the one that counts: the first includes warming up
    for d in found:
        print(f"{d['thing']:8s} {d['score']:.2f}  box {[round(v) for v in d['box']]}  ({d['label']})")
    print(f"{len(found)} found in {det.last_ms:.0f} ms ({a.kind}, {'tiles' if a.tiles else 'whole frame'}, {rgb.shape[1]} x {rgb.shape[0]})")
    if a.show:
        draw(rgb, found, a.show)


if __name__ == "__main__":
    main()
