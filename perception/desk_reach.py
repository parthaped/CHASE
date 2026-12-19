"""The desk test: the camera sees a named object, and the real arm goes to it. No training: detection, depth, a
calibration, inverse kinematics.

Before this: desk_calibrate.py, with the camera and the arm's base where they still are. Close arm_panel.py.

    P=~/perception-env/Scripts/python
    $P perception/desk_reach.py bottle --look            # camera only: the box, the position in the arm's frame, whether the arm could reach. Nothing is powered.
    $P perception/desk_reach.py bottle --point           # the arm rises, then holds its jaw 60 mm above the object. You judge how far off it is.
    $P perception/desk_reach.py bottle --grasp           # it closes on the object, lifts it 60 mm, holds 3 s, sets it down, lets go
    $P perception/desk_reach.py "bring me the keys" --grasp       # a spoken-style request works too (command.py reads it)
    add  --trials 20                                     # repeat, asking after each try what happened; the table goes to docs/perception/results_desk.json

SAFETY, the arm's rules (docs/arm-assembly/arm_joint_test.py, arm_panel.py), all kept by the arm program this talks to:
    - SWITCH THE 12 V SUPPLY OFF AND ON AFTER EVERY ARM CALIBRATION before anything powers the arm.
    - Keep a hand on the 12 V switch. Esc or Q in the picture window, or Ctrl+C here, switches the torque off: THE ARM DROPS.
    - The joints are powered one at a time at a low torque and watched; if one moves on its own everything goes off.
    - The first move after power-on is made one joint at a time, slowly. Every move is speed limited (--speed, 20 deg/s)
      and torque limited (--torque, 400 of 1000), inside the calibrated ranges, and stops if a joint is blocked.
    - The jaw is never sent lower than 8 mm above the desk as the calibration found it, nor outside REACH_BOX.
    - Before each move toward an object the program shows where it will go and waits for ENTER (not with --yes).
Clamp the base. Keep hands, cables and the camera clear of the arm's sweep.

How an object is approached:
    standing things (bottle, cup)             from the side, jaws level, along the line from the arm's base through the object
    flat things (phone, keys, remote, wrench) from above, jaws pointing down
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
import command  # noqa: E402
import desk_calibrate  # noqa: E402
import locate  # noqa: E402
from arm_model import JOINTS  # noqa: E402
from objects import BY_NAME  # noqa: E402

REACH_BOX = dict(x=(0.10, 0.44), y=(-0.30, 0.30), z=(0.0, 0.30))       # where the grip point may be sent, arm frame, metres
CLEAR = 0.008                # the grip point stays this far above the desk
HOVER = 0.06                 # how far above the object the jaw holds in --point
FROM_SIDE = ("bottle", "cup")
READY = np.array([0.0, -0.6, 0.9, 0.5, 0.0])        # hand up and forward, clear of the desk (arm_model.ArmModel.rest)
OPEN, SHUT = 1.3, 0.0        # gripper, model radians


class Stop(Exception):
    pass


def plan(arm, start_q, waypoints, grasp, step=0.015):
    """Joint angles along straight lines through the waypoints (grip point, arm frame). Raises if any point cannot be reached."""
    out, q = [], np.array(start_q, float)
    p = arm.point(q)
    for target in waypoints:
        target = np.asarray(target, float)
        n = max(1, int(np.ceil(np.linalg.norm(target - p) / step)))
        for i in range(1, n + 1):
            q, e, er = arm.ik(p + (target - p) * i / n, q0=q, grasp=grasp)
            if e > 0.004 or er > 0.08:
                raise Stop(f"the arm cannot reach {np.round(p + (target - p) * i / n, 3)} with the jaw held for a grasp from the {grasp or 'any side'} (off by {1000 * e:.0f} mm)")
            out.append(q.copy())
        p = target
    return out


def inside(p, desk_z):
    b = REACH_BOX
    return b["x"][0] <= p[0] <= b["x"][1] and b["y"][0] <= p[1] <= b["y"][1] and max(b["z"][0], desk_z + CLEAR) <= p[2] <= b["z"][1]


class Bench:
    def __init__(self, a):
        import cv2
        from detect import Detector
        from oak import OakCamera
        self.cv2, self.a = cv2, a
        self.T, self.arm, self.cal = desk_calibrate.load(a.calibration)
        self.desk_z = float(self.cal["desk_z_m"])
        print(f"calibration of {self.cal['made']}: {self.cal['points']} points, {self.cal['left_over_mm']['rms']} mm rms left over, desk at z = {1000 * self.desk_z:.0f} mm")
        self.cam = OakCamera(extended=a.extended)
        self.det = Detector(a.detector, conf=a.conf)
        self.link = None

    def see(self, thing, frames=6):
        """The object in the arm's frame, from the median of a few frames: (xyz, box, score, picture) or None."""
        found, img = [], None
        for _ in range(frames):
            rgb, depth = self.cam.frame()
            hits = self.det.detect(rgb, thing.name)
            img = np.ascontiguousarray(rgb[:, :, ::-1])
            for h in hits:
                got = locate.locate(depth, h["box"], self.cam.K, thing.thick_m)
                if got is None:
                    continue
                p_cam, _ = got
                w, hgt = locate.box_size_m(h["box"], p_cam[2], self.cam.K)
                if 0.5 * thing.size_m[0] <= max(w, hgt) <= 1.5 * thing.size_m[1]:
                    found.append((locate.apply(self.T, p_cam), h["box"], h["score"]))
                    break
        if len(found) < max(2, frames // 2):
            return None, img
        p = np.median([f[0] for f in found], axis=0)
        spread = float(np.max(np.linalg.norm(np.array([f[0] for f in found]) - p, axis=1)))
        box, score = found[-1][1], float(np.mean([f[2] for f in found]))
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        self.cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 230), 2)
        self.cv2.putText(img, f"{thing.name} {score:.2f}  arm frame {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f} m", (10, 24), self.cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 230), 2, self.cv2.LINE_AA)
        return dict(p=p, box=box, score=score, spread_mm=1000 * spread, seen=len(found), of=frames), img

    def show(self, img, wait_ms=30):
        self.cv2.imshow("desk", img)
        key = self.cv2.waitKey(wait_ms) & 0xFF
        if key in (27, ord("q")):
            raise Stop("stopped from the window")
        return key

    # ---- the arm
    def power(self):
        from armlink import ArmLink
        a = self.a
        self.link = ArmLink(a.port, a.id, torque=a.torque, speed=min(a.speed, 12.0))
        print("Powering the joints one at a time ...")
        self.link.on()
        self.q = self.arm.to_rad(self.link.state()["pos"])
        self.home = self.q.copy()
        print("First move: one joint at a time to the ready pose, slowly.")
        for j in (1, 2, 3, 0, 4):                               # lift the hand before anything turns
            self.q[j] = READY[j]
            self.send(self.q)
        self.link.speed(a.speed)

    def send(self, q, grip=None):
        q6 = np.array(self.q, float)
        q6[:5] = np.asarray(q, float)[:5]
        if grip is not None:
            q6[5] = grip
        self.show(self.last_img, 1) if getattr(self, "last_img", None) is not None else None
        self.link.goto(self.arm.to_counts(q6))
        self.q = q6

    def follow(self, path, grip=None):
        for q in path:
            self.send(q, grip)

    def confirm(self, text):
        if self.a.yes:
            return
        if input(f"{text}  ENTER to go, anything else to skip: ").strip():
            raise Stop("skipped")

    def attempt(self, thing, mode):
        """One try at one object. Returns a dict for the table."""
        seen, img = self.see(thing)
        self.last_img = img
        self.show(img)
        if seen is None:
            return dict(result="not seen")
        p = seen["p"].copy()
        side = thing.name in FROM_SIDE
        grasp = "side" if side else "top"
        row = dict(seen_at_m=[round(float(v), 4) for v in p], score=round(seen["score"], 2), spread_mm=round(seen["spread_mm"], 1), grasp=grasp)
        print(f"{thing.name}: seen in {seen['seen']} of {seen['of']} frames at {np.round(p, 3)} m in the arm's frame (frames agree within {seen['spread_mm']:.0f} mm), score {seen['score']:.2f}")
        aim = p.copy()
        aim[2] = max(aim[2], self.desk_z + CLEAR + (0.02 if side else 0.0))
        if not inside(aim, self.desk_z):
            return dict(row, result="out of reach", why=f"outside the box the arm is allowed in {REACH_BOX}")
        out = np.array([aim[0], aim[1], 0.0]) / max(1e-6, np.hypot(aim[0], aim[1]))       # from the base through the object
        try:
            if mode == "look":
                for what, test in (("can_point", lambda: plan(self.arm, READY, [aim + [0, 0, HOVER]], None)),
                                   ("can_grasp", lambda: self.grasp_paths(aim, out, side, READY))):
                    try:
                        test()
                        row[what] = True
                    except Stop as e:
                        row[what] = False
                        row[what + "_why"] = str(e)
                row["from_base_m"] = round(float(np.hypot(aim[0], aim[1])), 3)
                if not row["can_grasp"]:
                    print(f"   the arm cannot grasp it there from the {grasp}: " + ("a standing object is taken from the side 0.33 to 0.42 m from the arm's base"
                                                                                 if side else "a flat object is taken from above 0.15 to 0.27 m from the arm's base"))
                return dict(row, result="seen")
            if self.link is None:
                self.power()
            if mode == "point":
                path = plan(self.arm, self.q, [aim + [0, 0, HOVER + 0.04], aim + [0, 0, HOVER]], None)
                self.confirm(f"Hold the jaw {1000 * HOVER:.0f} mm above the {thing.name}?")
                self.follow(path)
                row["grip_point_sent_to_m"] = [round(float(v), 4) for v in self.arm.point(self.q)]
                row["result"] = "pointed"
            else:
                path_in, path_up, path_down, path_out = self.grasp_paths(aim, out, side, self.q)
                self.confirm(f"Grasp the {thing.name} from the {grasp}?")
                self.send(self.q, OPEN)
                self.follow(path_in)
                self.send(self.q, SHUT)
                time.sleep(0.6)
                self.follow(path_up)
                time.sleep(3.0)
                self.follow(path_down)
                self.send(self.q, OPEN)
                self.follow(path_out)
                row["result"] = "grasp done"
            self.follow(plan(self.arm, self.q, [self.arm.point(READY)], None))
        except Stop as e:
            return dict(row, result="not done", why=str(e))
        return row

    def grasp_paths(self, aim, out, side, start_q):
        """The four legs of a grasp as joint paths: in, up 60 mm, back down, out. Raises Stop if any point is out of reach."""
        grasp = "side" if side else "top"
        if side:
            pre = [aim - 0.09 * out + [0, 0, 0.05], aim - 0.08 * out, aim]         # high and short of it, down behind it, then in level
        else:
            pre = [aim + [0, 0, 0.09], aim + [0, 0, 0.012]]                        # above it, then down onto it
        path_in = plan(self.arm, start_q, pre, grasp)
        path_up = plan(self.arm, path_in[-1], [aim + [0, 0, 0.06]], grasp)
        path_down = plan(self.arm, path_up[-1], [pre[-1]], grasp)
        path_out = plan(self.arm, path_down[-1], [pre[0]], grasp)
        return path_in, path_up, path_down, path_out

    def close(self):
        try:
            if self.link is not None and self.link.last.get("mode") == "on":
                print("Returning to where the arm started, then torque off.")
                try:
                    for j in (0, 4, 3, 2, 1):
                        self.q[j] = self.home[j]
                        self.send(self.q)
                except Exception as e:
                    print("   could not return:", e)
        finally:
            if self.link is not None:
                self.link.close()
            self.cam.close()
            self.cv2.destroyAllWindows()


ASK = {"point": "How far is the jaw's middle from the point 60 mm above the object's middle, in mm (a number), or m = missed by more than 50: ",
       "grasp": "What happened?  l = lifted and held, d = lifted then dropped, t = touched but not lifted, m = missed: "}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("request", help="an object's name (" + ", ".join(BY_NAME) + ") or a spoken-style request")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--look", action="store_true")
    g.add_argument("--point", action="store_true")
    g.add_argument("--grasp", action="store_true")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--yes", action="store_true", help="do not wait for ENTER before each move")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm")
    ap.add_argument("--torque", type=int, default=400)
    ap.add_argument("--speed", type=float, default=20.0)
    ap.add_argument("--detector", default="open", choices=("open", "coco"))
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--calibration", default=desk_calibrate.OUT)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "perception", "results_desk.json"))
    a = ap.parse_args()
    name = a.request if a.request in BY_NAME else command.parse(a.request).thing
    if name is None:
        print(f"No object I know in {a.request!r}. Objects: {', '.join(BY_NAME)}")
        return 1
    thing, mode = BY_NAME[name], "look" if a.look else "point" if a.point else "grasp"
    bench, rows = Bench(a), []
    try:
        for k in range(a.trials):
            if a.trials > 1 and mode != "look":
                input(f"\nTry {k + 1} of {a.trials}: put the {thing.name} somewhere in reach, take your hand away, ENTER: ")
            row = bench.attempt(thing, mode)
            if mode != "look" and row["result"] in ("pointed", "grasp done"):
                row["judged"] = input(ASK[mode]).strip()
            row.update(thing=thing.name, mode=mode, n=k + 1)
            rows.append(row)
            print(json.dumps(row))
            if mode == "look" and a.trials == 1:
                print("Q or Esc in the window to close.")
                while True:
                    seen, img = bench.see(thing, frames=2)
                    bench.show(img, 60)
    except (Stop, KeyboardInterrupt) as e:
        print("Stopped:", e)
    finally:
        bench.close()
    if rows and mode != "look":
        old = []
        if os.path.exists(a.out):
            with open(a.out, encoding="utf-8") as f:
                old = json.load(f).get("tries", [])
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(what="perception/desk_reach.py: the real arm sent to objects the real camera sees; 'judged' is a person's reading",
                           calibration=dict(made=bench.cal["made"], left_over_mm=bench.cal["left_over_mm"]["rms"]),
                           tries=old + [dict(r, date=time.strftime("%Y-%m-%d %H:%M"), detector=a.detector) for r in rows]), f, indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
