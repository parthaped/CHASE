"""The real SO-101 arm behind a pipe, so a program in another Python environment can read and move it.

The camera, the detector and the arm's geometry live in perception-env; LeRobot and its Feetech support live in
lerobot-env. This file runs in lerobot-env and is started by armlink.py (ArmLink), which talks to it in JSON lines over
its standard input and output. It is docs/arm-assembly/arm_panel.py's control loop (ArmCore) without the window, so
every rule of the panel holds here too:

    nothing is powered until "on" is asked for; the joints are then powered one at a time at a low torque and watched,
    and everything is switched off if one moves on its own
    while powered, each joint follows its goal no faster than the speed limit, inside its calibrated range
    a joint that cannot follow (blocked) makes the arm hold where it is; a servo at 70 C switches the torque off
    the torque is switched off when this program ends, when its input closes (the other program died), and on "off"

SWITCH THE 12 V SUPPLY OFF AND ON AFTER EVERY CALIBRATION before powering the arm (see arm_joint_test.py for why).
If this program is killed while the arm is powered, the servos keep holding: switch off the 12 V supply.

    requests, one JSON object a line           reply to each: {"mode", "msg", "pos": {joint: counts}, "target", "stat", "limits"}
    {"cmd": "state"}
    {"cmd": "on"} / {"cmd": "off"} / {"cmd": "hold"} / {"cmd": "home"}
    {"cmd": "goto", "counts": {joint: counts, ...}}        only while on; joints not named keep their goal
    {"cmd": "speed", "deg_s": 20}                          5 to 60
    {"cmd": "quit"}

Only one program can hold the arm's serial port: close arm_panel.py before starting this.

    ~/lerobot-env/Scripts/python perception/arm_server.py --port COM3 --id chase_arm      # then type {"cmd": "state"}
"""
import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "docs", "arm-assembly")))
import arm_panel as panel  # noqa: E402


def state(core, limits):
    return dict(mode=core.mode, msg=core.msg, pos={j: int(v) for j, v in core.pos.items()}, target={j: float(v) for j, v in core.target.items()},
                stat=core.stat, limits=limits, speed=core.speed)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm", help="the name the arm was calibrated under")
    ap.add_argument("--torque", type=int, default=500, help="working torque limit, of 1000")
    ap.add_argument("--speed", type=float, default=20.0, help="speed limit, degrees a second")
    a = ap.parse_args()
    out = sys.stdout
    sys.stdout = sys.stderr                              # anything a library prints must not land among the replies

    def say(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    arm = panel.RealArm(a.port, a.id)
    if not arm.calibration:
        say(dict(error=f"No calibration for '{a.id}' at {arm.file}. Run lerobot-calibrate first."))
        return 1
    try:
        arm.open()
    except Exception as e:
        say(dict(error=f"Could not open the arm on {a.port} ({type(e).__name__}: {e}). Is arm_panel.py or another program using the port?"))
        return 1
    limits = {j: [int(lo), int(hi)] for j, (lo, hi) in arm.limits().items()}
    # One bad reading on the serial line must not drop the arm: in the second real run (2026-12-20) the shoulder lift read
    # 130 C once between readings of 34 C, and arm_panel.py switched the torque off with the hand over the box. A servo
    # cannot warm 20 C between two readings a fraction of a second apart, so such a jump is read again, twice, and the
    # coolest of the three is taken. A servo that really is hot reads hot three times and is still switched off.
    raw_get, last_temp = arm.get, {}

    def get(j, reg):
        v = raw_get(j, reg)
        if reg == "Present_Temperature":
            if j in last_temp and v - last_temp[j] > 20:
                v = min(v, raw_get(j, reg), raw_get(j, reg))
            last_temp[j] = v
        return v

    arm.get = get
    core = panel.ArmCore(arm, arm.limits(), panel.clamp(a.torque, 100, 1000))
    core.speed = panel.clamp(a.speed, 5.0, 60.0)
    worker = threading.Thread(target=core.run, daemon=True)
    worker.start()
    time.sleep(0.3)
    say(dict(ready=True, **state(core, limits)))
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd in ("on", "off", "hold", "home"):
                    core.command(cmd)
                elif cmd == "goto":
                    if core.mode != "on":
                        say(dict(error="The arm is not powered: ask for \"on\" first.", **state(core, limits)))
                        continue
                    for j, v in req["counts"].items():
                        core.target[j] = core.inside(j, float(v))
                elif cmd == "speed":
                    core.speed = panel.clamp(float(req["deg_s"]), 5.0, 60.0)
                elif cmd == "quit":
                    break
                elif cmd != "state":
                    say(dict(error=f"unknown request {cmd!r}", **state(core, limits)))
                    continue
                say(state(core, limits))
            except Exception as e:                       # a bad line must not leave the arm powered with nobody listening
                say(dict(error=f"{type(e).__name__}: {e}", **state(core, limits)))
    finally:
        core.command("off")
        end = time.time() + 2.0
        while core.mode != "off" and time.time() < end:
            time.sleep(0.05)
        core.alive = False
        worker.join(timeout=2.0)
        if core.mode != "off":
            core._off("")
        arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
