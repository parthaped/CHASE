"""The real arm from perception-env: starts arm_server.py in lerobot-env and talks to it.

    from armlink import ArmLink
    with ArmLink() as arm:                 # opens the serial port; nothing is powered
        counts = arm.state()["pos"]        # {joint: servo counts}; with the torque off the arm can be moved by hand
        arm.on()                           # powers the joints one at a time, watched; raises if a joint moves on its own
        arm.goto({"shoulder_pan": 2100})   # returns when the arm is there, or raises if it holds (blocked) or times out
    # leaving the block switches the torque off: THE ARM DROPS if it is not resting

Close arm_panel.py first: only one program can hold the arm's serial port.
"""
import json
import os
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LEROBOT_PYTHON = os.environ.get("CHASE_LEROBOT_PYTHON", os.path.join(os.path.expanduser("~"), "lerobot-env", "Scripts", "python.exe"))


class ArmError(RuntimeError):
    pass


class ArmLink:
    def __init__(self, port="COM3", name="chase_arm", torque=500, speed=20.0):
        self.p = subprocess.Popen([LEROBOT_PYTHON, "-X", "utf8", os.path.join(HERE, "arm_server.py"), "--port", port, "--id", name,
                                   "--torque", str(torque), "--speed", str(speed)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self.noise = []
        threading.Thread(target=lambda: [self.noise.append(line) for line in self.p.stderr], daemon=True).start()
        first = self._read()
        if "error" in first:
            self.close()
            raise ArmError(first["error"])
        self.limits = {j: tuple(v) for j, v in first["limits"].items()}
        self.last = first

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            raise ArmError("the arm program stopped: " + "".join(self.noise[-5:]).strip())
        return json.loads(line)

    def ask(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        self.last = self._read()
        if "error" in self.last:
            raise ArmError(self.last["error"])
        return self.last

    def state(self):
        return self.ask(cmd="state")

    def on(self, timeout=15.0):
        self.ask(cmd="on")
        end = time.time() + timeout
        while time.time() < end:
            s = self.state()
            if s["mode"] == "on":
                return s
            if s["mode"] == "off" and not s["msg"].startswith("Torque off. The sliders"):
                raise ArmError(s["msg"])
            time.sleep(0.1)
        self.off()
        raise ArmError("the arm did not power on in time; torque switched off")

    def off(self):
        return self.ask(cmd="off")

    def hold(self):
        return self.ask(cmd="hold")

    def speed(self, deg_s):
        return self.ask(cmd="speed", deg_s=deg_s)

    def goto(self, counts, wait=True, close=35, timeout=20.0, grip_ok=True):
        """Send goals (servo counts). With wait: return once every named joint is within `close` counts (3 degrees) and
        still; raise if the arm reports it is holding (a joint was blocked), was switched off, or runs out of time.
        A gripper that stops short on an object is not an error."""
        s0 = self.ask(cmd="goto", counts={j: float(v) for j, v in counts.items()})
        if not wait:
            return s0
        end, before, still = time.time() + timeout, None, 0
        while time.time() < end:
            time.sleep(0.1)
            s = self.state()
            if s["mode"] != "on":
                raise ArmError("the torque went off while moving: " + s["msg"])
            if "could not follow" in s["msg"]:
                raise ArmError(s["msg"])
            there = all(abs(s["pos"][j] - s["target"][j]) <= close for j in counts if not (grip_ok and j == "gripper"))
            moved = max(abs(s["pos"][j] - before[j]) for j in s["pos"]) if before else 99
            before = s["pos"]
            still = still + 1 if moved <= 3 else 0
            if there and still >= 3:
                return s
        self.hold()
        raise ArmError("the arm did not reach its goal in time; it is holding where it is")

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write(json.dumps(dict(cmd="quit")) + "\n")
                self.p.stdin.flush()
                self.p.wait(timeout=6)
        except Exception:
            pass
        if self.p.poll() is None:
            self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
