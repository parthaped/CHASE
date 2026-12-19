"""A control window for the assembled, calibrated SO-101 arm: one slider a joint, on this computer, over the USB cable.

    python arm_panel.py                 open the window (COM3, calibration 'chase_arm'); nothing is powered yet
    python arm_panel.py --torque 400    a lower working torque limit (of 1000; default 600)

The window opens with the torque off and the sliders following the arm. "Power on" powers the joints one at a time,
base first, each at a low torque, and watches each for moving on its own; if one does, everything is switched off.
With the arm holding, a slider sets where its joint should go and the joint follows no faster than the speed set.

    Hold here              every joint stays where it is now
    Return to start pose   back to the pose the arm was in when it was powered on, at the speed set
    STOP                   torque off at once (also the Esc key and the space bar). THE ARM DROPS if it is not resting.

SWITCH THE 12 V SUPPLY OFF AND ON AFTER EVERY CALIBRATION before powering the arm (see arm_joint_test.py for why).
If this program is killed while the arm is powered, the servos keep holding: switch off the 12 V supply.
While the torque is off the program only reads the arm: on these servos writing a goal switches the torque on by itself.

Angles are degrees from the middle of each joint's calibrated range; the gripper is percent open.
Run it with the Python that has LeRobot and its Feetech support (version 0.7 or newer).
"""
import argparse
import queue
import sys
import threading
import time

COUNTS_PER_DEG = 4096.0 / 360.0
RATE = 25.0               # control cycles a second
PROBE_LIMIT = 150         # of 1000: torque while a joint is first powered and checked
CREEP = 40                # counts (3.5 degrees): a joint moving this far on its own at power-on switches everything off
EDGE = 8                  # counts kept clear of each calibrated limit
OUTSIDE = 30              # counts: a joint further than this outside its range is not powered
FOLLOW = 300              # counts (26 degrees): a joint this far from its goal for LAG_S seconds makes the arm hold
LAG_S = 0.6
ACCEL = 50                # the servos' own acceleration limit while streaming goals
HOT_C, TOO_HOT_C = 60, 70
POWER_CYCLE = "If the arm was calibrated since the 12 V supply was last switched on, switch the supply off and on, then try again."


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class ArmCore:
    """The arm's control loop, with no window: runs in its own thread, takes commands, publishes what it reads."""

    def __init__(self, io, limits, torque=600):
        self.io, self.torque = io, torque
        self.joints = list(limits)
        self.lo = {j: limits[j][0] for j in self.joints}
        self.hi = {j: limits[j][1] for j in self.joints}
        self.mode, self.msg = "off", "Torque off. The sliders follow the arm."
        self.pos, self.cmd, self.target, self.home, self.was = {}, {}, {}, {}, {}
        self.stat = {j: dict(load=0.0, temp=0, volts=0.0) for j in self.joints}
        self.speed = 30.0         # degrees a second
        self.sync = 0             # goes up whenever the core, not the user, moves the targets
        self.alive, self.q, self.stop_now = True, queue.Queue(), threading.Event()

    # ---- units
    def shown(self, j, raw):
        """A raw position as the window shows it: percent open for the gripper, else degrees from mid-range."""
        if j == "gripper":
            return 100.0 * (raw - self.lo[j]) / (self.hi[j] - self.lo[j])
        return (raw - (self.lo[j] + self.hi[j]) / 2.0) / COUNTS_PER_DEG

    def raw(self, j, value):
        if j == "gripper":
            return self.lo[j] + value / 100.0 * (self.hi[j] - self.lo[j])
        return (self.lo[j] + self.hi[j]) / 2.0 + value * COUNTS_PER_DEG

    def span(self, j):
        return self.shown(j, self.lo[j] + EDGE), self.shown(j, self.hi[j] - EDGE)

    def inside(self, j, raw):
        return clamp(raw, self.lo[j] + EDGE, self.hi[j] - EDGE)

    # ---- from the window
    def command(self, what):
        if what == "off":
            self.stop_now.set()
        self.q.put(what)

    def set_target(self, j, value):
        if self.mode == "on":
            self.target[j] = self.inside(j, self.raw(j, value))

    # ---- the loop
    def run(self):
        dt, k, bad = 1.0 / RATE, 0, 0
        lag = {j: 0.0 for j in self.joints}
        while self.alive:
            t0 = time.time()
            try:
                while not self.q.empty():
                    self._do(self.q.get_nowait())
                pos = self.pos = self.io.positions()
                if self.mode == "on":
                    self._drive(pos, dt, lag)
                else:
                    self.target = dict(pos)
                self._status(self.joints[k % len(self.joints)])
                k, bad = k + 1, 0
            except Exception as e:                                    # a lost packet now and then is normal; five in a row is not
                bad += 1
                if bad >= 5:
                    self._off(f"Lost contact with the arm ({type(e).__name__}: {e}). Check the USB cable and the 12 V supply.", quiet=True)
                    bad = 0
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def _do(self, what):
        if what == "on" and self.mode == "off":
            self.stop_now.clear()
            self._power_on()
        elif what == "off":
            self._off("Torque off. The sliders follow the arm.")
        elif what == "hold" and self.mode == "on":
            self._hold("Holding where it is.")
        elif what == "home" and self.mode == "on":
            self.target = dict(self.home)
            self.sync += 1
            self.msg = "Returning to the pose it was powered on in."

    def _drive(self, pos, dt, lag):
        step = self.speed * COUNTS_PER_DEG * dt
        for j in self.joints:
            self.cmd[j] += clamp(self.inside(j, self.target[j]) - self.cmd[j], -step, step)
        self.io.goals({j: round(v) for j, v in self.cmd.items()})
        for j in self.joints:
            if j == "gripper":                                        # a gripper closed on something is meant to stop short
                continue
            lag[j] = lag[j] + dt if abs(pos[j] - self.cmd[j]) > FOLLOW else 0.0
            if lag[j] > LAG_S:
                lag[j] = 0.0
                self._hold(f"{j} could not follow (blocked or overloaded), so the arm is holding where it is.")

    def _status(self, j):
        s = self.stat[j]
        s["volts"] = self.io.get(j, "Present_Voltage") / 10.0
        s["temp"] = self.io.get(j, "Present_Temperature")
        v = self.io.get(j, "Present_Load")
        s["load"] = (abs(v) if v < 0 else v & 1023) / 10.0
        if self.mode == "on" and s["temp"] >= TOO_HOT_C:
            self._off(f"{j} reached {s['temp']} C, so the torque was switched off. Let it cool.")

    def _hold(self, msg):
        self.target = {j: self.inside(j, self.pos[j]) for j in self.joints}
        self.cmd = dict(self.target)
        self.sync += 1
        self.msg = msg

    def _still(self, j, ref, seconds):
        """Watch joint j for `seconds`. False if it left `ref` by more than CREEP, or STOP was pressed."""
        end = time.time() + seconds
        while time.time() < end:
            self.pos = self.io.positions()
            if self.stop_now.is_set() or abs(self.pos[j] - ref) > CREEP:
                return False
        return True

    def _power_on(self):
        pos = self.pos = self.io.positions()
        out = [j for j in self.joints if not self.lo[j] - OUTSIDE <= pos[j] <= self.hi[j] + OUTSIDE]
        if out:
            self.msg = f"Not powered: {', '.join(out)} is outside its calibrated range. Move it inside by hand and try again."
            return
        self.mode = "starting"
        self.was = {j: self.io.get(j, "Torque_Limit") for j in self.joints}
        for j in self.joints:
            self.msg = f"Starting: {j} ..."
            self.io.put(j, "Acceleration", ACCEL)
            self.io.put(j, "Torque_Limit", min(PROBE_LIMIT, self.was[j]))
            self.io.torque(True, j)
            for seconds, act in ((0.3, None), (0.5, "goal"), (0.3, "torque")):
                if act == "goal":
                    self.io.put(j, "Goal_Position", round(self.inside(j, pos[j])))
                elif act == "torque":
                    self.io.put(j, "Torque_Limit", min(self.torque, self.was[j]))
                if not self._still(j, pos[j], seconds):
                    stopped = self.stop_now.is_set()
                    self._off("Stopped while starting. Torque off." if stopped else
                              f"{j} moved on its own while being powered, so everything was switched off. {POWER_CYCLE}")
                    return
        self.cmd = {j: float(self.inside(j, pos[j])) for j in self.joints}
        self.target, self.home = dict(self.cmd), dict(self.cmd)
        self.sync += 1
        self.mode, self.msg = "on", "Torque on. Drag a slider to move a joint."

    def _off(self, msg, quiet=False):
        try:
            self.io.torque(False)
            for j, v in self.was.items():
                self.io.put(j, "Torque_Limit", v)
        except Exception as e:
            if not quiet:
                msg = f"COULD NOT SWITCH THE TORQUE OFF ({e}). Switch off the 12 V supply."
        self.mode, self.msg = "off", msg
        self.stop_now.clear()


class RealArm:
    """The arm through LeRobot: raw positions, no normalising."""

    def __init__(self, port, name):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(port=port, id=name))
        self.bus, self.calibration, self.file = robot.bus, robot.calibration, robot.calibration_fpath

    def limits(self):
        return {j: (c.range_min, c.range_max) for j, c in self.calibration.items()}

    def open(self):
        self.bus.connect()

    def close(self):
        self.bus.disconnect(disable_torque=False)

    def positions(self):
        return {j: int(v) for j, v in self.bus.sync_read("Present_Position", normalize=False, num_retry=2).items()}

    def get(self, j, reg):
        return int(self.bus.read(reg, j, normalize=False, num_retry=2))

    def put(self, j, reg, value):
        self.bus.write(reg, j, int(value), normalize=False, num_retry=2)

    def goals(self, goals):
        """A goal write switches a servo's torque ON by itself (seen 2026-12-11): only ever called while the arm is on."""
        self.bus.sync_write("Goal_Position", goals, normalize=False)

    def torque(self, on, j=None):
        (self.bus.enable_torque if on else self.bus.disable_torque)(j)


class Panel:
    """The window. It only reads the core's published state and sends it commands."""

    def __init__(self, root, core, title):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.root, self.core = tk, root, core
        self.seen_sync, self.setting = -1, False
        root.title(title)
        root.resizable(False, False)
        k = root.winfo_fpixels("1i") / 96.0                 # lengths in pixels grow with the display's scaling, as the text does
        px = lambda n: round(n * k)
        pad = dict(padx=px(8), pady=px(3))

        self.state = tk.Label(root, text="", font=("Segoe UI", 15, "bold"), anchor="w")
        self.state.grid(row=0, column=0, columnspan=6, sticky="we", padx=px(10), pady=(px(10), 0))
        self.msg = tk.Label(root, text="", font=("Segoe UI", 10), anchor="w", justify="left", wraplength=px(760))
        self.msg.grid(row=1, column=0, columnspan=6, sticky="we", padx=px(10), pady=(0, px(8)))

        for c, head in enumerate(("Joint", "Target", "", "Now", "Load", "Temp")):
            tk.Label(root, text=head, font=("Segoe UI", 9, "bold"), fg="#555").grid(row=2, column=c, sticky="w" if c < 3 else "e", **pad)
        self.scale, self.want, self.now, self.load, self.temp = {}, {}, {}, {}, {}
        for r, j in enumerate(core.joints, start=3):
            lo, hi = core.span(j)
            tk.Label(root, text=j.replace("_", " "), font=("Segoe UI", 11)).grid(row=r, column=0, sticky="w", **pad)
            self.want[j] = tk.Label(root, text="", width=8, font=("Consolas", 11), anchor="e")
            self.want[j].grid(row=r, column=1, **pad)
            self.scale[j] = ttk.Scale(root, from_=lo, to=hi, length=px(430), command=lambda v, j=j: self.dragged(j, float(v)))
            self.scale[j].grid(row=r, column=2, **pad)
            for store, c, w in ((self.now, 3, 8), (self.load, 4, 6), (self.temp, 5, 6)):
                store[j] = tk.Label(root, text="", width=w, font=("Consolas", 11), anchor="e")
                store[j].grid(row=r, column=c, **pad)

        r = 3 + len(core.joints)
        bar = tk.Frame(root)
        bar.grid(row=r, column=0, columnspan=6, sticky="we", padx=px(10), pady=(px(12), px(4)))
        tk.Label(bar, text="Speed limit", font=("Segoe UI", 10)).pack(side="left")
        self.speed = ttk.Scale(bar, from_=5, to=90, length=px(200), command=self.speed_set)
        self.speed.set(core.speed)
        self.speed.pack(side="left", padx=px(8))
        self.speed_text = tk.Label(bar, text="", font=("Consolas", 10), width=10, anchor="w")
        self.speed_text.pack(side="left")
        self.supply = tk.Label(bar, text="", font=("Consolas", 10), anchor="e")
        self.supply.pack(side="right")

        keys = tk.Frame(root)
        keys.grid(row=r + 1, column=0, columnspan=6, sticky="we", padx=px(10), pady=(px(4), px(12)))
        self.b_on = tk.Button(keys, text="Power on", width=14, font=("Segoe UI", 11), command=lambda: core.command("on"))
        self.b_hold = tk.Button(keys, text="Hold here", width=14, font=("Segoe UI", 11), command=lambda: core.command("hold"))
        self.b_home = tk.Button(keys, text="Return to start pose", width=20, font=("Segoe UI", 11), command=lambda: core.command("home"))
        self.b_stop = tk.Button(keys, text="STOP  (torque off)", width=20, font=("Segoe UI", 11, "bold"), bg="#c62828", fg="white",
                                activebackground="#8e0000", activeforeground="white", command=self.stop)
        for b in (self.b_on, self.b_hold, self.b_home):
            b.pack(side="left", padx=(0, px(8)))
        self.b_stop.pack(side="right")
        root.bind("<Escape>", lambda e: self.stop())
        root.bind("<space>", lambda e: self.stop())
        self.speed_set(core.speed)
        self.tick()

    def stop(self):
        self.core.command("off")

    def speed_set(self, v):
        self.core.speed = float(v)
        if hasattr(self, "speed_text"):
            self.speed_text.config(text=f"{float(v):.0f} deg/s")

    def dragged(self, j, value):
        if not self.setting:
            self.core.set_target(j, value)

    def text(self, j, raw):
        return f"{self.core.shown(j, raw):.0f} %" if j == "gripper" else f"{self.core.shown(j, raw):+.1f}"

    def tick(self):
        c = self.core
        on = c.mode == "on"
        self.state.config(text={"off": "Torque OFF", "starting": "Starting ...", "on": "Torque ON"}[c.mode],
                          fg={"off": "#444", "starting": "#b26a00", "on": "#1b7f3b"}[c.mode])
        self.msg.config(text=c.msg)
        follow = not on or c.sync != self.seen_sync          # off: sliders show the arm; on: only when the core moved the targets
        self.seen_sync = c.sync
        hot, volts = 0, []
        for j in c.joints:
            if j not in c.pos or j not in c.target:
                continue
            if follow:
                self.setting = True
                self.scale[j].set(c.shown(j, c.target[j]))
                self.setting = False
            self.want[j].config(text=self.text(j, c.target[j]) if on else "")
            self.now[j].config(text=self.text(j, c.pos[j]))
            s = c.stat[j]
            self.load[j].config(text=f"{s['load']:.0f} %")
            self.temp[j].config(text=f"{s['temp']} C", fg="#c62828" if s["temp"] >= HOT_C else "black")
            hot = max(hot, s["temp"])
            if s["volts"]:
                volts.append(s["volts"])
        if volts:
            self.supply.config(text=f"supply {min(volts):.1f} V   hottest {hot} C", fg="#c62828" if min(volts) < 10.5 or hot >= HOT_C else "#555")
        self.b_on.config(state="normal" if c.mode == "off" else "disabled")
        for b in (self.b_hold, self.b_home):
            b.config(state="normal" if on else "disabled")
        self.root.after(100, self.tick)


def sharp():
    """On Windows, tell the system this window scales itself, so its text is not blurred on a scaled display."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm", help="the name the arm was calibrated under")
    ap.add_argument("--torque", type=int, default=600, help="working torque limit, of 1000")
    a = ap.parse_args()

    import tkinter as tk
    from tkinter import messagebox
    arm = RealArm(a.port, a.id)
    if not arm.calibration:
        print(f"No calibration for '{a.id}' at {arm.file}. Run lerobot-calibrate first.")
        return 1
    arm.open()
    core = ArmCore(arm, arm.limits(), clamp(a.torque, 100, 1000))
    worker = threading.Thread(target=core.run, daemon=True)
    worker.start()
    sharp()
    root = tk.Tk()
    Panel(root, core, f"CHASE arm  |  {a.port}  |  {a.id}")

    def close():
        if core.mode != "off" and not messagebox.askokcancel("Close", "The torque will be switched off. The arm drops if it is not resting. Close?"):
            return
        core.command("off")
        end = time.time() + 2.0
        while core.mode != "off" and time.time() < end:
            time.sleep(0.05)
        core.alive = False
        worker.join(timeout=2.0)
        if core.mode != "off":                                # the loop did not get to it: do it here
            core._off("")
        arm.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
