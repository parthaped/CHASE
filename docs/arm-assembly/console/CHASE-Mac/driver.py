"""Mac launcher for Partha's CHASE SO-101 panel.
Source: https://github.com/parthaped/CHASE/blob/305bc8721e55d092c689966e2caa544449a8930d/docs/arm-assembly/arm_panel.py
Console adaptation: verified in-memory LeRobot calibration, Mac USB port, dry run,
read-only preflight, stricter start checks, initial slider speed 5 deg/s.
No calibration or ID writes. Open without flags for live monitoring. --dry checks the current pose once.
Support the arm, clear its path and cycle 12 V after calibration before powering.
"""
from pathlib import Path
from dataclasses import asdict
import json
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
OUTSIDE = 0              # counts: a joint further than this outside its range is not powered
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
        self.mode, self.msg = "off", "Torque off."
        self.pos, self.cmd, self.target, self.home, self.was = {}, {}, {}, {}, {}
        self.stat = {j: dict(load=0.0, temp=0, volts=0.0) for j in self.joints}
        self.speed = 5.0         # degrees a second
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

    def _status(self, j):
        s = self.stat[j]
        s["volts"] = self.io.get(j, "Present_Voltage") / 10.0
        s["temp"] = self.io.get(j, "Present_Temperature")
        self.temperature_sample(j,s["temp"])
        if self.mode=="fault":return
        v = self.io.get(j, "Present_Load")
        s["load"] = (abs(v) if v < 0 else v & 1023) / 10.0

    def temperature_sample(self,j,temp):
        if self.mode == "on" and (temp >= TOO_HOT_C or temp <= 0):
            self._off(f"{j} temperature reading {temp} C • Torque off")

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

    def blockers(self):
        pos=self.pos
        return [f"{j} {pos[j]} (range {self.lo[j]}–{self.hi[j]})" for j in self.joints
                if j in pos and not self.lo[j]<=pos[j]<=self.hi[j]]

    def _power_on(self):
        try:
            verify(self.io, verbose=False)
        except Exception as e:
            self.msg = f"Power blocked. {e}"
            return
        pos = self.pos = self.io.positions()
        out = [j for j in self.joints if not self.lo[j] - OUTSIDE <= pos[j] <= self.hi[j] + OUTSIDE]
        if out:
            self.msg = f"Not powered: {', '.join(out)} is outside its calibrated range. Move it inside by hand and try again."
            return
        if self.stop_now.is_set(): return
        self.mode = "starting"
        self.was = {j: self.io.get(j, "Torque_Limit") for j in self.joints}
        for j in self.joints:
            current=self.io.positions()
            if self.stop_now.is_set() or any(not self.lo[k]<=current[k]<=self.hi[k] or abs(current[k]-pos[k])>CREEP for k in self.joints):
                self._off("Startup canceled. Support the arm and check its position.")
                return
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
        self.mode, self.msg = "on", "Torque on. Hold a direction to move."

    def _off(self, msg, quiet=False):
        if self.mode=="off" and not self.was:
            self.msg=msg
            self.stop_now.clear()
            return
        try:
            self.io.torque(False)
            if any(self.io.get(j,"Torque_Enable") for j in self.joints): raise RuntimeError("Torque still enabled")
            for j, v in self.was.items():
                self.io.put(j, "Torque_Limit", v)
            self.was={}
        except Exception as e:
            self.mode="fault"
            if not quiet:
                msg = f"COULD NOT SWITCH THE TORQUE OFF ({e}). Switch off the 12 V supply."
            self.msg=msg
            return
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


ORDER = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
BASE = Path(__file__).resolve().parent.parent

def verify(arm,verbose=True,monitor=False):
    if (BASE/"chase_calibration.pending").exists():
        raise RuntimeError("Unfinished calibration detected. Do not power the motors.")
    live=arm.bus.read_calibration()
    data={k:asdict(v) for k,v in live.items()}
    if set(data)!=set(ORDER):
        raise RuntimeError("Expected all six SO-101 follower joints.")
    for i,j in enumerate(ORDER,1):
        c=live[j]
        if c.id!=i or c.drive_mode!=0 or not 0<=c.range_min<c.range_max<=4095 or c.range_max-c.range_min<100:
            raise RuntimeError(f"Unexpected profile for {j}.")
    candidates=[BASE/"chase_calibration.json",arm.file,*sorted(BASE.glob("chase_before_*.json"),reverse=True)]
    match=None
    for path in candidates:
        if not path.is_file(): continue
        try:
            if json.loads(path.read_text())==data:
                match=path
                break
        except (OSError,ValueError):
            continue
    if not match:
        raise RuntimeError("No saved calibration matches the six live offsets and limits. Do not power or recalibrate yet.")
    if not verbose and arm.calibration!=live:
        raise RuntimeError("Calibration changed since opening. Close the panel.")
    if verbose: print("Calibration matches:", match.name,flush=True)
    problems=[]
    pos=arm.positions()
    for j in ORDER:
        c=live[j]
        volts=arm.get(j,"Present_Voltage")/10
        temp=arm.get(j,"Present_Temperature")
        torque=arm.get(j,"Torque_Enable")
        status=arm.get(j,"Status")
        if verbose: print(f"{j:15} {pos[j]:4}  [{c.range_min:4}, {c.range_max:4}]  {volts:.1f} V  {temp} C  torque={torque}  status={status}")
        if torque or status or not 10.5<=volts<=13 or not 0<temp<60:
            problems.append(f"{j} check torque, status, voltage or temperature")
        if not monitor and not c.range_min<=pos[j]<=c.range_max:
            problems.append(f"{j} outside stored range")
    if problems: raise RuntimeError(" / ".join(problems))
    arm.calibration={j:live[j] for j in ORDER}

