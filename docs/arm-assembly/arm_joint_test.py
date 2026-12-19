"""A slow powered test of the assembled, calibrated SO-101 arm: one joint at a time, a few degrees and back.

    python arm_joint_test.py --dry     read every servo and say what the test would do; nothing moves
    python arm_joint_test.py           hold the arm where it is, then move each joint in turn and bring it back

The joints are powered one at a time, base first, each at a low torque, and each is watched for moving on its own
before the next: the torque is cut within a few degrees if one does. With the arm holding its pose, each joint then goes
--deg degrees (default 8) towards the middle of its calibrated range, slowly, and returns. The torque is limited while
this runs and is turned off at the end, also if anything goes wrong; the arm then rests where it started.
Clamp the base and keep hands and objects clear of the arm.

SWITCH THE 12 V SUPPLY OFF AND ON AFTER EVERY CALIBRATION, before this or anything else powers the arm. Calibration
rewrites each servo's stored offset while it is powered, and until the servo restarts its own sense of position can be
a whole turn from the one it reports: it holds still when its torque comes on, then runs to its end stop on the first
goal it is given (seen on the gripper, 2026-12-11). The low-torque check here is what catches that.

Run it with the Python that has LeRobot and its Feetech support (version 0.7 or newer).
"""
import argparse
import sys
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

COUNTS_PER_DEG = 4096.0 / 360.0
SUPPLY_V = (10.5, 13.0)   # the 12 V servos' supply as the servos read it
TORQUE_LIMIT = 600        # of 1000, while the joints move
PROBE_LIMIT = 150         # of 1000, while each joint is first powered and checked
CREEP = 40                # counts (3.5 degrees): a joint moving this far on its own when first powered stops the test
CLOSE = 45                # counts (4 degrees): how near its goal a loaded joint must end
RUNAWAY = 170             # counts (15 degrees): further than this from where it should be stops the test
HOT_C = 60


def mag(v, bit):
    """Feetech load and current are sign and magnitude: drop the sign bit if the read left it in."""
    v = int(v)
    return abs(v) if v < 0 else v & ((1 << bit) - 1)


class Arm:
    def __init__(self, port, name):
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=name))
        self.cal = self.robot.calibration
        self.bus = self.robot.bus
        self.joints = list(self.bus.motors)

    def read(self, what):
        return {j: int(v) for j, v in self.bus.sync_read(what, normalize=False, num_retry=3).items()}

    def state(self):
        pos, volt, temp = self.read("Present_Position"), self.read("Present_Voltage"), self.read("Present_Temperature")
        return pos, {j: v / 10.0 for j, v in volt.items()}, temp

    def still(self, joint, ref, seconds, what):
        """Watch one joint; cut its torque at once and stop the test if it leaves `ref` by more than CREEP."""
        end = time.time() + seconds
        while time.time() < end:
            at = int(self.bus.read("Present_Position", joint, normalize=False, num_retry=2))
            if abs(at - ref) > CREEP:
                self.bus.disable_torque(joint)
                raise RuntimeError(f"{joint} moved {(at - ref) / COUNTS_PER_DEG:+.1f} degrees on its own {what}. "
                                   "If the arm was calibrated since the 12 V supply was last switched on, switch it off and on and run this again.")

    def ramp(self, joint, a, b, hold, seconds, log):
        """Move one joint's goal from a to b in small steps, watching every joint. Returns where it ended."""
        steps = max(2, int(seconds / 0.04))
        for k in range(1, steps + 1):
            goal = round(a + (b - a) * k / steps)
            self.bus.write("Goal_Position", joint, goal, normalize=False)
            time.sleep(0.04)
            pos = self.read("Present_Position")
            for j, at in pos.items():
                want = goal if j == joint else hold[j]
                if abs(at - want) > RUNAWAY:
                    raise RuntimeError(f"{j} is {abs(at - want) / COUNTS_PER_DEG:.0f} degrees from where it should be (at {at}, wanted {want})")
            log["volts"] = min(log["volts"], int(self.bus.read("Present_Voltage", joint, normalize=False)) / 10.0)
            log["load"] = max(log["load"], mag(self.bus.read("Present_Load", joint, normalize=False), 10))
            log["mA"] = max(log["mA"], mag(self.bus.read("Present_Current", joint, normalize=False), 15) * 6.5)
        time.sleep(0.5)
        return self.read("Present_Position")[joint]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm", help="the name the arm was calibrated under")
    ap.add_argument("--deg", type=float, default=8.0, help="how far each joint goes, degrees")
    ap.add_argument("--dry", action="store_true", help="read and report only")
    a = ap.parse_args()

    arm = Arm(a.port, a.id)
    if not arm.cal:
        print(f"No calibration for '{a.id}'. Run lerobot-calibrate first.")
        return 1
    bus, step = arm.bus, round(a.deg * COUNTS_PER_DEG)
    bus.connect()
    powered = False
    try:
        start, volts, temps = arm.state()
        plan, ok = {}, True
        print(f"{'joint':13s} {'now':>5s} {'range':>11s}  {'V':>5s} {'C':>3s}  test")
        for j in arm.joints:
            lo, hi = arm.cal[j].range_min, arm.cal[j].range_max
            side = 1 if start[j] <= (lo + hi) / 2 else -1
            goal = min(max(start[j] + side * step, lo + 10), hi - 10)
            plan[j] = goal
            notes = []
            if not lo - 60 <= start[j] <= hi + 60:
                notes.append("OUTSIDE ITS CALIBRATED RANGE")
            if not SUPPLY_V[0] <= volts[j] <= SUPPLY_V[1]:
                notes.append(f"SUPPLY NOT {SUPPLY_V[0]:g} TO {SUPPLY_V[1]:g} V")
            if temps[j] >= HOT_C:
                notes.append("HOT")
            ok &= not notes
            print(f"{j:13s} {start[j]:5d} {lo:5d}-{hi:<5d} {volts[j]:5.1f} {temps[j]:3d}  to {goal} and back ({(goal - start[j]) / COUNTS_PER_DEG:+.0f} deg)  {'; '.join(notes)}")
        if not ok:
            print("Not moving: see the notes above.")
            return 1
        if a.dry:
            print("Dry run: nothing moved, torque untouched.")
            return 0

        was_limit = arm.read("Torque_Limit")
        powered = True
        print()
        for j in arm.joints:                      # one at a time, gently: hold, take a goal, then the working torque
            bus.write("Acceleration", j, 20, normalize=False)
            bus.write("Torque_Limit", j, min(PROBE_LIMIT, was_limit[j]), normalize=False)
            bus.enable_torque(j)
            arm.still(j, start[j], 0.3, "when its torque came on")
            bus.write("Goal_Position", j, start[j], normalize=False)
            arm.still(j, start[j], 0.5, "when told to stay where it was")
            bus.write("Torque_Limit", j, min(TORQUE_LIMIT, was_limit[j]), normalize=False)
            arm.still(j, start[j], 0.3, "at the working torque")
            print(f"{j:13s} holding")
        held = arm.read("Present_Position")
        print(f"The arm holds its pose; no joint is more than {max(abs(held[j] - start[j]) for j in arm.joints)} counts from where it started.\n")

        results = {}
        for j in arm.joints:
            log = dict(volts=99.0, load=0, mA=0.0)
            out = arm.ramp(j, start[j], plan[j], start, 1.5, log)
            back = arm.ramp(j, plan[j], start[j], start, 1.5, log)
            good = abs(out - plan[j]) <= CLOSE and abs(back - start[j]) <= CLOSE
            results[j] = good
            print(f"{j:13s} out: asked {plan[j]}, reached {out} ({(out - plan[j]) / COUNTS_PER_DEG:+.1f} deg)   back: asked {start[j]}, reached {back} "
                  f"({(back - start[j]) / COUNTS_PER_DEG:+.1f} deg)   peak load {log['load'] / 10:.0f}%, {log['mA']:.0f} mA, lowest supply {log['volts']:.1f} V   "
                  f"{'ok' if good else 'NOT REACHED'}")
        _, volts, temps = arm.state()
        print(f"\nAfter: hottest servo {max(temps.values())} C, supply {min(volts.values()):.1f} to {max(volts.values()):.1f} V")
        print("PASS: every joint moved and came back." if all(results.values()) else "CHECK: " + ", ".join(j for j, g in results.items() if not g))
        return 0 if all(results.values()) else 1
    finally:
        if powered:
            try:
                bus.disable_torque()
                for j in arm.joints:
                    bus.write("Torque_Limit", j, was_limit[j], normalize=False)
                print("Torque off.")
            except Exception as e:                # say so loudly: the arm may still be holding
                print(f"COULD NOT TURN THE TORQUE OFF ({e}). Switch off the 12 V supply.")
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    sys.exit(main())
