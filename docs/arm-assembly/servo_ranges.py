"""Record again the travel of chosen joints of a calibrated SO-101 arm. The rest of the calibration is kept.

    python servo_ranges.py shoulder_lift gripper

For when a full calibration left one or two joints short: the middle pose is not asked for again, only the two end
stops of the joints named. The torque is turned off, so hold the arm. The new limits go into the servos and into
LeRobot's calibration file for the arm (--id, default chase_arm); the file as it was is copied beside it first.

Run it with the Python that has LeRobot and its Feetech support (version 0.7 or newer).
"""
import argparse
import shutil
import sys

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper")   # wrist_roll is a full turn: nothing to record
EDGE = 30             # counts: a limit this near 0 or 4095 means the reading went round the end of the scale
DEG = 360.0 / 4096.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("joints", nargs="+", choices=JOINTS)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="chase_arm", help="the name the arm was calibrated under")
    a = ap.parse_args()

    robot = SO101Follower(SO101FollowerConfig(port=a.port, id=a.id))
    cal = robot.calibration
    if not cal:
        print(f"No calibration file for '{a.id}' at {robot.calibration_fpath}. Run lerobot-calibrate first.")
        return 1
    bus = robot.bus
    bus.connect()
    try:
        bus.disable_torque()
        print("Saved now:")
        for j in a.joints:
            print(f"  {j:13s} {cal[j].range_min:4d} to {cal[j].range_max:4d}  ({(cal[j].range_max - cal[j].range_min) * DEG:.0f} degrees)")
        input(f"\nTorque is off: hold the arm. Press ENTER, then move {' and '.join(a.joints)} to BOTH end stops, then press ENTER again.")
        mins, maxes = bus.record_ranges_of_motion(list(a.joints))

        print("\nRecorded:")
        changed = False
        for j in a.joints:
            lo, hi = int(mins[j]), int(maxes[j])
            line = f"  {j:13s} {lo:4d} to {hi:4d}  ({(hi - lo) * DEG:.0f} degrees)"
            if lo <= EDGE or hi >= 4095 - EDGE:
                print(line + "  NOT SAVED: the reading went round the end of the scale; this joint needs the full calibration")
                continue
            print(line)
            cal[j].range_min, cal[j].range_max = lo, hi
            changed = True
        if not changed:
            print("Nothing saved.")
            return 1
        backup = robot.calibration_fpath.with_suffix(".before_ranges.json")
        shutil.copyfile(robot.calibration_fpath, backup)
        bus.write_calibration(cal)
        robot._save_calibration()
        print(f"Saved to the servos and to {robot.calibration_fpath}\n(the file as it was: {backup})")
        return 0
    finally:
        bus.disconnect()


if __name__ == "__main__":
    sys.exit(main())
