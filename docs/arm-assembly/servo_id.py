"""Give one SO-101 arm servo its ID, then test it. One servo on the board at a time.

    python servo_id.py --scan                  what is on the board now, with each servo's voltage, temperature and
                                               position; changes nothing
    python servo_id.py shoulder_pan            set the connected servo to that joint's ID, then test it
    python servo_id.py shoulder_pan --no-move  set the ID, read the servo, do not turn it
    python servo_id.py shoulder_pan --supply 9 the same on a 9 V supply (the voltage check expects 12 V otherwise)

Joints and the IDs LeRobot's SO-101 follower expects: shoulder_pan 1, shoulder_lift 2, elbow_flex 3, wrist_flex 4,
wrist_roll 5, gripper 6. Setting an ID writes the servo's permanent memory (ID and baud rate); the test turns the
output about 18 degrees each way and back, then leaves the torque off.

Run it with the Python that has LeRobot and its Feetech support (pip install 'lerobot[feetech]', version 0.7 or newer).
"""
import argparse
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
STEP = 200            # counts each way in the test; 4096 counts a turn, so about 18 degrees
CLOSE = 20            # counts: how near the goal counts as there
SUPPLY_BAND = 1.5     # volts either side of the supply that still counts as right


def make_bus(port):
    return SerialMotorsBus(port=port, motors={n: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for n, i in JOINTS.items()})


def scan(bus):
    """Every servo answering on the board, at whichever baud rate: (baud, {id: model number}). The port ends at the default rate."""
    d = bus._definition("shoulder_pan")
    try:
        for rate in sorted(d.baudrates, key=lambda r: (r != bus.default_baudrate, r != d.factory_baudrate, r)):
            bus.set_baudrate(rate)
            found = dict(bus._scan(d))
            if found:
                return rate, found
        return None, {}
    finally:
        bus.set_baudrate(bus.default_baudrate)


def raw(bus, name, joint):
    return int(bus.read(name, joint, normalize=False, num_retry=2))


def move_to(bus, joint, goal, seconds=2.0):
    bus.write("Goal_Position", joint, goal, normalize=False)
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(0.05)
        at = raw(bus, "Present_Position", joint)
        if abs(at - goal) <= CLOSE:
            break
    time.sleep(0.2)
    return raw(bus, "Present_Position", joint)


def test(bus, joint, move, supply=12.0):
    ok = True
    volts = raw(bus, "Present_Voltage", joint) / 10.0
    start = raw(bus, "Present_Position", joint)
    print(f"  supply at the servo {volts:.1f} V, temperature {raw(bus, 'Present_Temperature', joint)} C, position {start} of 4096")
    if abs(volts - supply) > SUPPLY_BAND:
        print(f"  WARNING: on a {supply:g} V supply the servo should read {supply - SUPPLY_BAND:g} to {supply + SUPPLY_BAND:g} V")
        ok = False
    if not move:
        return ok
    if raw(bus, "Operating_Mode", joint) != 0:
        bus.set_operating_mode("position", joint)
    side = 1 if start < 4095 - 2 * STEP else -1
    bus.write("Acceleration", joint, 50, normalize=False)
    bus.enable_torque(joint)
    try:
        for label, goal in (("out", start + side * STEP), ("back", start)):
            at = move_to(bus, joint, goal)
            good = abs(at - goal) <= CLOSE
            ok &= good
            print(f"  turn {label}: asked {goal}, reached {at}  {'ok' if good else 'NOT REACHED'}")
    finally:
        bus.disable_torque(joint)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("joint", nargs="?", choices=list(JOINTS))
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--scan", action="store_true", help="only report what is on the board")
    ap.add_argument("--supply", type=float, default=12.0, help="the supply's voltage, for the voltage check (default 12)")
    ap.add_argument("--no-move", action="store_true", help="set the ID and read the servo, but do not turn it")
    a = ap.parse_args()
    if not a.scan and not a.joint:
        ap.error("name a joint, or use --scan")

    bus = make_bus(a.port)
    bus._connect(handshake=False)
    try:
        rate, found = scan(bus)
        if not found:
            print(f"No servo answers on {a.port}. Check, in this order: the 12 V supply is on and its plug is seated; "
                  "both jumpers on the board are on B; the 3-pin cable is pushed home at the servo and the board.")
            return 1
        print(f"On {a.port} at {rate} baud: " + ", ".join(f"ID {i} (model {m})" for i, m in sorted(found.items())))
        if a.scan:
            names = {i: n for n, i in JOINTS.items()}
            for i in sorted(found):
                if i not in names:
                    continue
                n = names[i]
                print(f"  ID {i} {n:13s} {raw(bus, 'Present_Voltage', n) / 10.0:4.1f} V  {raw(bus, 'Present_Temperature', n):2d} C  "
                      f"position {raw(bus, 'Present_Position', n):4d}  torque {'on' if raw(bus, 'Torque_Enable', n) else 'off'}")
            return 0
        if len(found) != 1:
            print("More than one servo is connected. Leave only the one to set up.")
            return 1
        (was,) = found
        want = JOINTS[a.joint]
        bus.setup_motor(a.joint, initial_baudrate=rate, initial_id=was)
        print(f"{a.joint}: ID {was} -> {want}, confirmed at {bus.default_baudrate} baud")
        ok = test(bus, a.joint, not a.no_move, a.supply)
        print(f"{a.joint} (ID {want}): {'PASS' if ok else 'CHECK THE LINES ABOVE'}. Write {want} on this servo.")
        return 0 if ok else 1
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    sys.exit(main())
