# The arm: building it and running it

The SO-101 follower arm (TheRobotStudio, Apache-2.0) with six 12 V STS3215 servos on one serial bus. It is built,
calibrated and moving on a desk, driven from a computer over the board's USB cable. It is not on the dog yet.

| File | What it is |
|---|---|
| [arm_assembly_guide.pdf](arm_assembly_guide.pdf) | how the arm is put together, step by step (`make_arm_guide.py` builds it) |
| `servo_id.py` | give one servo its ID and test it, before assembly |
| `servo_ranges.py` | record again the travel of chosen joints, keeping the rest of the calibration |
| `arm_joint_test.py` | the first powered test: one joint at a time, a few degrees and back |
| `arm_panel.py` | **the arm program**: a window with one slider a joint |

## Set up, once

Python 3.12 and LeRobot with its Feetech support, in an environment of its own outside the repository
(LeRobot 0.7.1 here; the programs need 0.7 or newer):

```
py -3.12 -m venv ~/lerobot-env
~/lerobot-env/Scripts/python -m pip install "lerobot[feetech]"
```

Plug in the board's USB cable and the 12 V supply, then find the port and calibrate under the name `chase_arm`:

```
~/lerobot-env/Scripts/lerobot-find-port
~/lerobot-env/Scripts/lerobot-calibrate --robot.type=so101_follower --robot.port=COM3 --robot.id=chase_arm
```

The programs assume port `COM3` and the name `chase_arm`; pass `--port` and `--id` if yours differ.

**Switch the 12 V supply off and on after every calibration, before anything powers the arm.** Calibration rewrites
each servo's stored offset while it is powered, and until the servo restarts it can run to its end stop on the first
goal it is given (seen on the gripper, 2026-12-11).

## Run it

Clamp the base, keep a hand on the 12 V switch and keep hands and objects clear of the arm.

```
~/lerobot-env/Scripts/python docs/arm-assembly/arm_joint_test.py --dry    # reads every servo, moves nothing
~/lerobot-env/Scripts/python docs/arm-assembly/arm_joint_test.py          # each joint a few degrees and back
~/lerobot-env/Scripts/python docs/arm-assembly/arm_panel.py               # the control window
~/lerobot-env/Scripts/python docs/arm-assembly/arm_panel.py --torque 400  # the same, at a lower torque limit (of 1000; default 600)
```

The control window opens with the torque off and the sliders following the arm; it only reads until you press a button.

| Control | What it does |
|---|---|
| Power on | powers the joints one at a time, base first, at a low torque, and switches everything off if one moves on its own |
| Sliders | set where each joint goes, in degrees from the middle of its range (the gripper in percent open), no faster than the speed set |
| Hold here | every joint stays where it is now |
| Return to start pose | back to the pose the arm had when it was powered on |
| STOP, Esc or space bar | torque off at once. **The arm drops if it is not resting** |

Only one program can hold the serial port, so close the window before starting another arm program. If the program is
killed while the arm is powered the servos keep holding: switch off the 12 V supply.

## The arm with the camera

[perception/](../../perception/README.md) drives the same arm from what the OAK-D Lite sees, through this folder's
control loop and its limits (`perception/arm_server.py`). `desk_calibrate.py` finds where the camera is relative to
the arm, and `desk_reach.py` sends the arm to a named object. These have passed their self-tests; they have not been
run on the real arm yet.

## CHASE 3.8

[Run on Mac or Windows](console/README.md) · [Review Shiv Patel’s data](Shiv-Patel/README.md)
