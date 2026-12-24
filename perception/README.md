# perception: from a spoken request to a walk command and a grasp target

The layer between "bring me my medicine" and the trained walk and the arm. What was chosen, what was measured and
what is not verified is in [docs/perception/README.md](../docs/perception/README.md). This file says what each
program is and how to run it.

```
microphone -> voice.py (speech to text) -> command.py (action, object)
OAK-D Lite -> oak.py (colour + depth) -> detect.py (a box round the named object) -> locate.py (its position, metres)
position   -> sim_fetch.py: forward / sideways / turn speed to the trained walk (simulation)
           -> desk_reach.py: joint angles for the real SO-101 arm, through a camera-to-arm calibration (desk)
```

Nothing under `sim/capstan` is edited; the simulation imports it. No policy is trained here.

## Set up

```
py -3.12 -m venv ~/perception-env
~/perception-env/Scripts/python -m pip install -r perception/requirements.txt
```

The environment lives outside the repository. Models download on first use into `~/perception-env/models`
(about 0.85 GB: the two detectors with the open-vocabulary one's text model, and the speech models). The
simulation-only programs with the true-box detector also run in the repository's `.venv`. The arm programs talk to
the LeRobot environment (`~/lerobot-env`) through `arm_server.py`.

## Programs

| File | What it does | Needs |
|---|---|---|
| `objects.py` | the objects and every name for them: spoken, COCO class, open-vocabulary prompt, size | |
| `command.py` | text to `{action, object}` and the FR-15 skills; `--self-test` | |
| `voice.py` | speech to text with any of six models; `--listen 4` uses the microphone | models |
| `voice_test.py` | every model on the phrases in `phrases/`, clean, with noise, with a room's echo | models |
| `voice_record.py` | record your own voice saying the phrases, for `voice_test.py` | microphone |
| `oak.py` | the OAK-D Lite: Luxonis's figures, a depth error model, live capture; `--snap` | camera for `--snap` |
| `detect.py` | the two detectors behind one call; whole frame, tiles, or one tile round a pixel | models |
| `locate.py` | a box and a depth image to a position in metres; frame changes; `--self-test` | |
| `see.py` | the real camera: what is in view and where, for the tape-measure test | camera |
| `detect_test.py` | how far away each detector still finds the bottle, on rendered views | models |
| `sim_camera.py` | an OAK-D Lite on the simulated dog: its field of view, stereo-like depth errors | |
| `sim_fetch.py` | the simulated dog walks to the named object from its camera's images | |
| `sim_trials.py` | many random rooms; arrival rate and error | |
| `arm_model.py` | the SO-101's kinematics from its model file: counts, angles, inverse kinematics | |
| `arm_server.py`, `armlink.py` | the real arm, through the safety rules of `docs/arm-assembly/arm_panel.py` | arm |
| `desk_calibrate.py` | where the camera is relative to the arm, from jaw-tip points; `--self-test` | camera, arm (unpowered) |
| `desk_reach.py` | the camera sees an object, the real arm goes to it: `--look`, `--point`, `--grasp` | camera, arm |
| `desk_sim.py` | the desk in simulation from the SO-101's real meshes: arm, box, camera; the stand-in world and arm | |
| `arm_rl.py` | pick-and-place of a box, learnt in simulation: the scripted path, demonstrations from it, PPO; `--check`, `train`, `eval`, `compare` | |
| `arm_physics.py` | the same policy or scripted path with contact physics (a free box, friction, servo torque): how many of the training simulation's pick-ups are real; `--the-box`, `--video` | |
| `arm_contact.py` | training with contact physics: scripted tries that really succeed, a policy copying them, PPO on what the box really does; `train`, `eval`, `--check` | |
| `desk_panel.py`, `desk_panel.html` | the desk panel in a browser: 3D view, camera, manual control of the arm, calibration by clicking, prediction, run, training; `--demo` needs nothing plugged in | camera, arm (not for `--demo`) |

`out/` holds calibration files and pictures from the camera. It is not for the repository (a camera picture shows
whoever is in the room).

## The checks

```
.venv/Scripts/python perception/command.py --self-test
.venv/Scripts/python perception/locate.py --self-test
.venv/Scripts/python perception/desk_calibrate.py --self-test
~/perception-env/Scripts/python perception/arm_rl.py --check
~/perception-env/Scripts/python perception/arm_physics.py --scripted --the-box --n 60     # contact physics: is a pick-up real? about 2 minutes
.venv/Scripts/python perception/sim_fetch.py "bring me my medicine" --pick
.venv/Scripts/python perception/sim_trials.py --n 30
~/perception-env/Scripts/python perception/voice_test.py
~/perception-env/Scripts/python perception/detect_test.py
~/perception-env/Scripts/python perception/sim_trials.py --n 24 --detector model --workers 3
~/perception-env/Scripts/python perception/see.py
```

## The desk panel

```
~/perception-env/Scripts/python perception/desk_panel.py --demo --open     # stand-in camera and arm: nothing real moves
~/perception-env/Scripts/python perception/desk_panel.py --open            # the OAK-D Lite and the arm on COM3
~/perception-env/Scripts/python perception/arm_contact.py train --run contact_6 --speed 30 --init perception/policies/contact_4.npz     # training with contact, at the arm program's speed limit; the Train tab follows it
~/perception-env/Scripts/python perception/arm_physics.py --scripted --the-box --speed 30 --arm-nm 1.6     # the scripted path checked with contact at the arm program's limits
```

One page, on this computer only (127.0.0.1). The red STOP and the Esc key cut the torque. Tabs:

- **Control**: power on (joints take up torque one at a time), a slider for each joint inside its calibrated range
  less 2 degrees, speed limit, hold, ready pose, return to the start pose.
- **Calibrate**: torque off, set the fixed jaw's tip down by hand, click it in the camera picture, twelve times, solve.
- **Pick and place**: the box as the depth picture gives it (place, turn, sides), where it goes, the prediction for
  the trained policy or the scripted path (time, energy, joint travel, how near a calibrated end), run. A policy
  trained with contact is predicted with contact physics; the scripted path's prediction is checked by one try with
  contact. Measure the box with the arm swung clear of it: the measure is kept when the arm then moves over the box.
  A run of a contact-trained policy stops when the arm has let go of the box (told from its measured angles).
- **Train**: start or follow a training run with contact physics (`arm_contact.py`); the 3D view shows what the
  newest saved policy would do. Runs of the older `arm_rl.py` are marked: their percentages are a grasp rule's count
  with no contact (docs/perception, section 7).

In `--demo` the stand-in desk is the same contact physics as the training, and its servos are driven as
`arm_server.py` drives the real ones (every goal, the gripper's too, at the speed limit; half torque): the box moves
only if the jaws really push or carry it.

**For the first physical run use the scripted path.** It waits for the jaws to stop before it lifts or leaves, and
with contact at 30 deg/s and half torque it sets the OAK-D Lite's box down in 81 of 100 tries. The trained policies in
`perception/policies/` (`contact_3`, `contact_4`) were trained with jaws six times faster than the arm program
allows and fail under its limit; they are for the stand-in's Train tab until a run trained with `--speed 30` is in.

The arm moves only when the Power on and Run buttons are pressed, by the person at the desk. Every target is clipped
to this arm's calibrated ranges (`ARM_LIMITS` in `arm_rl.py`, read from the LeRobot calibration file) less a margin.
`arm_panel.py` must be closed first: one program holds the serial port.

## The desk test, in order

The arm's rules come first: switch the 12 V supply off and on after every arm calibration, keep a hand on the
switch, clamp the base, close `arm_panel.py` (one program holds the serial port).

1. Camera on a tripod or a stack of books, 0.5 to 0.9 m from the arm, looking down at the arm and the desk in front of it.
2. `see.py --thing bottle --truth 0.60` with the bottle at tape-measured distances: is the position right?
3. `desk_calibrate.py`: the arm unpowered, moved by hand; click the jaw tip at twelve or more points.
4. `desk_reach.py bottle --look`: nothing powered; it says where the bottle is in the arm's frame and whether the arm can reach.
5. `desk_reach.py bottle --point`, then `--grasp`, then `--grasp --trials 20`.

## Licence note

`detect.py` uses Ultralytics (YOLOE-26s, YOLO11n), which is AGPL-3.0. That licence asks for the whole work that
uses it to be published under AGPL-3.0. The repository is public, which is half of that; its licence is the team's
decision. The detectors sit behind one class, so a detector under another licence can replace them without touching
the rest.
