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

`out/` holds calibration files and pictures from the camera. It is not for the repository (a camera picture shows
whoever is in the room).

## The checks

```
.venv/Scripts/python perception/command.py --self-test
.venv/Scripts/python perception/locate.py --self-test
.venv/Scripts/python perception/desk_calibrate.py --self-test
.venv/Scripts/python perception/sim_fetch.py "bring me my medicine" --pick
.venv/Scripts/python perception/sim_trials.py --n 30
~/perception-env/Scripts/python perception/voice_test.py
~/perception-env/Scripts/python perception/detect_test.py
~/perception-env/Scripts/python perception/sim_trials.py --n 24 --detector model --workers 3
~/perception-env/Scripts/python perception/see.py
```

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
