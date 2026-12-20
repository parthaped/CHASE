# CHASE: A Next-Generation Assistive Robot Dog

## Arm branch · SO-101 console 3.8

[Mac and Windows setup](docs/arm-assembly/console/README.md) · [Shiv Patel’s recordings, weights and calibration](docs/arm-assembly/Shiv-Patel/README.md)

Install Git LFS before cloning to retrieve the ACT checkpoints. Start in simulation or offline review.


A legged robot dog with an arm and a personal memory, for everyday physical help at home: it knows who is asking, remembers what that person asked before, walks to where an object was last seen, picks it up and brings it. Rutgers ECE Senior Capstone Design, 14:332:449 (Fall 2026) and 14:332:448 (Spring 2027), team SP27-26.

CHASE is named for its five subsystems: **C**apstan actuation (the rope-drive leg joints the team builds), **H**uman identification (face and voice), **A**rticulated manipulation (the arm), **S**emantic memory (what it retains about each person) and **E**dge inference (speech, vision and language models on the computer it carries). The repository and the site are named CHASE; some code identifiers (`vaid_*`, `VAID_*`) keep the working title V-AID.

**Status, December 2026: a design checked in simulation, with the arm built.** The arm is assembled, calibrated and moving on a desk ([run it](#the-arm-running-it)), and the camera streams colour and depth. No leg part has been printed, no motor wound and nothing on the dog measured: every torque, mass and margin below comes from the drawing, a MuJoCo model of it, or an estimate, and each file says which.

![CHASE as drawn](docs/chase-dog/capstan_dog_twin_knees_back.png)

## The robot

| | |
|---|---|
| Size and mass | 1.04 m long, 0.40 m wide, hip axis 0.44 m above the floor standing; 17.1 kg with the arm |
| Legs | thigh 230 mm, shank 270 mm, all four knees pointing back (chosen for stairs and slopes), cast silicone ball feet |
| Leg joints | twelve capstan (rope) drives, no gears: a small motor drum winds 1 mm low-creep Dyneema DM20 rope round a large printed drum sector. 21:1 at hip and knee, 12:1 at abduction, taken on the rope's centre line |
| Motor and driver | TYI 5008 hobby outrunner rewound by hand to 90 KV (USD 18.50), one MKS XDrive Mini driver board behind every motor, CAN |
| Where the drives are | all twelve motors and boards inside the body: hip and knee motors side by side in a carriage at each corner, abduction motors in the core. Only thigh, rod and shank hang below. Placement follows Aaed Musa's [CARA](https://www.aaedmusa.com/projects/cara); the leg, ratios, plates and body are ours |
| Joint torque as designed | peak 14.5 / 25.4 / 25.4 N·m (abduction / hip / knee); continuous 5.1 / 9.0 / 9.0 N·m by our estimate for a hand-rewound motor |
| Knee spring | one steel extension spring behind each shank carries part of the standing load |
| Arm | SO-101 5-axis servo arm (TheRobotStudio, Apache-2.0) on a seat at the front of the back, above the camera. The middle of the back stays free for a carried load |
| Sensors and computer | OAK-D Lite depth camera, microphone array and speaker in a plain nose pod (no face), Jetson Orin Nano Super, a separate safety microcontroller, e-stop on the back over the hind legs |
| Structure | printed PLA, steel pins, aluminium rod; 7.2 kg of filament for the whole robot |
| Cost to buy | about USD 1,700: Phase 1 USD 1,188 (eight joints, arm, structure, electronics, tethered), Phase 2 USD 486 (four abduction joints, battery). USD 1,000 is in hand |

## What the simulation shows

- **Fetch demonstration.** One continuous MuJoCo run: a person asks for their medicine, the dog walks nose-first to a table, picks up the bottle with the arm on the front of its back, identifies the person, carries the bottle 2.7 m and sets it down upright 9 mm from its target. Perception and speech are not simulated. Clips in [docs/assignments/round1/media/](docs/assignments/round1/media/).
- **Walking on a non-ideal drive.** The gait is trained in Isaac Lab 3 + Newton on Rutgers Amarel with latency, rope slack and stretch, drive friction, encoder error, weak motors, slippery floors, sensor noise and shoves, and no body-speed sensor. Replayed on an independent MuJoCo model with the same effects: 90 test runs over ten drive and floor conditions, no falls, 5 runs outside the limits we set (all too slow, backwards, sideways or turning, on a worn or random drive). At 0.4 m/s it draws 151 W and works the knee at 87 % of its estimated continuous torque. This walk was trained with the arm in the middle of the back and is replayed here with the arm at the front.
- **Strength.** Stands with 33.4 kg on its back, gets up from its lowest crouch with 28.3 kg. 55 of 56 hand load checks on the printed parts, pins, bearings and rope meet the margin we set; the other is the hip and knee rope at 3.5 times its load where we set 5, inside its maker's rated work load.
- **Also trained:** a small hop that lands within 15 mm of where it left, and seven body-language clips (play bow, wiggle, slump, tilt, stretch, paw, nod).

**Not met or not known yet:** knee continuous torque is an estimated 9 N·m against the 10 we required, and nobody rates a hand-rewound motor, so one joint goes on the bench first. The dog is 1.04 m long where requirement PR-2 asks 0.90 m. The arm reaches 0.27 m past the nose at table height; it reaches the floor only with the body bowed 26° nose-down, and no pick from the floor has been simulated. Walking blind on slopes and steps is being trained: 19° slopes and steps of about 90 mm in simulation so far, and a 170 mm house stair stops it.

## Repository

| Path | What it is |
|---|---|
| [cad/](cad/README.md) | the drawing of the whole dog as code (`capstan_dog.py`), its checks, and the parts it exports |
| [sim/capstan/](sim/capstan/README.md) | the MuJoCo model built from the drawing, the strength and load checks, the non-ideal drive, the fetch demonstration, and the training package for Amarel |
| [sim/chase/](sim/chase/README.md) | shared helpers the model uses: the room, the arm, the demonstration script, rendering |
| [sim/isaaclab3/](sim/isaaclab3/README.md) | Isaac Lab 3 + Newton set-up on Amarel and the base task package the dog's training tasks inherit from |
| [sim/policies/](sim/policies/) | the trained policies: walk, hop, body-language clips, and the run, terrain and front-arm walks |
| [docs/arm-assembly/](docs/arm-assembly/README.md) | **the arm**: its assembly guide and the programs that run the real arm |
| [perception/](perception/README.md) | from a spoken request to a walk command and a grasp target: speech to text, the camera, detection, the desk test with the real arm. Results in [docs/perception/](docs/perception/README.md) |
| [cad/print_plates/](cad/print_plates/) | the print projects, one a plate set, for a 220 mm bed; oversize parts are split and keyed, never rescaled |
| [docs/leg-build/](docs/leg-build/), [docs/leg-test/](docs/leg-test/) | the leg build guide and the bench test of one leg, with the printed test stand |
| [docs/](docs/README.md) | planning documents: proposal, requirements, statement of work, block diagrams, compute and memory design |
| [docs/chase-dog/](docs/chase-dog/) | result files, figures and videos the tools write |
| [docs/assignments/](docs/assignments/) | course submissions: the Round I deck and what builds it, the conceptual design report, the cost assessment, the statement of work |
| `index.html` | the project vision board, served by GitHub Pages at https://parthaped.github.io/CHASE/ : nine boards on the need, the robot as drawn, the simulated fetch run, the budget, the risks and the roadmap |

## Running the simulation

Python (3.12 here) with `mujoco`, `numpy`, `manifold3d`, `shapely`, `trimesh`, `matplotlib`, `pillow`, `imageio`, `torch` and `python-pptx` in `.venv`.

```bash
.venv/Scripts/python cad/capstan_dog.py                      # draw, check and export the dog (about 15 minutes; --quick for coarse sweeps)
.venv/Scripts/python sim/capstan/capstan_twin.py             # standing, carrying, getting up
.venv/Scripts/python sim/capstan/capstan_real.py --policy sim/policies/kbr_trote2_1r_policy.pt     # the walk on ten non-ideal drives
.venv/Scripts/python sim/capstan/capstan_demo.py --policy sim/policies/kbr_trote2_1r_policy.pt     # the fetch run
```

The arm's meshes are not in the repository: fetch TheRobotStudio's SO-ARM100 and run `sim/chase/prep_meshes.py --so101 <path to SO-ARM100/Simulation/SO101>` once. Training runs only through SLURM jobs on Amarel, never on a login node; see [sim/capstan/README.md](sim/capstan/README.md).

## The arm: running it

The SO-101 arm is built and runs from a computer over USB. Its programs are in [docs/arm-assembly/](docs/arm-assembly/README.md), which also has the assembly guide, the set-up and the calibration steps.

```bash
py -3.12 -m venv ~/lerobot-env                                            # once: LeRobot in its own environment
~/lerobot-env/Scripts/python -m pip install "lerobot[feetech]"            # once (0.7.1 here)

~/lerobot-env/Scripts/python docs/arm-assembly/arm_joint_test.py --dry    # reads every servo, moves nothing
~/lerobot-env/Scripts/python docs/arm-assembly/arm_joint_test.py          # each joint a few degrees and back
~/lerobot-env/Scripts/python docs/arm-assembly/arm_panel.py               # the control window: one slider a joint
```

The window opens with the torque off and only reads the arm until **Power on** is pressed. **STOP**, Esc or the space bar cuts the torque at once, and the arm drops if it is not resting. The programs assume port `COM3` and the calibration name `chase_arm` (`--port`, `--id`). Switch the 12 V supply off and on after every calibration before powering the arm, clamp the base and keep a hand on the switch.

To drive the arm from the camera, see [perception/](perception/README.md); that path has passed its self-tests and has not been run on the real arm yet.
