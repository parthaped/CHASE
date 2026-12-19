# CHASE in simulation

The dog drawn in [../../cad/capstan_dog.py](../../cad/capstan_dog.py) as a MuJoCo model, the checks run on it, a non-ideal model of its rope drive, the fetch demonstration, and the package that trains its gaits on Rutgers Amarel.

**Nothing here has been built or measured.** Masses are as drawn with a 10 percent margin. The motor's continuous torque is a guess for a hand-rewound motor. Every range in the non-ideal drive is an estimate.

Files named `*_knees_back` belong to the dog as it is, with all four knees pointing back.

## Files

| File | What it does |
|---|---|
| [capstan_study.py](capstan_study.py) | sizes one joint by hand: drum sizes for a ratio taken on the rope's centre line, rope force, preload, strength margin, depth and mass |
| [capstan_model.py](capstan_model.py) | the MuJoCo model, built from the drawing's meshes and `summary.json`: body, carriages, legs with crank and rod, the knee motor acting on hip + knee, the spring cord, the arm, the carried parts. The room, the arm and some helpers come from [../chase/](../chase/README.md) |
| [capstan_twin.py](capstan_twin.py) | standing, carrying 5 kg and its own weight again, a 50 mm drop, shifted and spread stances, getting up from the lowest crouch, a trot on the spot, and the same dog if the rewound motors give four fifths of the torque |
| [capstan_strength.py](capstan_strength.py) | the heaviest load it stands, gets up and trots on the spot with, and the arm at its longest reach with a load |
| [capstan_loads.py](capstan_loads.py) | every load-carrying part against its load by hand formulas: beams, pins, bearings, buckling, the spine in twist, the rope |
| [capstan_checks.py](capstan_checks.py) | walking with the abduction joints held still (the Phase 1 robot), the arm's reach, the camera's view of a standing face, joint torque against requirement PR-3 |
| [capstan_cost_table.py](capstan_cost_table.py) | everything to buy, item by item with Phase 1 and Phase 2, from the stored cost breakdown `capstan_compare.json` |
| [capstan_real.py](capstan_real.py) | the non-ideal drive and world between a policy and the joints, and the test of a walk over ten such worlds |
| [capstan_policy.py](capstan_policy.py) | replays a trained gait on the model and measures speed, tilt, stride, smoothness, torque and power |
| [capstan_legs.py](capstan_legs.py) | what each leg does in a walk: steps a second, foot travel, lift, sliding, share of weight and of forward push |
| [capstan_acts.py](capstan_acts.py), [capstan_tricks.py](capstan_tricks.py) | the body-language clips (written for training by the first, replayed and measured by the second) and the hop |
| [capstan_terrain.py](capstan_terrain.py), [capstan_yard.py](capstan_yard.py) | rough ground, ramps, stairs and blocks, and a yard with garden steps, a ramp and a house staircase, for testing terrain policies |
| [capstan_gait.py](capstan_gait.py) | a scripted trot (no training), and the glue that points the shared room and demonstration scripts at this model |
| [capstan_demo.py](capstan_demo.py) | the fetch demonstration as one continuous simulation, walking on a trained policy through the non-ideal drive |
| [capstan_verify.py](capstan_verify.py) | checks that run frame by frame: only feet touch the floor, no leg clashes on the exact meshes, the arm never enters the body, the bottle is always held or resting |
| [capstan_shots.py](capstan_shots.py), [capstan_stills.py](capstan_stills.py) | the Round I deck's video clips and still pictures |
| [train/](train/) | training in Isaac Lab 3 + Newton through Amarel SLURM jobs |

```bash
.venv/Scripts/python cad/capstan_dog.py                  # first: writes the meshes this model loads
.venv/Scripts/python sim/capstan/capstan_twin.py         # several minutes
.venv/Scripts/python sim/capstan/capstan_strength.py
.venv/Scripts/python sim/capstan/capstan_loads.py        # needs capstan_twin's results
.venv/Scripts/python sim/capstan/capstan_checks.py
.venv/Scripts/python sim/capstan/capstan_real.py --policy sim/policies/kbr_trote2_1r_policy.pt
.venv/Scripts/python sim/capstan/capstan_legs.py --policy sim/policies/kbr_trote2_1r_policy.pt
```

Results go to [../../docs/chase-dog/](../../docs/chase-dog/).

## The model

17.12 kg with the arm, which stands on a seat at the front of the back. Peak torque 14.5 / 25.4 / 25.4 N·m at abduction, hip and knee; estimated continuous 5.1 / 9.0 / 9.0 N·m. The knee motor turns hip + knee (its sector drives the shank through a crank and a rod), so torques are reported per motor.

| | |
|---|---|
| Stands with | 33.4 kg on its back |
| Gets up from its lowest crouch with | 28.3 kg |
| Trots on the spot with (scripted trot, ideal drive) | 25.3 kg |
| The same with four fifths of the motor torque | 31.9, 28.1 and 11.9 kg |
| Hand load checks meeting the margin we set (twice a peak load, 1.5 times a held one, 5 times on rope) | 55 of 56 |
| The one that does not | hip and knee rope, 3.5 times its load, inside its maker's rated work load |

Not known: real layer strength, fatigue and stiffness of printed parts, and the rope's strength over a 9.1 mm drum. A pull test and the first printed leg settle them.

## The non-ideal drive

Policies are trained and judged with a drive and a world that are not ideal. In training each of the 4,096 robots draws its own at every reset:

| effect | range |
|---|---|
| latency, policy to motor | 0 to 15 ms |
| dry friction at a motor's output | 0 to 0.25 N·m abduction, 0 to 0.45 hip and knee |
| viscous drag at the output | 0 to 0.15 and 0 to 0.30 N·m·s/rad |
| rope slack (lost motion when the torque changes sign) | 0 to 0.015 rad abduction, 0 to 0.010 hip and knee |
| rope stretch | 1,200 to 5,500 N·m/rad abduction, 2,000 to 9,000 hip and knee |
| encoder zero error | ±0.02 rad a motor |
| motor strength | 0.85 to 1.05 of rated, 3 % ripple |
| no-load speed | 0.85 to 1.0 of drawn; torque falls in a line to zero at that speed |
| position-loop gains | ±10 % |
| floor friction | feet 0.3 to 1.1 |
| body mass | 0.9 to 1.25 of drawn |
| shoves | the body's speed knocked by up to 0.4 m/s every 6 to 10 s |
| sensing | no body-speed reading; turn rate ±0.2 rad/s, gravity direction ±0.05, joint angle ±0.01 rad, joint speed ±1.5 rad/s. The joint angle is the encoder's, on the motor's side of the rope |

Creep stands in as slack and zero error between two tensionings; a rope lengthening during a run is not modelled. Nor are the rope as a spring with its own motion, motor heating over time, cable drag or battery sag within a run.

[capstan_real.py](capstan_real.py) writes the same effects a second time, independently, on the full MuJoCo model, and replays the exported policy in ten worlds: ideal, fresh, typical, typical on a slippery floor, typical with smooth friction, worn, and four drawn at random. Each world runs nine commands: standing, forward at 0.2, 0.4 and 0.6 m/s, backwards, sideways, turning, walking while turning, and walking through a 70 N sideways shove. A run is outside the limits if the dog falls, misses its commanded speed by more than 0.06 m/s or 15 %, misses its turn rate by more than 25 %, tilts more than 10°, or holds a motor at its limit more than 5 % of the time.

## Trained policies in use

All in [../policies/](../policies/), trained on the `Capstan-*-Real` tasks.

**Walk: `kbr_trote2_1r`** (`Capstan-Trot-Real-E2`, a trot paid by the watt, continued from a walk that already went in every direction). Typical drive, 0.4 m/s asked:

| | |
|---|---|
| speed | 0.404 m/s |
| power from the bus | 151 W, cost of transport 2.23 |
| each foot | 2.5 steps a second, 95 to 106 mm of travel under the body |
| knee, RMS over estimated continuous | 0.87 (0.93 at 0.6 m/s, 1.01 on a worn drive) |
| a motor at its peak limit | 2.1 % of the time |
| the ten-world test | 90 runs, no falls, 5 outside the limits: backwards, sideways and turning on the worn drive and backwards on two random drives, all too slow |

It is even and calm but not on a fixed rhythm, and it is a flat-floor walk. It was trained with the arm in the middle of the back; the figures above are from replaying it with the arm at the front, where the dog's centre of mass sits 21 mm ahead of the middle of its feet (5 mm before).

**Slopes and steps, blind: `kbr_terraing_2`** (`Capstan-Terrain-Real-G`, a trot timed by a clock at 1.8 cycles a second; replay with `CAPSTAN_CLOCK=1.8` and `--history 5`). Trained and tested with the arm in the middle of the back. Typical drive: slopes to 19°, stairs of 88 mm at 0.36 m/s and of 102 mm at 0.18 m/s, loose blocks to 48 mm; on a worn drive, stairs of 72 mm. It stalls on stairs of 132 mm and more, so a 170 mm house stair is out of reach without seeing the ground. On a flat floor it works harder than the walk above: 206 W, knee at 0.96 of continuous, a motor at its limit 23 % of the time. Tests: `capstan_terrain.py` (a ladder of slopes, stairs and blocks) and `capstan_yard.py` (gate to porch by ramp or stairs).

**Hop: `kbr_hop_9r`** (`Capstan-Hop-Real-Narrow-More`). Typical drive: all four feet off the floor for 0.20 to 0.22 s, the lowest foot clears 46 to 51 mm, it lands 4 to 15 mm from where it left and turns at most 3.3°. It tilts 11° and runs the abduction motors at 1.1 to 1.2 times continuous over a cycle, so it is a hop now and then. Video: `docs/chase-dog/capstan_hop_real_kbr_hop_9r.mp4`.

**Body-language clips: `kbr_actcalm_1`** (`Capstan-Act-Real-Calm`): play bow, wiggle, slump, tilt, stretch, paw, nod, with the feet planted. Typical drive: joint error 0.9 to 3.9° RMS over a clip, no falls in any world or under a 40 N sideways nudge; an 80 N shove for 0.2 s topples it in the stretch. Video: `docs/chase-dog/capstan_acts_real_kbr_actcalm_1.mp4`.

## The fetch demonstration

```bash
.venv/Scripts/python sim/capstan/capstan_demo.py --policy sim/policies/kbr_trote2_1r_policy.pt     # writes out/run.npz
.venv/Scripts/python sim/capstan/capstan_verify.py
.venv/Scripts/python sim/capstan/capstan_shots.py          # then --join, then --cards
.venv/Scripts/python sim/capstan/capstan_stills.py
.venv/Scripts/python docs/assignments/round1/make_charts.py
.venv/Scripts/python docs/assignments/round1/build_deck.py
powershell -File docs/assignments/round1/finish_deck.ps1
```

One continuous run of 47.4 s on the typical drive: the dog walks up to a side table nose-first, lifts an 80 g bottle 0.31 m ahead of the arm's base (gripper servo limited to 1 N·m, held by friction), pulls it in over the nose, turns to the person, carries it and sets it down upright 9 mm from its target. Stops within 20 and 13 mm, body tilt at most 4.8°, a motor at its limit 1.2 % of the time. Only the feet touch the room and the arm never enters the body. The navigation hands the walk a speed command and steers by the body's position from the simulator. Perception, speech and the language model are not simulated; the dialogue in the clips is drawn on.

## Training on Amarel

[train/make_capstan_mjcf.py](train/make_capstan_mjcf.py) folds the model into a plain tree of bodies the trainer can read and writes what was folded (`train/capstan_knees_back/`: the tree, `model.json`, the clips). [train/capstan/](train/capstan/) is the task package: the coupled knee drive and the non-ideal drive are its own actuator class (`capstan_actuator.py`, `real.py`), rewards in `rewards.py`, tasks in `capstan_env_cfg.py`. It inherits base task and PPO settings from the package in [../isaaclab3/](../isaaclab3/README.md), which also holds the Isaac Lab set-up on Amarel.

Everything runs as SLURM jobs on the `gpu` partition; nothing is computed on a login node.

```bash
# on the laptop: copy train/capstan/ plus the three files of train/capstan_knees_back/ into one folder on Amarel, with train/amarel/ beside it
# on Amarel, K = that folder
sbatch --export=ALL,CAPSTAN_TRAIN=$K $K/amarel/setup.sbatch
sbatch --export=ALL,CAPSTAN_TRAIN=$K,RUN_LIST=Capstan-Trot-Real-E2-v0:Capstan-Trot-Real-E2-Play-v0:my_run $K/amarel/train_set.sbatch
```

The exported policy lands in `~/vaid-work/runs/rsl_rl/capstan_flat/<time>_<run>/exported/policy.pt`; copy it to `sim/policies/<run>_policy.pt` and test it with `capstan_real.py` and `capstan_legs.py` before using it.

## Sources

- Aaed Musa, CARA and CARA 2.0 (drive placement, the rewound motor, the thin rope): https://www.aaedmusa.com/projects/cara , https://www.aaedmusa.com/projects/cara2 , capstan drive test stand https://www.aaedmusa.com/projects/capstandrive
- TheRobotStudio SO-ARM100 (the arm's model and meshes, Apache-2.0): https://github.com/TheRobotStudio/SO-ARM100
- Isaac Lab and Newton (training), MuJoCo (the model and every check here)
