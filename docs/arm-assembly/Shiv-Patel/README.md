# Shiv Patel's SO-101 recordings, ACT weights and calibration

Shiv Patel recorded **Pick up the black box** with the OAK-D Lite and trained these three checkpoints on the Mac. The calibration and saved poses are specific to Shiv's physical SO-101. Keep them separate from your own hardware configuration. Do not apply them to another arm.

| Location | Contents |
|---|---|
| [Recordings and runs](sessions/poses-1ae6e9b2ad2cca2e/oak/) | 10 takes, 2,963 RGB JPEGs, synchronized joint observations and commands in frames.jsonl, and take metadata |
| [10 steps](sessions/poses-1ae6e9b2ad2cca2e/oak/run-20261219-193308-8ae8/) | Setup test |
| [500 steps](sessions/poses-1ae6e9b2ad2cca2e/oak/run-20261219-193812-4171/) | Intermediate checkpoint |
| [5,000 steps](sessions/poses-1ae6e9b2ad2cca2e/oak/run-20261219-201659-f21e/) | Longest run |
| [Calibration and presets](hardware/) | Six motor offsets, limits and saved poses |

Each run includes model.pt, info.json and comparison.json. Check the training and held-out IDs in info.json. A comparison measures prediction error on recorded inputs. It does not establish pickup success.

## Review without motors

Install Git LFS before cloning. From the repository root run `git lfs pull`. Follow the [console setup](../console/README.md) including ACT dependencies. Stop simulation and run these commands from the platform folder. The importer copies the recorded sessions into a new local directory and refuses to overwrite an existing group. Hardware calibration stays here.

macOS

```bash
../.venv/bin/python ../../Shiv-Patel/import_review.py
../.venv/bin/python chase.py --review
```

Windows PowerShell

```powershell
..\.venv\Scripts\python.exe ..\..\Shiv-Patel\import_review.py
..\.venv\Scripts\python.exe chase.py --review
```

Choose a run under Autonomous and play its comparison. Use Analyze take to recompute it. Review shows the recorded target in white and the prediction in teal.
