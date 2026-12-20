# CHASE SO-101 console 3.8

Choose [macOS](CHASE-Mac/README.md) or [Windows](CHASE-Windows/README.md). Both folders include the controller, 3D meshes, browser interface, OAK-D Lite recording, ACT training and evaluation, simulated tests and third-party licenses. Keep the folders intact. The platform launchers use a Python 3.12 environment in this directory.

## Start in simulation

From the repository root on the arm branch, use one of the following. Simulation runs locally with synthetic images and no motor connection. Open one tab at the URL printed by the server. Stop the server with Ctrl+C.

### macOS

```bash
cd docs/arm-assembly/console
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd CHASE-Mac
bash "Start CHASE.command"
```

### Windows PowerShell

```powershell
Set-Location docs/arm-assembly/console
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location CHASE-Windows
& ".\Start CHASE.cmd"
```

## Camera, learning and hardware

From the platform folder use the activated Python on Mac or `..\.venv\Scripts\python.exe` on Windows in place of `python`. Install the optional stack with `python -m pip install "lerobot[feetech]==0.7.1" "depthai>=3,<4" rustypot pyserial torch torchvision`. Check dependencies with `python -m pip check`. For NVIDIA acceleration install a CUDA-compatible PyTorch build and verify `torch.cuda.is_available()`. CPU training is supported.

- Run `python -m unittest` for simulated controller tests. Use `python chase.py --camera` to test the camera with simulated motors.
- Read the [assembly guide](../README.md) and confirm mechanical support, calibration and clearance. Resolve temperature and USB faults before enabling power. Keep the physical disconnect accessible. Torque loss can drop the arm.
- Place the matching six-motor calibration backup in the console directory as `chase_calibration.json`. Identify the adapter with `python -m serial.tools.list_ports -v`. Replace PORT with its verified device path or COM name. Run `python chase.py --dry --port PORT` to check without motion.
- Close other controllers. Use `bash Hardware.command PORT` on Mac or `& ".\Hardware.cmd" PORT` on Windows. Both check the port before launching. Power is enabled separately in Control.
- Record successful takes for one task in Training. With torque off, train and use Autonomous to compare a held-out recording against predictions. The 10-step run checks setup only. Use `python chase.py --review` with existing OAK sessions for offline inspection.
- Physical ACT tests are supervised and hold-to-run. Optional Master Mode corrects predictions up to 20 counts beyond the permitted interval while keeping the eight-count margin inside calibration. Larger errors block motion. There is no collision planner.

## Local data

Keep sessions, private model weights, calibration, logs and presets local. Back them up before moving installations. By default sessions live under the selected platform folder. Legacy CHASE-V3 and CHASE-Console folders beside it can supply prior sessions and presets. See the platform guides for keyboard controls, limits, data layout and attribution.

See [Shiv Patel’s recordings, ACT weights and calibration](../Shiv-Patel/README.md) for offline analysis.
