# CHASE 3.8 · Supervised ACT test

In Control → ACT test, optionally select Master Mode before loading the model. This setting resets when you reopen the dialog. Predictions up to 20 counts beyond the permitted range are clamped to its nearest endpoint, even if the raw prediction crosses the stored calibration limit. Commands stay 8 counts inside calibration. For shoulder limits 805–3199, 793 becomes 813 and 792 blocks the whole sample. The last adjustment is a prediction, not confirmation of movement. This option does not recalibrate motors. Confirm calibration and resolve USB and temperature faults before physical use.

The most recent out-of-range prediction is shown during blocked tests and in read-only Live predictions. Limits include an 8-count margin at both ends. This history clears on model load. The live test waits for 400 ms of steady valid samples before enabling Follow. Each prediction expires 250 ms after camera capture. Dashes mean motion is unavailable. Check the camera and inference timing if the stream stays intermittent.

Use the original folder. Quit the old controller before updating. Keep sessions, calibration, presets and logs in place.

1. With torque off, train for 500 or more steps and choose Autonomous → Analyze take. Use the same camera mounting, calibration, object and starting pose. Only use your own trusted checkpoints. Training and analysis use your computer, not the motor board.
2. Check the replay. The supervised test requires ACT to beat Hold on the held-out recording. That comparison evaluates 0.48 seconds ahead, not the first live target. It does not verify grasp success, clearance or safe operation.
3. Do not use physical mode until the previous temperature faults have been investigated and fixed. Keep the base secured, provide mechanical support, clear the workspace and have a physical power disconnect within reach. Never rely on the browser as an emergency stop. Try simulation first with a simulation checkpoint.
4. From Control, power on only when safe. With the arm stationary select ACT test in the header. Select the same run, confirm hardware readiness if applicable, and Load live model. Loading starts a local prediction process. The numbers are joint changes in degrees, not commanded motion.
5. Watch the arm directly. Hold the on-screen button for a short test. Release to hold. Each new press is limited to 2 seconds and 5 degrees of target displacement per joint at up to 5 degrees per second. End test closes the model and retains holding torque. Esc or Stop releases torque and can drop the arm.

This uses the first target of a live prediction, not a replay or a full autonomous pickup. It rejects large offsets, stale input, thermal faults and missing feedback. If the computer cannot produce fresh predictions, the test will stop. No collision or force sensing. Keep clear of pinch points. Tests on simulated hardware do not certify operation on a real arm.

## Angles and thermal diagnostics

Extract over the existing platform folder with the console stopped. Do not delete or replace the directory. Saved sessions stay in their original location. No sessions, weights or calibration are bundled.
The six readings show servo degrees relative to 2048 counts. Grip is motor rotation, separate from the opening percentage.
During live monitoring, temperatures.csv records timestamped samples beside chase.py. Diagnostics and connection.log retain the original trigger. At 70 C or above, or an invalid nonpositive reading, power is locked for the session. With torque off, the controller checks the affected motor again for four seconds and reports the range and combined status flags. This is a repeat read of the same sensor. A lower reading does not prove the motor is safe. Do not restart to clear a fault without investigating. No automatic resumption.
 
## Connection diagnostics

Open Diagnostics to see recent stops and faults. Controller events also go to connection.log beside chase.py. Browser-only warnings appear in the panel. A fault stops the controller thread and requires investigation before restarting. A failed torque release leaves motor state unknown. This build does not automatically reconnect or resume movement. Keep the arm supported and the power disconnect accessible.

# CHASE-Windows • Integrated console 3.8

Place CHASE-Windows directly into the console folder alongside your existing .venv.
Keep the calibration JSON in the console folder. Close other controllers first.
Open Start CHASE.cmd for simulated motors and camera. It opens Control, Training and Autonomous in the browser.
From a terminal inside CHASE-Windows, run `& ".\Start CHASE.cmd"`. Ctrl+C ends the server.
Use Python 3.12 with NumPy and OpenCV. If missing, run `..\.venv\Scripts\python.exe -m pip install numpy opencv-python-headless`.
For ACT use the existing LeRobot 0.7.1, torch and torchvision environment.
ACT uses CUDA when available, otherwise CPU.
For OAK-D Lite use DepthAI 3. Real arm control also requires the configured LeRobot SO-101 motor dependencies.

## Separate hardware launch

Support the arm, clear its travel area and keep the power disconnect accessible.
Close simulation before starting hardware mode. Follow the [launch instructions](../README.md) and pass the verified serial port to the hardware launcher. It runs the read-only check before opening with torque off.
Use `..\.venv\Scripts\python.exe chase.py --camera` for the real camera with simulated motors.
Use `..\.venv\Scripts\python.exe chase.py --review` for offline evaluation with saved OAK data.
If CHASE-V3 exists beside this folder, its sessions are reused. Otherwise sessions are stored here.
Back up existing sessions before use. No calibration, trained weights or personal recordings are bundled.

## Visual evaluation

The graph defaults to the joint with the largest recorded span. Select another joint or Mean error from the dropdown. White and teal use a shared scale. Travel is the difference between maximum and minimum angle. The app flags predicted spans below 10% of the demonstration for joints with at least 10 degrees of demonstrated travel. Largest miss uses the selected graph. The comparison uses the actual predictions without stretching or forcing them to match the demonstration.

The optional --review launch is for disconnected inspection only and hides manual controls and recording. Use Start CHASE.cmd for the complete interface.

Offline review opens the most recently trained OAK calibration group, without opening any motor or camera connection. Select a run and choose Analyze take. Wait for the comparison, then click Play. Click the speed button to switch between normal and quarter speed. Click or drag along the timeline, or use Largest miss to jump to the frame with the highest mean absolute joint error. Drag the 3D view to orbit. A cached comparison.json is saved alongside the selected model. The original checkpoint and recordings are unchanged.

The video shows a human demonstration. White shows recorded target counts and teal shows ACT's forecast for that moment. These are estimated poses, not camera overlays or a physics simulation. Hover over a joint to inspect the measured encoder value as well. Gripper degrees refer to the servo shaft. The 3D view uses an approximate zero and axis convention. Verify alignment before interpreting the spatial geometry.

Every third step on the training grid, the model takes a recorded image and six encoder positions and predicts the target 12 steps (0.48 seconds) later. Frame times are approximate due to irregular sampling. We compare mean absolute error over all six joints to a baseline that keeps the starting encoder values. Lower is better. In Mean error mode orange marks points at or above 80% of the worst average error in this replay, not a physical safety threshold. The earlier V3 score averaged several horizons on fewer samples and will differ. Each forecast uses real recorded inputs, not the previous forecast. This does not estimate grasp success or show how the arm would actually behave under autonomous control.

In hardware mode, switch torque off with the arm supported before entering Autonomous. Live predictions use the first ACT target rather than the replay horizon. This Autonomous tab remains read-only.

## Record a task

1. Fix the OAK-D Lite relative to the base. Keep the gripper, object and workspace visible. Start with an empty gripper, low speed and consistent initial pose. Check the feed in Training before powering. Do not rely on a delayed video feed to monitor the physical arm.
2. Power on from the controller. Enter one consistent task name. Press Record and use the normal keys or hold arrows. The app samples after sending each goal, pairing actual encoder counts with the targets from that control cycle and the most recent camera frame. A take ends automatically at 60 seconds. Release motion before pressing End take. End take only ends recording. It does not disable torque.
3. Replay and scrub show camera images only. No recorded commands go to the arm. Choose Save take for a successful demonstration or Discard for a failed attempt. Unsaved takes live in RAM until accepted. No confirmation is required to discard an unsaved take. The saved-take menu replays accepted recordings. Choose Live before continuing.
4. Keep the browser active. Interrupted, static, short or poorly timed takes can be rejected. If the camera fails, secure the arm, stop, close the app and check USB. Review the data quality before recording a large set.

## Train and inspect

When finished, support the arm and release torque. The red Stop button releases all six motors. To avoid holding a loaded arm during a training run, put it in a mechanically supported rest position first. Do not leave the powered system unattended. The 10-step test checks installation, data loading and saving. It initializes the network without pretrained weights. Longer runs start fresh with ImageNet ResNet-18 weights and may download them once. Two accepted takes with an identical task name enable a test. The latest matching take is held out. Collect many varied successes before expecting useful predictions. The task name filters the data for a single-task policy. It is not a language input.

Choose Train. Progress shows device, steps and loss. Cancel job stops the worker. Each completed run saves a new local checkpoint. Keep the server open until saving completes. The training process uses LeRobot ACTPolicy with 25-frame chunks, batch 4 on CUDA or 2 on CPU, a 320×240 normalized RGB input and scaled joint counts. Held-out error measures mean absolute target error in counts, not grasp success. No automatic uploads. The Autonomous tab lets you select a checkpoint and preview six predicted targets from live images and measured positions with torque off. Only the separate supervised ACT test can move motors using predictions. End the preview before powering. Keep torque off while training or inspecting predictions.

V3 uses a custom local dataset under the active sessions folder, separated by calibration and camera type. Simulated sessions never train the hardware model. Each accepted take has meta.json, frames.jsonl and 640×480 JPEGs. Each row stores observation time t, image capture estimate cam, goal send completion sent (seconds relative to first observation), measured p and commanded a in joint order. Capture is software synchronized. Frames over 100 ms old are excluded. Recording targets 25 Hz and rejects long gaps or low average rates. Training uses the most recent sample on a 25 Hz grid. Keep the whole run folder including info.json with model.pt. These files use the bundled learn.py worker, not the standalone LeRobot CLI dataset format.

## Controls

- Select a joint with 1–6, a card or the model. Hold left/right to decrease/increase. Release to command a hold at the measured pose. Direction refers to encoder counts. The first key of each pair decreases the count.
- A/D base, S/W shoulder, R/F elbow, T/G wrist flex, Q/E wrist roll, Z/X gripper. Hold multiple joint keys together. W increases shoulder counts and S decreases them. Releasing one stops that joint. Opposite directions cancel that joint until pressed again. Cartesian stays single-axis.
- Up/down changes speed. Hold Shift before pressing a direction for 20% speed. Speed is a requested rate. Actual motion can lag.
- Set, then 1–3, then name and save. This stores all six readings locally. Simulation and each calibration have separate poses-*.json files. Select a slot or Shift+1–3 to preview. Return home also previews. Move to pose starts automatic joint interpolation at the live joint slider speed (1–90°/s) for the longest move. Other joints scale proportionally. Home uses the same rate. Start slowly and check the path before raising speed. The ghost shows the destination only. There is no collision planning or obstacle detection.
- Space or Hold pose interrupts motion and requests a powered hold. Losing focus requests hold. A hold can slip. If the elbow sags or stalls, stop testing and check the load and mechanism.
- Esc or Stop requests torque OFF on all joints. The arm may drop. Closing the page or losing communication for over three seconds can also cut torque. Browser suspension, serial failure or computer failure can prevent any software stop. Do not rely on the keyboard as a physical emergency stop. Support the arm before shutdown, confirm torque off, then exit Terminal with Ctrl+C.
- Drag to orbit, pinch or scroll to zoom, double-click to reset. The 3D model and XYZ are estimates using 2048 counts as zero and positive encoder direction for every axis. Gripper percentage is relative encoder travel.
- Cartesian mode jogs the modeled tool in millimeters along base-frame X, Y or Z. W/S, A/D and R/F respectively decrease/increase those coordinates. Several joints may move together and wrist orientation can change. XYZ is enabled in simulation. Hardware XYZ stays locked unless the operator has independently verified the joint axes, reference angles, scale and tool position over the intended workspace and adds --xyz-verified to --hardware. If the model disagrees with reality, leave it locked. This flag does not perform calibration or verification.
- Diagnostics displays raw actual and commanded counts, stored limits, voltage, temperature, load and raw current. Off mode echoes measured counts in the command column. Simulation has no physical telemetry.

## Sources and tests

Run python -m unittest from inside CHASE-Windows. Tests use simulated motors.

Driver adapted from [Partha's CHASE arm panel](https://github.com/parthaped/CHASE/blob/305bc8721e55d092c689966e2caa544449a8930d/docs/arm-assembly/arm_panel.py). Model transforms and simplified repacked meshes derived from [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101), so101_new_calib.urdf and assets, Apache 2.0. Three.js r170 and OrbitControls with local import, MIT. See licenses/.

## Feedback-paced manual movement

In Joint control the slider is a speed ceiling. Each tick can advance the selected goal only up to 52 counts ahead of the measured position in the requested direction. Extra travel is discarded. Keep holding during a Pacing message. A lack of measurable progress under sustained demand cancels movement. The existing all-joint tracking checks remain active, including on joints that are supposed to hold still. Fault messages retain the measured and commanded counts from the trip. Support the arm and investigate repeated errors before continuing. Preset motion slows together if a joint lags. Cartesian speed remains separate at 1–30 mm/s.
