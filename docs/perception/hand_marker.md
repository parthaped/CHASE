# Where the hand really is: the marker measurement, step by step

`perception/hand_marker.py` reads a printed marker on the SO-101's gripper with the OAK-D Lite and finds the camera's
place, the joint zeros and the marker's own place on the hand together. It replaces clicking the jaw tip in
`desk_calibrate.py` (the clicks are not needed first). **It has not been run on the real arm or camera yet**; what is
known comes from made-up data and a simulated arm (last section).

`PY` below is `~/perception-env/Scripts/python`, run from the repository.

## 1. Print

1. `perception/print/hand_marker_sheet.pdf` (US Letter; `hand_marker_sheet_a4.pdf` for A4) at **100 %, no "fit to
   page"**, matt paper. Measure both 150 mm rulers. If they are not 150.0, print again, or give the length you
   measured to `measure` as `--printed 149.2`.
2. `perception/print/hand_marker_mount.stl` as it lies: the large face on the bed, no supports, 15 cm3 solid.
3. Cut one hand marker along its corner marks (56 x 56 mm, white border left on). Glue it flat on the mount's large
   outer face, the edge marked "this edge towards the hand" at the foot. Keep the spare out of the camera's view.

## 2. Fit the mount

The foot goes on the flat outer face of the **fixed** jaw's block (the side away from the moving jaw), the two cheeks
round the block, the plate standing out sideways and level with the wrist end. Fix it with thin double-sided tape
(about 0.5 mm), pushed on until the plate's marker face is 2 mm below the block's upper edge. By the arm's meshes it is
then 32 mm or more from the moving jaw at any opening and 5.7 mm from the wrist at any roll. Turn the roll by hand
once each way and look, the arm unpowered: the printed arm is not the drawing.

The mount may be off by a millimetre or two (that is fitted) but it must not shift during the measurement. Its
squareness matters for one thing: a mount or card 2 degrees crooked gives a wrist roll zero 2 degrees wrong.

## 3. The desk

1. Camera bolted overhead, looking down at the pick-up band. From a low place in front of the arm (as on 20 December)
   the hand hides the marker. The camera and the arm's base must not move from here on.
2. Tape the lower part of the sheet flat on the desk, in view, beside the pick-up band but within the arm's reach.
   This ties the camera to the desk top, and its four crosses are used in step 6.
3. Everything else off the desk within 45 cm of the arm: **the box too**.
4. Close `arm_panel.py` and `desk_panel.py`. See that both markers are read (no arm needed):

```bash
~/perception-env/Scripts/python perception/hand_marker.py look
```

About 45 px a side and steady to under 0.3 px is good. "Not seen" with the marker in plain view usually means that part
of its white border is covered or in a hard shadow; that is refused on purpose.

## 4. Measure

**If the arm has been calibrated in LeRobot since it was last powered: 12 V supply off and on first.** Base clamped, a
hand on the 12 V switch.

Safest, torque off, you pose the arm (24 poses, ENTER after each; it says which movement is still missing):

```bash
~/perception-env/Scripts/python perception/hand_marker.py measure --by-hand
```

Or the arm moves itself, at half torque and 20 deg/s, the first moves at 12:

```bash
~/perception-env/Scripts/python perception/hand_marker.py measure --powered --camera 0.30 0.00 0.70
```

`--camera` is the camera's place from the arm's base by tape measure, in metres (forward, left, up); within 10 cm will do.
Nothing is powered until you type `go`, and every move waits for ENTER (`a` lets the rest run). The first ten poses stay
45 mm above the desk; once the zeros are roughly known the rest go down to 20 mm. It keeps clear of the desk and of the
arm itself, but **it does not know of anything else standing there**. At the end it goes back to the first pose to see
whether anything slipped, then asks you to support the arm before the torque goes off.

Type `q` at a prompt to stop calmly. The 12 V switch and Ctrl-C both cut the torque, and the arm drops.

By hand and powered can differ: only the powered run has the arm's weight on the servos the way a pick-up does. If by
hand is good and the box is still missed, measure powered as well.

## 5. Read the result

- **The table**: per pose, how far (mm: out, to the left, up) the marker is from where the model puts it, first with one
  camera pose and no zeros, then with the zeros fitted *by a fit that did not see that pose*.
- **Joint zeros**, each with its give or take.
- **Cannot be told apart**: shoulder pan's zero is always mixed with the camera's turn (harmless), wrist roll's zero with
  the marker's turn on the hand (split by trusting the mount). Anything named under "by THESE poses" needs more varied
  poses: roll, lean and reach.
- **USABLE / NOT USABLE** and why. Usable needs 12 poses, unseen poses within 4 mm rms, the jaw tip known to 4 mm over
  the pick-up band, and nothing that moved during the run.

If you also have a calibration made **with the camera where it is now**, `fit --compare <that file>` says how far the jaw
tip lands from its target with it. The one from before the camera was moved says nothing.

Large errors on unseen poses with the zeros fitted mean something the fit has no name for: play in the joints, a
loose horn, a link off its drawn length. Do not go on to the box; look at which reach or roll they come with.

## 6. Check the jaw itself

The marker measures the hand, not the jaw: a jaw printed long or bent does not show in step 5. With the torque off and
the sheet where it was, put the fixed jaw's tip on each cross:

```bash
~/perception-env/Scripts/python perception/hand_marker.py touch
```

A few mm in the same direction of the hand every time is the jaw's own size.

## 7. Give it to the panel

```bash
~/perception-env/Scripts/python perception/hand_marker.py install
```

This copies a usable result over `perception/out/desk_calibration.json` (the old one is kept beside it). It refuses a
result that is not usable or is from the stand-in. Start `desk_panel.py` again and, the desk bare and the
arm turned aside, redo its depth fit: the old depth factor is not carried over, and it was 0.965 last time (2 cm at the desk). The page
has no button for it; open the browser's console on the panel's page (F12) and type `act("desk_fit")`. The log says what it found. **Take the mount off before running with the box**: the depth picture could take
its plate for something on the desk. The zeros stay valid without it until the arm is calibrated again.

`desk_panel.py` was not changed. The file is `desk_calibrate.py`'s own format (`T_arm_cam`, `joint_offsets_rad`, `limits`,
`left_over_mm`), read by the panel's `load_calibration()` at start, with the details under `hand_marker`. Worth adding there, if
wanted: a "Fit depth to bare desk" button (`act("desk_fit")`), a "Reload calibration" button that calls `load_calibration()`, the wrist roll's zero in the display (it shows
lift, elbow and flex only), and a warning when `hand_marker.usable` is false.

No camera picture is written at any point; `perception/out/hand_marker_data.json` holds servo counts and corner positions,
and `hand_marker.py fit` fits them again without the arm.

## What has been checked, and what has not (2026-12-24)

- **Made-up data** (`self-test`, 12 desks, about 15 s): zeros up to 4 deg off, corner noise 0.25 px a picture, 0.12 px that
  averaging leaves, edges seen 0.15 px out or in, 0.15 deg of joint play. Jaw tip over the pick-up band 1.0 mm from the
  truth (median desk), 1.9 mm at worst; 9.0 mm when only the camera's pose is fitted. Lift, elbow and flex zeros to 0.1 to
  0.2 deg rms, roll to 0.6. One wrong pose is found and dropped; too-similar poses and an arm with 2 deg of play are called out.
- **Stand-in** (`measure --stand-in`, about 10 s: simulated arm behind the real calls, rendered pictures, real marker
  detection): four runs, jaw tip 0.4 to 1.5 mm (median) from the truth; the crosses, on the three of them checked, 0.8 to 1.4 mm rms.
- **Two faults it showed, both fixed**: a marker with one corner behind the hand is still read, with that corner 3 to 4 px off
  (14 mm of false error), so a marker without its whole white border in view is refused; and a marker seen 0.15 px too
  large put the tip 2 mm low, so that is now one of the unknowns.
- **Not checked**: the real camera and arm, the mount as printed, real lamp light, the lens's own calibration, the arm's
  real play, and an arm whose links are not as drawn.
