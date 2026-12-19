"""The bench test of the front left leg as a guide: the stand, then the gates in order, each test with how to measure
it, its pass figure and the file of this repository the figure comes from.

    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/make_leg_test_guide.py            # html, then pdf through Edge
    .venv/Scripts/python -X utf8 -W ignore docs/leg-test/make_leg_test_guide.py --no-pdf

Reads: bench_figures.py (the pass figures, which it also writes to bench_figures.json), the stand's own report
(cad/stl/capstan_dog_knees_back/test_stand/stand.json), the print plates (cad/print_plates/plates.json, sliced.json),
the cut parts' report (print_split/split.json). Pictures: stand_views.py, into img/. Style: the leg build guide's.

Nothing in it is measured. It says where the repository has no figure, and which gates wait on a part that is not drawn.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "docs", "leg-build"))
import bench_figures as BF  # noqa: E402
import make_leg_guide as LG  # noqa: E402  (its style sheet, table() and the motor's figures as rewound)

G0 = 9.81
STL = os.path.join(ROOT, "cad", "stl", "capstan_dog_knees_back")
B = BF.build()
ST = json.load(open(os.path.join(STL, "test_stand", "stand.json"), encoding="utf-8"))
sys.path.insert(0, os.path.join(ROOT, "cad"))
import capstan_test_stand as TS  # noqa: E402
ST_FOOT_END = TS.FOOT["y"][1]                      # the outboard end of a bracket's foot, from the abduction axis (negative: inboard)
SPLIT = json.load(open(os.path.join(STL, "print_split", "split.json"), encoding="utf-8"))
PL = json.load(open(os.path.join(ROOT, "cad", "print_plates", "plates.json"), encoding="utf-8"))
SL = json.load(open(os.path.join(ROOT, "cad", "print_plates", "sliced.json"), encoding="utf-8"))
S = json.load(open(os.path.join(STL, "summary.json"), encoding="utf-8"))
table = LG.table
J = B["joints"]
MOT = B["motor"]
PR3 = B["requirement_PR3"]

CSS = LG.CSS + """
  .test { border: 1px solid #C9CCD1; border-radius: 6px; padding: 6px 11px 4px; margin: 9px 0 11px; break-inside: avoid; }
  .test h3 { margin: 2px 0 4px; }
  .test table { margin: 4px 0 6px; }
  .test td.k { width: 62px; font-weight: 700; background: #EEF0F2; }
  .pass { background: #F3F7EE; }
  .from { color: #5A5E66; font-size: 9.4pt; }
  .gate { background: #2B2E33; color: #fff; padding: 2px 9px; border-radius: 4px; font-size: 11pt; margin-right: 8px; }
  td.fill { height: 26px; }
  .red { color: #B00020; font-weight: 700; }
"""


def f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def f2(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


def code(s):
    return f"<code>{s}</code>"


def test(num, title, how, passes, src, note=""):
    """One test: how to measure it, what passes, where the figure is from."""
    return f"""<div class="test">
<h3><span class="num">{num}</span>{title}</h3>
<table>
<tr><td class="k">How</td><td>{how}</td></tr>
<tr><td class="k">Pass</td><td class="pass">{passes}</td></tr>
<tr><td class="k">From</td><td class="from">{src}</td></tr>
</table>
{note}
</div>
"""


def rise(torque, lever_mm):
    """What the scale gains for a motor torque at the joint: kg."""
    return torque / (lever_mm / 1000.0) / G0


def level_rows(j, keys):
    d = J[j]
    lever = d["test_pose"]["lever_mm"]
    names = dict(walking_rms=("Walking, average (RMS)", f"walk {B['walk']} at 0.4 m/s, 'typical' world"),
                 walking_rms_worn_world=("Walking, average, 'worn' world", "the same walk with the drive and world at their worst"),
                 PR3_continuous=("Requirement PR-3, continuous", "docs/requirements.md"),
                 expected_continuous=("Expected continuous (a guess)", "0.45 N·m at the motor, never measured"),
                 walking_peak=("Walking, highest", "the same walk"),
                 PR3_peak=("Requirement PR-3, peak", "docs/requirements.md"),
                 design_peak=("Design peak", "1.274 N·m at the motor (Aaed Musa's figure for this rewind)"))
    out = []
    for k in keys:
        r = d["levels"][k]
        out.append((names[k][0], f1(r["torque_Nm"]), f2(r["current_A"]), f2(rise(r["torque_Nm"], lever)), names[k][1]))
    return out


def sliced_rows():
    """The print projects of this test and what OrcaSlicer made of each, from cad/print_plates/sliced.json."""
    done = {p["file"]: p for p in SL.get("projects", [])}
    rows = []
    for p in PL["projects"]:
        if p["file"][:2] not in ("01", "02", "03", "12"):
            continue
        d = done.get(p["file"])
        if d is None:
            res = '<span class="red">not sliced yet</span>'
            hours = grams = ""
        else:
            bad = []
            for q in d["plates"]:
                if q.get("warnings"):
                    bad.append(f"plate {q['plate']}: " + "; ".join(q["warnings"]))
                if q.get("parts_left_out"):
                    bad.append(f"plate {q['plate']}: left out " + ", ".join(q["parts_left_out"]))
                if q.get("furthest_line_past_the_bed_mm", 0) > 0:
                    bad.append(f"plate {q['plate']}: a line {q['furthest_line_past_the_bed_mm']:g} mm past the bed")
                if q.get("orcaslicer_says_outside"):
                    bad.append(f"plate {q['plate']}: OrcaSlicer says a part is outside the bed")
            res = "sliced clean: no warning, every part sliced, no line past the bed" if not bad else '<span class="red">' + "; ".join(bad) + "</span>"
            hours, grams = f1(d["hours"]), f"{d['grams']:.0f}"
        rows.append((code(p["file"]), p["what"], str(p["plates"]), str(p["parts"]), hours, grams, res))
    return rows


def build():
    hip, knee, col = J["hip"], J["knee"], J["collar"]
    lock = ST["abduction_lock"]
    reach = ST["reach_under_the_board"]
    sw = ST["sweep"]
    ld = ST["loads"]
    wl = B["whole_leg_standing"]
    hold = wl["walking_load_hold"]
    coupon = SPLIT["fit_coupon"]
    typ, worn = hip["drive_assumed"]["typical"], hip["drive_assumed"]["worn"]
    ctyp, cworn = col["drive_assumed"]["typical"], col["drive_assumed"]["worn"]
    ktyp, kworn = knee["drive_assumed"]["typical"], knee["drive_assumed"]["worn"]
    rope = B["rope"]
    rpm = MOT["no_load_rpm_at_supply"]
    hip_axis = ST["hip_axis_above_bench_top_mm"]
    foot_r = S["layout"]["foot_radius"]
    below = dict(knee=S["layout"]["thigh_mm"] + foot_r - hip_axis, hip=S["layout"]["calf_mm"] + foot_r - hip_axis, stand=ST["standing_foot_below_bench_top_mm"])
    clamp_rows = [r for r in ld["checks"] if r["part"].startswith("each clamp")]
    tight_walk = hip["preload_N"] + hip["levels"]["walking_rms"]["torque_Nm"] / (LG.P["hip"]["rope_centre_radius_sector_mm"] / 1000.0) / 2.0
    tight_walk_k = knee["preload_N"] + knee["levels"]["walking_rms"]["torque_Nm"] / (LG.P["knee"]["rope_centre_radius_sector_mm"] / 1000.0) / 2.0
    tight_worn_k = knee["preload_N"] + knee["levels"]["walking_rms_worn_world"]["torque_Nm"] / (LG.P["knee"]["rope_centre_radius_sector_mm"] / 1000.0) / 2.0
    span = LG.P["hip"]["free_span_mm"]
    # the second motor of test 3.10: a 5010, the 5008's housing with a 10 mm core in place of 8 mm. Every figure here is an estimate from the core's length
    core = 10.0 / 8.0
    t2 = round(LG.T_NEW / core)                                                    # turns a tooth for the same KV
    awg23_mm, awg23_area = 0.573, 0.258
    ohm2 = (t2 / LG.T_NEW) * ((LG.TURN_MM + 4.0) / LG.TURN_MM) * (LG.AWG24_AREA / awg23_area)   # its winding's resistance against the 5008's
    gain2 = ohm2 ** -0.5                                                           # all-day torque against the 5008's, at the same heat
    at_motor = lambda k: knee["levels"][k]["torque_Nm"] / (knee["ratio"] * MOT["drive_efficiency_assumed"])
    tight2 = hip["preload_N"] + core * hip["rope_pull_at_peak_N"] / 2.0
    pluck = 4.0 * hip["preload_N"] * 2.0 / span
    h = []
    A = h.append

    # ------------------------------------------------------------------ title, gates
    A(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CHASE: bench test of the front left leg</title>
<style>{CSS}</style></head>
<body>
<h1>CHASE: bench test of the front left leg</h1>
<p class="sub">The stand that holds one leg on a bench, and the tests the leg has to pass before the other three are built. Team SP27-26. First issue, 11 December 2026.</p>
<div class="note"><b>What this is, and what it is not.</b>
One leg is built and tested first. This guide gives the order of the tests (five gates), how to make each measurement with a scale, a thermometer and a ruler, and the figure each one has to reach.
Every pass figure is taken from this repository: the requirements, the load checks, and the walking simulation of the walk <code>{B['walk']}</code>. Each test names its file.
<b>Nothing here has been printed, built or measured.</b> The figures are design figures, simulation results and estimates, and several rest on the motor's continuous torque, which is a guess until test 3.8 is run.
Where the repository has no figure, the guide says so (section F).</div>

<h2>A. The gates</h2>
<p>Each gate is passed before the next is started. A gate that fails is reported, not worked round: a change to the robot's drawing is the team's decision.</p>
{table(["Gate", "What is done", "Passed when", "Can start"],
       [("<b>0</b> Fit coupon", "Print the coupon with the robot's filament and settings.", f"The key pushes by hand into the socket with {SPLIT['clearance_chosen_mm']:g} mm clearance.", "now"),
        ("<b>1</b> Print the leg", "Print the stand, the leg's rope parts and its structure. Put the leg together dry.", "Every part is there and to size, the joints turn freely over their whole travel, the leg goes on the stand.", "after gate 0"),
        ("<b>2</b> Rope it", "Wind and tension the hip rope (later the knee's and abduction's).", "The rope stays in its grooves and on its rim over the whole travel; the marks have not moved after a day.", "when the motor's mount and the drum's fixing are drawn"),
        ("<b>3</b> One actuator alone", "The hip motor drives the thigh on the stand, abduction locked.", "No slip at the motor's peak; torque for each amp, friction, slack and the motor's all-day current are inside their figures.", "after gate 2, with the bench program"),
        ("<b>4</b> The whole leg", "Hip and knee together, then abduction.", f"Joint range, peak torque, ten minutes at walking load under {MOT['winding_stop_C']:.0f} °C at the windings, the walk's motion replayed.", "after gate 3; abduction when its sector's joint is drawn")])}
<div class="wait"><b>What gates 2 to 4 wait on.</b> The motor's bolt pattern in the inner plate, the drum's fixing to the motor's bell, the encoder magnet's holder and the driver board's mount are not drawn: they need a TYI 5008 in the hand
(leg build guide, section 7). The abduction sector's joint to its hub is not drawn either, so nothing yet carries the abduction motor's torque. Gates 0 and 1 wait on nothing.</div>
""")

    # ------------------------------------------------------------------ what you need
    A(f"""<h2 style="margin-top:14px">B. What you need</h2>
<div class="two">
<div>
<h3>To measure with</h3>
{table(["Tool", "For"],
       [("Platform scale, 15 kg or more, reading to 10 g (a parcel or luggage platform scale; a bathroom scale reads too coarsely)", "the foot's push: hip and knee torque"),
        ("Hanging scale, 10 kg or more (a luggage scale)", "abduction torque, friction with the motor off, rope tension"),
        ("Thermometer with a probe (a thermocouple meter); an infrared one as well if there is one", "windings, motor case, the print beside the motor, the driver board"),
        ("Ruler and a square; a dial gauge on a stand if there is one", "slack at the foot, travel"),
        ("Phone with an angle app, or a digital angle gauge", "joint angles, the real ratio"),
        ("Calipers", "printed parts"),
        ("Paint pen", "the slip marks on the rope"),
        ("Watch or timer", "the heat tests")])}
</div>
<div>
<h3>To run it</h3>
{table(["Item", "Note"],
       [("The stand (section C)", "three printed brackets, a board, two clamps, M6 hardware"),
        ("A box or stool and blocks under the scale", f"the scale's top stands {below['knee']:.0f}, {below['hip']:.0f} or {below['stand']:.0f} mm below the bench's top, by test (section C.4)"),
        (f"A {MOT['supply_V']:.0f} V supply with a current limit, and its switch within reach", "the switch is the emergency stop"),
        ("Driver boards on the motors under test (MKS XDrive Mini, ODrive 0.5.1 firmware)", "set up as in the leg build guide, section 6"),
        ("One 5010 motor beside the three 5008s (test 3.10)", "same housing, longer core; rewound and tested like the others, to choose the motor for the other nine"),
        ("The bench program", "from the robot-control work in <code>robot/</code>: what it has to do is listed in section E"),
        ("Eye protection", f"a rope carries up to {hip['tight_side_N']:g} N at the motor's peak")])}
</div>
</div>
<div class="note"><b>Safety.</b> The leg can press its foot down with more than {hip['levels']['design_peak']['torque_Nm'] / 0.23 / G0:.0f} kg and swing the foot faster than a hand can follow.
Keep hands out of the leg's sweep whenever the supply is on. Begin every new test at a current limit of {LG.I_CONT:.0f} A. Raise it only for the tests that say so, and only for the seconds they say.
Stop at once if a paint mark has moved, a rope has left a groove, or a print creaks or shows a white line.</div>
""")

    # ------------------------------------------------------------------ the stand
    A(f"""<section class="page">
<h2>C. The stand</h2>
<p>On the robot a leg's carriage turns on two hubs: the short hub in the nose plate, the long hub in the body's brace and wall, with the abduction motor between those two.
The stand is that corner of the body and nothing else: three printed brackets with the robot's own bearing seats at the robot's own spacing, screwed along the edge of a board. The leg goes on the stand exactly as it goes on the robot
and comes off unchanged. The board is clamped to a bench with that edge standing out past the bench, so the leg hangs beside the board and swings under it. Drawn in <code>cad/capstan_test_stand.py</code>.</p>
<img class="mid" src="img/stand.png" alt="The stand alone">
<p class="small" style="text-align:center">The stand alone. Orange: the three printed brackets.</p>
<img class="mid" src="img/stand_leg.png" alt="The leg on the stand, its foot on a scale">
<p class="small" style="text-align:center">The leg on the stand, standing with its foot on a scale. Seen from the tail side.</p>
<h3>C.1 Parts</h3>
{table(["Printed (print project <code>12_test_stand.3mf</code>)", "On the bed, mm", "cm³", "Holds"],
       [(code(r["file"]), " x ".join(f"{v:.0f}" for v in r["on_the_bed_mm"]), f1(r["volume_cm3"]), r["what"]) for r in ST["printed"]], right=(1, 2))}
<p class="small">Each bracket prints flat with its bearing seat face down, the foot and ribs standing up, no supports, with the settings of the leg's structure (4 walls, 40 % fill). None is cut: all fit the 220 mm bed.</p>
{table(["Bought or from the workshop", "How many", "Note"],
       [(r["item"] + (f", {' x '.join(f'{v:.0f}' for v in r['size_mm'])} mm" if "size_mm" in r else "") + (f", {r['length_mm']} mm long" if "length_mm" in r else ""), str(r["count"]), r["note"]) for r in ST["bought"]], right=(1,))}
<h3>C.2 The board</h3>
<img class="fit" src="img/stand_drill.png" alt="The board's six holes">
<p>Six 6.5 mm holes, measured from the board's tail end and from its outboard edge (the edge the leg hangs beside). Easier than measuring: put the brackets on the tie rods, stand them on the board with the outboard end of each foot
{-ST_FOOT_END - ST['board']['outboard_edge_inboard_of_axis_mm']:.0f} mm in from the edge, and drill through the feet. Countersink each hole from below until an M6 countersunk head sits flush: the board's underside has to stay flat on the bench.</p>
<h3>C.3 Putting it together</h3>
<ol>
<li>Press a 30 x 42 x 7 bearing into each bracket, and the 6 x 19 x 6 bearing into the brace bracket's small seat. They are the robot's own bearings and go into the body afterwards.</li>
<li>Run an M6 screw once through each of the two {lock['hole_printed_mm']:g} mm holes in the nose bracket, so it cuts its thread, and take it out again.</li>
<li>Put the wall and the brace bracket on the two M6 tie rods, a nut and a washer on each side of each plate. Set the two plates {ST['printed'][1]['plate_along_the_body_mm'][0] - ST['printed'][0]['plate_along_the_body_mm'][1]:.1f} mm apart, face to face, and parallel.
With the leg: the brace bracket goes on the carriage's long hub first, then the abduction sector, then the wall bracket, as in the body.</li>
<li>Slide the nose bracket on to the short hub. Leave 1.5 mm between each bracket and the carriage's end plate (a 1.5 mm drill shank is a gauge). As on the robot, those two gaps are all that stops the carriage sliding along its hubs.</li>
<li>Screw the three brackets to the board: an M6 x 35 countersunk screw from below through each hole, a washer and a nut on the bracket's foot.</li>
<li>Clamp the board to the bench (C.4). Turn the carriage by hand through its ±30° before fitting anything else: nothing may touch.</li>
</ol>
<h3>C.4 The bench, the clamps and the scale</h3>
<p>With the foot swung in as far as abduction goes, the leg reaches under the board. How far the board has to stand out past the bench's edge depends on the bench:</p>
{table(["Bench", "Board's outboard edge past the bench's edge", "Why"],
       [("Closed below its top (a cabinet, drawers, a rail)", f"<b>{reach['overhang_for_a_bench_closed_below_its_top_mm']:.0f} mm</b> (as drawn)", f"the leg reaches {reach['deepest_reach_mm']:.0f} mm inboard of the board's edge at its deepest; {ST['sweep']['gap_asked_mm'] * 5:.0f} mm is kept"),
        ("Open table, top up to 50 mm thick, nothing hanging under it", f"<b>{reach['overhang_for_an_open_table_with_a_top_up_to_50_mm_thick_mm']:.0f} mm</b>", "the leg swings in below the top")], right=())}
{table(["Depth below the bench's top, mm"] + [f"{r['below_the_bench_top_mm'][0]} to {r['below_the_bench_top_mm'][1]}" for r in reach["by_depth"]],
       [["Leg reaches inboard of the board's edge, mm"] + [f"{r['leg_reaches_inboard_of_the_boards_edge_mm']:.0f}" for r in reach["by_depth"]]], right=tuple(range(1, 8)))}
<p class="small">Anything fixed under the bench has to stay 25 mm further in than the reach at its own depth. The hip axis stands {hip_axis:.0f} mm above the bench's top.</p>
<ul>
<li><b>Clamps.</b> One F-clamp at each end of the board where it crosses the bench's edge, its pad about 45 mm back from the edge. With the board {reach['overhang_for_a_bench_closed_below_its_top_mm']:.0f} mm out and the foot pressed as hard as the two leg motors can
({ld['taken']['foot_pressed_down_N']:.0f} N), each clamp has to hold {clamp_rows[0]['value']:.0f} N: a screw F-clamp does (about 1,500 N), a one-handed bar clamp (about 650 N) does not. On an open table the load is {clamp_rows[2]['value']:.0f} N.</li>
<li><b>The scale</b> stands on a box or stool with blocks. Its top is {below['knee']:.0f} mm below the bench's top for the knee test, {below['hip']:.0f} mm for the hip test and {below['stand']:.0f} mm for the standing tests. The box must not rock, and must carry 20 kg.</li>
</ul>
<h3>C.5 The abduction lock</h3>
<img class="mid" src="img/stand_lock.png" alt="The two lock screws in the nose bracket">
<img class="mid" src="img/stand_lock_plan.png" alt="How the two screws hold the end plate">
<p>The foot stands {lock['loads']['foot_outboard_of_the_abduction_axis_mm']:g} mm outboard of the abduction axis, so a push on the foot also turns the carriage. For the hip and knee tests the carriage is locked:
two M6 x 20 screws go through the nose bracket, one above the axis and one below, and their ends stand beside the inboard edge of the carriage's nose end plate. The push then goes into the stand, and the tests can run with no abduction drive on the leg.</p>
<ul>
<li><b>To lock:</b> put a nut and then a washer on each screw, up against its head. With the carriage upright (abduction 0), screw each into its hole until the washer seats on the bracket, and nip it up. The nut and washer set how far the end stands out ({lock['end_stands_out_of_the_seat_face_mm']:g} mm).</li>
<li><b>To free:</b> take both screws out. Do this before any abduction test, and before turning the carriage by hand.</li>
<li>Locked, the carriage can still turn {lock['carriage_can_still_turn_deg']['foot_outboard']:g}° with the foot going outboard and {lock['carriage_can_still_turn_deg']['foot_inboard']:g}° inboard, from the {lock['gap_to_the_end_plates_edge_as_drawn_mm']:g} mm drawn beside each screw. That play does not enter a hip or knee reading.</li>
</ul>
<h3>C.6 What was checked on the drawing</h3>
{table(["Check", "Result"],
       [(f"The whole leg swept through abduction, hip and knee ({sw['poses']} poses) against the brackets, tie rods, screws, board, clamps and a bench closed below its top",
         f"nothing closer than {sw['smallest_gap_to_anything_else_mm']:g} mm, apart from the robot's own running gaps; {sw['gap_asked_mm']:g} mm was asked"),
        ("The robot's own running gaps", "; ".join(f"{r['stand']} to {'the carriage' if r['link'] == 'scapula' else 'the ' + r['link']} {r['gap_mm']:g} mm" + (f" (the body's own plate: {r['the_robots_own_plate_gap_mm']:g} mm)" if "the_robots_own_plate_gap_mm" in r else "") for r in sw["the_robots_own_running_gaps"])),
        ("The abduction motor, drum, pin, bearings, board and cover", "sit in the brackets as they sit in the body's core; no overlap"),
        ("The lock screws, with hip and knee moved over their whole travel", f"nearest part of the carriage after the end plate: {lock['nearest_parts_of_the_carriage'][1]['part'].replace('_', ' ')} at {lock['nearest_parts_of_the_carriage'][1]['gap_mm']:g} mm; no moving link within {min(lock['nearest_moving_link_over_hip_and_knee_travel_mm'].values()):g} mm"),
        ("Strength, by hand formulas, the foot pressed with " + f"{ld['taken']['foot_pressed_down_N']:.0f} N", "; ".join(f"{r['part']}: factor {float(r['safety_factor']):g}" for r in ld["checks"][:4]) + f"; lock screw's seat in the bracket: factor {lock['loads']['safety_factor']:g}"),
        ("Out of line", "nothing" if not ST["out_of_line"] else '<span class="red">' + "; ".join(ST["out_of_line"]) + "</span>")])}
<p class="small">These are checks of the drawing with hand formulas, printed parts taken at 70 % of solid as in <code>docs/chase-dog/capstan_loads.json</code>. They are not a test. Not drawn on the stand, as on the robot: the abduction motor's bolt circle in the wall bracket and its driver board's mount.</p>
<img class="wide" src="img/stand_travel.png" alt="The leg at the ends of each joint's travel on the stand">
<p class="small">The leg at the ends of each joint's travel on the stand. Top row seen from the nose, bottom row from outboard (clamps and bench left out of the bottom row).</p>
</section>
""")

    # ------------------------------------------------------------------ gate 0, gate 1
    A(f"""<section class="page">
<h2><span class="gate">Gate 0</span>The fit coupon</h2>
{test("0.1", "Key clearance of this printer",
      f"Print {code(coupon['files'][0])} and {code(coupon['files'][1])} (print project {code('01_fit_coupon.3mf')}), both flat, with the filament and the settings meant for the robot. "
      f"The bar has six sockets with {', '.join(f'{c:g}' for c in coupon['sockets_clearance_mm'])} mm of clearance, marked by one to six notches. Push the key into each by hand, without a tool.",
      f"The tightest socket the key goes into by hand is the <b>{SPLIT['clearance_chosen_mm']:g} mm</b> one (five notches), and the key does not rock in it. "
      f"If the tightest is another socket, stop: the cut parts are drawn with {SPLIT['clearance_chosen_mm']:g} mm and are made again with the printer's own figure before anything else is printed.",
      "cad/capstan_split.py and its report print_split/split.json; leg build guide, section 5.1")}
<p class="small">A wider gap than drawn is not a pass either: the keys locate the two halves of each cut plate, and a loose key lets them sit out of line.</p>

<h2 style="margin-top:14px"><span class="gate">Gate 1</span>Print the leg</h2>
<h3>The print projects</h3>
{table(["Project", "What", "Plates", "Parts", "Hours", "Grams", "Sliced in OrcaSlicer"], sliced_rows(), right=(2, 3, 4, 5))}
<p class="small">The projects are in <code>cad/print_plates/</code>, made by <code>cad/capstan_plates.py</code>, with tree (auto) supports switched on. Parts drawn to print without supports carry their own setting. A project is printed only once it has sliced with no error, no warning, every part sliced and no line past the bed.
From <code>02_rope_parts.3mf</code> only the plate named "front left leg" is needed for this test.</p>
{test("1.1", "Every part, to size",
      "Check the parts off against the plate lists in <code>cad/print_plates/plates.json</code>. With calipers measure, on the two carriage plates, the thigh and each bracket: the plate thickness (7.0 mm), a 42 mm bearing seat, and one key or socket.",
      "Every part present; each measured size within <b>0.10 mm</b> of the drawing. That is how far off the test fits in the model assumed a printed surface could be.",
      "leg build guide, section 5.1 (print_split/split.json: print errors tried)")}
{test("1.2", "Weight of the printed leg",
      "Weigh all the printed parts of the leg together, without the stand, bearings, screws or motors.",
      f"No more than 10 % over <b>{S['printed_g']['one_leg']:,} g</b>, the print in one leg as drawn: 10 % is the margin the simulation's masses carry.",
      "summary.json (printed_g); sim/capstan/capstan_model.py (10 percent margin)")}
{test("1.3", "Dry assembly and free travel",
      "Put the leg together without ropes, motors or the knee spring (leg build guide, section 5). Put it on the stand with the lock screws out. Move each joint by hand from one end of its travel to the other, with an angle gauge on the link.",
      f"Abduction reaches <b>{col['range_deg'][0]:g}° and +{col['range_deg'][1]:g}°</b>; the hip <b>{hip['range_deg'][0]:g}° to {hip['range_deg'][1]:g}°</b>; the knee <b>{knee['range_deg'][0]:g}° to {knee['range_deg'][1]:g}°</b>, "
      f"with the shank's angle to the carriage (hip + knee) between {B['shank_range_deg'][0]:g}° and +{B['shank_range_deg'][1]:g}°. Nothing rubs or binds, the leg touches no part of the stand, and each joint falls under its own weight when let go.",
      "summary.json (layout: range_rad, shank_range_rad); stand.json (sweep)",
      '<p class="small">Angles: abduction 0 is the leg\'s plane upright, positive with the foot outboard. Hip 0 is the thigh hanging straight down, positive with the knee towards the tail. Knee 0 would be the shank in line with the thigh; it is always negative.</p>')}
</section>
""")

    # ------------------------------------------------------------------ gate 2
    A(f"""<section class="page">
<h2><span class="gate">Gate 2</span>Rope it</h2>
<p>Wind and tension the rope as in the leg build guide, sections 4.6 to 4.8. Rope the <b>hip</b> first; the knee's rope and the two abduction ropes pass this same gate when their turn comes.
Only the low-creep rope is used ({rope['name']}).</p>
{test("2.1", "The rope stays where it is drawn",
      "Turn the joint by hand ten times from one end of its travel to the other. Watch the rope on the motor drum and on the sector's rim.",
      f"The rope lies in its groove at every turn, never climbs a groove's wall and never reaches the drum's end. At each end of the travel some rim is still under the rope "
      f"(drawn: {hip['rim_left_under_rope_at_end_of_travel_deg']:g}° of rim on hip and knee, {col['rim_left_under_rope_at_end_of_travel_deg']:g}° on abduction).",
      "docs/leg-build/rope_plan.py; leg build guide, section 4.6")}
{test("2.2", "The ratio, by counting turns",
      "Mark the motor drum. Move the joint through its whole travel and count the drum's turns.",
      f"Hip: <b>{hip['motor_turns_over_travel']:g} turns</b> over {hip['travel_deg']:g}°. Knee: <b>{knee['motor_turns_over_travel']:g}</b> over {knee['travel_deg']:g}°. Abduction: <b>{col['motor_turns_over_travel']:g}</b> over {col['travel_deg']:g}°. "
      "Within a quarter turn. The exact ratio is measured in test 3.3.",
      "docs/leg-build/rope_plan.py (motor_turns_over_travel)")}
{test("2.3", "Standing tension",
      f"Tension by the take-up in the build guide (about {hip['stretch_at_preload_mm'] / 0.5 / 2:.1f} turns of each M3 tensioner on a hip or knee rope). As a rough check, hook the hanging scale to the middle of a free span "
      f"({span:.0f} mm long on the hip) and pull it 2 mm sideways against a ruler.",
      f"About <b>{pluck / G0:.1f} kg</b> on the scale for 2 mm at the planned <b>{hip['preload_N']:g} N</b> (force = 4 x tension x deflection / span). Never under {hip['least_preload_N']:g} N on a leg rope ({col['least_preload_N']:g} N on an abduction rope), "
      f"which would read {4.0 * hip['least_preload_N'] * 2.0 / span / G0:.1f} kg. This check is good to a quarter at best; the proof of the tension is the slip test (3.5).",
      "docs/leg-build/rope_plan.py (preload_N, free_span_mm); leg build guide, section 4.7",
      '<p class="small">If the span cannot be reached with the scale inside the carriage, leave this check out and rely on the take-up and the slip test.</p>')}
{test("2.4", "Settling over a day",
      "Put a paint mark across the rope and the motor drum, and one across the rope and the rim's end. Leave the joint a day. Then bring the tension back and count the turns each tensioner needed.",
      "Both marks where they were. The turns needed are written down. <b>The repository has no figure for how much tension a rope may lose</b>: the build guide says only to expect to re-tension once or twice, then rarely. A rope that needs tightening a third time is reported.",
      "leg build guide, section 4.8")}
</section>
""")

    # ------------------------------------------------------------------ gate 3
    hip_rows = level_rows("hip", ("walking_rms", "PR3_continuous", "expected_continuous", "PR3_peak", "walking_peak", "design_peak"))
    A(f"""<section class="page">
<h2><span class="gate">Gate 3</span>One actuator alone: the hip</h2>
<p>The carriage is on the stand with the <b>abduction lock in</b>. Only the hip motor, its drum, its rope and the thigh are needed; the shank may hang from the knee or be left off.
The thigh is the lever: its knee end rests on the platform scale, <b>{hip['test_pose']['lever_mm']:g} mm</b> from the hip axis, with the thigh level and pointing to the tail (hip 90°).</p>
<div class="note"><b>How the scale reads the motor's torque.</b> Read the scale with the motor's current at zero and the thigh resting on it: that is the leg's own weight. Then
<b>torque at the joint = (reading - reading at zero current) x 9.81 x lever</b>, with the reading in kg and the lever in metres. In the tables below, "scale rises by" is that difference.</div>
{test("3.1", "The motor, before the rope is on",
      f"As in the leg build guide, sections 3.6 and 6: lead-to-lead resistance on all three pairs; KV by spinning the rotor with a drill; then the driver's motor and encoder calibration, and a slow turn each way. "
      f"Then let the motor run free at {MOT['supply_V']:.0f} V and read its speed from the driver.",
      f"The three resistances agree within 5 % (about {2 * LG.PHASE_OHM:.1f} ohm is expected, our estimate). KV between <b>{MOT['kv_accepted'][0]} and {MOT['kv_accepted'][1]}</b>. The calibration ends without an error and the motor turns smoothly both ways. "
      f"Free speed at least <b>{rpm * 0.85:.0f} rpm</b> (design {rpm} rpm; the worst drive the walk was tested with has 0.85 of that). At the hip that is {hip['no_load_speed_worn_world_rad_s']:g} rad/s, against the {PR3['speed_rad_s']:g} rad/s requirement PR-3 names.",
      "leg build guide, sections 3.6 and 6; summary.json (no_load_speed_rad_s); capstan_real_" + B["walk"] + ".json (worlds: no_load_speed_scale)")}
{test("3.2", "Travel and the driver's limits",
      f"With the rope on, at a current limit of {LG.I_CONT:.0f} A, move the thigh slowly to each end of its travel and note the motor's angle at each. Set the driver's position limits a few degrees inside.",
      f"The thigh reaches <b>{hip['range_deg'][0]:g}° and {hip['range_deg'][1]:g}°</b> with the rope still on the rim. The joint has no hard stop that protects the rope, so the limits are the protection: no later test runs without them.",
      "summary.json (range_rad); leg build guide, section 6")}
{test("3.3", "The real ratio",
      "Turn the thigh through 90° against the angle gauge and read how far the motor turned.",
      f"Written down, and used in the software in place of {hip['ratio']:g}. Expected: {hip['ratio'] * 0.25:.2f} motor turns for 90°. The build guide expects the real figure a few percent off; more than 5 % off is reported.",
      "summary.json (ratio); leg build guide, section 6")}
{test("3.4", "Friction",
      "Thigh off the scale. The bench program moves the thigh slowly (about 0.2 rad/s) up and then down through the same 40°, and logs the motor's current. Friction at the joint = half the difference between the current going up and going down, x "
      f"{hip['torque_per_amp_Nm']:g} N·m per amp. Without the program: motor unplugged, pull the knee end slowly up with the hanging scale and let it slowly down; friction = half the difference of the two readings x 9.81 x 0.23.",
      f"<b>{typ['dry_friction_Nm']:g} N·m or less</b> ({typ['friction_as_current_A']:.2f} A, or {typ['friction_as_force_at_lever_N'] / G0 * 1000:.0f} g on the hanging scale): what the 'typical' drive of the walking tests has. "
      f"Up to {worn['dry_friction_Nm']:g} N·m ({worn['friction_as_current_A']:.2f} A) the walk was still tested, as 'worn'; above that it was not.",
      "capstan_real_" + B["walk"] + ".json (worlds: dry_friction_Nm)")}
{test("3.5", "Slip",
      f"The leg build guide's slip test (section 4.7). Thigh level on the scale. Raise the current limit and drive the motor down against the scale in steps of 2 A up to <b>{LG.I_PEAK:.0f} A</b> (the motor's peak, {MOT['peak_Nm']:g} N·m), one second a step. "
      "Then the other way: tie the knee end down, through the hanging scale, to something that cannot lift, and drive up in the same steps. Look at the paint mark on the drum after every step.",
      f"<b>The mark has not moved</b> at {LG.I_PEAK:.0f} A, in both directions. If it moves: half a turn more on each tensioner and again. If it still slips with half as much take-up again as planned, stop: the answer is then a change to the design, not more tension.",
      "leg build guide, section 4.7; rope_plan.py (tight side " + f"{hip['tight_side_N']:g} N at peak, rope's working load {rope['makers_work_load_N']:g} N)")}
{test("3.6", "Torque for each amp, and peak torque",
      "Thigh level on the scale. Read the scale at zero current. Then command 2, 4, 6, 8, 10, 12 and 14 A, pressing down; above 5 A hold each for two seconds only and wait a minute between steps. Write down the scale's reading at each.",
      f"Torque for each amp (the slope) at least <b>{0.95 * hip['torque_per_amp_Nm']:.2f} N·m per amp</b> (design {hip['torque_per_amp_Nm']:g}; the 'typical' drive has 0.95 of it, the 'worn' one 0.85 = {0.85 * hip['torque_per_amp_Nm']:.2f}). "
      f"At {LG.I_PEAK:.0f} A the scale has risen by at least <b>{rise(PR3['peak_Nm']['hip'], 230):.2f} kg</b> (PR-3's {PR3['peak_Nm']['hip']:g} N·m for a hip); the design figure is {rise(hip['peak_Nm'], 230):.2f} kg ({hip['peak_Nm']:g} N·m). "
      f"The same drive at the knee has to reach {PR3['peak_Nm']['knee']:g} N·m, so a hip that stops short of {rise(PR3['peak_Nm']['knee'], 230):.2f} kg is reported.",
      "docs/requirements.md (PR-3); summary.json (peak_Nm, ratio); capstan_real_" + B["walk"] + ".json (worlds: motor_strength)")}
{table(["Hip, thigh level, lever 230 mm", "Torque at the joint, N·m", "Motor current, A", "Scale rises by, kg", "Where the figure is from"], hip_rows, right=(1, 2, 3))}
{test("3.7", "Slack (backlash)",
      "The driver holds the motor's position. Push the knee end up and then down with about 200 g on the hanging scale, and read how far it moves between the two on a dial gauge or a ruler at the knee pin. "
      "Subtract what the motor itself turned (from the log, divided by the ratio, x 230 mm).",
      f"<b>{typ['slack_at_lever_mm']:.1f} mm or less</b> at the knee pin ({typ['slack_rad']:g} rad, {typ['slack_deg']:g}°): the 'typical' drive. Up to {worn['slack_at_lever_mm']:.1f} mm ({worn['slack_rad']:g} rad) is the 'worn' drive the walk was still tested with.",
      "capstan_real_" + B["walk"] + ".json (worlds: slack_rad)",
      f'<p class="small">The same set-up with a dial gauge gives the drive\'s stiffness: press with a known torque and read the deflection. The walking tests took {typ["rope_stiffness_Nm_rad"]:,} N·m/rad at hip and knee ("typical") and {worn["rope_stiffness_Nm_rad"]:,} ("worn"): '
      f'at 10 N·m that is {10.0 / typ["rope_stiffness_Nm_rad"] * 230:.2f} mm and {10.0 / worn["rope_stiffness_Nm_rad"] * 230:.2f} mm at the knee pin. Too small to read with a ruler.</p>')}
{test("3.8", "Heat: the motor's all-day current",
      f"The build guide's heat test (section 6), on the first rewound motor. Thigh level on the scale so the rotor is held. Thermometer probe against the windings. Step the current up from 2 A in 1 A steps, <b>ten minutes a step</b>. "
      "Each minute write down: windings, motor case, the printed plate beside the motor, the rope on the drum, the driver board. Stop at the first step where the windings pass "
      f"{MOT['winding_stop_C']:.0f} °C. The step before it is the motor's all-day current.",
      f"All-day current <b>{LG.I_CONT:.0f} A or more</b> ({MOT['continuous_Nm_a_guess']:g} N·m at the motor, {hip['expected_continuous_Nm']:g} N·m at the hip): every continuous figure in the repository rests on this guess. "
      f"The rope on the drum stays under <b>{rope['no_creep_claim']['below_C']:g} °C</b>: its maker's no-creep claim holds only below that. "
      "<b>The repository has no figure for the printed plate beside the motor</b>; PLA softens near 55 to 60 °C (a general figure), so write its temperature down and report anything over 50 °C.",
      "leg build guide, section 6; capstan_dog.py (the rope's creep claim); capstan_twin_knees_back.json (expected_continuous_torque_Nm)",
      '<p class="small">If the all-day current comes out under 5 A, the continuous torque of every joint falls with it, and the walking tests have to be judged again with the measured figure before more legs are built.</p>')}
{test("3.9", "Ten minutes at walking load",
      f"Thigh level on the scale. Command <b>{hip['levels']['walking_rms']['current_A']:.2f} A</b> pressing down ({hip['levels']['walking_rms']['torque_Nm']:g} N·m, the hip's average in the walk) and hold it ten minutes. Log the same five temperatures each minute, and the motor's angle.",
      f"The scale has risen by about {rise(hip['levels']['walking_rms']['torque_Nm'], 230):.2f} kg and stays there. Windings under <b>{MOT['winding_stop_C']:.0f} °C</b> and no longer rising by more than 1 °C in the last two minutes (our rule: the repository has none for 'settled'). "
      f"Rope under {rope['no_creep_claim']['below_C']:g} °C. The motor's angle has not crept by more than {typ['slack_rad']:g} rad at the joint (our rule), and the paint marks have not moved. "
      f"The tight side of the rope is then {tight_walk:.0f} N, under the {rope['no_creep_below_N']} N (20 % of its breaking load) below which its maker claims no creep.",
      "capstan_real_" + B["walk"] + ".json (typical, forward_0.4: hip rms_Nm); leg build guide, section 6; summary.json (rope)",
      '<p class="small">A joint held still reproduces the heat of the current in the windings, not the losses of a turning motor, and the walk\'s current comes in bursts. The simulation puts the walk\'s winding heat at '
      f'{B["walking"]["winding_heat_W_twelve_motors"]:g} W for twelve motors, {B["walking"]["heat_over_what_the_motors_can_shed"]:g} of what they can shed by its estimate.</p>')}
{test("3.10", "A second motor beside it: one 5010",
      "One 5010 is bought with the three 5008s: the same 58 mm housing with a 10 mm core in place of 8 mm (seen at RobotDigg on 13 December 2026 as BM5010, USD 38, beside its 5008 at USD 29). "
      "Before anything else measure it: diameter, length, bolt pattern, shaft and mass, and write down whether it fits the hip motor's place in the carriage. Open it and count the turns, the wire and the connection, as for the 5008. "
      f"Rewind it in star for the same 90 KV: about <b>{t2} turns a tooth of {awg23_mm:.2f} mm wire</b> (23 AWG), which is the 5008's {LG.T_NEW} turns x 8/10 with the same copper in the slot (our estimate; trial-wind one tooth first). "
      "Then run tests 3.1 and 3.8 on it exactly as on the 5008, in the hip motor's place. If it does not fit the carriage, run test 3.8 on both motors out of it: each screwed to the same printed plate, rotor held, same probe places, same room.",
      f"KV between {MOT['kv_accepted'][0]} and {MOT['kv_accepted'][1]}, as for the 5008. For each motor: <b>all-day torque = all-day current x 8.27 / its measured KV</b>. "
      f"<b>No pass figure: the two results are the answer.</b> Expected for the 5010: about {gain2:.2f} times the 5008's all-day torque (our estimate: {ohm2:.2f} of the heat at the same torque). "
      f"What it is weighed against: the knee's average in the walk is {at_motor('walking_rms'):.2f} N·m at the motor, and {at_motor('walking_rms_worn_world'):.2f} N·m with the body a quarter heavier and the drive worn; the 5008's guess is {MOT['continuous_Nm_a_guess']:g} N·m. "
      "Which motor the other nine are is then chosen from the two measured figures, before they are bought.",
      "RobotDigg's listing (BM5008, BM5010); leg build guide, section 3; capstan_real_" + B["walk"] + ".json (typical and worn, forward_0.4: knee rms_Nm)",
      f'<p class="small">Keep the 5010\'s current limit at {LG.I_PEAK:.0f} A. Its longer core could give about a quarter more peak torque, but at {hip["ratio"]:g}:1 the rope\'s tight side would then be {tight2:.0f} N, over its maker\'s working load of {rope["makers_work_load_N"]:g} N. '
      'What the 5010 can add on this drive is all-day torque, not peak torque. If only 24 AWG wire is at hand, the same '
      f'{LG.T_NEW} turns give about {MOT["kv"] / core:.0f} KV: the comparison still holds, because it is made in torque.</p>')}
</section>
""")

    # ------------------------------------------------------------------ gate 4
    knee_rows = level_rows("knee", ("walking_rms", "walking_rms_worn_world", "expected_continuous", "PR3_continuous", "PR3_peak", "design_peak"))
    col_rows = level_rows("collar", ("walking_rms", "PR3_continuous", "expected_continuous", "walking_peak", "PR3_peak", "design_peak"))
    kp, hp = knee["test_pose"], hip["test_pose"]
    A(f"""<section class="page">
<h2><span class="gate">Gate 4</span>The whole leg</h2>
<p>Hip and knee are both roped and driven. The abduction lock stays in until test 4.7. Run the tests first <b>without the knee spring</b>: the model's spring is a drawn one and no catalogue spring is chosen yet.</p>
<img class="wide" src="img/pulls.png" alt="Where the scale stands or pulls in each torque test">
<div class="note"><b>Why these poses.</b> The knee motor sits in the carriage and sets the shank's angle to the carriage through the crank and the rod. So a push straight down on the foot loads each motor by the <i>level</i> length of its own link:
the hip motor by the thigh's, the knee motor by the shank's. Thigh hanging and shank level: only the knee motor works against the scale, with a lever of {kp['lever_mm']:g} mm. Thigh level and shank hanging: only the hip motor, {hp['lever_mm']:g} mm.
In each pose the other motor only holds its link in place.</div>
{test("4.1", "The knee motor: tests 3.2 to 3.7 again",
      f"Pose: thigh hanging straight down (hip 0°), shank level (knee -90°), foot on the scale. Lever <b>{kp['lever_mm']:g} mm</b>. Travel and limits, the real ratio (shank through 90°: {knee['ratio'] * 0.25:.2f} motor turns), friction, slip to {LG.I_PEAK:.0f} A both ways, "
      "torque for each amp and peak, slack at the foot. The hip motor holds the thigh upright throughout.",
      f"Shank to carriage from <b>{B['shank_range_deg'][0]:g}° to +{B['shank_range_deg'][1]:g}°</b>. Friction {ktyp['dry_friction_Nm']:g} N·m or less ({ktyp['friction_as_current_A']:.2f} A). No slip at {LG.I_PEAK:.0f} A. "
      f"At least {0.95 * knee['torque_per_amp_Nm']:.2f} N·m per amp. At {LG.I_PEAK:.0f} A the scale has risen by at least <b>{rise(PR3['peak_Nm']['knee'], kp['lever_mm']):.2f} kg</b> (PR-3: {PR3['peak_Nm']['knee']:g} N·m). "
      f"Slack at the foot <b>{ktyp['slack_at_lever_mm']:.1f} mm or less</b> ({ktyp['slack_rad']:g} rad; 'worn' {kworn['slack_at_lever_mm']:.1f} mm).",
      "as tests 3.2 to 3.7; summary.json (shank_range_rad)")}
{table(["Knee, shank level, lever 270 mm", "Torque at the joint, N·m", "Motor current, A", "Scale rises by, kg", "Where the figure is from"], knee_rows, right=(1, 2, 3))}
<p class="small">With the motor idle the model puts {kp['scale_with_motor_idle_no_spring']['kg']:g} kg on the scale in the knee pose and {hp['scale_with_motor_idle_no_spring']['kg']:g} kg in the hip pose, from the leg's own weight (the model's masses carry a 10 % margin).</p>
{test("4.2", "The knee's continuous torque: the one figure the design is known to miss",
      f"Shank level on the scale. Ten minutes at <b>{knee['levels']['walking_rms']['current_A']:.2f} A</b> ({knee['levels']['walking_rms']['torque_Nm']:g} N·m, the knee's average in the walk), temperatures and motor angle logged as in 3.9. "
      f"Then, for the record only, ten minutes at {knee['levels']['PR3_continuous']['current_A']:.2f} A ({PR3['continuous_Nm']['knee']:g} N·m, PR-3's continuous figure), stopping at {MOT['winding_stop_C']:.0f} °C.",
      f"At the walking load: windings under <b>{MOT['winding_stop_C']:.0f} °C</b> and settled, rope under {rope['no_creep_claim']['below_C']:g} °C, marks and motor angle unmoved. "
      f"<b>The rope's tight side is then {tight_walk_k:.0f} N, at the {rope['no_creep_below_N']} N limit of its maker's no-creep claim</b> (with the 'worn' world's {knee['levels']['walking_rms_worn_world']['torque_Nm']:g} N·m it is {tight_worn_k:.0f} N, over it), "
      f"so this is the hold in which creep would show first. "
      f"At PR-3's {PR3['continuous_Nm']['knee']:g} N·m no pass is expected: the design's own estimate is {knee['expected_continuous_Nm']:g} N·m. The temperature it reaches, and after how long, is the measurement.",
      "docs/requirements.md (PR-3); capstan_real_" + B["walk"] + ".json (knee rms_Nm: typical " + f"{knee['levels']['walking_rms']['torque_Nm']:g}, worn {knee['levels']['walking_rms_worn_world']['torque_Nm']:g}); capstan_twin_knees_back.json")}
{test("4.3", "Hip and knee together, standing",
      f"Pose: standing (hip {wl['joint_deg'][1]:g}°, knee {wl['joint_deg'][2]:g}°), foot on the scale straight under the hip. Each motor then has the same lever, {wl['thigh_level_mm']:g} mm. "
      f"First press the foot down until the scale shows the standing load, <b>{wl['at_the_standing_foot_force']['no_spring']['scale_kg']:g} kg</b> ({wl['at_the_standing_foot_force']['no_spring']['foot_force_N']:g} N), and note both currents. "
      f"Then press until the knee motor reads <b>{hold['knee_current_A']:.2f} A</b> ({hold['knee_motor_Nm']:g} N·m) and hold ten minutes, logging as in 3.9 for both motors.",
      f"At the standing load, without the spring: knee motor about {wl['at_the_standing_foot_force']['no_spring']['knee_motor_Nm']:g} N·m ({wl['at_the_standing_foot_force']['no_spring']['knee_motor_Nm'] / knee['torque_per_amp_Nm']:.1f} A), hip motor about {wl['at_the_standing_foot_force']['no_spring']['hip_motor_Nm']:g} N·m. "
      f"In the ten-minute hold the scale shows about <b>{hold['no_spring']['scale_kg']:g} kg</b> and the hip motor gives about {hold['no_spring']['hip_motor_Nm']:g} N·m, a little over its own walking average ({hip['levels']['walking_rms']['torque_Nm']:g}). "
      f"Both windings under <b>{MOT['winding_stop_C']:.0f} °C</b> and settled; rope under {rope['no_creep_claim']['below_C']:g} °C; marks unmoved; the print beside each motor written down.",
      "capstan_loads.json (standing_foot_force_N); bench_figures.json (whole_leg_standing); capstan_real_" + B["walk"] + ".json",
      f'<p class="small">With the knee spring fitted the motors carry less at the same foot load: the model\'s spring gives {wl["spring_helps_each_motor_Nm"]:g} N·m at this knee angle, and the standing load then asks '
      f'{wl["at_the_standing_foot_force"]["with_spring"]["knee_motor_Nm"]:g} N·m of the knee motor and {wl["at_the_standing_foot_force"]["with_spring"]["hip_motor_Nm"]:g} of the hip motor (the simulation\'s standing case has {wl["twin_standing_holding_torque_Nm"][2]:g} and {wl["twin_standing_holding_torque_Nm"][1]:g}). '
      f'The ten-minute hold at the same knee current then shows about {hold["with_spring"]["scale_kg"]:g} kg.</p>')}
{test("4.4", "The walk's motion, foot in the air",
      f"Scale and box away. The bench program replays the front left leg's hip and knee angles from the walk <code>{B['walk']}</code> at 0.4 m/s for ten minutes, and logs commanded angle, measured angle, current and the board's temperature.",
      f"The leg follows without knocking: {B['leg']['steps_per_s']:g} steps a second, the hip swinging about {B['leg']['joint_swing_deg']['hip']:g}° and the knee about {B['leg']['joint_swing_deg']['knee']:g}°. Marks unmoved after ten minutes. "
      f"The delay from command to motion, read from the log, is <b>{B['latency_ms']['typical']:g} ms or less</b> ('typical'; the 'worn' drive has {B['latency_ms']['worn']:g} ms). "
      "<b>The repository records no joint speed for this walk</b>, so the highest speed in the log is written down, not judged.",
      "capstan_legs_" + B["walk"] + "_typical.json (FL); capstan_real_" + B["walk"] + ".json (worlds: latency_ms)",
      '<p class="small">In the air the motors carry almost no load, so this test proves the motion and the logging, not the heat. The heat is tests 3.9, 4.2 and 4.3.</p>')}
{test("4.5", "Speed",
      f"Foot in the air. The program swings the hip as a sine of ±40° and raises its rate until the joint's speed at mid-swing reaches {PR3['speed_rad_s']:g} rad/s (1.4 swings a second). The same for the shank.",
      f"<b>{PR3['speed_rad_s']:g} rad/s</b> reached at hip and knee with the current under the limit. Design free speed {hip['no_load_speed_rad_s']:g} rad/s; the walking tests took {hip['no_load_speed_typical_world_rad_s']:g} ('typical') and {hip['no_load_speed_worn_world_rad_s']:g} ('worn'). "
      f"<b>What this cannot show is torque at that speed</b>, which is what PR-3 asks: a scale only loads a joint that stands still. The only joint speeds on record are an earlier gait's: "
      f"knee {B['speed_99th_percentile_of_the_earlier_gait_rad_s']['knee']:g}, hip {B['speed_99th_percentile_of_the_earlier_gait_rad_s']['hip']:g}, abduction {B['speed_99th_percentile_of_the_earlier_gait_rad_s']['collar']:g} rad/s (99th percentile).",
      "docs/requirements.md (PR-3 and its basis table); summary.json (no_load_speed_rad_s)")}
{test("4.6", "The knee spring, when there is one",
      "Fit the spring. Knee pose (thigh hanging, shank level), knee motor idle, foot resting on the scale.",
      f"The scale shows about <b>{kp['scale_with_motor_idle_with_spring']['kg']:g} kg</b>, against {kp['scale_with_motor_idle_no_spring']['kg']:g} kg without the spring: the drawn spring gives {kp['knee_spring_Nm']:g} N·m at a knee angle of -90° "
      f"({B['knee_spring']['torque_Nm']['standing']:g} N·m standing, {B['knee_spring']['torque_Nm']['folded']:g} folded). In this pose the hip motor has to hold the spring's {kp['other_motor_holds_the_spring_Nm']:g} N·m all the time, so keep the holds short. Then run 4.3 again.",
      "summary.json (knee_spring); bench_figures.json (test_pose)",
      '<p class="small">A bought spring will not match the drawn one exactly. Its torque as measured here is what the simulation should then use.</p>')}
{test("4.7", "Abduction",
      f"<b>Take both lock screws out.</b> Leg standing. The abduction motor holds the carriage upright. Hook the hanging scale to the foot and pull level and outboard, square to the leg. Lever <b>{col['test_pose']['lever_mm']:g} mm</b> (abduction axis to the foot's centre). "
      f"The leg's own weight pulls the foot inboard with {col['test_pose']['own_weight_Nm']:g} N·m, so here torque at the joint = scale x 9.81 x {col['test_pose']['lever_mm'] / 1000:g} - {col['test_pose']['own_weight_Nm']:g}. "
      "Run travel and limits, ratio, friction, slip, torque for each amp, peak, slack and the ten-minute hold as for the hip.",
      f"Travel <b>±{col['range_deg'][1]:g}°</b> ({col['motor_turns_over_travel']:g} motor turns). Friction {ctyp['dry_friction_Nm']:g} N·m or less ('worn' {cworn['dry_friction_Nm']:g}). At least {0.95 * col['torque_per_amp_Nm']:.2f} N·m per amp (design {col['torque_per_amp_Nm']:g}). "
      f"Peak: at least <b>{col['levels']['PR3_peak']['scale_no_spring']['kg']:g} kg</b> on the hanging scale (PR-3: {PR3['peak_Nm']['collar']:g} N·m); design {col['levels']['design_peak']['scale_no_spring']['kg']:g} kg ({col['peak_Nm']:g} N·m). "
      f"Slack at the foot {ctyp['slack_at_lever_mm']:.1f} mm or less ({ctyp['slack_rad']:g} rad; 'worn' {cworn['slack_at_lever_mm']:.1f} mm). Ten minutes at {col['levels']['PR3_continuous']['current_A']:.2f} A (PR-3's {PR3['continuous_Nm']['collar']:g} N·m continuous): windings under {MOT['winding_stop_C']:.0f} °C.",
      "docs/requirements.md (PR-3); summary.json; capstan_loads.json (sideways_foot_force_abduction_can_hold_N: " + f"{B['leg']['sideways_foot_force_abduction_can_hold_N']:g} N); capstan_real_" + B["walk"] + ".json",
      '<div class="wait">This test waits on the abduction sector\'s joint to its hub, which is not drawn: as the model stands, nothing carries the abduction motor\'s torque into the carriage.</div>')}
{table(["Abduction, leg standing, lever 430 mm", "Torque at the joint, N·m", "Motor current, A", "Hanging scale shows, kg", "Where the figure is from"],
       [(r[0], r[1], r[2], f2(col["levels"][k]["scale_no_spring"]["kg"]), r[4]) for r, k in zip(col_rows, ("walking_rms", "PR3_continuous", "expected_continuous", "walking_peak", "PR3_peak", "design_peak"))], right=(1, 2, 3))}
{test("4.8", "After the session",
      "Supply off. Look at every paint mark. Look at each rope where it leaves its drum and at the rims' ends. Look at the thigh's hub, the cut joints of the plates and the shank, the sectors' end spokes, and the feet of the stand's brackets. Bring the rope tension back and count the turns.",
      "No mark moved, no fuzz on a rope, no crack or white line in a print, and the turns each tensioner needed written down. The build guide names the cut joints, the thigh's hub and the end spokes as the places whose strength was not worked out again.",
      "leg build guide, sections 4.8 and 7")}

</section>

<section class="page">
<h2>D. Record sheet</h2>
{table(["Test", "Figure to reach", "Measured", "Pass?"],
       [("0.1 Key clearance", f"{SPLIT['clearance_chosen_mm']:g} mm socket", "", ""),
        ("1.2 Printed leg", f"≤ {S['printed_g']['one_leg'] * 1.1:,.0f} g", "", ""),
        ("1.3 Free travel", "abduction ±30°, hip -10° to 95°, knee -143° to -30°", "", ""),
        ("2.2 Drum turns over travel", f"hip {hip['motor_turns_over_travel']:g}, knee {knee['motor_turns_over_travel']:g}, abduction {col['motor_turns_over_travel']:g}", "", ""),
        ("3.1 KV; resistance; free speed", f"{MOT['kv_accepted'][0]} to {MOT['kv_accepted'][1]}; three alike; ≥ {rpm * 0.85:.0f} rpm", "", ""),
        ("3.3 Real ratio, hip / knee / abduction", f"{hip['ratio']:g} / {knee['ratio']:g} / {col['ratio']:g}, within 5 %", "", ""),
        ("3.4 Friction, hip / knee / abduction", f"≤ {typ['dry_friction_Nm']:g} / {ktyp['dry_friction_Nm']:g} / {ctyp['dry_friction_Nm']:g} N·m", "", ""),
        ("3.5 Slip at " + f"{LG.I_PEAK:.0f} A, both ways", "mark unmoved", "", ""),
        ("3.6 Torque for each amp, hip / knee / abduction", f"≥ {0.95 * hip['torque_per_amp_Nm']:.2f} / {0.95 * knee['torque_per_amp_Nm']:.2f} / {0.95 * col['torque_per_amp_Nm']:.2f} N·m per amp", "", ""),
        ("3.6 Peak torque, hip / knee / abduction", f"≥ {PR3['peak_Nm']['hip']:g} / {PR3['peak_Nm']['knee']:g} / {PR3['peak_Nm']['collar']:g} N·m", "", ""),
        ("3.7 Slack, hip / knee / abduction", f"≤ {typ['slack_rad']:g} / {ktyp['slack_rad']:g} / {ctyp['slack_rad']:g} rad", "", ""),
        ("3.8 Motor's all-day current", f"≥ {LG.I_CONT:.0f} A with windings ≤ {MOT['winding_stop_C']:.0f} °C", "", ""),
        ("3.9, 4.2, 4.3 Ten minutes at walking load", f"windings ≤ {MOT['winding_stop_C']:.0f} °C, rope ≤ {rope['no_creep_claim']['below_C']:g} °C, marks unmoved", "", ""),
        ("3.8 to 4.3 Print beside the motor, highest", "no figure; report over 50 °C", "", ""),
        ("3.10 The 5010: fits the carriage; KV; all-day current", f"for the record; expected about {gain2:.2f} x the 5008's all-day torque", "", ""),
        ("4.2 Knee at 10 N·m for ten minutes", "for the record", "", ""),
        ("4.4 Delay, command to motion", f"≤ {B['latency_ms']['typical']:g} ms", "", ""),
        ("4.5 Speed, hip / knee", f"≥ {PR3['speed_rad_s']:g} rad/s", "", ""),
        ("2.4, 4.8 Tensioner turns to restore, each rope", "no figure; report a third re-tension", "", "")])}
</section>
""")

    # ------------------------------------------------------------------ program, no figure, sources
    A(f"""<section class="page">
<h2>E. What the tests need from the bench program</h2>
<p>The program that talks to the driver boards is the robot-control work in <code>robot/</code>, not part of this guide, and no CAN code is written here. For these tests it has to be able to:</p>
<ol>
<li><b>Limit and stop.</b> A current limit for each motor that the operator sets for each test ({LG.I_CONT:.0f} A to begin, up to {LG.I_PEAK:.0f} A), position limits inside each joint's travel, and one key that sets every motor idle.</li>
<li><b>Hold a position</b> at a joint angle, for each motor alone (tests 3.7, 4.1, 4.7).</li>
<li><b>Command a current</b> (a torque) on one motor, as a step held for a set time, while the others hold position (tests 3.5, 3.6, 3.8, 3.9, 3.10, 4.2, 4.3).</li>
<li><b>Sweep slowly</b> between two angles at a set speed, both ways (tests 3.2, 3.4).</li>
<li><b>Swing as a sine</b> of a set size and rate (test 4.5).</li>
<li><b>Replay the walk:</b> the front left leg's joint angles from <code>{B['walk']}</code> at 0.4 m/s, for ten minutes (test 4.4).</li>
<li><b>Log to a file</b>, at 100 lines a second or faster, for each motor: time, commanded angle, measured angle, measured current, the board's temperature, bus voltage.</li>
<li><b>Take the measured ratio and KV</b> of each joint as settings, not the design's {hip['ratio']:g} and {MOT['kv']:g}.</li>
</ol>
<p>The limits, ratios, test currents and pass figures of this guide are in <code>docs/leg-test/bench_figures.json</code>, for the program to read.</p>

<h2 style="margin-top:16px">F. Where the repository has no figure</h2>
<ul>{"".join(f"<li>{x[0].upper() + x[1:]}.</li>" for x in B["no_figure_in_the_repository"])}</ul>
<p>Three rules in this guide are therefore ours and marked so where they are used: "settled" as a rise under 1 °C in two minutes, a report of any print over 50 °C, and motor-angle creep under the 'typical' slack during a ten-minute hold.</p>

<h2 style="margin-top:16px">G. What the figures rest on</h2>
<ul>
<li><b>The motor's torque.</b> Peak {MOT['peak_Nm']:g} N·m at {LG.I_PEAK:.0f} A and {MOT['torque_constant_Nm_per_A']:.3f} N·m per amp are Aaed Musa's published figures for this rewind at 90 KV. Continuous {MOT['continuous_Nm_a_guess']:g} N·m ({LG.I_CONT:.0f} A) is a guess. Test 3.8 replaces the guess, and test 3.10 measures one 5010 (a longer core in the same housing) beside it.</li>
<li><b>The drive's efficiency</b> is taken as {MOT['drive_efficiency_assumed']:g}. Test 3.6 measures it together with the motor's torque for each amp.</li>
<li><b>The walk.</b> <code>{B['walk']}</code> walking forward at 0.4 m/s on a flat floor in MuJoCo, with a non-ideal drive and world ("typical"; "worn" is the worst case tried): {B['walking']['runs']} runs in all, {B['walking']['failed']} failed (walking backwards, sideways and turning in the worn or random worlds).
The front left leg carries {B['leg']['share_of_weight_walking']:g} of the weight in that walk. The whole robot stands {B['leg']['standing_foot_force_N']:g} N on each foot.</li>
<li><b>"Typical" and "worn"</b> are the two drives the walk was judged with: friction, slack, rope stiffness, motor strength, free speed and delay. They are estimates. The bench tests above are what turns them into measurements;
when a measured figure falls outside "worn", the walk has not been tested with a drive that bad.</li>
<li><b>The own-weight torques</b> of the poses are from the simulation model, whose masses carry a 10 % margin.</li>
<li><b>The stand</b> is drawn and checked on the drawing only (section C.6).</li>
</ul>
<h3>Files</h3>
<ul>
{"".join(f"<li><code>{v}</code></li>" for v in B["sources"].values())}
<li><code>cad/capstan_test_stand.py</code> (the stand), <code>docs/leg-test/bench_figures.py</code> (the pass figures), <code>docs/leg-test/stand_views.py</code> (the pictures)</li>
</ul>
<p class="small">This guide is generated by <code>docs/leg-test/make_leg_test_guide.py</code> from those files, so its numbers follow them when they change.</p>
</section>
</body>
</html>
""")
    return "".join(h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(HERE, "bench_figures.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(B, f, indent=1)
    html = os.path.join(HERE, "leg_test_guide.html")
    open(html, "w", encoding="utf-8", newline="\n").write(build())
    print("wrote", html)
    if not a.no_pdf:
        pdf = os.path.join(HERE, "leg_test_guide.pdf")
        import tempfile
        import time
        if os.path.exists(pdf):
            os.remove(pdf)
        prof = os.path.join(tempfile.gettempdir(), "chase_edge_print")              # its own profile, or a running Edge swallows the job
        subprocess.run([LG.EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                        "file:///" + html.replace("\\", "/")], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        for _ in range(60):                                                         # Edge can hand the job to a child and return early
            if os.path.exists(pdf) and os.path.getsize(pdf) > 0:
                break
            time.sleep(1)
        print("wrote", pdf, os.path.getsize(pdf) // 1024, "kB")
