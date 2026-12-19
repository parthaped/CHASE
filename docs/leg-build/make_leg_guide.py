"""Writes the leg build guide (leg_build_guide.html beside this file, and its PDF) from the dog as it is drawn.

Every figure in the text is read from cad/capstan_dog.py or worked out in rope_plan.py, so the guide follows the
drawing. The pictures come from leg_figures.py (drawings) and leg_renders.py (step pictures); run those first.

    .venv/Scripts/python cad/capstan_dog.py                   # the model: writes summary.json
    .venv/Scripts/python cad/capstan_leg_print.py             # the rope parts, thigh and hip joint as printed: writes print/checks.json and parts.json
    .venv/Scripts/python cad/capstan_frame_print.py           # the carriage's screws: writes print_frame/frame.json
    .venv/Scripts/python cad/capstan_split.py                 # the parts cut for the printer's bed: writes print_split/split.json
    .venv/Scripts/python docs/leg-build/split_views.py
    .venv/Scripts/python docs/leg-build/hip_joint_views.py
    .venv/Scripts/python docs/leg-build/frame_views.py
    .venv/Scripts/python docs/leg-build/leg_figures.py
    .venv/Scripts/python docs/leg-build/leg_renders.py
    .venv/Scripts/python docs/leg-build/leg_print_views.py
    .venv/Scripts/python docs/leg-build/make_leg_guide.py [--no-pdf]
"""
import argparse, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import rope_plan as RP  # noqa: E402
from cross_check import CROSS, CHANGED  # noqa: E402

G = RP.G
P = RP.PLANS
S = json.load(open(os.path.join(ROOT, "cad", "stl", "capstan_dog_knees_back", "summary.json"), encoding="utf-8"))
MASS = {r["part"]: r["mass_g"] for r in S["mass_table_front_left"]}
CC = S["capstan_check"]
PRINT = os.path.join(ROOT, "cad", "stl", "capstan_dog_knees_back", "print")       # written by cad/capstan_leg_print.py
PR = json.load(open(os.path.join(PRINT, "checks.json"), encoding="utf-8"))
PARTS = json.load(open(os.path.join(PRINT, "parts.json"), encoding="utf-8"))
FRAME = json.load(open(os.path.join(os.path.dirname(PRINT), "print_frame", "frame.json"), encoding="utf-8"))       # written by cad/capstan_frame_print.py
SPLIT = json.load(open(os.path.join(os.path.dirname(PRINT), "print_split", "split.json"), encoding="utf-8"))       # written by cad/capstan_split.py
HJ = PR["hip_joint"]
SLIDER_G = 0.59 * 1.25                                                             # one printed slider, cm3 x an assumed 1.25 g/cm3
KS = S["knee_spring"]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# ---------------------------------------------------------------- the motor, as rewound
KV_STOCK, T_STOCK, T_NEW, KV_MEASURED = 335.0, 22, 40, 90.0
KV_BY_TURNS = KV_STOCK * T_STOCK / T_NEW / math.sqrt(3)
KT = 8.27 / KV_MEASURED
PEAK_NM, CONT_NM = G.MOTOR["peak_Nm"], G.MOTOR["cont_Nm"]
I_PEAK, I_CONT = PEAK_NM / KT, CONT_NM / KT
AWG24_MM, AWG24_AREA, AWG24_OHM_M = 0.511, 0.205, 0.0842
TURN_MM = 37.0                                   # mean length of one turn round a tooth: an estimate, the tooth is not measured
PHASE_M = 4 * T_NEW * TURN_MM / 1000.0
PHASE_OHM = PHASE_M * AWG24_OHM_M
CUT_M = 7.5
MOTORS = 12


def marks(name):
    """Where to mark a cut rope: the two points that sit at the rim's ends, and the middle."""
    p = P[name]
    half = p["working_length_mm"] / 2
    mid = p["cut_length_mm"] / 2
    return round(mid - half), round(mid), round(mid + half)


def f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


CSS = """
  @page { size: Letter; margin: 14mm 14mm 16mm 14mm; }
  * { box-sizing: border-box; }
  body { font-family: "Segoe UI", Arial, sans-serif; color: #2B2E33; line-height: 1.42; font-size: 11pt; margin: 0 auto; max-width: 980px; padding: 18px; }
  h1 { font-size: 25pt; margin: 0 0 4px; line-height: 1.15; }
  h2 { font-size: 16.5pt; margin: 0 0 8px; padding-top: 4px; border-top: 3px solid #2B2E33; break-after: avoid; }
  h3 { font-size: 12.5pt; margin: 14px 0 4px; break-after: avoid; }
  p { margin: 5px 0 8px; }
  ul, ol { margin: 4px 0 8px; padding-left: 22px; }
  li { margin: 3px 0; }
  a { color: #1B4F8A; }
  table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 10pt; }
  th, td { border: 1px solid #C9CCD1; padding: 4px 7px; text-align: left; vertical-align: top; }
  th { background: #EEF0F2; }
  td.n { text-align: right; white-space: nowrap; }
  th.n { text-align: right; }
  section.page { break-before: page; }
  .keep { break-inside: avoid; }
  .sub { color: #5A5E66; font-size: 11pt; margin: 0 0 10px; }
  .note { border: 1.5px solid #2B2E33; border-radius: 6px; padding: 7px 11px; margin: 8px 0 10px; background: #FAF6EE; break-inside: avoid; }
  .note b:first-child { display: block; }
  .wait { border-left: 5px solid #8A8F98; background: #F1F2F4; padding: 5px 10px; margin: 6px 0 8px; font-size: 10.2pt; break-inside: avoid; }
  .step { display: grid; grid-template-columns: 46% 1fr; gap: 14px; align-items: start; break-inside: avoid; margin: 6px 0 12px; padding-top: 8px; border-top: 1px solid #C9CCD1; }
  .step img { width: 100%; border: 1px solid #C9CCD1; border-radius: 5px; }
  .step h3 { margin-top: 0; }
  .num { display: inline-block; min-width: 25px; height: 25px; line-height: 25px; border-radius: 13px; background: #2B2E33; color: #fff; text-align: center; font-size: 10.5pt; font-weight: 700; margin-right: 6px; padding: 0 6px; }
  img.wide { width: 100%; border: 1px solid #C9CCD1; border-radius: 5px; margin: 4px 0; }
  img.fit { width: 80%; display: block; margin: 4px auto; border: 1px solid #C9CCD1; border-radius: 5px; }
  img.mid { width: 72%; display: block; margin: 4px auto; border: 1px solid #C9CCD1; border-radius: 5px; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }
  .two img { width: 100%; border: 1px solid #C9CCD1; border-radius: 5px; }
  .small { font-size: 9.6pt; color: #5A5E66; }
  .mine { color: #5A5E66; font-size: 9.4pt; white-space: nowrap; }
  .ours { color: #5A5E66; font-size: 9.4pt; }
  a.url { word-break: break-all; }
  @media print { body { padding: 0 2px; max-width: none; } }
  tr { break-inside: avoid; }
"""


def table(head, rows, right=()):
    h = "".join(f'<th class="n">{c}</th>' if i in right else f"<th>{c}</th>" for i, c in enumerate(head))
    b = "".join("<tr>" + "".join(f'<td class="n">{c}</td>' if i in right else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>\n" for r in rows)
    return f"<table>\n<tr>{h}</tr>\n{b}</table>"


SPLIT_NAMES = dict(carriage_outer_plate="Carriage outer plate", carriage_inner_plate="Carriage inner plate", carriage_outer_skin="Carriage outer skin, piece 1", carriage_lid="Carriage lid", shank="Shank and foot ball")


def split_rows():
    out = []
    for r in SPLIT["parts"]:
        if r["part"] not in SPLIT_NAMES:
            continue
        sizes = sorted({" x ".join(f"{v:.0f}" for v in q["on_the_bed_mm"]) for q in r["pieces"]})
        out.append((SPLIT_NAMES[r["part"]], " x ".join(f"{v:.0f}" for v in sorted(r["size_as_drawn_mm"], reverse=True)), "; ".join(sizes), str(sum(j["keys"] for j in r["joints"])),
                    ", ".join(sorted({q["file"].replace("_L.stl", "_L/R.stl").replace("_R.stl", "_L/R.stl") for q in r["pieces"]})), "yes" if r["carries_load"] else "no"))
    return out


def split_strips():
    """split_legs.png is one tall sheet, a strip for each part: cut it into its strips so a page can break between them."""
    from PIL import Image
    im = Image.open(os.path.join(HERE, "img", "split_legs.png"))
    n = 5
    h = im.height // n
    out = []
    for i in range(n):
        f = f"split_leg_{i + 1}.png"
        im.crop((0, i * h, im.width, (i + 1) * h)).save(os.path.join(HERE, "img", f))
        out.append(f)
    return out


def frame_file_rows():
    seen, out = set(), []
    for r in FRAME["files"]:
        name = r["file"][:-6]
        if name in seen:
            continue
        seen.add(name)
        hands = "A, B" if r["file"].endswith("_A.stl") else "L, R"
        out.append((f"<code>{name}_{hands[0]}.stl</code>, <code>_{hands[-1]}</code>", " x ".join(f"{v:.0f}" for v in r["on_the_bed_mm"]), "2 of each", r["on_the_bed"]))
    return out


def frame_hardware_rows():
    rows = [(k, str(v // 4)) for k, v in FRAME["hardware_a_robot"].items()]
    rows += [("M3 heat-set insert, 5.7 mm long, 4.0 mm hole: the hip sector's retainer, in the thigh's head", "2"), ("M3 x 8 button head screw (ISO 7380): the hip sector's retainer", "2")]
    return rows


def factor(rows, word):
    return min(r["safety_factor"] for r in rows if word in r["part"] or word in r["check"])


def step(n, title, img, body):
    return f"""<div class="step">
<img src="img/{img}.png" alt="{title}">
<div><h3><span class="num">{n}</span>{title}</h3>
{body}
</div></div>
"""


def build():
    hip, knee, col = P["hip"], P["knee"], P["collar"]
    mh, mk, mc = marks("hip"), marks("knee"), marks("collar")
    one_leg_m = (hip["cut_length_mm"] + knee["cut_length_mm"] + 2 * col["cut_length_mm"]) / 1000.0
    printed = [("Inner plate (wall plate)", "wall_plate"), ("Outer plate", "outer_plate"), ("Outer skin", "outer_skin"), ("End plates", "end_plates"), ("Lid", "lid"),
               ("Abduction hubs", "hubs"), ("Abduction sector", "abd_sector"), ("Thigh beam", "thigh_beam"), ("Hip sector (top of the thigh)", "thigh_sector"),
               ("Knee sector with its crank", "knee_sector"), ("Shank with the foot's core", "calf_beam"), ("Hip motor's drum", "hip_drum"),
               ("Knee motor's drum", "knee_drum"), ("Abduction motor's drum", "abd_drum"), ("Three board covers", None)]
    printed_rows = [(n, f1(MASS[k]) if k else f1(3 * MASS["hip_cover"])) for n, k in printed] + [("Eight tensioner sliders", f1(8 * SLIDER_G))]
    printed_total = sum(MASS[k] for n, k in printed if k) + 3 * MASS["hip_cover"] + 8 * SLIDER_G

    h = []
    A = h.append
    A(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CHASE leg build guide: motors, rope and one leg</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{CSS}</style>
</head>
<body>

<section>
<h1>CHASE leg build guide: motors, rope and one leg</h1>
<p class="sub">How to rewind the motors, cut and wind the rope, and put one leg of the rope-drive dog together, in the order to do it.
Team SP27-26, 5 December 2026. Third issue: the parts are now cut to fit a 220 mm printer bed, the hip sector has its joint to the thigh, and the carriage's screws are drawn. Written before anything is built.</p>

<div class="note">
<b>Read this first</b>
Nothing in this guide has been built or measured by us yet. The leg exists as a model (<code>cad/capstan_dog.py</code>, fifth draft, knees back).
The rope parts are drawn as they are to be printed (<code>cad/capstan_leg_print.py</code>): the screw-thread grooves on the three motor drums
and the three sectors, the rounded rim ends, and the tensioners with their screws. <b>New in this issue:</b> every part that is longer than the printer's 220 mm bed is cut in two
and joined with male and female keys, with a simulated test fit (section 5.1); the hip sector and the thigh are two prints with a keyed joint (section 5.2); and the carriage's frame has its
standoffs, screws, inserts and tabs (section 5.3). There is now a print file for every printed part of a leg except the three board covers. So this guide is split honestly:
<ul>
<li><b>You can do now:</b> buy the motors, wire and rope; rewind and test the motors (section 3); cut, mark and pre-stretch the rope (section 4);
print the fit coupon, then one whole leg's parts, and put the leg's frame, thigh, sectors and shank together dry (section 5).</li>
<li><b>Still waits on a motor and a driver board in the hand:</b> the motors' screw holes in the inner plate, how each drum fixes to its motor, the encoder magnet's holder, the boards' mounting and their covers.
Steps that wait are marked with a grey bar. Section 7 lists them. The inner plate printed today has no motor screw holes.</li>
<li><b>Nothing here has been printed yet.</b> The fits are simulated, with printed surfaces up to 0.10 mm off the drawing. The fit coupon is what ties that to your printer.</li>
</ul>
Where a figure is Aaed Musa's (the motor rewind and the rope method come from his published work) the text says so. Everything else is worked out
from our own model. The whole guide has been set against other open documentation, point by point, in section 8; that check changed seven things, listed there.
</div>

<div class="two">
<div><img src="img/whole.png" alt="One leg as it is drawn, closed"><p class="small">One leg as drawn, closed. Rear left leg, standing.</p></div>
<div><img src="img/open.png" alt="The same leg with the outer plate, skin and lid taken off"><p class="small">The same leg with the outer plate, skin, lid and end plates off.</p></div>
</div>
</section>
""")

    # ------------------------------------------------------------ 1 how the leg works
    A(f"""<section class="page">
<h2>1. How one leg works</h2>
<p>Each leg has three joints and three identical motors. None of the motors sits on a joint. Each turns a small drum, and a thin rope wound round that
drum pulls a large printed drum sector round. The ratio is the sector's radius over the motor drum's radius, both measured to the middle of the rope.</p>
{table(["Joint", "Motor sits", "Ratio", "Travel", "Motor turns over the travel", "Peak torque at the joint", "Rope force at that peak", "Ropes"],
       [("Abduction (leg swings out and in)", "in the body's core", f"{col['ratio']:g} to 1", "30° each way", f1(col['motor_turns_over_travel']), "14.5 N·m", f"{col['rope_force_at_motor_peak_N']:g} N in each", "2"),
        ("Hip (thigh swings fore and aft)", "in the leg's carriage, front", f"{hip['ratio']:g} to 1", "10° forward to 95° back", f1(hip['motor_turns_over_travel']), "25.4 N·m", f"{hip['rope_force_at_motor_peak_N']:g} N", "1"),
        ("Knee", "in the leg's carriage, rear", f"{knee['ratio']:g} to 1", "30° to 143° of bend", f1(knee['motor_turns_over_travel']), "25.4 N·m", f"{knee['rope_force_at_motor_peak_N']:g} N", "1")],
       right=(2, 4, 5, 6, 7))}
<p><b>The carriage</b> is the box at the top of the leg: an outer plate and an inner plate held {f1(G.V_WALL[0] - G.V_PLATE[1])} mm apart by four aluminium standoffs.
It carries the hip and knee motors, and it swings as a whole for abduction. Both large sectors turn on the hip axis, side by side:</p>
<ul>
<li>The <b>hip sector</b> is the top of the thigh itself. Its motor swings the thigh.</li>
<li>The <b>knee sector</b> turns freely on the thigh's hub on two bearings. It carries a 48 mm crank, and an aluminium rod joins that crank to a pin 48 mm down the
shank. Sector, rod, thigh and shank form a parallelogram, so the shank always keeps the knee sector's angle. The knee motor stays up in the carriage and the
lower leg stays light.</li>
<li>A steel <b>helper spring</b> behind the shank, pulled by a cord over a round heel at the knee, carries part of the dog's weight so the knee motor does not have to.</li>
</ul>
<img class="wide" src="img/stack.png" alt="Section across the carriage">
</section>
""")

    # ------------------------------------------------------------ 2 parts
    A(f"""<section class="page">
<h2>2. What one leg needs</h2>
<h3>Bought parts, for one leg</h3>
{table(["Part", "Size", "For one leg", "Where it goes"],
       [("Motor", "TYI 5008, 335 KV, rewound (section 3)", "3", "abduction, hip, knee"),
        ("Motor driver", "MKS XDrive Mini, 63 x 58 x 27.8 mm", "3", "behind each motor, under a printed cover"),
        ("Rope", "Mastrant-M 1 mm, Dyneema DM20", f"{one_leg_m:.2f} m cut (section 4)", "four ropes: hip, knee, two for abduction"),
        ("Thin bearing", "30 x 42 x 7 mm", "7", "2 hip (outer and inner plate), 2 inside the knee sector, 3 on the abduction axis"),
        ("Bearing", "6 x 19 x 6 mm (626)", "3", "the far end of each motor drum's pin"),
        ("Tensioner screws", "M3 x 25 socket head (4), M3 x 20 socket head (4), M3 x 10 socket head (8), M3 small washer 6 mm across (16), M3 square nut (8), M3 hexagon nut (8)", "48 pieces", "eight tensioners: two on the hip sector, two on the knee sector, four on the abduction sector (section 4.6)"),
        ("Hardened steel pin", "6 mm, about 70 mm long", "3", "through each motor drum"),
        ("Standoff", "stock 100 mm aluminium, 10 mm round or 8 mm hexagon, M4 thread in both ends (the plates stand " + f1(G.V_WALL[0] - G.V_PLATE[1]) + " mm apart; each end sits 0.9 mm into its plate)", "4", "tie the two carriage plates together; two of them run through the end plates"),
        ("Rod", "6 mm aluminium flat bar, 12 mm wide, two 8.2 mm holes 230 mm apart", "1", "knee sector's crank to the shank"),
        ("Rod pins and bushes", "8 mm pin, 12 mm steel bush", "2 of each", "the rod's two ends"),
        ("Knee pin and bearings", "10 mm pin, 2 bearings", "1 set", "the knee"),
        ("Extension spring", f"{KS['wire_mm']:g} mm wire, {KS['outside_mm']:g} mm outside, {KS['active_coils']} coils, {KS['rate_N_per_mm']:g} N/mm, {KS['free_length_inside_hooks_mm']:g} mm inside the hooks", "1", "knee helper; <b>no catalogue spring chosen yet</b>"),
        ("Cord", "3 mm Dyneema (Liros D-Pro Static)", "about 0.3 m", "spring to thigh, over the heel"),
        ("Pins for the spring", "8 mm and 6 mm steel", "1 of each", "shank fork and thigh bridge"),
        ("Silicone", "for one cast foot", "1", "over the shank's printed ball; <b>mould not drawn yet</b>"),
        ("Frame screws", "M4 x 12 countersunk (6), M4 x 12 button head (2), M3 x 6 button head (4), M3 x 5 button head (" + str(FRAME["counts_a_carriage"]["skin_screws_and_inserts"]) + "), M3 x 8 button head (2)", str(14 + FRAME["counts_a_carriage"]["skin_screws_and_inserts"]) + " pieces", "the carriage's frame and the hip sector's retainer (sections 5.2 and 5.3)"),
        ("Heat-set inserts", "M3, for a 4.0 mm hole: 5.7 mm long (6), 4 mm long (" + str(FRAME["counts_a_carriage"]["skin_screws_and_inserts"]) + ")", str(6 + FRAME["counts_a_carriage"]["skin_screws_and_inserts"]) + " pieces", "lid, hip sector's retainer, outer skin"),
        ("Glue", "slow epoxy, and thin cyanoacrylate", "", "the keyed joints of cut parts, the hip sector's seat, the smallest skin piece"),
        ("Screws for the motors, drums, boards and covers", "<b>not specified yet</b>", "", "wait on a motor in the hand: section 7")])}
<div class="two">
<div>
<h3>Printed parts, for one leg</h3>
{table(["Part", "Mass, g"], printed_rows + [("<b>All printed parts of one leg</b>", f"<b>{printed_total:.0f}</b>")], right=(1,))}
<p class="small">Masses are from the model at its assumed print density. One whole leg with its three joints is {S['one_leg_with_its_three_joints_kg']:g} kg.
There are print files for all of them except the three board covers: the rope parts in section 4.5, the rest in sections 5.1 to 5.3.</p>
</div>
<div>
<h3>Tools</h3>
<ul>
<li>For the motors: soldering iron and solder, fine sandpaper or a blade for the wire's enamel, multimeter that reads below 1 ohm (or a bench supply and two meters),
flush cutters, tweezers, a wooden or plastic stick to press turns down, heat-shrink sleeve, a cordless drill for the spin test, thin tape for counting marks.</li>
<li>For the rope: sharp scissors or a blade, lighter, steel rule or tape, fine marker, a paper clip to push the rope into the grooves,
a luggage scale that reads to 25 kg or more.</li>
<li>For the leg: hex keys (2, 2.5 and 3 mm), a small press or vice with flat jaws for bearings, a soldering iron with an insert tip for heat-set inserts, a fine flat file, thread-locker.</li>
</ul>
<h3>Order of work</h3>
<ol>
<li>Rewind and test all motors (section 3). This is the slow job: plan an evening for the first motor.</li>
<li>Cut, mark and pre-stretch the ropes (section 4.1 to 4.3).</li>
<li>Print one hip drum, one hip sector and two sliders now, and try the rope and a tensioner on them by hand (section 4.6).</li>
<li>Print the fit coupon and settle the key clearance for your printer (section 5.1), then print the rest of one leg.</li>
<li>Build <b>one joint on the bench first</b> (a hip: inner plate, motor, thigh, rope) and test it for slip before printing four legs.</li>
<li>Assemble the leg (section 5), then power it up (section 6).</li>
</ol>
</div>
</div>
</section>
""")

    # ------------------------------------------------------------ 3 motors
    A(f"""<section class="page">
<h2>3. The motors: which one, and how to rewind it</h2>
<h3>3.1 Which motor</h3>
<p>The motor is the <b>TYI 5008, 335 KV</b> outrunner (58.3 mm across, 38.2 mm long, 160 g, about USD 18.50; sold by xntyi.com). It has 12 stator teeth and 14 magnets.
As sold it is a fast, low-torque motor. Rewound with more turns of thinner wire it becomes a slow, high-torque one, which is what a 21 to 1 rope drive needs.
This is Aaed Musa's recipe from his CARA 2.0 robot dog, and the figures in this table are his unless marked.</p>
{table(["", "As sold", "Rewound"],
       [("Wire", "one strand of 22 AWG", "one strand of <b>24 AWG</b> magnet wire (0.511 mm copper)"),
        ("Turns on each tooth", "22", "<b>40</b>"),
        ("Connection", "delta", "<b>star</b>"),
        ("KV", "335", f"<b>90</b> as he measured it. By turns and connection alone it works out to {KV_BY_TURNS:.0f} <span class='mine'>(our sum)</span>, so measure yours."),
        ("Torque with the rotor held", "0.421 N·m", "<b>1.274 N·m</b> as he measured it"),
        ("Torque for each amp", "", f"{KT:.3f} N·m per amp at 90 KV <span class='mine'>(our sum: 8.27 / KV)</span>"),
        ("Current for 1.274 N·m", "", f"about {I_PEAK:.0f} A as the driver counts amps (peak of the phase current; {I_PEAK / 1.414:.0f} A RMS). That is about {1.5 * I_PEAK ** 2 * PHASE_OHM:.0f} W of heat in the copper: <b>a few seconds only</b> <span class='mine'>(our sum)</span>"),
        ("Current to hold all day", "", f"<b>not known.</b> Our torque checks assume {CONT_NM:g} N·m, about {I_CONT:.0f} A ({I_CONT / 1.414 / AWG24_AREA:.0f} A/mm² RMS in this wire). Published rules of thumb for small motors are 3 to 8 A/mm² in still or gently moving air and 8 to 12 with forced air, so <b>this figure is a target to prove with a thermometer, not a rating</b> <span class='mine'>(ours)</span>")])}
<p>His page gives the wire, the turns, the connection and the measured results. It does not give the order of the teeth, how he took the old winding off, how he
joined the ends, or what he tested. Those steps below are standard practice for this kind of motor, set against open guides in section 8.</p>

<h3>3.2 What to buy for twelve motors</h3>
<ul>
<li><b>Magnet wire, 24 AWG, rated 180 °C or 200 °C.</b> The higher the class, the longer the enamel lasts hot. Know which kind you bought: polyurethane wire (155 or 180 °C) can be tinned straight through its enamel with a hot iron; 200 °C wire cannot and must be scraped or sanded bright. One phase takes about {PHASE_M:.1f} m on the teeth ({T_NEW} turns x 4 teeth x about {TURN_MM:g} mm a turn;
the turn length is our estimate, the tooth has not been measured). Cut <b>{CUT_M:g} m for each phase</b>, so about {3 * CUT_M:.0f} m a motor and about <b>{3 * CUT_M * MOTORS:.0f} m for twelve</b>.
Buy at least {math.ceil(3 * CUT_M * MOTORS * 1.25 / 50) * 50} m: the first motor or two will be redone.</li>
<li>Three colours of thin silicone lead wire (18 or 20 AWG) for the leads to the driver, heat-shrink sleeve, thin fibreglass or heat-shrink sleeve for the star joint.</li>
<li>Thin cyanoacrylate glue or winding varnish to lock the finished coils. High-temperature varnish (open guides use this), or Kapton tape or a little epoxy (our suggestion), to repair the stator's coating if it gets scratched.</li>
<li>Do not reuse the old wire.</li>
</ul>

<h3>3.3 Take the motor apart and strip it</h3>
<ol>
<li><b>Photograph the motor</b> from both ends before touching it, with the leads in view.</li>
<li>Remove the circlip or the screw on the shaft at the stator end. Pull the rotor (the bell with the magnets) straight off. It pulls back hard: keep fingers clear and
put the bell down away from steel swarf and screws. Do not let the magnets snap onto the stator.</li>
<li>Find the three places where the old winding's ends are soldered to the leads. Unsolder them or cut them.</li>
<li>Unwind the old wire tooth by tooth. <b>Count the turns on the first tooth</b> as you take them off (it should be {T_STOCK}) and note which way they go round the tooth:
this checks the motor against the recipe before you commit wire to it. Check too whether the old winding was joined as a delta (three joints of two wires each) as the recipe says.</li>
<li>Look at every tooth and slot. The stator is coated (usually green or blue epoxy) so the wire never touches bare steel. <b>Any bare metal at a slot's edge must be
covered</b> with a strip of Kapton or a thin coat of epoxy, and left to cure, before winding. A scratch there is where a rewound motor shorts.</li>
<li>Number the teeth 1 to 12 with a marker on the stator's hub, going clockwise with the lead side facing you.</li>
</ol>

<h3>3.4 Wind it</h3>
<img class="wide" src="img/winding.png" alt="Which tooth belongs to which phase, and which way each is wound">
<ol>
<li>Cut three {CUT_M:g} m lengths of wire. Hold the stator on a bolt through its hub in a vice, or on a wooden dowel, so both hands are free.</li>
<li><b>Trial-wind one tooth first.</b> {T_NEW} turns of 24 AWG is about 14 % more copper on a tooth than the motor came with ({T_NEW * AWG24_AREA:.1f} against {T_STOCK * 0.326:.1f} mm²), so it only fits if the turns lie neatly.
Wind tooth 1, see that the last turn sits below the tooth's tip and clear of its neighbours' space, then unwind it and start for real.</li>
<li><b>Every phase is the same four moves:</b> {T_NEW} turns clockwise on its first tooth, {T_NEW} anticlockwise on the next tooth, carry the wire round the hub side of the stator to the tooth
six places on from the first, {T_NEW} turns anticlockwise there, {T_NEW} clockwise on the tooth after it. "Clockwise" here always means as you look in at the tooth's tip from outside the stator.
Only the direction of one tooth against another matters, so keep to one way of looking.</li>
<li><b>Phase A starts on tooth 1.</b> Leave 150 mm of wire free as the lead. Tooth 1 clockwise, tooth 2 anticlockwise, round to tooth 7 anticlockwise, tooth 8 clockwise. Leave 150 mm free and cut.
Tag the two ends "A start" and "A end".</li>
<li>Lay the first layer turn beside turn from the root of the tooth out to its tip, the second layer back down, and so on. Keep every turn <b>snug but not hard-pulled</b>: wire dragged tight
over a tooth's corner cuts through its own enamel. Press each layer down with the wooden stick, never with metal. Expect about three layers <span class="mine">(our estimate from the motor's size)</span>.</li>
<li>Count out loud, or put a tally mark on tape every ten turns, <b>on every tooth</b>. A tooth with 39 or 41 turns makes the motor run rough, and it cannot be seen afterwards.</li>
<li><b>Before starting the next phase</b>, put the meter between the wire's bare end and the stator's steel: it must read open circuit. Finding a short now costs one phase, not three.</li>
<li><b>Phase B starts on tooth 9:</b> tooth 9 clockwise, tooth 10 anticlockwise, round to tooth 3 anticlockwise, tooth 4 clockwise. Tag the ends and test to the steel.</li>
<li><b>Phase C starts on tooth 5:</b> tooth 5 clockwise, tooth 6 anticlockwise, round to tooth 11 anticlockwise, tooth 12 clockwise. Tag the ends and test to the steel.</li>
<li>Check that no turn stands proud of the teeth's tips. The magnets pass about half a millimetre from them.</li>
</ol>
<p class="small">The rule behind the order: read the teeth round the stator as A a b B C c a A B b c C, where a capital is one direction and a small letter the other. Two neighbouring teeth of one phase
are always wound opposite ways. Starting the three phases on teeth 1, 9 and 5 is what lets all three be wound with the same moves; a phase started on tooth 3 with those moves would come out reversed.</p>

<h3>3.5 Join the ends</h3>
<ol>
<li><b>Star point.</b> Bring the three "end" wires together. Scrape or sand the enamel off the last 10 mm of each until the copper is bright all the way round, twist them,
solder them, and cover the joint with sleeve. The star point connects to nothing else. Tuck it against the windings where it cannot touch the rotor, and tie it down with thread or glue. Then check with the meter that each of the three leads connects to it.</li>
<li><b>Leads.</b> Scrape the three "start" wires the same way. Solder each to a silicone lead and sleeve each joint. Anchor the leads to the stator so a pull on a lead never
reaches a coil.</li>
<li>Wick thin glue or varnish into the coils so turns cannot move, and let it cure fully before closing the motor.</li>
</ol>

<h3>3.6 Test before it goes anywhere near the leg</h3>
{table(["Check", "How", "Pass"],
       [("No short to the stator", "Meter on its highest ohm range, one probe on bare stator steel, the other on each lead in turn.", "Open circuit on all three."),
        ("Three phases alike", f"Measure lead to lead, all three pairs. A plain multimeter cannot read this well: pass 1 A from a bench supply through a pair and measure the volts across it.",
         f"Each pair about {2 * PHASE_OHM:.1f} ohm cold <span class='mine'>(our estimate from the wire length)</span>, and the three within 5 % of each other. One pair 10 % or more off is a fault: a short between turns or a miscount."),
        ("Turns freely", "Refit the rotor and circlip. Spin it by hand with the leads apart.", "Smooth, even notches, no scraping."),
        ("Drag with the leads shorted", "Twist all three leads together and spin by hand.", "Clearly stiffer than before, and evenly stiff all the way round. Lumpy means a short between turns; no extra drag means a broken phase."),
        ("KV", "Spin the rotor with a drill at a steady speed and read the AC volts (RMS) between two leads. KV = rpm / (1.414 x volts). Do all three pairs. Hobby pages add a 0.95 factor: leave it out, the driver's formula does not use it. An oscilloscope is safer than a cheap meter at these frequencies, and gives the speed too: rpm = 60 x frequency / 7.",
         f"Between {KV_MEASURED:.0f} and {KV_BY_TURNS:.0f}, the three pairs alike. All twelve motors within a few percent of each other."),
        ("Direction and sense", "Left for the driver's own calibration (section 6).", "")])}
<p><b>Write the KV on each motor.</b> The driver needs the torque for each amp, which is 8.27 divided by the KV you measured.</p>
<div class="wait">Waits on drawing: the driver reads the motor's angle from a small magnet on the end of the motor's shaft. The holder for that magnet and the
board's exact distance from it are not in the model yet.</div>
</section>
""")

    # ------------------------------------------------------------ 4 rope
    def groove_row(n, label):
        g, c = PR["grooves"][n], CC[n]
        cut = g["turns_held"] + g["motor_turns_over_travel"] + 1.0                 # half a spare turn at each end
        return (label, f1(g["turns_held"]), f1(g["groove_pitch_mm"]), f1(cut), f1(g["rim_thread_lead_mm"]), f"{g['rim_grooves_set_aside_mm']:.1f}", f"{g['fleet_angle_deg']:.1f}°",
                f"{f1(c['drum_length_needed_mm'])} of {f1(g['rim_width_mm'])}", f1(c["rim_under_the_rope_at_end_of_travel_mm"]))

    def print_row(r):
        where = {"left_legs": "left legs", "right_legs": "right legs", "front_left_and_back_right": "front left, back right",
                 "front_right_and_back_left": "front right, back left", "see used_at": "tensioners (section 4.6)"}[r["for_legs"]]
        return (f"<code>{r['file']}</code>", " x ".join(f1(v) for v in r["size_mm"]), str(r["a_robot"]), where, r["on_the_bed"], r["print"])

    gh, gk, gc = PR["grooves"]["hip"], PR["grooves"]["knee"], PR["grooves"]["collar"]
    th, tc = PR["tensioners"]["hip"], PR["tensioners"]["collar"]
    poses = PR["hardware"]["hip"]["poses"]

    A(f"""<section>
<h2 style="margin-top:18px">4. The rope: what to cut, and how it is wound</h2>
<h3>4.1 The rope</h3>
<p>Use only <b>Mastrant-M 1 mm</b>: a core of Dyneema DM20 fibre inside a braided polyester cover. DM20 is the grade made not to creep, which matters here because every rope stays
under tension for the robot's whole life. Ordinary Dyneema (SK75, SK78) slowly lengthens under a steady pull and the joints would go slack. The maker's no-creep claim is for
loads under 20 % of the breaking load and temperatures under 40 °C; our standing tension is 16 %, and the motor drum should not be left hot. The rope measures
about {G.ROPE_D:g} mm across, breaks at about {G.ROPE['breaks_N']:.0f} N (100 kg) and its maker gives a working load of {G.ROPE['makers_work_load_N']:.0f} N (30 kg).
One 100 m spool does every joint many times over.</p>

<h3>4.2 Cut list for one leg</h3>
{table(["Rope", "Cut", "Mark from one end at", "Of which: on the sector's rim", "free between the drums", "round the motor drum", "tail at each end"],
       [("Hip", f"<b>{hip['cut_length_mm']} mm</b>", f"{mh[0]}, <b>{mh[1]}</b>, {mh[2]} mm", f"{hip['on_rim_mm']:g} mm", f"2 x {hip['free_span_mm']:g} mm", f"{hip['on_motor_drum_mm']:g} mm ({hip['turns_on_motor_drum']:g} turns)", f"{(hip['cut_length_mm'] - hip['working_length_mm']) / 2:.0f} mm"),
        ("Knee", f"<b>{knee['cut_length_mm']} mm</b>", f"{mk[0]}, <b>{mk[1]}</b>, {mk[2]} mm", f"{knee['on_rim_mm']:g} mm", f"2 x {knee['free_span_mm']:g} mm", f"{knee['on_motor_drum_mm']:g} mm ({knee['turns_on_motor_drum']:g} turns)", f"{(knee['cut_length_mm'] - knee['working_length_mm']) / 2:.0f} mm"),
        ("Abduction, two the same", f"<b>2 x {col['cut_length_mm']} mm</b>", f"{mc[0]}, <b>{mc[1]}</b>, {mc[2]} mm", f"{col['on_rim_mm']:g} mm", f"2 x {col['free_span_mm']:g} mm", f"{col['on_motor_drum_mm']:g} mm ({col['turns_on_motor_drum']:g} turns)", f"{(col['cut_length_mm'] - col['working_length_mm']) / 2:.0f} mm"),
        ("<b>One leg</b>", f"<b>{one_leg_m:.2f} m</b>", "", "", "", "", ""),
        ("<b>Four legs</b>", f"<b>{4 * one_leg_m:.1f} m</b>", "", "", "", "", "")])}
<p>The middle mark (bold) sits at the middle of the turns on the motor drum when the joint is at the middle of its travel. The two outer marks then sit exactly at the
two ends of the sector's rim. The tail beyond each outer mark goes round the rim's rounded end, across to the tensioner's clamp screw and once round it (about 50 mm in all),
and leaves a hand's hold for pulling out the slack and knotting. The reference test stand, an 8 to 1 drive with a smaller sector, uses about 760 mm for its one rope,
so these lengths are of the same order.</p>

<h3>4.3 Prepare each rope</h3>
<ol>
<li>Pull rope off the spool without twisting it. Measure against a steel rule laid flat, with the rope pulled straight but not stretched.</li>
<li>Cut with a sharp blade. <b>Seal each cut end</b> at once: hold it near the side of a lighter flame until the polyester cover melts back into a small bead over the core, then roll the bead
between wet fingers so it is no thicker than the rope. A fat bead will not go through the tensioner's hole. A drop of thin cyanoacrylate on the end does the same job without heat.</li>
<li>Make the three marks from the table with a fine marker. Go right round the rope so a mark can be seen from any side.</li>
<li><b>Pre-stretch.</b> A new braid is loose: the first time it is loaded the strands bed down and the rope gets a little longer for good. Take that out now, not in the
leg. Tie a loop in each tail, hang the rope from a hook and hang about 20 kg from it for an hour (use the luggage scale to check the load; stay under the maker's 30 kg).
Aaed Musa pre-stretches his ropes for the same reason; he gives no load or time. <span class="mine">(The load and time are our choice.)</span></li>
<li>Check the marks against the rule again afterwards. If the outer marks have moved apart by more than 2 mm, re-mark from the middle mark.</li>
</ol>

<h3>4.4 Where the rope runs</h3>
<img class="wide" src="img/rope_hip.png" alt="The hip rope's path at the middle and the end of travel">
<p>Follow one rope from end to end: <b>tensioner</b> inside the rim, round the <b>rim's end</b>, along the outside of the <b>rim</b>, off the rim and across the {G.GAP:g} mm gap
to the <b>far side of the motor drum</b>, about five turns round the drum in its screw-thread groove (four on abduction), off the drum's other side, across the gap again, on to the rim, along
it to the <b>other end</b>, round it, to the <b>second tensioner</b>. The two free lengths cross each other between the drums, so the motor and the sector turn opposite ways.</p>
<img class="wide" src="img/drum.png" alt="The motor drum with the rope's turns at the two ends of travel">
<p>As the joint moves, rope comes off one side of the rim, goes round the drum and is laid on the other side of the rim. The number of turns on the drum never changes.
The turns only travel along the drum, {hip['rope_walks_along_drum_mm']:g} mm for the hip from one end of the travel to the other. On the rim the rope therefore lies as a
very shallow screw thread too, not in a straight line round it.</p>
<div class="two">
<div><img src="img/groove_drum.png" alt="The hip motor's drum and the hip sector's rim with the rope in their grooves"></div>
<div><p class="small">The hip motor's drum and the hip sector's rim as they are now drawn, with the rope at the middle of the travel. The drum has a raised lip at each end of its groove.
On the rim the rope's two runs lie in two parallel grooves, about {f1(gh['one_ropes_band_mm'] - 1.43)} mm apart at their widest; the empty lengths of groove are where the rope lies at other joint angles.</p></div>
</div>
<img class="wide" src="img/rope_abduction.png" alt="The abduction rope's path">

<h3>4.5 The grooves, as drawn, and the print files</h3>
<p>The grooves are now in the drawing (<code>cad/capstan_leg_print.py</code>). That file also lays the rope in them as a {G.ROPE_D:g} mm tube at the middle and both ends of each joint's travel
and checks that the tube lies on the groove's bottom and cuts into nothing; it does, on all three joints.</p>
{table(["Joint", "Turns held on the drum", "Groove pitch, mm", "Turns of groove cut on the drum", "Rim's thread: mm for a whole turn of the sector", "Rim grooves set outward, mm", "Angle the rope meets its groove at", "Rim width used, mm", "Rim left past the rope at the end of travel, mm"],
       [groove_row("hip", "Hip"), groove_row("knee", "Knee"), groove_row("collar", "Abduction (two ropes)")], right=(1, 2, 3, 4, 5, 6, 7, 8))}
<ul>
<li><b>Groove:</b> round-bottomed, {gh['groove_mm']['width']:g} mm wide (10 % wider than the rope) and {gh['groove_mm']['depth']:g} mm deep, on drums and rims alike, with {gh['groove_mm']['print_between_turns']:g} mm of print between
neighbouring turns on the drum. The drum's groove is {G.SMALL_ROOT:g} mm across at its root, so the rope's centre runs at {hip['rope_centre_radius_motor_drum_mm']:g} mm radius; on the rims it runs at
{hip['rope_centre_radius_sector_mm']:g} mm (legs) and {col['rope_centre_radius_sector_mm']:g} mm (abduction).</li>
<li><b>Pitch {gh['groove_pitch_mm']:g} mm</b> on all three drums (the first issue said 2.3 mm, then proposed 2.0). The finer pitch is what makes the band fit on the rims with room to do the next point.</li>
<li><b>The rim's grooves are set outward.</b> The rope leaves the small drum along its screw-thread groove, at a slant of {S['capstan_check']['hip']['groove_slant_deg']:.1f}°. If the rim's two grooves sat square opposite the drum's,
the rope would meet each of them at that angle and rub on the groove's edge. So each run's groove on the rim is moved outward by the amount in the table, as far as the rim's width allows, which leaves the rope
meeting its grooves at {gh['fleet_angle_deg']:.1f}° (hip), {gk['fleet_angle_deg']:.1f}° (knee) and {gc['fleet_angle_deg']:.1f}° (abduction). <span class="ours">(About 2° is the figure usually quoted for wire rope on grooved drums; we opened no source for it,
and none exists for this rope on printed grooves. The abduction joint is over it; see section 7.)</span></li>
<li><b>Hand:</b> the rim's two grooves are two parallel shallow threads of the <b>opposite hand</b> to the motor drum's thread, as on a pair of meshing helical gears. A right leg's parts are the mirror image of a left leg's.</li>
<li><b>Ends of the drum:</b> half a spare turn of groove and a raised lip at each end. A published failure of a copied drive was the turns feeding off the end of the drum.</li>
<li><b>Ends of the rim:</b> each groove runs straight on past the last point the rope ever leaves from, so the rope can lift out of it cleanly, then round the rim's rounded end in a small channel.</li>
</ul>
<h3>Print files for the rope parts</h3>
<p>In <code>cad/stl/capstan_dog_knees_back/print/</code>, in millimetres, each lying as it should on the printer's bed. L is a left leg's part as drawn and R its mirror image; A is the front left and back right
abduction and B its mirror image. The sliders come in two hands (a, b) and two kinds: plain, and "crossed" for the two abduction rope ends that reach their slider from over it.</p>
{table(["File", "Size on the bed, mm", "For one robot", "Where", "On the bed", "Print"], [print_row(r) for r in PARTS["parts"]], right=(2,))}
<p class="small">The settings are our starting point, not tested. Aaed Musa printed his small drums solid in carbon-filled PET because they are the highest-stressed printed part; ours have a 6 mm steel pin down the middle to carry the rope's pull.
Printed upright, a drum's far lip has a 45° underside so it needs no support. The sectors print flat so their layers run round the rim, along the rope. <b>The hip sector's file now carries the ring that joins it to the thigh</b>, and the table lists the thigh and the small retainer plate with it (section 5.2).
The parts that are cut to fit the bed, and the carriage's end plates and skins, are listed in sections 5.1 and 5.3.</p>

<h3>4.6 Winding a rope on to a joint, step by step</h3>
<p>This is the method of Aaed Musa's capstan test stand, adapted to our sector and our own tensioner. The hip is described. The knee and each abduction rope go the same way.</p>
<img class="wide" src="img/tensioner.png" alt="A tensioner cut through its pull screw, slack and tight">
<div class="two">
<div><img src="img/tensioner_view.png" alt="One tensioner of the knee sector seen from its open side"></div>
<div>
<p><b>How a tensioner works.</b> Each rope end comes off the rim over the rim's rounded end, turns back under the rim and is clamped to a small printed <b>slider</b> (orange). The slider sits in a pocket in the block under the rim.
One <b>pull screw</b> goes in through a hole in the rim's end, through the slider, and into a square nut held in the pocket's far wall. Turning it clockwise draws the slider away from the rim's end and tightens the rope:
0.5 mm a turn, {th['slider_travel_mm']:g} mm of travel on a hip or knee tensioner ({th['take_up_a_rope_mm']:g} mm for the rope, with both ends) and {tc['slider_travel_mm']:g} mm on an abduction one ({tc['take_up_a_rope_mm']:g} mm for the rope).
The pocket and the nut's slot are open to the rim's side face, so everything goes in from the side. There are no rollers at the rim's ends: the rope slides over the rounded end only while it is being tensioned.</p>
<p class="small">Checked in the model: the sliders, screws and drum lips touch no other part of the leg or the body at {poses} poses over the joints' ranges, and every pull screw can be reached with a straight 2.5 mm key at some angle of its own joint.</p>
</div>
</div>
<p><b>Fit the tensioners first</b>, before any rope:</p>
<ol>
<li>Push an <b>M3 square nut</b> into the slot in each pocket's far wall, and an <b>M3 hexagon nut</b> into the recess in the back of each slider.</li>
<li>Put each slider into its pocket from the side, nut inwards, its cut-back corner towards the rim's end. On the abduction sector the two inner rope ends take the "crossed" sliders.</li>
<li>Put a small washer on an <b>M3 x 25</b> screw (M3 x 20 on the abduction sector), pass it through the hole in the rim's end and through the slider, and turn it <b>two turns only</b> into the square nut.
The slider is now at the front of its pocket with its whole travel left.</li>
<li>Start an <b>M3 x 10</b> screw with a small washer two turns into each slider's side. This is the rope's clamp.</li>
</ol>
<p><b>Then wind:</b></p>
<ol>
<li><b>Set the joint to the middle of its travel</b> and lock it there. The middle is where the two ends of the rim are the same distance from the motor drum.
For the hip that is the thigh about {f1((math.degrees(G.RANGE['hip'][0]) + math.degrees(G.RANGE['hip'][1])) / 2)}° back from straight down; for the knee, {f1(-(math.degrees(G.RANGE['knee'][0]) + math.degrees(G.RANGE['knee'][1])) / 2)}° of bend.
Use a printed jig or a clamp. The sector must not turn while you wind.</li>
<li><b>Check both sliders are right forward</b> (pull screws two turns in), so each has its whole travel left for tightening.</li>
<li><b>Start at the motor drum, with the rope's middle mark.</b> Turn the motor drum by hand until the middle of its groove faces away from the sector. Lay the middle mark
in the groove there.</li>
<li><b>Wind towards both ends at once.</b> From the middle mark, lay about two and a half turns in the groove going one way along the drum, and two and a half going the other way,
so that both ends of the rope leave the drum on the side facing the sector. Every turn must sit in its own groove with no turn riding over another. Push the rope down with a
paper clip, never with a blade. Keep the turns pulled snug with a finger on the drum.</li>
<li><b>Cross the two ends over</b> in the gap, so the end leaving the left side of the drum goes to the right half of the rim and the other to the left half.
Look along the motor's axis and compare with the small enlarged view in the drawing above.</li>
<li><b>Lay each end along the rim</b> in its own groove, out to the rim's end. The outer mark should arrive at the rim's end within a few millimetres. If one mark is short and
the other over, the drum is not centred: turn the motor drum a little to share the rope out.</li>
<li><b>Take each tail round the rim's end</b>, in the small channel there, and across to its slider. Lead it <b>once round the clamp screw</b>, between the slider's face and the washer, passing on the hub's side of the screw first
(as in the drawing above). Pull out all the slack by hand and tighten the clamp screw firmly on the rope. Then tie a <b>figure-of-eight stopper knot</b> in the tail, hard against the screw. The knot is what stops the rope pulling through;
the turn and the washer keep most of the pull off it. Leave the tail long for now, tucked into the pocket.
Do not use a bowline, a fisherman's knot or half hitches: in this rope they slip or cost far more strength. <span class="ours">(This clamp is our own design, not a published one: pull-test one clamped and knotted sample in a spare slider to 30 kg before trusting it.)</span></li>
<li><b>Take up the tension evenly</b>, a turn at a time on one pull screw and then the same on the other, so the middle mark stays at the middle of the drum.
Each screw is turned with a 2.5 mm hexagon key through the hole in the rim's end. If a slider reaches the back of its pocket before the rope is tight, slacken it, re-clamp the rope shorter and start again.</li>
<li><b>How tight:</b> the hip and knee ropes want about <b>{hip['preload_N']:g} N</b> (16 kg) of standing tension, each abduction rope about <b>{col['preload_N']:g} N</b>. By the rope's published stretch that is about
<b>{hip['stretch_at_preload_mm']:g} mm</b> of take-up on a hip or knee rope after the slack is gone, about {col['stretch_at_preload_mm']:g} mm on an abduction rope, shared between the two tensioners.
With M3 screws (0.5 mm a turn) that is roughly {hip['stretch_at_preload_mm'] / 0.5 / 2:.1f} turns on each tensioner for a hip or knee rope. <span class="mine">(Our estimate; set it properly with the slip test below.)</span></li>
<li><b>Unlock the joint and work it</b> slowly by hand through its whole travel ten times. Watch the rope walk along the drum and stay in its grooves at both ends of the travel.
It must never climb a groove wall or reach the drum's end.</li>
<li><b>Re-tension.</b> The knots and the braid settle in those first movements. Bring the tension back, then only now trim the tails to about 15 mm, seal them and put a drop of thin glue on each knot.
Knot and tail must lie wholly inside the pocket: the next sector passes 1 mm from the rim's side face.</li>
<li><b>Put a paint mark</b> across the rope and the motor drum at one spot, and another across the rope and the rim's end. These are the slip witnesses.</li>
</ol>

<h3>4.7 The slip test</h3>
<p>The rope is not tied to the motor drum in our drawing. It is held there by friction alone, and the standing tension is what makes that friction. Too slack and the drum
turns inside the rope under load; the joint then loses its zero.</p>
<ol>
<li>Clamp the joint's output (thigh or shank) so it cannot move.</li>
<li>Drive the motor against it, raising the current in steps up to the peak ({I_PEAK:.0f} A, 1.274 N·m), a second at a time, both directions.</li>
<li>After each step look at the paint mark on the drum. <b>If the mark has moved, the rope slipped:</b> add half a turn to each tensioner and repeat.</li>
<li>If it still slips with half as much take-up again as given above, stop tightening. At the planned tension the rope is already at its maker's working load at peak, so the answer is then a change to the design
(section 7, point 1), not more tension.</li>
</ol>
{table(["Rope", "Pull at the motor's peak, N", "Standing tension, N", "Tight side at peak, N", "Rope's strength over that", "Share of the maker's working load"],
       [("Hip, knee", f"{hip['rope_force_at_motor_peak_N']:g}", f"{hip['preload_N']:g}", f"{hip['tight_side_N']:g}", f"{hip['strength_over_load']:g} times", f"{hip['tight_side_N'] / G.ROPE['makers_work_load_N'] * 100:.0f} %"),
        ("Abduction, each of two", f"{col['rope_force_at_motor_peak_N']:g}", f"{col['preload_N']:g}", f"{col['tight_side_N']:g}", f"{col['strength_over_load']:g} times", f"{col['tight_side_N'] / G.ROPE['makers_work_load_N'] * 100:.0f} %")],
       right=(1, 2, 3, 4, 5))}
<p class="small">The standing tension is sized with a friction of 0.08 between rope and drum and four full turns counted as holding (three on abduction, which is why its tension rose from 80 to {col['preload_N']:g} N in this issue). That is the published figure for bare Dyneema and so a worst case:
this rope's polyester cover grips about 0.2 on metal, and nobody publishes a figure on printed plastic. If the slip test passes with less tension, use less, but never under {hip['rope_force_at_motor_peak_N'] / 2:.0f} N
on a leg rope ({col['rope_force_at_motor_peak_N'] / 2:.0f} N on an abduction rope): below half the peak pull the slack side goes loose and the joint gets backlash.
A knot in covered Dyneema holds only about half the rope's strength, so the 3.5 times above is on the straight rope; the turn round the clamp screw and the washer are there so the knot does not see the full pull.
Pull-test one knotted sample to 30 kg before trusting it. Rope makers usually ask for 5 times; we are inside this maker's own working load, but only just.</p>

<h3>4.8 Looking after the ropes</h3>
<ul>
<li>Check the paint marks before every session for the first week, then weekly. A moved mark means slip or a creeping knot.</li>
<li>Re-tension after the first hour of walking. Expect to do it once or twice, then rarely.</li>
<li>Replace a rope that looks fuzzy where it leaves the drum or at a rim's end. The motor drum is 7 rope thicknesses across, just under the 8 that rope makers ask for a running sheave,
so bending wear at the drum is the expected way these ropes wear out. Keep four spare cut and marked ropes with the robot.</li>
<li>After any re-tension, set the joint's zero again.</li>
</ul>
</section>
""")

    # ------------------------------------------------------------ 5 assembly
    wait = '<div class="wait">Waits on a motor and a board in the hand: the screws and bolt pattern for this step.</div>'
    hrows = HJ["strength"]["rows"]
    errs = HJ["test_fit_by_print_error"]
    off10 = max(v["off_centre"] for k in ("-0.10", "+0.10") for v in errs[k]["by_pull"].values())
    thigh = [r for r in PARTS["parts"] if r["file"] == "thigh_L.stl"][0]
    fc = FRAME["counts_a_carriage"]
    frows = FRAME["strength"]["rows"]
    A(f"""<section class="page">
<h2>5. Putting one leg together</h2>
<h3>5.1 The prints, and fitting them on a 220 mm bed</h3>
<p>The printer is a Flashforge Adventurer 5M: {SPLIT['bed_mm'][0]:g} x {SPLIT['bed_mm'][1]:g} x {SPLIT['bed_mm'][2]:g} mm. We keep {SPLIT['kept_clear_at_each_edge_mm']:g} mm clear at each edge of the bed.
Five parts of a leg are longer than that. <b>None of them is made smaller.</b> Each is cut in two and the halves are joined by dovetail keys: the keys are on one half (male), the sockets in the other (female), and the half
with the keys slides in across the part's thickness. The put-together part is the size that was drawn, to the last hundredth of a millimetre in the model.</p>
{"".join(f'<img class="fit" src="img/{f}" alt="A leg part cut in two: sliding together, and together">' for f in split_strips())}
{table(["Part", "As printed, whole, mm", "Pieces on the bed, mm", "Keys", "Files, in <code>print_split/</code>", "Carries load"], split_rows(), right=(3,))}
<div class="two">
<div><img src="img/split_key.png" alt="Two keys close up, and the fit coupon"></div>
<div>
<p><b>The test fit.</b> Every joint was put together in the model with its printed surfaces moved in and out by up to {max(SPLIT['print_errors_tried_mm']):g} mm, at key clearances from {min(SPLIT['clearance_tried_mm']):g} to {max(SPLIT['clearance_tried_mm']):g} mm.
The clearance in the files, <b>{SPLIT['clearance_chosen_mm']:g} mm</b> all round each key, is the smallest at which every joint still goes together by hand with every surface 0.10 mm proud. That is a simulation, not a print.</p>
<p><b>Print the fit coupon first</b> (<code>fit_coupon_male.stl</code> and <code>fit_coupon_sockets.stl</code>, both flat, with the filament and settings meant for the robot). The bar has six sockets with
{", ".join(f"{c:g}" for c in SPLIT['fit_coupon']['sockets_clearance_mm'])} mm of clearance, marked by one to six notches. The tightest socket the key pushes into by hand is your printer's clearance.
If it is not {SPLIT['clearance_chosen_mm']:g} mm, tell us the number before printing the cut parts: the files are made again with it in a few minutes.</p>
<p><b>Joining.</b> Push the keyed half in until the two faces are flush, with slow epoxy on the keys and the cut faces. The keys locate the halves and stop them pulling apart; the glue is what makes the joint stiff.
Glue the two plates and the shank on a flat surface. <span class="ours">(The cut joints of the plates and the shank have not been put through the load checks: the cuts sit away from the bearings and standoffs, but treat them as the first place to look if a plate cracks.)</span></p>
</div>
</div>

<h3>5.2 The hip sector's joint to the thigh</h3>
<p>The thigh with the hip sector on its top does not fit the bed as one piece, so they are two prints. The joint has to carry the hip's whole torque ({HJ['strength']['hip_peak_Nm']:g} N·m at the motor's peak) and keep the sector's rim true to the hub.
The thigh keeps its whole head and hub. It gains <b>two dovetail keys</b> on its head, either side of the sector's middle spoke, and a 1 mm <b>lip</b> on its outboard face. The sector loses its hub disc and gains a <b>ring</b>
({HJ['ring_mm']['inner'] * 2:g} mm bore, {HJ['ring_mm']['outer'] * 2:g} mm outside, {HJ['ring_mm']['thick']:g} mm thick) with a socket for each key.</p>
<img class="mid" src="img/hip_joint_drawing.png" alt="The hip sector's joint to the thigh, seen along the hub">
<img class="wide" src="img/hip_joint_parts.png" alt="The thigh, the hip sector and the retainer plate: apart, sliding on, together">
<p class="small">Left: the three prints (retainer plate, sector, thigh; only the thigh's top is shown). Middle: the sector slides on along the hub from the inboard end. Right: home against the lip, with the retainer plate and its two screws.</p>
<p><b>How it locates.</b> Each key touches its socket on <b>one flank only</b>, the one drawn blue, with no clearance. Everywhere else there is room: {HJ['clearance_mm']['bore']:g} mm round the head, {HJ['clearance_mm']['key_tips']:g} mm beyond each key's tip,
{HJ['clearance_mm']['keys_other_sides']:g} mm beside each key's other side. The rope's pull draws the sector away from the head and seats both blue flanks at once, which centres the rim and takes out the play. With all four flanks touching, the model showed
the joint would not go together at all once the print was 0.05 mm proud; with two it goes together from {min(float(k) for k, v in errs.items() if v['goes_on']):+.2f} to {max(float(k) for k, v in errs.items() if v['goes_on']):+.2f} mm.</p>
<ol>
<li><b>Inserts.</b> Press two M3 heat-set inserts (5.7 mm long) into the two 4.0 mm holes in the inboard face of the thigh's head, flush or a hair below the face. Let them cool.</li>
<li><b>Dry fit.</b> Slide the sector along the hub from the <b>inboard</b> end, sockets over keys, until it stops against the lip. It should go on by hand. If it will not, file the keys' tips and their <b>non-seating</b> sides a little.
Do not file the blue seating flanks: they set where the rim sits.</li>
<li><b>Seat it.</b> Pull the sector away from the hub along its middle spoke until both seating flanks touch. Measure from the hub to the rim's groove at the two ends and the middle of the rim: the three should agree within 0.3 mm.
By the model the rim sits off centre by about {HJ['strength']['rim_off_centre_per_mm_of_print_error']:g} times the print's surface error (up to {off10:g} mm at 0.10 mm), and the rope's length round the rim changes by
{HJ['strength']['rope_path_changes_per_mm_off_centre']:g} mm for each millimetre off centre, which the tensioners take up.</li>
<li><b>Glue it</b> (recommended). Take the sector off, put a thin film of slow epoxy on the two seating flanks and on the lip, slide it home and pull it to its seat again.</li>
<li><b>Retainer.</b> Lay the printed retainer plate on the head's inboard face, over the ring, and fix it with two <b>M3 x 8 button head</b> screws into the inserts. It stops the sector sliding back along the hub.
Hold the sector on its seat (a strong rubber band from the rim's middle round the far side of the hub does it) until the glue has set.</li>
</ol>
<p class="small">Checked in the model: the sector slides on without cutting the thigh; the ring, keys, lip, retainer and its screws touch no other part at {HJ['sweep']['poses']} poses over the joints' ranges
(nearest: the ring {HJ['sweep']['nearest_other_part_mm']['ring']['gap']:g} mm from the crank pin, the keys {HJ['sweep']['nearest_other_part_mm']['keys_and_lip']['gap']:g} mm from the rod).
Hand strength checks give {min(r['safety_factor'] for r in hrows):g} or better, where 2.0 is asked for peak loads and 1.5 for loads held all the time (a key's seating flank taking the motor's peak alone {[r for r in hrows if "peak alone" in r["check"]][0]['safety_factor']:g}, the ring {min(r['safety_factor'] for r in hrows if r['part'].startswith("sector's ring")):g}).
<b>Without glue</b> the joint stays seated up to about {HJ['strength']['seated_without_glue_up_to_Nm']:g} N·m by an estimate that leaves friction out; above that the sector can shift by its clearances and comes back when the torque drops. That would be felt as backlash at the hip, so glue it.
The ring is new material that the model and the simulation do not have: the printed thigh and sector together are {abs(HJ['mass_g']['printed_pair_less_model']):g} g lighter than the model counts for them.
<b>The thigh's print</b> ({thigh['size_mm'][0]:g} x {thigh['size_mm'][1]:g} x {thigh['size_mm'][2]:g} mm on the bed, of {SPLIT['bed_mm'][0] - 2 * SPLIT['kept_clear_at_each_edge_mm']:g} allowed): {thigh['on_the_bed']}; {thigh['print']}.
Printed this way the hub's layers lie across its axis, the weak way for bending; the load check that passes the hub assumes the stronger way. Print the thigh with 5 or more walls and watch the hub's root on the first leg.</p>

<h3>5.3 The carriage's frame: every screw</h3>
<p>The carriage is two plates {f1(G.V_WALL[0] - G.V_PLATE[1])} mm apart with the motors and sectors between them, closed by two end plates, a lid and a thin outer skin. This is how they are held:</p>
<img class="fit" src="img/frame_screws.png" alt="Where every screw of the carriage's frame goes">
<img class="wide" src="img/frame_parts.png" alt="The frame's prints apart, together, and an end plate with its standoff">
<p class="small">Left: the frame's prints apart; the end plates (orange) drop on to the inner plate's tabs, then the outer plate, the skin and the lid follow. Middle: together. Right: an end plate from inside the carriage, its boss with the standoff part way in; the inner plate is grey.</p>
<ul>
<li><b>Four standoffs</b>, stock 100 mm long, tapped M4 in both ends. The plates stay where they were drawn: each end of a standoff sits in a round pocket 0.9 mm deep, which also locates it. No standoff has to be cut.</li>
<li><b>Outer plate:</b> one M4 x 12 countersunk screw into each standoff, flush with the outer face.</li>
<li><b>End plates:</b> the two end standoffs run inside the end plates. Each end plate has a boss that wraps its standoff, so the standoff ties it to both plates. At the inboard end the screw's hole lies partly in the end plate and partly in the inner plate's end;
a countersunk M4 x 12 seats in both and sits flush, which it must, because the board cover stands 3 mm from it. Each end plate is one print with its abduction hub.</li>
<li><b>Inner plate:</b> two tabs at each end drop into notches in the end plate's inboard edge (male and female, 0.30 mm clearance), so an end plate cannot turn about its standoff. One M4 x 12 button head from the inboard side into each of the two middle standoffs.</li>
<li><b>Outer skin:</b> the outer plate has a ledge 7 mm wide and 5 mm thick round its arms, under the skin. The skin's four larger pieces are screwed to it with {fc['skin_screws_and_inserts']} M3 x 5 button heads in heat-set inserts
({", ".join(str(n) for n in fc['skin_screws_by_piece'] if n)} on pieces 1 to 4), and stand 0.2 mm clear of the arms all round. The fifth piece is a strip 4 mm tall under the lid's edge, too narrow for a screw: glue it to the ledge.
The screw heads stand 1.65 mm proud of the skin.</li>
<li><b>Lid:</b> four M3 x 6 button heads into inserts in the end plates' top edges.</li>
</ul>
{table(["Fasteners, for one leg", "Number"], frame_hardware_rows(), right=(1,))}
{table(["Files, in <code>print_frame/</code>", "On the bed, mm", "A robot", "How it lies"], frame_file_rows())}
<p class="small">The outer plate, inner plate, lid and skin piece 1 are in <code>print_split/</code> (section 5.1), cut, with these holes, tabs, pockets and ledge in them. A and B are the two hands of an end plate: A for the front left and back right legs.
<b>Before assembly</b> press every insert: {fc['skin_screws_and_inserts']} of 4 mm in the outer plate's ledge, two of 5.7 mm in each end plate's top edge.</p>
<p class="small">Checked in the model: no print cuts another or a standoff; each part goes on in the order below without cutting what is already there; the new material and the screw heads touch no other part of the leg or the body at {FRAME['sweep']['poses']} poses
(nearest: {FRAME['sweep']['nearest_other_part_mm']['printed']['gap']:g} mm from the knee sector, as the plate itself was). Hand checks: bearing under the outer plate's screws {factor(frows, "outer plate"):g}, the tabs in shear {factor(frows, "tabs"):g}, where 2.0 is asked.
An end plate stands on its inboard edge to print, so its hub lies down and its layers run along the hub, the strong way; the wall between the standoff's bore and the end plate's outer face is 0.85 mm, two lines of print.
Screws that hold printed plastic are tightened gently, about 1 N·m for M4, with thread-locker on the threads in aluminium. {FRAME['where']['left_off_mm3']['skin_above_the_lid'] / 1000:.1f} cm³ of skin that the model draws poking up through the lid's rolled edge is left off the prints.</p>

<h3 style="margin-top:18px">5.4 Assembly, step by step</h3>
<p>The pictures are rendered from the model: the rear left leg, standing, seen from outside the dog unless the text says otherwise. The part added in each step is orange,
rope is blue. The pictures show no screws, grooves or tensioner parts: they are rendered from the plain shapes the clash checks use. The order below is the order the parts can physically go together.</p>
{step(1, "Inner plate and its bearing", "s01", f"<p>Glue the inner plate's two halves first (section 5.1). Press one 30 x 42 x 7 bearing into the round boss at the bottom of the inner plate, square and flush. Press on the bearing's outer ring only. The two round holes near the plate's ends are where the motors' drums come through.</p>")}
{step(2, "Motors and their drums", "s02", f"<p>Press a 6 mm steel pin through each printed drum until it stands about {f1(G.V_BAND2[0])} mm out of the far end. Fix each drum's flange to its motor's bell. Fix each motor's base to the inner plate so the drum points outward. The hip motor is the forward one and the knee motor the rear one, on all four legs.</p><p>Spin each drum by hand and watch its tip: it must run true. A drum that wobbles will throw the rope.</p>{wait}")}
{step(3, "Driver boards and covers", "s03", "<p>Seen from the body's side. One driver board sits behind each motor on the back of the inner plate, with the motor's three leads soldered or screwed to it and its magnet facing the board's sensor. Fit the printed cover over each board. Leave the covers off until the motors have been calibrated if you want to see the boards' lights.</p>" + wait)}
{step(4, "Thigh with the hip sector", "s04", "<p>On the bench first, join the hip sector to the thigh and fit its retainer plate (section 5.2). Then slide the thigh's 30 mm hub through the bearing in the inner plate from the outside. The sector's rim now passes 6 mm from the hip motor's drum. Swing the thigh through its travel and check nothing touches.</p><p>Fit the 6 mm pin for the spring's cord across the slot near the knee end of the thigh now, while it is easy to reach.</p>")}
{step(5, "Hip rope", "s05", f"<p>Wind the hip rope as in section 4.6, on the half of the drum next to the motor. Cut {hip['cut_length_mm']} mm, marks at {mh[0]}, {mh[1]} and {mh[2]} mm. It is easiest now, with the sector in the open. Take the slack out but leave the final tension until the outer plate is on in step 9: until then the drum's far end is not supported.</p>")}
{step(6, "Knee sector", "s06", "<p>Press two 30 x 42 x 7 bearings into the knee sector's hub, one from each side. Slide the sector on to the thigh's hub, in front of the hip sector. It must turn freely on the thigh. Fit the 8 mm crank pin and its steel bush in the crank's eye, 48 mm from the centre.</p>")}
{step(7, "Shank, knee pin and rod", "s07", "<p>Join the shank to the thigh with the 10 mm knee pin and its bearings. Put the rod on the crank pin, then pin its lower end to the shank with the second 8 mm pin and bush, 48 mm below the knee. Check the parallelogram: turn the knee sector by hand and the shank must follow it exactly, with no slack felt at either pin.</p>")}
{step(8, "Knee rope", "s08", f"<p>Wind the knee rope the same way, on the outer half of the knee motor's drum. Cut {knee['cut_length_mm']} mm, marks at {mk[0]}, {mk[1]} and {mk[2]} mm. Lock the knee at the middle of its travel first. Slack out only, as for the hip.</p>")}
{step(9, "Standoffs, end plates and outer plate", "s09", "<p>The end plates go on <b>before</b> the outer plate. Put a standoff into each end plate's boss. Lower each end plate on to its end of the inner plate from the outboard side, so the inner plate's two tabs drop into the notches and the standoff's end drops into its pocket. From the inboard side put an M4 x 12 countersunk screw through the shared hole into the standoff. Screw the two middle standoffs to the inner plate with M4 x 12 button heads from the inboard side.</p><p>Press a 30 x 42 x 7 bearing and two 6 x 19 x 6 bearings into the outer plate. Lower the outer plate on so that the thigh's hub enters the large bearing, both drum pins enter their small bearings and the four standoffs enter their pockets together. Fit the four M4 x 12 countersunk screws, then tighten all eight M4 screws evenly.</p><p><b>Now bring both ropes to full tension</b> and do the slip test (sections 4.6 and 4.7). Swing each joint until the hole in the rim's end points out of the carriage's open edge, and reach the pull screw through it with a long 2.5 mm key.</p>")}
{step(10, "Lid, skin and the abduction sector", "s10", "<p>Fit the lid with four M3 x 6 button heads. Leave the skin off until the ropes have been re-tensioned after the first hour of walking, because the tensioners are behind it. Then screw the four larger skin pieces to the outer plate's ledge with M3 x 5 button heads and glue the narrow fifth piece under the lid's edge (section 5.3). The abduction hubs are already there: they are part of the end plates. The abduction sector goes on the long hub that reaches into the body's core.</p><div class='wait'>Waits on drawing: the abduction sector's joint to the long hub (it must carry 14.5 N·m; section 7).</div>")}
{step(11, "Knee spring, cord and foot", "s11", f"<p>Hook the spring's lower end on the 8 mm pin in the fork at the back of the shank. Cut about 300 mm of 3 mm cord. Tie it to the spring's upper hook, lead it up over the round heel at the top of the shank and tie it round the 6 mm pin in the thigh, so that with the knee straight the spring is just at its free length. Between the thigh's pin and the spring's hook the cord is {KS['geometry']['cord_from_anchor_to_standing_hook_knee_straight_mm']:.0f} mm long. Fold the knee fully by hand and check the cord stays in the heel's groove.</p><p>Cast the silicone foot over the printed ball on the shank.</p><div class='wait'>Waits on: a catalogue spring (its hooks are not checked), and the foot's mould.</div>")}
{step(12, "On the body: abduction motor and its two ropes", "s12", f"<p>Seen from the body's side; the body's core, which holds this motor, is left out of the picture. With the leg's hubs in their three bearings in the body, fit the abduction motor, its drum and its board in the core. Wind the two abduction ropes side by side on the drum and the abduction sector: cut 2 x {col['cut_length_mm']} mm, marks at {mc[0]}, {mc[1]} and {mc[2]} mm, leg hanging straight down. Tension the two ropes equally.</p>" + wait)}
<img class="mid" src="img/spring.png" alt="The knee's helper spring and cord">
</section>
""")

    # ------------------------------------------------------------ 6 power up, 7 open, 8 cross-check
    A(f"""<section class="page">
<h2>6. First power-up of one joint</h2>
<p>Do this on the bench, on one joint, with the leg clamped and nothing in its way.</p>
<ol>
<li><b>Before the rope is on</b> (or with the tensioners backed off): connect one driver to its motor and a current-limited 24 V supply. The XDrive Mini runs ODrive firmware (0.5.1), so the
settings are ODrive's. Its amps are the peak of the phase current, not RMS.
{table(["Setting", "Value", "Why"],
       [("<code>motor.config.motor_type</code>", "high current (the default)", "The gimbal type is for motors above 1 ohm a phase and gives no current control."),
        ("<code>motor.config.pole_pairs</code>", "7", "14 magnets."),
        ("<code>motor.config.torque_constant</code>", f"8.27 / your KV (about {KT:.3f})", "N·m for each amp."),
        ("<code>motor.config.calibration_current</code>", "3 to 4 A", f"The default of 10 A through about {PHASE_OHM:.1f} ohm needs 5 V and the calibration stops with a resistance error."),
        ("<code>motor.config.resistance_calib_max_voltage</code>", "4 V", "Default is 2 V. Must cover current x resistance and stay under half the supply voltage."),
        ("<code>motor.config.current_lim</code>", "5 A to begin with", f"Raise to {I_PEAK:.0f} A only for the slip test."),
        ("<code>motor.config.requested_current_range</code>", "25 to 30 A", "Default is 60 A; a smaller range reads small currents more finely. Needs a save and restart. Check the board's own allowed maximum first.")])}
Run the driver's motor calibration and its encoder calibration with the motor free to turn. The resistance it reports is for one phase: about half your lead-to-lead reading.</li>
<li>Command a slow speed. The motor should turn smoothly both ways and hold a position against a finger.</li>
<li><b>With the rope on and tensioned:</b> move the joint slowly to each end of its travel under low current and note the motor's angle at each. Set the driver's position limits
a few degrees inside those. The joint has no hard stops that protect the rope.</li>
<li><b>Measure the real ratio:</b> turn the joint through a known angle against a protractor or a printed gauge and divide the motor's turns by it. Use the measured ratio in the software, not {hip['ratio']:g}.
Rope thickness changes under tension, so the real figure will be a few percent off.</li>
<li>Raise the current limit in steps to {I_PEAK:.0f} A and repeat the slip test.</li>
<li><b>Heat.</b> With the rotor held, step the current up from 2 A, ten minutes a step, with a thermometer probe against the windings. Stop at the first step where the windings pass 80 °C and call the step before it the motor's all-day current.
Our torque checks assume {I_CONT:.0f} A ({CONT_NM:g} N·m); published rules of thumb suggest it may be well under that without a fan. <b>Do this test on the first rewound motor, before winding the other eleven.</b></li>
<li>Write down for each motor: measured KV, lead-to-lead resistance, the two angle limits, the tension take-up that passed the slip test.</li>
</ol>
<div class="wait">The driver's CAN wiring and firmware settings for twelve boards are a separate job, not covered here.</div>

<h2 style="margin-top:18px">7. What changed in this issue, what is still open, and what is still to draw</h2>
<h3>Drawn and checked in this, the third, issue</h3>
<ul>
<li><b>The printer's bed.</b> Every part longer than 220 mm is cut in two with male and female keys and test-fitted in the model at six clearances and five print errors (section 5.1). No part changed size.</li>
<li><b>The hip sector's joint to the thigh</b> (section 5.2): two keys, a ring, a lip and a screwed retainer, with a test fit over six print errors and three directions of the rope's pull, strength checks and a clash sweep.</li>
<li><b>The carriage's frame</b> (section 5.3): standoffs, screws, inserts, tabs and the skin's ledge, and a print file for each end plate and skin piece. The end plates are one print with their hubs.</li>
<li>The model itself (<code>cad/capstan_dog.py</code>) and the walking simulation are <b>not</b> changed by any of this: the ring, ledge, bosses and screws add about {FRAME['mass_g']['added_print'] + FRAME['mass_g']['screws_and_inserts'] - FRAME['mass_g']['removed_for_holes_pockets_and_overlaps'] + HJ['mass_g']['printed_pair_less_model']:.0f} g a leg that the simulation does not carry.</li>
</ul>
<h3>Drawn and checked in the second issue</h3>
<ul>
<li><b>The grooves</b> on the three motor drums and the three sectors, the lips at the drums' ends and the channels round the rims' ends (section 4.5).</li>
<li><b>The abduction sector's rim</b> now reaches {G.COLLAR_MARGIN:g}° beyond the travel at each end (it was 20°). The rope stays on the rim over the whole ±30°, with {f1(CC['collar']['rim_under_the_rope_at_end_of_travel_mm'])} mm of rim to spare at the end of travel.
The leg's clash checks give the same result as before the change.</li>
<li><b>The rope's band now fits:</b> it needs {f1(CC['hip']['drum_length_needed_mm'])} of the {f1(gh['rim_width_mm'])} mm rim on hip and knee, and {f1(CC['collar']['drum_length_needed_mm'])} of {f1(gc['rim_width_mm'])} mm on abduction.
To get there the pitch went to {gh['groove_pitch_mm']:g} mm, and the abduction ropes now make four turns in the groove in place of five. With one turn fewer holding, each abduction rope's standing tension rose from 80 to {col['preload_N']:g} N
so the grip is the same; its strength over the tight side's load fell from 6.9 to {col['strength_over_load']:g} times, still inside what we ask.</li>
<li><b>The tensioners</b> (section 4.6), with every screw, washer and nut, and a print file for each rope part.</li>
<li>The model, its load checks and the walking tests were run again on the changed drawing. One leg is 27 g heavier ({S['one_leg_with_its_three_joints_kg']:g} kg). All load checks that passed before still pass.</li>
</ul>
<h3>Two corrections to the first issue</h3>
<ul>
<li><b>The rope cannot be locked to the motor drum on hip and knee.</b> The first issue offered, as a choice, to lock the rope's middle in a notch or under a screw at the middle of the groove. That does not work:
the drum holds {f1(gh['turns_held'])} turns, but turns {f1(gh['motor_turns_over_travel'])} times (hip) and {f1(gk['motor_turns_over_travel'])} times (knee) over the joint's travel, so the rope's middle has left the drum well before either end of the travel.
The rope is held by friction alone, as on CARA and the Stanford Hapkit, and the slip test in section 4.7 is the proof it needs. On abduction ({f1(gc['turns_held'])} turns held, {f1(gc['motor_turns_over_travel'])} of travel) a lock would be possible; it is not drawn.</li>
<li><b>The pitch is {gh['groove_pitch_mm']:g} mm, not the 2.0 mm proposed.</b> The first issue's arithmetic did not count the slant at which the rope leaves the small drum (section 4.5). Setting the rim's grooves outward to allow for it took the remaining width.</li>
</ul>
<h3>Still open</h3>
<ol>
<li><b>Friction on the motor drum.</b> The standing tension of {hip['preload_N']:g} N was sized on a friction of 0.08 with four turns counted, which leaves no margin if the true figure on printed plastic is that low, and the motor's own
sensor cannot see the rope slip. If the slip test fails at the planned tension, the choices are a larger motor drum (and sector), or two ropes side by side as on abduction. Neither is drawn.</li>
<li><b>The abduction rope meets its rim grooves at {gc['fleet_angle_deg']:.1f}°</b>, against {gh['fleet_angle_deg']:.1f}° and {gk['fleet_angle_deg']:.1f}° on the legs, because two ropes share that rim and leave little room to set the grooves outward.
The abduction motor turns only {f1(gc['motor_turns_over_travel'])} times over its travel and moves little in walking, so we have left it. Watch these ropes for fuzz at the rim first. The remedy, if needed, is three turns held and more tension.</li>
<li><b>The end spokes</b> of each sector now have a 6.2 mm hole through them for the pull screw's head and key, and a slot for the rope. Their strength with those cuts has not been worked out again.</li>
<li><b>Fits.</b> The sliders have 0.2 mm of clearance in their pockets and the nuts 0.15 mm in their slots. Print one slider and one sector first and adjust for your printer.</li>
<li><b>The motor's all-day current</b> (section 6): prove it on the first rewound motor before winding the rest.</li>
</ol>
<h3>Still to draw</h3>
<ul>
<li><b>The motor's bolt pattern</b> on the inner plate and in the body's core, and <b>how each drum's flange fixes to the motor's bell.</b> This needs a motor in the hand: the maker publishes no dimensioned drawing, and the figures on its
sales page (four M3 holes in the base on about 25 mm, M3 holes in the bell on about 12 mm, 33.5 mm long against the 38.2 mm Aaed Musa gives) do not agree well enough to print from. Measure with calipers: the base's hole circle and thread,
the bell's hole circle, thread and number of holes, the shaft's diameter and how far it stands out at each end, the overall length, and where the wires leave. The fixing must be positive (screws into the bell), not a press fit:
a published failure is a printed drum slipping on its shaft. If the bell's holes really are on 12 mm they fall under the drum's 11.1 mm body, so the flange will need its own design.</li>
<li><b>The holder for the encoder magnet, and the board's mounting.</b> The driver board is 63 x 58 mm with six 3.3 mm holes and reads a magnet through a window under its middle; no magnet comes with it. The sensor's maker uses an 8 x 3 mm disc magnet
magnetised across its diameter, 0.5 to 3 mm from the chip. <span class="ours">(Board and magnet figures are from the makers' published pages, read for us in a research pass; check them against the board in the hand.)</span> The holder depends on the motor's rear end, so it waits on the same measurements.</li>
<li><b>The abduction sector's joint to the long hub.</b> The sector sits on the hub in the model with nothing to carry its 14.5 N·m. It wants a keyed seat like the hip's (section 5.2).</li>
<li><b>The three board covers and their screws.</b> They wait on the board's own holes.</li>
<li><b>Load checks of the cut joints</b> in the plates and the shank (section 5.1), and of the thigh's hub as it is printed, with its layers across the axis (section 5.2).</li>
<li><b>The foot's mould</b>, and a <b>catalogue spring</b> with checked hooks for the knee.</li>
</ul>
</section>

<section class="page">
<h2>8. Set against open documentation</h2>
<p>Each point of this guide that could be checked was compared with openly published sources on 5 December 2026. "Confirmed" means a source that was opened and read says the same. The sources are put in our own words.
Not reached: Aaed Musa's videos and paid build guide, the RCGroups forum, and the bavaria-direct winding calculator (offline).</p>
<h3>What the check changed in this guide</h3>
<ul>{"".join(f"<li>{c}</li>" for c in CHANGED)}</ul>
<h3>Point by point</h3>
{table(["What this guide says", "Result", "Source"], CROSS)}
<h3>Sources this guide is built on</h3>
<ul>
<li>Aaed Musa, CARA 2.0 (the rewound TYI 5008, the rope, the XDrive Mini): <a class="url" href="https://www.aaedmusa.com/projects/cara2">https://www.aaedmusa.com/projects/cara2</a>.
The motor figures marked as his in section 3 are from this page. His full build guide is behind a paywall and was not read.</li>
<li>Aaed Musa, Capstan Drive Test Stand Build Guide (8 to 1), CC BY-NC 4.0. The rope method in section 4.6 follows it in our own words. It is kept outside the repository.</li>
<li>ODrive documentation and firmware source (the XDrive Mini runs ODrive firmware), for section 6.</li>
<li>Our own model: <code>cad/capstan_dog.py</code>; the rope parts as printed and their checks: <code>cad/capstan_leg_print.py</code>; the rope lengths: <code>docs/leg-build/rope_plan.py</code>.</li>
</ul>
<p class="small">This guide is generated by <code>docs/leg-build/make_leg_guide.py</code> from the model, so its numbers follow the drawing when the drawing changes.</p>
</section>
</body>
</html>
""")
    return "".join(h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    html = os.path.join(HERE, "leg_build_guide.html")
    open(html, "w", encoding="utf-8", newline="\n").write(build())
    print("wrote", html)
    if not a.no_pdf:
        pdf = os.path.join(HERE, "leg_build_guide.pdf")
        import tempfile, time
        if os.path.exists(pdf):
            os.remove(pdf)
        prof = os.path.join(tempfile.gettempdir(), "chase_edge_print")              # its own profile, or a running Edge swallows the job
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                        "file:///" + html.replace("\\", "/")], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        for _ in range(60):                                                         # Edge can hand the job to a child and return early
            if os.path.exists(pdf) and os.path.getsize(pdf) > 0:
                break
            time.sleep(1)
        print("wrote", pdf, os.path.getsize(pdf) // 1024, "kB")
