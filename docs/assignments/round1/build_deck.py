"""Build the Round I deck on the department's template (python-pptx). PowerPoint then adds the videos,
transitions and animations (finish_deck.ps1), because python-pptx cannot write those.

The deck shows the capstan (rope-drive) robot dog with all four knees pointing back, walking on the trained policy
kbr_trote2_1r through the non-ideal drive of capstan_real.py. Its numbers are read from the result files in docs/chase-dog.

    .venv/Scripts/python sim/capstan/capstan_demo.py --policy sim/policies/kbr_trote2_1r_policy.pt && .venv/Scripts/python sim/capstan/capstan_verify.py      # the run and its checks
    .venv/Scripts/python sim/capstan/capstan_shots.py  (then --join, then --cards)                              # the clips
    .venv/Scripts/python sim/capstan/capstan_checks.py                                                          # walking on eight joints, reach, camera, torque asked and used
    .venv/Scripts/python sim/capstan/capstan_stills.py && .venv/Scripts/python docs/assignments/round1/make_charts.py

    .venv/Scripts/python docs/assignments/round1/build_deck.py
    powershell -File docs/assignments/round1/finish_deck.ps1

Shapes named  anim<N>_...  fade in as group N after the slide appears. A shape named  VIDEO:<file>  is replaced
by that file from media/. Sizes are in points on the template's 960 x 540 slide.
"""
import json
import math
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
TEMPLATE = os.path.join(HERE, "Round_I_Presentation_Template.pptx")
OUT = os.path.join(HERE, "CHASE_Round_I_draft.pptx")

SCARLET, INK, GREY, MID, PANEL, WHITE, LINE = "CC0033", "23262B", "5F6670", "9AA1AB", "F2F3F5", "FFFFFF", "D5D8DD"
SOFT = "FBE9ED"         # a tint of scarlet for highlighted cells
GREEN = "1E7B4B"

TEAM = ["Partha Pediredla", "Shiv Patel", "Ved Patel", "Tirth Patel"]
CALLOUTS = json.load(open(os.path.join(MEDIA, "callouts.json"), encoding="utf-8"))
RUN = json.load(open(os.path.join(MEDIA, "run_summary.json"), encoding="utf-8")) if os.path.exists(os.path.join(MEDIA, "run_summary.json")) else {}
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))


def _read(*parts):
    p = os.path.join(ROOT, *parts)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


STRENGTH = _read("docs", "chase-dog", "capstan_strength_knees_back.json")     # sim/capstan/capstan_strength.py (scripted trot, ideal drive)
LOADS = _read("docs", "chase-dog", "capstan_loads.json")                # sim/capstan/capstan_loads.py
if LOADS:
    LOADS["checks"] = sorted(LOADS["checks"], key=lambda c: c["safety_factor"] / c["asked"])       # weakest first
COST = _read("docs", "chase-dog", "capstan_compare.json").get("cost", {})    # sim/capstan/capstan_compare.py
DOG = _read("cad", "stl", "capstan_dog_knees_back", "summary.json")     # cad/capstan_dog.py
CHECKS = _read("docs", "chase-dog", "capstan_checks_knees_back.json")   # sim/capstan/capstan_checks.py
TORQUE = CHECKS.get("strength", {})
WALKS = _read("docs", "chase-dog", "capstan_real_kbr_trote2_1r.json")     # sim/capstan/capstan_real.py: the trained walk on the non-ideal drive, 9 cases in 10 worlds
WALK = WALKS.get("worlds", {}).get("typical", {}).get("cases", {})      # the typical drive and floor
WORN = WALKS.get("worlds", {}).get("worn", {}).get("cases", {})
WORLD = WALKS.get("worlds", {}).get("typical", {}).get("world", {})
W_RUNS = WALKS.get("summary", {}).get("runs", 90)
W_MISS = WALKS.get("summary", {}).get("failed", 1)
W_FELL = sum(c.get("fell", False) for w in WALKS.get("worlds", {}).values() for c in w["cases"].values())


def _pc(case, joint="knee"):
    """Share of the estimated continuous torque a joint works at in one test case, in percent."""
    return 100 * case.get(joint, {}).get("rms_over_continuous", 0.0)
DRIVE = DOG.get("drive", {})

# Budget, USD at December prices, counted bottom-up from the capstan study's parts list.
# Phase 1: the eight hip and knee joints, legs and body. Phase 2: the four abduction joints. Leg hardware is bought in whole packs
# (two thirds of it in Phase 1), the rope as one 100 m spool, and filament for the whole robot in Phase 1.
_pr = COST.get("prices", {})
MOTOR_USD = _pr.get("motor_usd", {}).get("fourth_draft", 18.50)
DRIVER_USD = _pr.get("driver_usd", 40.99)
_hw = _pr.get("capstan_bought_hardware_one_leg_usd", {})
_packs = 4 * (_hw.get("in_whole_packs", 94.5) - _hw.get("rope_1_mm_three_joints_estimate", 2.0))      # bearings, screws, pins, springs for four legs, without the rope
ROPE_SPOOL = 48.95                                                                                    # Mastrant-M 1 mm, 100 m (cad/capstan_dog.py: where it is bought)
_wire = _pr.get("motor_usd", {}).get("rewinding_wire_for_twelve_estimate", 15.0)
_filament = COST.get("twelve_joints_legs_and_body_usd", {}).get("capstan", {}).get("filament", 105.39)
_lot = 35.0                                                                                           # heat-set inserts, fasteners for the body, silicone for the feet
ACT1 = 8 * (MOTOR_USD + DRIVER_USD) + _wire + _packs * 2 / 3 + ROPE_SPOOL + _filament + _lot
ACT2 = 4 * (MOTOR_USD + DRIVER_USD) + _packs / 3
P1 = round(ACT1) + 130 + 70 + 50          # + arm, control and safety electronics, shipping and tax: unchanged from the cost assignment
P2 = round(ACT2) + 125                    # + battery, charger and dock
ACT1, ACT2 = round(ACT1), round(ACT2)
BOTH = P1 + P2
JOINT_USD = COST.get("one_joint_usd", {}).get("totals", {}).get("capstan", 93.75)


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.prs = Presentation(TEMPLATE)
        self.title_layout = self.prs.slide_layouts.get_by_name("Title Slide")
        self.content_layout = self.prs.slide_layouts.get_by_name("Title and Content")
        self.old = list(self.prs.slides._sldIdLst)
        self.n = 0

    def finish(self):
        for sld in self.old:                      # drop the template's own six slides
            self.prs.part.drop_rel(sld.rId)
            self.prs.slides._sldIdLst.remove(sld)
        self.prs.save(OUT)

    def slide(self, title, notes, layout=None, size=32):
        s = self.prs.slides.add_slide(layout or self.content_layout)
        self.n += 1
        for ph in list(s.placeholders):
            if ph.placeholder_format.idx != 0:
                ph._element.getparent().remove(ph._element)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Pt(48), Pt(18), Pt(864), Pt(58)
        tf = t.text_frame
        tf.text = title
        tf.margin_left = tf.margin_right = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in tf.paragraphs:
            p.alignment = PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size = Pt(size)
                r.font.color.rgb = rgb(INK)
        s.notes_slide.notes_text_frame.text = notes
        if layout is None:
            text(s, 700, 506, 212, 16, f"CHASE  ·  SP27-26  ·  {self.n}", 10, color=MID, align="r", name="footer")
        return s


def text(s, x, y, w, h, body, size=14, bold=False, color=INK, align="l", anchor="t", name=None, italic=False, spacing=None):
    """A text box. `body` is a string, or a list of paragraphs; a paragraph is a string or a list of (text, opts) runs."""
    tb = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    paras = body if isinstance(body, list) else [body]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing is not None and i > 0:
            p.space_before = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for rt, o in runs:
            r = p.add_run()
            r.text = rt
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", italic)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def box(s, x, y, w, h, fill=PANEL, line=None, radius=8.0, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line_w=0.75):
    sh = s.shapes.add_shape(shape, Pt(x), Pt(y), Pt(w), Pt(h))
    if name:
        sh.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = min(0.5, radius / max(1e-6, min(w, h)))     # corner radius in points
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def label(sh, body, size=13, bold=False, color=INK, align="c", anchor="m", margin=6):
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(margin)
    tf.margin_top = tf.margin_bottom = Pt(2)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    paras = body if isinstance(body, list) else [body]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        runs = para if isinstance(para, list) else [(para, {})]
        for rt, o in runs:
            r = p.add_run()
            r.text = rt
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
    return sh


def badge(s, x, y, d, letter, name=None, fill=SCARLET, size=None):
    sh = box(s, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name=name)
    label(sh, letter, size=size or d * 0.5, bold=True, color=WHITE, margin=0)
    return sh


def line(s, x1, y1, x2, y2, color=MID, w=1.0, name=None, arrow=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(w)
    if name:
        c.name = name
    if arrow:
        ln = c.line._get_or_add_ln()
        tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle", "w": "med", "len": "med"})
        ln.append(tail)
    return c


def picture(s, fn, x, y, w=None, h=None, name=None):
    p = s.shapes.add_picture(os.path.join(MEDIA, fn), Pt(x), Pt(y), Pt(w) if w else None, Pt(h) if h else None)
    if name:
        p.name = name
    return p


def dot(s, x, y, d=7, color=SCARLET, name=None):
    return box(s, x - d / 2, y - d / 2, d, d, fill=color, shape=MSO_SHAPE.OVAL, name=name)


# --------------------------------------------------------------------------------------------- slides
def s_title(D):
    s = D.slide("CHASE: A Next-Generation Assistive Robot Dog",
                "0:15. Introduce the team and advisor by name. One sentence: CHASE is a four-legged robot with an arm that knows who it is "
                "helping and remembers what it learned about them. The picture is our own simulation model, with every component at real size. "
                "The C in the name is now Capstan: the leg joints are rope drives we build, not gearboxes.",
                layout=D.title_layout, size=40)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Pt(50), Pt(150), Pt(500), Pt(150)
    t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    for p in t.text_frame.paragraphs:
        p.alignment = PP_ALIGN.LEFT
    r0 = t.text_frame.paragraphs[0].runs[0]
    r0.text = "CHASE"
    r0.font.bold = True
    r0.font.size = Pt(66)
    r0.font.color.rgb = rgb(SCARLET)
    p2 = t.text_frame.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    r = p2.add_run()
    r.text = "A Next-Generation Assistive Robot Dog"
    r.font.size = Pt(30)
    r.font.color.rgb = rgb(INK)
    text(s, 50, 312, 500, 20, [[("C", {"bold": True, "color": SCARLET}), ("apstan actuation   ", {}), ("H", {"bold": True, "color": SCARLET}), ("uman identification   ", {}),
                                 ("A", {"bold": True, "color": SCARLET}), ("rticulated manipulation", {})],
                                [("S", {"bold": True, "color": SCARLET}), ("emantic memory   ", {}), ("E", {"bold": True, "color": SCARLET}), ("dge inference", {})]],
         13, color=GREY, name="anim1_acronym", spacing=2)
    text(s, 50, 372, 480, 80, [[("Project SP27-26", {"bold": True})],
                                 "  ·  ".join(TEAM),
                                 [("Advisor: ", {"color": GREY}), ("Prof. Zhao Zhang", {}), (", Electrical and Computer Engineering", {"color": GREY})]],
         15, name="team", spacing=5)
    w = 330
    hgt = w * CALLOUTS["hero"]["size"][1] / CALLOUTS["hero"]["size"][0]
    picture(s, "robot_hero.png", 580, 66, w=w, name="hero")
    text(s, 580, 66 + hgt + 2, w, 14, "Our simulation model, components at real size", 10, color=MID, align="c")


def s_background(D):
    s = D.slide("Background Information",
                "0:50. The motivation. The help older adults ask a home robot for is fetching, carrying and finding things. Three ways to get that "
                "help exist today and each fails on cost or capability: a service dog does the job but costs as much as a car and has a waitlist; "
                "consumer robot dogs are affordable but have no arm; industrial legged robots have the arm but cost six figures. "
                "The gap is the combination: legs, an arm, and memory of the person, at a price a household could pay. "
                "Why now: hobbyists have shown that a printed rope drive can replace a gearbox in a walking robot, which takes the most expensive part of a legged robot down to parts a student team can buy.")
    text(s, 48, 84, 864, 44, [[("The help people ask a home robot for is ", {}), ("fetching, carrying and finding things", {"bold": True, "color": SCARLET}),
                                ("; a dropped phone brought back, an item moved between rooms.", {})]], 17, color=INK)
    cards = [
        ("Service dog", "USD 20,000 to 50,000", "1 to 3 year waitlist", "Does the tasks. Out of reach for most households.", "dog"),
        ("Consumer robot dog", "USD 1,600 to 2,900", "Unitree Go2, Sony aibo", "Walks and entertains. No arm, so it cannot pick anything up.", "toy"),
        ("Industrial legged robot with an arm", "Six figures", "Boston Dynamics Spot + arm", "Does the tasks. Built and priced for industry.", "ind"),
    ]
    x0, wc, gap = 48, 272, 24
    for i, (name, big, small, body, _) in enumerate(cards):
        x = x0 + i * (wc + gap)
        box(s, x, 142, wc, 176, name=f"anim{i + 1}_card{i}")
        text(s, x + 18, 156, wc - 36, 20, name, 14, bold=True, color=GREY, name=f"anim{i + 1}_cardname{i}")
        text(s, x + 18, 182, wc - 36, 40, big, 26, bold=True, color=INK, name=f"anim{i + 1}_cardbig{i}")
        text(s, x + 18, 222, wc - 36, 20, small, 13, color=SCARLET, bold=True, name=f"anim{i + 1}_cardsmall{i}")
        line(s, x + 18, 252, x + wc - 18, 252, color=LINE, name=f"anim{i + 1}_cardrule{i}")
        text(s, x + 18, 262, wc - 36, 48, body, 14, color=INK, name=f"anim{i + 1}_cardbody{i}")
    b = box(s, 48, 340, 864, 62, fill=SCARLET, name="anim4_gap")
    label(b, [[("The gap: ", {"bold": True}), ("no affordable robot combines legs, an arm and a memory of the people it serves.", {})]], size=19, color=WHITE)
    text(s, 48, 420, 864, 40, "Why a student team can try now: open designs show a printed rope (capstan) drive can stand in for a gearbox on a walking robot (Aaed Musa’s CARA), "
         "speech and language models run on a 25 W embedded GPU, and research shows a robot can answer from its own history (ReMEmbR).", 14, color=GREY, name="anim5_whynow")
    text(s, 150, 484, 500, 12, "Sources: published service-dog provider costs and waits; list prices; survey of older adults on robot help (2025). Full list in the report.", 8, color=MID)


def s_solution(D):
    s = D.slide("Proposed Solution",
                "0:40. What we are building: a quadruped with a five-degree-of-freedom arm that serves the people enrolled with it, by voice, with no "
                "remote control. The name is the architecture: five subsystems. Walk through them in one sentence each. The first one changed since our "
                "first model: the leg joints are now rope drives, a small motor winding a rope round a large printed drum, with every motor inside the body. "
                "Everything runs on the robot; nothing about a person leaves it.")
    text(s, 48, 82, 430, 50, [[("A legged robot with an arm that ", {}), ("knows who it is helping", {"bold": True, "color": SCARLET}), (" and remembers what it learned about them.", {})]], 17)
    w = 250
    picture(s, "robot_hero.png", 138, 140, w=w, name="hero")
    rows = [
        ("C", "Capstan actuation", "Leg joints the team builds: a small brushless motor winds low-creep rope round a printed drum, 21:1, no gears. All twelve motors sit inside the body."),
        ("H", "Human identification", "Face and voice together, on the robot. Opt-in enrollment; “forget me” deletes it."),
        ("A", "Articulated manipulation", "Open-source SO-101 arm, six servos, soft gripper; a depth camera finds and sizes the object."),
        ("S", "Semantic memory", "Per-person record of tasks, preferences and where things were. A correction said once is kept."),
        ("E", "Edge inference", "Wake word, speech recognition and a small language model on a Jetson. No cloud."),
    ]
    y0, rh = 86, 76
    for i, (L, name, body) in enumerate(rows):
        y = y0 + i * rh
        badge(s, 500, y + 4, 44, L, name=f"anim{i + 1}_badge{i}")
        text(s, 560, y + 2, 352, 20, name, 16, bold=True, name=f"anim{i + 1}_name{i}")
        text(s, 560, y + 24, 352, 44, body, 13, color=GREY, name=f"anim{i + 1}_body{i}")
    text(s, 96, 462, 380, 28, "Platform: our own body and legs, printed in PLA. Where the rope drives sit follows the open CARA design; the parts are ours.", 10.5, color=MID, align="l")


def s_different(D):
    s = D.slide("Proposed Solution",
                "0:35. How it differs from what exists. Read the table by columns: Go2 walks and nothing else on this list; aibo recognises faces but "
                "cannot help; Spot with its arm can fetch but is driven from a tablet and does not know who you are. CHASE is the only column filled "
                f"to the bottom, and the last row is why it matters. Say plainly that the price is parts only, about {BOTH:,.0f} dollars at December prices, and that only 1,000 dollars of it is in hand.")
    text(s, 48, 82, 864, 24, [[("How it differs: ", {"bold": True}), ("the only column filled to the bottom, at the price of a consumer robot dog.", {})]], 17)
    cols = ["Unitree Go2", "Sony aibo", "Spot + arm", "CHASE"]
    rows = [
        ("Walks", [1, 1, 1, 1]),
        ("Picks up and carries objects", [0, 0, 1, 1]),
        ("Recognises who it is with", [0, 1, 0, 1]),
        ("Remembers each person’s preferences", [0, 0, 0, 1]),
        ("Takes spoken requests, no app or tablet", [0, 0, 0, 1]),
    ]
    x_label, w_label, x0, wc, y0, rh = 48, 330, 392, 130, 122, 46
    box(s, x0 + 3 * wc + 4, y0 - 6, wc - 8, rh * 7 + 6, fill=SOFT, name="chase_column")
    for j, c in enumerate(cols):
        text(s, x0 + j * wc, y0, wc, rh - 8, c, 15, bold=True, color=SCARLET if j == 3 else INK, align="c", anchor="m")
    for i, (name, vals) in enumerate(rows):
        y = y0 + (i + 1) * rh
        line(s, x_label, y, 912, y, color=LINE)
        text(s, x_label, y, w_label, rh, name, 14, anchor="m", name=f"anim{i + 1}_row{i}")
        for j, v in enumerate(vals):
            cx, cy = x0 + j * wc + wc / 2, y + rh / 2
            if v:
                box(s, cx - 9, cy - 9, 18, 18, fill=SCARLET if j == 3 else INK, shape=MSO_SHAPE.OVAL, name=f"anim{i + 1}_yes{i}{j}")
            else:
                box(s, cx - 7, cy - 1.5, 14, 3, fill=LINE, shape=MSO_SHAPE.RECTANGLE, name=f"anim{i + 1}_no{i}{j}")
    y = y0 + 6 * rh
    line(s, x_label, y, 912, y, color=LINE)
    text(s, x_label, y, w_label, rh, "Price", 14, bold=True, anchor="m")
    for j, p in enumerate(["USD 1,600", "USD 2,900", "six figures", f"about USD {round(BOTH, -2):,.0f}"]):
        text(s, x0 + j * wc + 6, y, wc - 12, rh, p, 13, bold=(j == 3), color=SCARLET if j == 3 else INK, align="c", anchor="m")
    text(s, 48, 452, 864, 30, "Filled dot: the product does this as sold. aibo recognises faces and Spot’s arm is teleoperated or scripted. "
         "CHASE figures are design targets; the price is the parts still to buy for the complete prototype at December prices (USD 1,000 in hand, the rest not yet funded); "
         "the USD 449 computer, camera and audio the team already has are not in it.", 10.5, color=GREY)


def s_demo(D):
    s = D.slide("Proposed Solution: demonstrated in simulation",
                "0:45, the video runs 43 seconds. Let it play and narrate over it. It opens with the request: the user asks CHASE for their medicine, CHASE "
                "answers, fetches the bottle, finds who asked and sets it down beside them. This is one continuous physics run, no cuts and no teleporting, "
                "of the rope-drive robot as it is drawn today. Say plainly how it walks: the gait is a policy we trained on the Amarel cluster, and it runs here "
                "through a model of the rope drive that is not ideal: ten milliseconds of delay, friction, slack and stretch in the rope, noisy sensors. "
                "Those drive figures are our estimates until the bench joint measures them. Joint torques are capped at what the rope drives can give. "
                "The bottle is held by friction between the gripper pads, nothing glues it. What is not simulated: seeing, hearing and deciding; "
                "the speech bubbles are drawn on, and the robot is told where the bottle and the person are. That part is this year's work.")
    ph = box(s, 132, 82, 696, 391.5, fill=INK, radius=0.0, name="VIDEO:full.mp4", shape=MSO_SHAPE.RECTANGLE)
    label(ph, "full.mp4", color=WHITE)
    text(s, 132, 478, 696, 24, f"One continuous MuJoCo run, {RUN.get('duration_s', 51):.0f} s of simulated time. Simulated: dynamics, a gait trained on Rutgers Amarel, a rope drive with delay, friction, slack and stretch (our estimates), torque limits, friction grasp. "
         "Not simulated: perception, speech (the dialogue is drawn on), the language model. Nothing here has been built or measured.", 8.5, color=GREY)


def s_scope(D):
    s = D.slide("Scope of Work and Conceptual Design",
                "0:35. What we commit to and what we do not. Four core capabilities are the commitment; two more are stretch goals we attempt only "
                "after the core passes. Every capability is proven on a wheeled test cart first, so the arm, recognition and memory do not wait for the legs. "
                "The targets are measurable and apply to the core. The limits are deliberate: five objects, a fixed menu of requests, flat indoor floors.")
    text(s, 48, 80, 864, 22, [[("Core capabilities ", {"bold": True}), ("(committed for the Expo, proven on a wheeled test cart first, then on legs)", {"color": GREY})]], 15)
    caps = [("a", "Identify the person", "Face and voice, greet by name, apply their permissions", "cap_identify.png"),
            ("b", "Remember past tasks", "Who asked, what, where it was found, any correction", "cap_memory.png"),
            ("c", "Go from A to B", "Walk to a named place on a spoken request", "cap_go.png"),
            ("d", "Grab at A, bring to B", "Find a known object, grasp it, carry it, deliver it", "cap_grab.png")]
    x0, wc, gap, y = 48, 204, 16, 108
    for i, (L, name, body, img) in enumerate(caps):
        x = x0 + i * (wc + gap)
        box(s, x, y, wc, 206, name=f"anim{i + 1}_cap{i}")
        if os.path.exists(os.path.join(MEDIA, img)):
            picture(s, img, x + 8, y + 8, w=wc - 16, name=f"anim{i + 1}_capimg{i}")
        else:
            box(s, x + 8, y + 8, wc - 16, (wc - 16) * 9 / 16, fill=WHITE, name=f"anim{i + 1}_capimg{i}", radius=0.0, shape=MSO_SHAPE.RECTANGLE)
        badge(s, x + 12, y + 124, 26, L, name=f"anim{i + 1}_capbadge{i}", size=13)
        text(s, x + 46, y + 126, wc - 56, 22, name, 14, bold=True, anchor="m", name=f"anim{i + 1}_capname{i}")
        text(s, x + 12, y + 156, wc - 24, 44, body, 12, color=GREY, name=f"anim{i + 1}_capbody{i}")
    yb = 328
    box(s, 48, yb, 424, 62, fill=None, line=LINE, name="anim5_stretch")
    text(s, 62, yb + 8, 400, 16, "Stretch (attempted once the core passes)", 12, bold=True, color=GREY, name="anim5_stretchh")
    text(s, 62, yb + 28, 400, 30, [[("e  ", {"bold": True, "color": SCARLET}), ("Give from person A to person B     ", {}), ("f  ", {"bold": True, "color": SCARLET}), ("Open a lever-handle door", {})]], 13, name="anim5_stretchb")
    box(s, 488, yb, 424, 62, fill=None, line=LINE, name="anim5_limits")
    text(s, 502, yb + 8, 400, 16, "Limits of version 1", 12, bold=True, color=GREY, name="anim5_limitsh")
    text(s, 502, yb + 28, 400, 30, "Five household objects  ·  fixed menu of requests  ·  flat indoor floors  ·  not a substitute for a service animal", 12, name="anim5_limitsb")
    targets = [("5 of 5", "consecutive passes of each core capability"), ("> 95 %", "true accept, with false accept under 1 %"),
               ("> 80 %", "grasp success on five objects"), ("< 2 s", "from request to spoken confirmation")]
    wt = 204
    for i, (big, small) in enumerate(targets):
        x = x0 + i * (wt + gap)
        text(s, x, 404, wt, 34, big, 26, bold=True, color=SCARLET, name=f"anim6_tbig{i}")
        text(s, x, 440, wt, 34, small, 12, color=GREY, name=f"anim6_tsmall{i}")


def s_architecture(D):
    s = D.slide("Scope of Work and Conceptual Design",
                "0:50. The conceptual design in one picture. Sensors on the left, the Jetson in the middle, motion on the right. "
                "The design rule is the red boundary: the language model can only choose from a tested menu of nine skills, and a separate "
                "microcontroller owns speed and force limits, the emergency stop and a watchdog. So the part that can be wrong cannot move a motor unsafely. "
                "Memory is a local database queried before each request; nothing is retrained, which is why a correction takes effect immediately and can be deleted. "
                "The walking controller is a gait we trained on Amarel. It walks in simulation on a model of our drive; it has not run on hardware.")
    text(s, 48, 80, 864, 22, [[("System design: ", {"bold": True}), ("the language model chooses a skill; a separate controller decides whether it is safe to move.", {})]], 16)
    # three columns: sense, decide (Jetson), act
    yc, hc = 116, 300
    box(s, 48, yc, 190, hc, name="col_sense")
    box(s, 262, yc, 420, hc, fill=WHITE, line=SCARLET, line_w=1.5, name="col_jetson")
    box(s, 706, yc, 206, hc, name="col_act")
    text(s, 48, yc + 8, 190, 18, "SENSE", 11, bold=True, color=GREY, align="c")
    text(s, 262, yc + 8, 420, 18, "DECIDE: Jetson Orin Nano Super, ROS 2, all on the robot", 11, bold=True, color=SCARLET, align="c")
    text(s, 706, yc + 8, 206, 18, "ACT", 11, bold=True, color=GREY, align="c")

    def node(x, y, w, h, title, sub, name, fill=WHITE, edge=LINE, tcol=INK):
        b = box(s, x, y, w, h, fill=fill, line=edge, name=name)
        label(b, [[(title, {"bold": True, "size": 12.5, "color": tcol})], [(sub, {"size": 10, "color": WHITE if fill in (SCARLET, INK) else GREY})]], margin=5)
        return b

    node(62, yc + 34, 162, 54, "OAK-D Lite", "colour + depth camera", "anim1_n_cam")
    node(62, yc + 98, 162, 54, "Microphone array", "four microphones", "anim1_n_mic")
    node(62, yc + 162, 162, 54, "Joint encoders, IMU", "12 legs + 6 arm", "anim1_n_enc")
    node(62, yc + 226, 162, 54, "E-stop button", "hard-wired", "anim1_n_estop")
    node(276, yc + 34, 190, 54, "Human identification", "ArcFace face + ECAPA voice", "anim2_n_id")
    node(276, yc + 98, 190, 54, "Speech in", "wake word, recognition", "anim2_n_asr")
    node(276, yc + 162, 190, 54, "Scene", "map, object finding, grasp pose", "anim2_n_scene")
    node(480, yc + 34, 188, 54, "Semantic memory", "per person, local, deletable", "anim3_n_mem")
    node(480, yc + 98, 188, 54, "Language model", "picks 1 of 9 tested skills", "anim3_n_llm", fill=SCARLET, edge=None, tcol=WHITE)
    node(480, yc + 162, 188, 54, "Skill executor", "go to, find, pick, place, …", "anim3_n_skill")
    node(276, yc + 226, 392, 54, "Walking controller", "gait trained on Rutgers Amarel; walks in simulation, not yet on hardware", "anim3_n_gait")
    node(720, yc + 34, 178, 62, "Safety microcontroller", "limits, E-stop, watchdog", "anim4_n_mcu", fill=INK, edge=None, tcol=WHITE)
    node(720, yc + 112, 178, 50, "12 rope-drive joints (CAN)", "8 in Phase 1", "anim4_n_legs")
    node(720, yc + 172, 178, 50, "Arm, 6 servos", "SO-101 pattern", "anim4_n_arm")
    node(720, yc + 232, 178, 48, "Speaker", "spoken confirmation", "anim4_n_spk")

    def route(pts, name, arrow=True):
        for k in range(len(pts) - 1):
            line(s, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1], color=GREY, w=1.25, name=f"{name}_{k}", arrow=arrow and k == len(pts) - 2)

    route([(224, yc + 61), (276, yc + 61)], "anim2_cam")
    route([(224, yc + 125), (276, yc + 125)], "anim2_mic")
    route([(224, yc + 189), (250, yc + 189), (250, yc + 245), (276, yc + 245)], "anim3_enc")
    route([(466, yc + 61), (480, yc + 61)], "anim3_idmem")
    route([(466, yc + 125), (480, yc + 125)], "anim3_asrllm")
    route([(466, yc + 189), (480, yc + 189)], "anim3_sceneskill")
    route([(574, yc + 88), (574, yc + 98)], "anim3_memllm")
    route([(574, yc + 152), (574, yc + 162)], "anim3_llmskill")
    route([(668, yc + 189), (690, yc + 189), (690, yc + 78), (720, yc + 78)], "anim4_skillmcu")
    route([(668, yc + 253), (690, yc + 253), (690, yc + 189)], "anim4_gaitmcu", arrow=False)
    route([(809, yc + 96), (809, yc + 112)], "anim4_mculegs")
    route([(224, yc + 262), (240, yc + 262), (240, yc + 312), (699, yc + 312), (699, yc + 48), (720, yc + 48)], "anim4_estop")
    chips = [("On the robot", "Biometric data and memories never leave it"), ("Fixed menu", "The model cannot invent a motion"),
             ("Separate safety", "A second processor can always stop the motors")]
    for i, (h, b) in enumerate(chips):
        x = 48 + i * 296
        text(s, x, 440, 272, 18, h, 13, bold=True, color=SCARLET, name=f"anim5_ch{i}")
        text(s, x, 458, 272, 20, b, 12, color=GREY, name=f"anim5_cb{i}")


def s_design(D):
    R = RUN
    walk = WALK.get("forward_0.4", {})
    s = D.slide("Scope of Work and Conceptual Design",
                "0:55. Say: this is the preliminary mechanical design, checked in simulation before we order parts. Our first model used printed gearboxes: it came out at 23 kilograms "
                "with every motor outside the body. We redrew it around rope drives, the capstan in our name: a small motor winds a thin rope round a large printed drum. "
                f"It is now {R.get('mass_kg', 16.2):.0f} kilograms, all twelve motors are inside the body, and a joint costs about {JOINT_USD:.0f} dollars in parts instead of about 140. "
                f"All four knees point back, the layout we keep for slopes and stairs later. In simulation it walks on a gait we trained, carries the arm, and stands with {STRENGTH.get('heaviest_load_it_stands_with_kg', 33.8):.0f} kilograms on its back. "
                "One thing is not settled and we show it: the motor is a hobby motor rewound by hand, so its continuous torque is our estimate, 9 newton-metres at the knee where our requirement asks 10. "
                "One joint goes on the bench this month to measure it. "
                "IF ASKED. Strength: all three joints now meet the peak torque we required. The knee did not at first, 19 against 25, so we enlarged the hip and knee drums; that made the body 12 centimetres longer and about a kilogram heavier. "
                f"The trained walk at {walk.get('speed_m_s', 0.39):.1f} metres a second works the knee at about {_pc(walk):.0f} percent of the continuous torque we estimate, and {_pc(WALK.get('forward_0.6', {})):.0f} percent at {WALK.get('forward_0.6', {}).get('speed_m_s', 0.61):.1f}, and {_pc(WORN.get('forward_0.4', {})):.0f} on a worn drive: the margin at the knee is small and rests on an estimate, which is why the bench measurement comes first (backup slide 17). "
                f"The walk was tested in {W_RUNS} runs over ten drive and floor conditions, with shoves: {'no falls' if not W_FELL else str(W_FELL) + ' falls'}, {W_MISS} {'run' if W_MISS == 1 else 'runs'} outside the limits we set. "
                f"Rope: {LOADS.get('passing', 55)} of our {len(LOADS.get('checks', [])) or 56} hand load checks meet the margin we set; the hip and knee rope has three and a half times its load where we set five, inside its maker's rating, and a sample is pulled to breaking before legs are built. "
                f"Fit: nothing clashes in the run, but with the knees back {R.get('leg_poses_touching', 52)} of {R.get('leg_poses_checked', 1008):,} extreme leg poses touch, a front thigh against the body at the far end of the hip's travel. The walk never goes there; the hip limit or the skin still has to change. "
                "The arm stands at the front of the back, above the camera, and the dog walks up to a table nose-first. Still open: the arm reaches a table but not the floor unless the body bows nose-down, which is not simulated yet, and the camera sees a standing face only from about two metres.")
    text(s, 48, 80, 864, 22, [[("Preliminary design, checked in simulation ", {"bold": True}), ("before any part is ordered", {"color": GREY})]], 16)
    w = 300
    cw, ch = CALLOUTS["xray"]["size"]
    hgt = w * ch / cw
    px, py = 78, 108
    picture(s, "robot_xray.png", px, py, w=w, name="xray")
    P = CALLOUTS["xray"]["points"]
    tags = [("gripper", "SO-101 arm", (48, -40)), ("estop", "E-stop", (-40, -44)), ("mic", "Mic array and speaker", (113, -12)),
            ("oakd", "OAK-D Lite camera", (36, 10)), ("jetson", "Jetson Orin Nano", (128, 60)), ("battery", "Battery (Phase 2)", (-70, 70)),
            ("spring", "Knee spring", (50, 20))]
    for i, (k, lab, (ox, oy)) in enumerate(tags):
        ax, ay = px + P[k][0] * w, py + P[k][1] * hgt
        line(s, ax, ay, ax + ox, ay + oy, color=SCARLET, w=0.9, name=f"anim1_lead{i}")
        dot(s, ax, ay, 5, name=f"anim1_dot{i}")
        badge(s, ax + ox - 8, ay + oy - 8, 16, str(i + 1), name=f"anim1_num{i}", size=9)
        lx, ly = 48 + (i % 3) * 140, 436 + (i // 3) * 17
        badge(s, lx, ly, 13, str(i + 1), name=f"anim1_legn{i}", size=7.5)
        text(s, lx + 18, ly - 1, 120, 15, lab, 10, color=INK, anchor="m", name=f"anim1_legt{i}")
    x = 470
    lim = R.get("torque_limit_Nm", [14.5, 19.4, 19.4])
    low = LOADS["checks"][0] if LOADS else {}
    knee = TORQUE.get("what_the_joints_have", {}).get("knee", {})
    asked = TORQUE.get("requirement_PR3", {}).get("knee", {}).get("asked", {})
    facts = [
        (f"{R.get('mass_kg', 16.2):.0f} kg", "Walks, turns and stops with the arm fitted", f"Trained gait on a rope drive with delay, friction and slack. Torque capped at {lim[0]:g} / {lim[1]:g} / {lim[2]:g} N·m (abduction / hip / knee). Body tilt stayed under {math.ceil(R.get('max_tilt_deg', 3.8))}°.", False),
        ("80 g", "Bottle held by friction through a 2.7 m walk", f"Gripper servo limited to 1 N·m. Set down upright {R.get('place_error_mm', 8):.0f} mm from the target.", False),
        ("IMG:robot_drive.png", "Our own leg joint: a rope drive, no gears", f"A {DRIVE.get('motor_drum_groove_mm', 9.1):g} mm motor drum winds 1 mm low-creep Dyneema round a 217 mm printed drum: 21:1 on the rope’s centre line. Motors inside the body.", False),
        (f"{STRENGTH.get('heaviest_load_it_trots_on_the_spot_with_kg', 13.1):.0f} kg", "Carries more than the arm", f"Scripted trot on the spot with {STRENGTH.get('heaviest_load_it_trots_on_the_spot_with_kg', 13.1):g} kg on its back; gets up from its lowest crouch with {STRENGTH.get('heaviest_load_it_gets_up_with_kg', 19.5):g} kg; stands with {STRENGTH.get('heaviest_load_it_stands_with_kg', 30.6):g} kg. Knee springs help.", False),
        (f"{knee.get('peak_Nm', 25.4):.0f} N·m", f"Knee peak torque: meets the {asked.get('peak_Nm', 25):g} N·m we required", "Hip and abduction meet theirs. Larger hip and knee drums raised it from 19; the body grew 12 cm.", False),
        (f"{knee.get('continuous_Nm_estimated', 9.0):.0f} N·m", f"Knee continuous torque: estimated, {asked.get('continuous_Nm', 10):g} required", f"The motor is a hobby TYI 5008 rewound by hand (USD {MOTOR_USD:.2f}); nobody rates it. One joint is measured on the bench in December.", True),
    ]
    for i, (big, head, body, warn) in enumerate(facts):
        y = 108 + i * 57
        box(s, x, y, 442, 52, fill=SOFT if warn else PANEL, name=f"anim{i + 2}_fact{i}")          # tinted only where a requirement is not met
        if big.startswith("IMG:"):
            picture(s, big[4:], x + 20, y + 3, h=46, name=f"anim{i + 2}_factimg{i}")
        else:
            text(s, x + 14, y, 96, 52, big, 22, bold=True, color=SCARLET, anchor="m", name=f"anim{i + 2}_factbig{i}")
        text(s, x + 116, y + 4, 316, 18, head, 13, bold=True, name=f"anim{i + 2}_facthead{i}")
        text(s, x + 116, y + 21, 316, 30, body, 10, color=GREY, name=f"anim{i + 2}_factbody{i}")
    text(s, 470, 452, 442, 48, f"Checked on the model: all {R.get('fitted_parts_checked', 11)} carried parts fit and touch nothing; no clash anywhere in the run. {R.get('leg_poses_touching', 52)} of {R.get('leg_poses_checked', 1008):,} extreme leg poses touch (front thigh on the body at the end of the hip’s travel): open. "
         f"{LOADS.get('passing', 54)} of {len(LOADS.get('checks', [])) or 55} hand load checks meet the margin we set (the hip and knee rope has {low.get('safety_factor', 3.47):.1f} × where we set {low.get('asked', 5):g} ×, inside its maker’s rating). "
         "Still open: the arm reaches a table but not the floor; the camera sees a standing face from about 2.1 m.", 9.5, color=GREY, name="anim8_checks")


def s_plan(D):
    s = D.slide("General Work Plan",
                "0:50. Say: the plan has two tracks that meet in March. The test cart carries the arm, recognition and memory from January, while the legs are built. Each date has a pass check. "
                "The first one that matters is December 20: one complete rope-drive joint on the bench and a rope sample pulled to breaking; we order the other seven joints only if it passes. "
                f"Budget, said plainly: at December prices Phase 1 costs {P1:,.0f} dollars against 1,000 in hand. The rope drive cut that gap from 384 dollars to {P1 - 1000:.0f}. "
                "It is still open: the options are to move the arm to Phase 2 or to ask for more seed money in February. "
                f"Phase 2, the four abduction joints and the battery, is about {round(P2, -1):.0f} dollars. "
                "IF ASKED. The bench figures, 25 newton-metres peak and 9 held for ten minutes, are what this joint is designed for; the knee requirement written for the first model was 25 and 10. "
                f"A joint is about {JOINT_USD:.0f} dollars in parts: the motor is {MOTOR_USD:.2f} dollars and each joint carries its own 41 dollar driver board. "
                "If Phase 2 is not funded, the Expo robot is the Phase 1 robot on a tether; in simulation it walks and turns with the abduction joints held still (a scripted trot; the trained gait uses all twelve).")
    text(s, 48, 80, 864, 22, [[("Ten dated mini milestones, each with a pass check. ", {"bold": True}), ("Two tracks meet in March.", {"color": GREY})]], 16)
    x0, x1 = 60, 900
    months = ["Dec", "Jan", "Feb", "Mar", "Apr"]

    def X(day):                                   # Dec 1 = 0 ... Apr 30 = 151 days
        return x0 + (x1 - x0) * day / 151.0
    starts = [0, 31, 62, 90, 121, 151]
    ya, hb = 250, 12
    for i, mth in enumerate(months):
        a, b = X(starts[i]), X(starts[i + 1])
        box(s, a + 1, ya - hb, b - a - 2, 2 * hb, fill=PANEL if i % 2 == 0 else "E7E9EC", radius=0.0, shape=MSO_SHAPE.RECTANGLE, name=f"axis{i}")
        text(s, a, ya - hb, b - a, 2 * hb, mth + (" 2026" if i == 0 else " 2027" if i == 1 else ""), 10.5, bold=True, color=GREY, align="c", anchor="m")
    # milestones: (day, track, when, what)
    ms = [(9, "legs", "Dec 10", "Design report"), (19, "legs", "Dec 20", "Bench joint: 25 N·m peak, 9 N·m for 10 min; rope pull test"), (45, "legs", "Jan 15", "Body and legs printed"),
          (61, "cart", "Jan 31", "Cart: identifies 2 people, answers in < 2 s"), (76, "legs", "Feb 15", "8 joints built; one leg tracks the gait"),
          (84, "cart", "Round II", "Cart: identity, memory, A to B"), (104, "legs", "Mar 15", "Walks 3 m, tethered"),
          (113, "cart", "Round III", "Arm on robot; grab-and-bring at 80 % on cart"), (135, "legs", "Apr 15", "All 4 core pass 5 of 5 on legs"), (146, "cart", "Expo", "Live demonstration")]
    text(s, 48, 108, 300, 16, "LEGS AND STRUCTURE", 10, bold=True, color=SCARLET)
    text(s, 48, 292, 250, 16, "TEST CART: ARM, RECOGNITION, MEMORY", 10, bold=True, color=INK)
    up_slots, down_slots = [124, 180, 124, 180, 124, 180], [274, 332, 274, 332]
    ui = di = 0
    for i, (day, track, when, what) in enumerate(ms):
        x = X(day)
        col = SCARLET if track == "legs" else INK
        if track == "legs":
            y = up_slots[ui]
            ui += 1
            line(s, x, y + 50, x, ya - hb, color=col, w=1.0, name=f"anim{i + 1}_stem{i}")
        else:
            y = down_slots[di]
            di += 1
            line(s, x, ya + hb, x, y, color=col, w=1.0, name=f"anim{i + 1}_stem{i}")
        dot(s, x, ya - hb if track == "legs" else ya + hb, 9, color=col, name=f"anim{i + 1}_dot{i}")
        wbox = 156
        bx = min(max(x - wbox / 2, 48), 912 - wbox)
        b = box(s, bx, y, wbox, 50, fill=WHITE, line=col, name=f"anim{i + 1}_ms{i}", line_w=1.0)
        label(b, [[(when, {"bold": True, "size": 11.5, "color": col})], [(what, {"size": 9.5 if len(what) > 44 else 10.5, "color": INK})]], margin=3)
    # budget strip
    yb = 404
    text(s, 48, yb, 120, 16, "BUDGET", 10, bold=True, color=GREY)
    in_hand = 1000.0
    total = P1 + P2
    wbar = 560
    a, g = wbar * in_hand / total, wbar * (P1 - in_hand) / total
    b1 = box(s, 48, yb + 18, a, 30, fill=INK, radius=0.0, shape=MSO_SHAPE.RECTANGLE, name="anim11_b1")
    label(b1, "In hand: USD 1,000 (dept 300, advisor 200, team 500)", size=10.5, color=WHITE, bold=True)
    bg = box(s, 48 + a, yb + 18, g, 30, fill=SOFT, line=SCARLET, radius=0.0, shape=MSO_SHAPE.RECTANGLE, name="anim11_bg", line_w=1.25)
    label(bg, f"Gap {P1 - in_hand:.0f}", size=9.5, color=SCARLET, bold=True, margin=1)
    b2 = box(s, 48 + a + g, yb + 18, wbar - a - g, 30, fill=WHITE, line=SCARLET, radius=0.0, shape=MSO_SHAPE.RECTANGLE, name="anim11_b2", line_w=1.25)
    label(b2, f"Phase 2: about USD {round(P2, -1):.0f}", size=10.5, color=SCARLET, bold=True)
    text(s, 624, yb + 10, 288, 46, [[(f"Phase 1, USD {P1:,.0f}: ", {"bold": True}), (f"8 rope-drive joints, arm, structure, electronics, tethered. USD {P1 - in_hand:.0f} over at December prices; open. ", {}),
                                    ("Phase 2 (seed money, Feb): ", {"bold": True}), ("4 hip-abduction joints, battery, dock.", {})]], 10, color=GREY, name="anim11_btext")
    text(s, 48, 462, 864, 14, "Fallback if the legs slip: the cart carries the full demonstration. If Phase 2 is not funded: the Expo robot walks on eight joints, tethered.", 10.5, color=GREY)


def s_tasks(D):
    s = D.slide("Task Allocations",
                "0:30. Five workstreams for four people, two or three owners on each, and everyone shares the reports. Partha and Shiv own the legs and gait and the arm and hand. "
                "Tirth, Partha and Shiv own compute, safety and power. Tirth and Ved own perception and identity. Partha and Ved own the agent and memory. "
                "Say what each stream delivers by Round II in February.")
    text(s, 48, 80, 864, 22, [[("Five workstreams, four members: ", {"bold": True}), ("two or three owners on each.", {})]], 16)
    streams = [
        ("A", "Legs and gait", "Partha and Shiv", ["First rope-drive joint on the bench", "Rope sample pulled to breaking", "Motors rewound to 90 KV"], ["8 joints built, body printed", "Gait retrained on bench-joint data"]),
        ("B", "Arm and hand", "Partha and Shiv", ["Arm assembled", "Reach study: mount position", "Soft gripper printed"], ["Grasps on the cart", "3 of 5 objects"]),
        ("C", "Compute, safety, power", "Tirth, Partha, Shiv", ["Jetson bring-up", "Safety MCU and E-stop loop", "CAN bus, tether power"], ["Test cart running", "Safety tests passed"]),
        ("D", "Perception and identity", "Tirth and Ved", ["Camera detection on the OAK-D", "Face + voice enrollment", "Camera bracket angle"], ["2 members identified", "Room mapped"]),
        ("E", "Agent and memory", "Partha and Ved", ["Wake word + speech on Jetson", "Memory schema", "Retrieval prototype"], ["Remembered correction", "Request confirmed < 2 s"]),
    ]
    x0, wc, gap, y = 48, 162, 13.5, 112
    for i, (L, name, owner, fall, r2) in enumerate(streams):
        x = x0 + i * (wc + gap)
        box(s, x, y, wc, 286, name=f"anim{i + 1}_ws{i}")
        badge(s, x + 12, y + 12, 34, L, name=f"anim{i + 1}_wsb{i}", size=16)
        text(s, x + 54, y + 12, wc - 62, 34, name, 13.5, bold=True, anchor="m", name=f"anim{i + 1}_wsn{i}")
        o = box(s, x + 12, y + 56, wc - 24, 24, fill=WHITE, line=SCARLET, name=f"anim{i + 1}_wso{i}", line_w=1.0)
        label(o, owner, size=11, bold=True, color=SCARLET)
        text(s, x + 12, y + 92, wc - 24, 14, "THIS SEMESTER", 9, bold=True, color=GREY, name=f"anim{i + 1}_wsf{i}")
        text(s, x + 12, y + 108, wc - 24, 84, fall, 11.5, name=f"anim{i + 1}_wsfl{i}", spacing=4)
        line(s, x + 12, y + 198, x + wc - 12, y + 198, color=LINE, name=f"anim{i + 1}_wsl{i}")
        text(s, x + 12, y + 208, wc - 24, 14, "BY ROUND II (FEB)", 9, bold=True, color=SCARLET, name=f"anim{i + 1}_wsr{i}")
        text(s, x + 12, y + 224, wc - 24, 50, r2, 11.5, name=f"anim{i + 1}_wsrl{i}", spacing=4)
    b = box(s, 48, 412, 864, 44, fill=INK, name="anim6_shared")
    label(b, [[("Shared by all four:  ", {"bold": True}), ("statement of work, design report, presentations, poster and video.   ", {}),
               ("Point of contact: ", {"bold": True}), ("Partha Pediredla", {})]], size=13, color=WHITE)


def s_close(D):
    s = D.slide("What we will show in April",
                "0:15. Close on the commitment: at the Expo, live and without a remote, CHASE recognises an enrolled person, remembers a correction, "
                "walks to a named place, and fetches a known object. Then take questions. Likely questions: why legs and not wheels; why a rope instead of gears; "
                "whether a hand-rewound motor is a risk; what happens to face data; what if the seed money does not come.")
    w = 330
    picture(s, "robot_side.png", 566, 170, w=w, name="side")
    text(s, 48, 92, 520, 50, [[("Live, without a remote control, for the people enrolled with it:", {})]], 18)
    items = [("a", "It knows who is asking"), ("b", "It remembers what it learned about them"), ("c", "It walks to the place they name"), ("d", "It brings them the thing they asked for")]
    for i, (L, t) in enumerate(items):
        y = 150 + i * 56
        badge(s, 48, y, 38, L, name=f"anim{i + 1}_cb{i}", size=17)
        text(s, 100, y, 440, 38, t, 20, anchor="m", name=f"anim{i + 1}_ct{i}")
    text(s, 48, 396, 520, 40, "Questions?", 34, bold=True, color=SCARLET, name="anim5_q")
    text(s, 48, 444, 520, 20, "Team SP27-26  ·  " + "  ·  ".join(TEAM) + "  ·  Advisor Prof. Zhao Zhang", 11, color=GREY)


def s_backup_risks(D):
    W4 = STRENGTH.get("if_the_rewind_gives_four_fifths_of_the_torque", {})
    low = LOADS["checks"][0] if LOADS else {}
    s = D.slide("Backup: risks and what we do about them", "Backup for questions.")
    rows = [("Legged control eats the schedule", f"A gait trained on Amarel already walks, turns, side-steps and takes shoves in simulation on a non-ideal model of our drive: {W_RUNS} test runs over ten drive and floor conditions, {'no falls' if not W_FELL else str(W_FELL) + ' falls'}, {W_MISS} outside our limits. It has not run on hardware; the cart carries the demonstration if the legs slip."),
            ("Knee continuous torque may fall short", f"The knee is designed for 25.4 N·m peak, which meets the 25 we required since we enlarged the hip and knee drums to 21:1. Its continuous torque is our estimate for a hand-rewound motor nobody rates: 9 N·m against 10 required. One joint is measured in December before seven more are ordered. If short: a slower gait or a larger motor on the knees. At four-fifths torque the robot still stands with {W4.get('heaviest_load_it_stands_with_kg', 31.9):g} kg."),
            ("The rope stretches or breaks", f"The rope is Dyneema DM20, chosen because it does not creep. Abduction runs two ropes side by side (6.9 times its load). Hip and knee have {low.get('safety_factor', 3.47):.1f} times, inside the maker’s rating but under the {low.get('asked', 5):g} we set: a sample is pulled to breaking on our own drum before legs are built; two ropes there is the fallback."),
            ("PLA instead of aluminium", f"Hand formulas on every load-carrying part: {LOADS.get('passing', 54)} of {len(LOADS.get('checks', [])) or 55} checks have twice the strength a peak load needs, or 1.5 times a load held all the time. The motor drums gained a steel pin after the first pass. To be confirmed on the first printed leg."),
            ("Wrong identity leaks someone’s memories", "Face and voice fused with thresholds; unknown people are guests; every memory is scoped to an audience."),
            ("The money does not cover the build", f"Phase 1 is USD {P1:,.0f} at December prices against 1,000 in hand. One joint is bought and tested first. Options: arm moved to Phase 2, a larger seed-money request in February. Without Phase 2 the Expo robot walks on eight joints, tethered."),
            ("The arm cannot reach the floor", "Found in simulation. The arm now stands at the front of the back: a level gripper works 0.24 to 0.40 m out at table height, up to 0.27 m past the nose, and does not reach the floor standing or crouched. With the body bowed 26° nose-down it reaches the floor 0.25 m ahead of the nose; that pick has not been simulated yet.")]
    for i, (r, m) in enumerate(rows):
        y = 90 + i * 55
        box(s, 48, y, 864, 49)
        text(s, 62, y, 280, 49, r, 14, bold=True, anchor="m")
        text(s, 356, y, 544, 49, m, 10.5 if len(m) < 300 else 9.5, color=GREY, anchor="m")


def s_backup_budget(D):
    s = D.slide("Backup: budget by subsystem", "Backup for questions. Counted from the rope-drive robot's own parts list at the prices found on 2 and 3 December. "
                f"The Phase 1 gap of {P1 - 1000:.0f} dollars is open. The hours to rewind twelve motors by hand, a winding jig and motors spoiled while learning are not costed.")
    hdr = ["Subsystem", "Phase 1", "Phase 2 (not yet funded)", "Owned or loaned"]
    rows = [("Capstan actuation: leg joints, structure", f"${ACT1:,.0f}", f"${ACT2:,.0f}", ""), ("Human identification: camera, mic, speaker", "$0", "$0", "$174"),
            ("Articulated manipulation: arm", "$130", "", ""), ("Semantic memory: software", "$0", "", ""),
            ("Edge inference: Jetson Orin Nano Super", "$0", "$0", "$275"), ("Control, power and safety", "$70", "$125", ""),
            ("Shipping and tax", "$50", "", ""), ("Contingency", "$0", "", ""), ("Total", f"${P1:,.0f}", f"${P2:,.0f}", "$449")]
    xs, ws = [48, 420, 590, 760], [360, 160, 160, 152]
    y0, rh = 92, 36
    for j, h in enumerate(hdr):
        text(s, xs[j], y0, ws[j], rh, h, 12, bold=True, color=GREY, align="l" if j == 0 else "r", anchor="m")
    for i, r in enumerate(rows):
        y = y0 + (i + 1) * rh
        last = i == len(rows) - 1
        line(s, 48, y, 912, y, color=INK if last else LINE, w=1.25 if last else 0.75)
        for j, c in enumerate(r):
            text(s, xs[j], y, ws[j], rh, c, 13, bold=last, color=SCARLET if (last and j > 0) else INK, align="l" if j == 0 else "r", anchor="m")
    text(s, 48, 456, 864, 44, f"December prices. One rope-drive joint is about USD {JOINT_USD:.0f} in parts: motor {MOTOR_USD:.2f}, driver board {DRIVER_USD:.2f}, bearings, rope and screws about 28, filament about 6 "
         f"(the geared joint we drew first was about 140). Phase 1 actuation: 8 joints, one 100 m spool of rope (USD {ROPE_SPOOL:.2f}), 6.5 kg of filament, bearings and screws in whole packs. "
         "Not costed: the hours to rewind twelve motors by hand. USD 1,000 is in hand. Department money goes through the department order system; other parts are paid for personally.", 10, color=GREY)


def s_backup_sim(D):
    R = RUN
    lim = R.get("torque_limit_Nm", [14.5, 19.4, 19.4])
    s = D.slide("Backup: how the simulation was checked", "Backup for questions on the animation.")
    dry, visc = WORLD.get("dry_friction_Nm", [0.125, 0.225, 0.225]), WORLD.get("viscous_Nm_s_rad", [0.075, 0.15, 0.15])
    rows = [("Model", f"Body, legs and rope drives from our own CAD, with the masses of the parts as drawn; all four knees point back; knee sector, rod and helper spring as moving bodies; SO-101 arm from its makers’ model; {R.get('mass_kg', 16.2):g} kg."),
            ("Legs", f"A gait trained on Rutgers Amarel (Isaac Lab, 4,096 robots at once), run 50 times a second. It reads joint angles and an inertial sensor, with noise, and no body speed. Each motor is on a position loop, torque clipped to {lim[0]:g} / {lim[1]:g} / {lim[2]:g} N·m. A motor was at its limit {100 * R.get('share_of_time_a_motor_is_at_its_limit', 0.02):.1f} % of the time."),
            ("Drive", f"Not ideal: {WORLD.get('latency_ms', 10):g} ms delay, dry friction {dry[1]:g} N·m and viscous {visc[1]:g} N·m·s/rad at hip and knee, rope slack and stretch, motors {100 * (1 - WORLD.get('motor_strength', [0.95])[0]):.0f} % under their nominal torque, torque ripple, a torque limit that falls with speed. Floor friction {WORLD.get('floor_friction', 0.7):g}. Every figure is our estimate; none is measured."),
            ("Arm, grasp", f"The SO-101 model’s own servo limits; straight-line moves by inverse kinematics; gripper limited to 1 N·m. Friction only, no weld. Deepest sink of the bottle into the pads: {R.get('pad_sink_mm', 0.14):.2f} mm."),
            ("Fit", f"{R.get('fitted_parts_checked', 11)} carried parts sit inside their housings and touch nothing. In the run: no leg clash in {R.get('leg_frames_checked', 105)} sampled frames, the arm never enters the body, and only the feet touch the room. Of {R.get('leg_poses_checked', 1008):,} extreme leg poses, {R.get('leg_poses_touching', 52)} touch: a front thigh against the body at the far end of the hip’s travel. Not fixed yet (exact mesh checks)."),
            ("Feet", f"Deepest foot sink into the floor at a footfall: {R.get('foot_sink_mm', 1.6):.1f} mm, with stiff ground contact."),
            ("Not simulated", "The rope as a wound cable: the drive is a model of its delay, friction, slack and stretch. Seeing, hearing, deciding, mapping: the robot is given the bottle’s and the person’s positions, and steers by its own position from the simulator. The speech bubbles and the name label are drawn on.")]
    for i, (h, b) in enumerate(rows):
        y = 90 + i * 54
        box(s, 48, y, 864, 47)
        text(s, 62, y, 130, 47, h, 13.5, bold=True, color=SCARLET, anchor="m")
        text(s, 200, y, 700, 47, b, 11 if len(b) > 200 else 12, anchor="m")


def s_backup_actuator(D):
    J = DOG.get("joints", {})
    C = DOG.get("capstan_check", {})
    K = DOG.get("knee_spring", {})
    s = D.slide("Backup: the rope-drive joint we designed",
                "Backup for questions on the actuators. Top left: the front left carriage with its skin and lid off; two motors, each winding a rope round its own sector on the hip axis. "
                "Below: the same leg from outside. Everything on this slide is from the model and from simulation; nothing has been built or measured yet.")
    picture(s, "robot_drive.png", 48, 90, w=236, name="drive")
    text(s, 48, 244, 236, 24, "One carriage, skin and lid off: two motors, two rope sectors on the hip axis, driver boards under the red covers.", 8.5, color=GREY)
    picture(s, "robot_leg.png", 76, 274, h=178, name="leg")
    text(s, 48, 456, 236, 24, "The leg from outside, skin off: sectors, the rod to the shank, the helper spring behind it.", 8.5, color=GREY)
    rows = [("Design", f"A {DRIVE.get('motor_drum_groove_mm', 9.1):g} mm drum on the motor winds a rope round a {2 * J.get('hip', {}).get('large_drum_groove_radius_mm', 108.55):.0f} mm printed sector: {J.get('hip', {}).get('ratio', 16):g}:1 at hip and knee, {J.get('collar', {}).get('ratio', 12):g}:1 at abduction, no gear teeth. The knee motor sits beside the hip motor and drives the shank through a rod, so the leg carries no motor."),
            ("Ratio", f"Counted on the rope’s centre line, drum plus rope thickness: {C.get('hip', {}).get('ratio_on_the_rope_centre_line', 21.0):.1f}:1. Ignoring the 1.3 mm rope would call the same parts {C.get('hip', {}).get('ratio_if_rope_ignored', 23.9):.1f}:1 and overstate the torque."),
            ("Rope", f"Mastrant-M 1 mm, Dyneema DM20, picked because the fibre does not creep under a held load. One rope at hip and knee, preloaded to {C.get('hip', {}).get('preload_N', 160):g} N; two side by side at abduction."),
            ("Motor", f"TYI 5008 rewound by hand to 90 KV, USD {MOTOR_USD:.2f}, one MKS XDrive Mini driver behind each. Peak {J.get('collar', {}).get('peak_Nm', 14.5):g} / {J.get('hip', {}).get('peak_Nm', 19.4):g} / {J.get('knee', {}).get('peak_Nm', 19.4):g} N·m at the joints from a stall torque another builder measured."),
            ("Knee spring", f"One steel spring behind each shank pulls the knee straight: {K.get('torque_Nm', {}).get('standing', 4.3):.1f} N·m standing, {K.get('torque_Nm', {}).get('crouched', 9.2):.1f} N·m in a crouch. It is what lets the robot get up with weight on its back."),
            ("Not known yet", "Real torque per amp and heat of the rewound motor, how the rope beds in on a printed groove, noise. One joint is built and measured by December 20 before the rest are ordered.")]
    for i, (h, b) in enumerate(rows):
        y = 90 + i * 62
        box(s, 300, y, 612, 55)
        text(s, 312, y, 104, 55, h, 13, bold=True, color=SCARLET, anchor="m")
        text(s, 420, y, 484, 55, b, 10.5 if len(b) > 230 else 11, anchor="m")


def s_backup_strength(D):
    W4 = STRENGTH.get("if_the_rewind_gives_four_fifths_of_the_torque", {})
    A = LOADS.get("assumed", {})
    s = D.slide("Backup: the legs and rope drives under load",
                "Backup for questions on whether a printed, rope-driven leg can carry the robot. Top: the heaviest load on its back the simulated robot stands with, gets up with and trots with; "
                "the grey bars are the same with a motor that gives only four-fifths of its torque. Bottom: every load check, weakest first; one is under the margin we set ourselves, the hip and knee rope, which is inside its maker's rating. "
                "These are simulations and hand formulas, not finite elements and not a test of a built part.")
    picture(s, "payload.png", 44, 86, w=356, name="payload_chart")
    picture(s, "margins.png", 44, 300, w=356, name="margins_chart")
    rows = [("Carrying", f"MuJoCo model, {STRENGTH.get('mass_kg', 16.2):g} kg with the arm, Earth gravity, torque clipped to each motor’s peak. It stands with {STRENGTH.get('heaviest_load_it_stands_with_kg', 30.6):g} kg, gets up from its lowest crouch with {STRENGTH.get('heaviest_load_it_gets_up_with_kg', 19.5):g} kg and trots on the spot with {STRENGTH.get('heaviest_load_it_trots_on_the_spot_with_kg', 13.1):g} kg (scripted trot, ideal drive)."),
            ("Weaker motor", f"If the hand rewind gives four-fifths of the torque: {W4.get('heaviest_load_it_stands_with_kg', 25.6):g}, {W4.get('heaviest_load_it_gets_up_with_kg', 14.7):g} and {W4.get('heaviest_load_it_trots_on_the_spot_with_kg', 4.8):g} kg. It still carries the arm."),
            ("Heat", f"The trained walk at {WALK.get('forward_0.4', {}).get('speed_m_s', 0.39):.2f} m/s on a typical drive works the knee at {WALK.get('forward_0.4', {}).get('knee', {}).get('rms_Nm', 8.3):g} N·m RMS, {_pc(WALK.get('forward_0.4', {})):.0f} % of the continuous torque we estimate (hip {_pc(WALK.get('forward_0.4', {}), 'hip'):.0f} %); at {WALK.get('forward_0.6', {}).get('speed_m_s', 0.61):.2f} m/s the knee is at {_pc(WALK.get('forward_0.6', {})):.0f} %. Nobody rates the rewound motor, so this is the first thing the bench joint measures."),
            ("Parts", f"Printed PLA at {A.get('pla_peak_MPa', 30):g} MPa on a peak and {A.get('pla_held_MPa', 10):g} MPa held, {100 * A.get('fill', 0.7):.0f} % of solid; steel pins, aluminium rod, bearings at their ratings. Asked: twice a peak load, 1.5 times a held one, 5 times on rope."),
            ("Result", f"{LOADS.get('passing', 54)} of {len(LOADS.get('checks', [])) or 55} checks meet the margin we set. The other is the hip and knee rope: 3.5 times its load where we set 5, inside its maker’s rated work load."),
            ("Not known yet", "Real layer strength, fatigue and stiffness of the printed parts, and the rope’s strength over our drum; a pull test and the first printed leg settle them.")]
    for i, (h, b) in enumerate(rows):
        y = 90 + i * 66
        box(s, 420, y, 492, 60)
        text(s, 432, y, 86, 60, h, 11.5, bold=True, color=SCARLET, anchor="m")
        text(s, 522, y, 382, 60, b, 10, anchor="m")


def s_backup_requirement(D):
    H = TORQUE.get("what_the_joints_have", {})
    a, h, k = (H.get(n, {}) for n in ("abduction", "hip", "knee"))
    slow, fast, worn = WALK.get("forward_0.4", {}), WALK.get("forward_0.6", {}), WORN.get("forward_0.4", {})
    s = D.slide("Backup: did we meet the strength requirement?",
                "Backup for the question of whether the joints are strong enough. Short answer: all three joints meet the peak torque we required, the knee since we enlarged the hip and knee drums. "
                "Continuous torque at the knee is 9 newton-metres by our estimate where we asked 10: that is the one figure not met, and the bench joint measures it. "
                f"The trained walk shows why it matters: at {slow.get('speed_m_s', 0.39):.1f} metres a second the knee works at {_pc(slow):.0f} percent of that estimate, and on a worn drive at {_pc(worn):.0f} percent. "
                "Every figure here is a simulation or an estimate; no joint has been built or measured.")
    picture(s, "torque.png", 44, 92, w=372, name="torque_chart")
    text(s, 48, 420, 364, 40, "Bars: what each joint is designed to give. Scarlet line: what requirement PR-3 asks. Grey: what the trained walk takes in simulation, on a typical drive. "
         "Continuous torque is our estimate for a hand-rewound motor.", 9, color=GREY)
    rows = [("Asked", "Requirement PR-3, written on 29 November for the 18 kg first model walking at 0.5 m/s: knee 25 N·m peak and 10 N·m continuous, hip 15 and 5, abduction 8 and 3, at 6 rad/s or faster.", False),
            ("Met", f"Peak torque at every joint: abduction {a.get('peak_Nm', 14.5):g}, hip {h.get('peak_Nm', 25.4):g}, knee {k.get('peak_Nm', 25.4):g} N·m. Continuous at abduction and hip: {a.get('continuous_Nm_estimated', 5.1):g} and {h.get('continuous_Nm_estimated', 9.0):g} N·m. Speed: {h.get('no_load_speed_rad_s', 10.8):.0f} rad/s with no load.", False),
            ("Not met", f"Knee continuous torque: an estimated {k.get('continuous_Nm_estimated', 9.0):g} N·m against 10. The motor is rewound by hand and nobody rates it.", True),
            ("Walking takes", f"Trained walk at {slow.get('speed_m_s', 0.39):.2f} m/s, typical drive: hip and knee work at {slow.get('hip', {}).get('rms_Nm', 6.3):g} and {slow.get('knee', {}).get('rms_Nm', 8.3):g} N·m RMS, the knee at {_pc(slow):.0f} % of its estimated continuous torque; a motor touches its peak limit {100 * slow.get('share_of_time_a_motor_is_at_its_limit', 0.012):.1f} % of the time. At {fast.get('speed_m_s', 0.61):.2f} m/s: {_pc(fast):.0f} % and {100 * fast.get('share_of_time_a_motor_is_at_its_limit', 0.068):.1f} %. Worn drive, {worn.get('speed_m_s', 0.37):.2f} m/s: {_pc(worn):.0f} %.", False),
            ("What changed", f"The knee was first drawn for 19.4 N·m. Hip and knee drums went from 16:1 to 21:1 on the same motor. The cost: the body is 116 mm longer ({DOG.get('envelope_standing_mm', {}).get('length', 1035) / 1000:.2f} m), the robot weighs {RUN.get('mass_kg', 17.06):g} kg instead of 16.2, and the joints are slower (14 down to {h.get('no_load_speed_rad_s', 10.8):.0f} rad/s).", False),
            ("What we do", "Measure torque and heat on the bench joint in December, then retrain the gait on the measured figures. If continuous torque is short: a slower gait, or a larger motor on the knees.", False)]
    for i, (hd, b, warn) in enumerate(rows):
        y = 90 + i * 66
        box(s, 432, y, 480, 60, fill=SOFT if warn else PANEL)
        text(s, 444, y, 96, 60, hd, 11.5, bold=True, color=SCARLET, anchor="m")
        text(s, 544, y, 360, 60, b, 10, anchor="m")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = Deck()
    for fn in (s_title, s_background, s_solution, s_different, s_demo, s_scope, s_architecture, s_design, s_plan, s_tasks, s_close,
               s_backup_risks, s_backup_budget, s_backup_sim, s_backup_actuator, s_backup_strength, s_backup_requirement):
        fn(D)
    D.finish()
    print("wrote", OUT, D.n, "slides")
    print(f"budget: phase 1 {P1} (actuation {ACT1}), phase 2 {P2} (actuation {ACT2}), both {BOTH}, one joint {JOINT_USD}")


if __name__ == "__main__":
    main()
