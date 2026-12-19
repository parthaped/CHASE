"""Figures for the CHASE conceptual design report (team SP27-26).

Every figure is drawn at the size it is printed at in the IEEE two-column page
(one column 3.5 in, both columns 7.16 in), so the type in a figure is the size
that is read on paper.

    .venv/Scripts/python docs/assignments/conceptual-design/make_figures.py

Writes PDF (drawings) and JPG (pictures from the simulation) into figures/.
The robot pictures are the renders the Round I deck uses (docs/assignments/round1/media).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Arc, Circle, Rectangle
from PIL import Image
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MEDIA = ROOT / "docs" / "assignments" / "round1" / "media"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

CHAR = "#2B2E33"   # charcoal
SAND = "#E3C28F"   # sand
PALE = "#F6ECD9"   # sand, light
GREY = "#ECEDEF"
MID = "#8A8F98"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 7.5,
    "axes.linewidth": 0.6,
})

COL = 3.5      # one column, inches
FULL = 7.16    # both columns, inches


def canvas(w_in, h_in, xmax, ymax):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, fc=WHITE, ec=CHAR, lw=0.8, size=7.5, subsize=6.4,
        bold=True, dashed=False, round_=0.6, tc=CHAR):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                fc=fc, ec=ec, lw=lw, ls="--" if dashed else "-", zorder=3))
    if sub:
        n = sub.count("\n") + 1
        gap = h * (0.20 if n == 1 else 0.14)
        ax.text(x + w / 2, y + h / 2 + gap + (0.5 if n > 1 else 0), title, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=tc, zorder=4)
        ax.text(x + w / 2, y + h / 2 - gap - (0.1 if n > 1 else 0), sub, ha="center", va="center", fontsize=subsize,
                color=tc, zorder=4, linespacing=1.05)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=tc, zorder=4, linespacing=1.05)
    return (x, y, w, h)


def arrow(ax, pts, label=None, lpos=None, dashed=False, lw=0.8, color=CHAR, size=6.0, both=False, la="center"):
    """A line through pts with an arrow head at the end."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls="--" if dashed else "-", zorder=2,
                solid_capstyle="butt", solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw,
                                ls="--" if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=6.5), zorder=2)
    if label:
        if lpos is None:
            lpos = ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
        ax.text(lpos[0], lpos[1], label, ha=la, va="center", fontsize=size, color=color, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)


def band(ax, x, y, w, h, label, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec="none", zorder=1))
    ax.text(x + 0.9, y + h - 1.25, label, ha="left", va="center", fontsize=6.3, color=CHAR, fontweight="bold", zorder=4)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


# --------------------------------------------------------------------------- Fig: system block diagram

def fig_block():
    W, H = 100.0, 59.0
    fig, ax = canvas(FULL, FULL * H / W, W, H)

    # bands, top to bottom
    band(ax, 0.5, 51.6, 99, 7.0, "OPTIONAL, OFF THE ROBOT (home Wi-Fi). Never receives face or voice data. Cannot command a motor.", GREY)
    band(ax, 0.5, 21.6, 99, 29.0, "ON-ROBOT COMPUTER: Jetson Orin Nano Super, ROS 2 (everything here runs locally)", PALE)
    band(ax, 0.5, 10.0, 99, 10.8, "REAL-TIME CONTROL AND SAFETY MICROCONTROLLER (always on, independent of the computer above)", GREY)
    ax.add_patch(FancyBboxPatch((0.5, 0.4), 99, 8.8, boxstyle="round,pad=0,rounding_size=0.8", fc=PALE, ec="none", zorder=1))
    ax.text(1.4, 1.5, "ACTUATORS, SENSORS AND POWER", ha="left", va="center", fontsize=6.3, color=CHAR, fontweight="bold", zorder=4)

    # optional band
    box(ax, 62, 52.3, 17, 4.0, "Home edge node", "larger planner, hard requests", subsize=5.8)
    box(ax, 82, 52.3, 15, 4.0, "Caregiver app", "status and check-in", subsize=5.8)
    arrow(ax, [(79, 54.3), (82, 54.3)], dashed=True, color=MID, both=True)

    # computer band
    y1, y2, y3 = 41.0, 32.4, 23.4
    hh = 5.8
    box(ax, 2, y1, 12.5, hh, "Microphones", "4-channel array", fc=GREY)
    box(ax, 2, y3, 12.5, hh, "OAK-D Lite", "color + stereo depth", fc=GREY)

    box(ax, 19.5, y1, 17, hh, "Speech to text", "wake word, Whisper")
    box(ax, 19.5, y2, 17, hh, "Identity", "face (ArcFace) + voice\n(ECAPA), fused", subsize=6.0)
    box(ax, 19.5, y3, 17, hh, "Perception", "object detector, depth to\n3-D position, room map", subsize=6.0)

    box(ax, 42.5, y1, 20.5, hh, "Request understanding", "picks one skill from a fixed menu;\ncannot write motor commands", subsize=5.8)
    box(ax, 42.5, y2, 20.5, hh, "Personal memory", "per-person store + vector index,\nretrieved before every request", subsize=5.8)

    box(ax, 69, y1, 21, hh, "Skill executor", "go to, find, pick, place, hand over;\nchecks every argument", subsize=5.8)
    box(ax, 80, y3, 13.5, hh, "Speaker", "says the plan", fc=GREY)

    arrow(ax, [(14.5, y1 + hh / 2), (19.5, y1 + hh / 2)])
    arrow(ax, [(8.25, y1), (8.25, y2 + hh * 0.68), (19.5, y2 + hh * 0.68)])
    arrow(ax, [(8.25, y3 + hh), (8.25, y2 + hh * 0.32), (19.5, y2 + hh * 0.32)])
    arrow(ax, [(14.5, y3 + hh / 2), (19.5, y3 + hh / 2)])
    arrow(ax, [(36.5, y1 + hh / 2), (42.5, y1 + hh / 2)], "text", (39.5, y1 + hh / 2 + 1.2))
    arrow(ax, [(36.5, y2 + hh / 2), (42.5, y2 + hh / 2)], "who", (39.5, y2 + hh / 2 + 1.2))
    arrow(ax, [(52.75, y2 + hh), (52.75, y1)], "memories", (52.75, (y2 + hh + y1) / 2))
    arrow(ax, [(63, y1 + hh / 2), (69, y1 + hh / 2)], "skill call", (66, y1 + hh / 2 + 1.2))
    arrow(ax, [(72, y1), (72, y2 + hh / 2), (63, y2 + hh / 2)], "outcome, corrections", (72.0, y2 + hh / 2 - 1.3))
    arrow(ax, [(36.5, y3 + hh / 2), (77, y3 + hh / 2), (77, y1)], "object and place positions", (56, y3 + hh / 2 + 1.2))
    arrow(ax, [(86.75, y1), (86.75, y3 + hh)], "confirmation", (86.75, (y1 + y3 + hh) / 2))
    # optional plan
    arrow(ax, [(66, 52.3), (66, 49.0), (58, 49.0), (58, y1 + hh)], dashed=True, color=MID)
    ax.text(66.8, 50.6, "optional plan", ha="left", va="center", fontsize=5.8, style="italic", color=MID, zorder=5)

    # control band
    yc, hc = 10.8, 5.0
    bus = 17.6
    box(ax, 5, yc, 22, hc, "Gait controller", "trained walking policy, joint targets", subsize=6.0)
    box(ax, 32, yc, 20, hc, "Arm controller", "inverse kinematics, torque limit", subsize=6.0)
    box(ax, 58, yc, 36, hc, "Safety supervisor", "speed and torque limits, heartbeat watchdog, E-stop",
        subsize=6.0, lw=1.6)
    arrow(ax, [(58, yc + hc / 2), (52, yc + hc / 2)], "stop", (55, yc + hc / 2 + 1.1), lw=1.2)
    arrow(ax, [(32, yc + hc / 2), (27, yc + hc / 2)], lw=1.2)
    arrow(ax, [(90, y1 + hh / 2), (96.8, y1 + hh / 2), (96.8, bus), (16, bus), (16, yc + hc)])
    arrow(ax, [(42, bus), (42, yc + hc)])
    arrow(ax, [(76, bus), (76, yc + hc)])
    ax.text(59, bus, "motion targets + heartbeat (CAN / UART)", ha="center", va="center", fontsize=6.0, style="italic",
            color=CHAR, bbox=dict(fc=GREY, ec="none", pad=0.8), zorder=5)

    # hardware band
    yh, hw = 3.2, 5.2
    box(ax, 3, yh, 26, hw, "12 rope-drive leg joints", "one FOC driver a joint, 2 CAN buses\n(8 joints in Phase 1)", subsize=5.8)
    box(ax, 32, yh, 20, hw, "SO-101 arm", "6 serial-bus servos", subsize=6.0)
    box(ax, 55, yh, 13.5, hw, "IMU, joint\nencoders", size=7.0)
    box(ax, 70.5, yh, 13.5, hw, "24 V power", "tether, then battery", subsize=5.8)
    box(ax, 86, yh, 11.5, hw, "E-stop\nbutton", size=7.0, lw=1.6)
    arrow(ax, [(16, yc), (16, yh + hw)], both=True)
    arrow(ax, [(42, yc), (42, yh + hw)], both=True)
    arrow(ax, [(61.75, yh + hw), (61.75, yc)])
    arrow(ax, [(77.25, yh + hw), (77.25, yc)])
    arrow(ax, [(91, yh + hw), (91, yc)], lw=1.2)
    save(fig, "fig_block.pdf")


# --------------------------------------------------------------------------- Fig: fetch flowchart
def diamond(ax, cx, cy, w, h, text, size=6.8):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True,
                         fc=PALE, ec=CHAR, lw=0.8, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=CHAR, zorder=4, linespacing=1.0)


def fig_flow():
    W, H = 50.0, 74.0
    fig, ax = canvas(COL, COL * H / W, W, H)
    cx, bw, bh = 17.0, 28.0, 5.0
    x0 = cx - bw / 2

    def state(y, title, sub):
        return box(ax, x0, y, bw, bh, title, sub, size=7.0, subsize=6.0)

    ys = dict(idle=68.0, hear=60.6, who=53.6, mem=45.6, pick=38.2, conf=31.2, walk=23.2, found=16.2, grasp=8.2, deliver=0.8)
    state(ys["idle"], "Idle", "standing, listening for the wake word")
    state(ys["hear"], "Hear the request", "speech to text; face and voice checked")
    diamond(ax, cx, ys["who"] + 1.8, bw, 6.4, "Enrolled person\nrecognized?")
    state(ys["mem"], "Retrieve memories", "this person's places, names, corrections")
    state(ys["pick"], "Choose one skill", "from the fixed menu, with arguments")
    diamond(ax, cx, ys["conf"] + 1.8, bw, 6.4, "Person confirms\nthe spoken plan?")
    state(ys["walk"], "Walk to the place", "remembered or stated location")
    diamond(ax, cx, ys["found"] + 1.8, bw, 6.4, "Object seen\nwithin reach?")
    state(ys["grasp"], "Grasp and lift", "position from depth; retry up to twice")
    state(ys["deliver"], "Carry, deliver, record", "store the outcome and any correction")

    def down(a, b, label=None, a_is_d=False, b_is_d=False):
        y_from = (ys[a] + 1.8 - 3.2) if a_is_d else ys[a]
        y_to = (ys[b] + 1.8 + 3.2) if b_is_d else ys[b] + bh
        arrow(ax, [(cx, y_from), (cx, y_to)])
        if label:
            ax.text(cx + 1.0, (y_from + y_to) / 2, label, ha="left", va="center", fontsize=6.0, style="italic", color=CHAR)

    down("idle", "hear")
    down("hear", "who", b_is_d=True)
    down("who", "mem", "yes", a_is_d=True)
    down("mem", "pick")
    down("pick", "conf", b_is_d=True)
    down("conf", "walk", "yes", a_is_d=True)
    down("walk", "found", b_is_d=True)
    down("found", "grasp", "yes", a_is_d=True)
    down("grasp", "deliver")

    # side boxes
    sx, sw = 35.0, 14.2
    box(ax, sx, ys["who"] - 0.7, sw, 5.0, "Guest mode", "public skills only,\nno personal memory", size=6.8, subsize=5.6)
    arrow(ax, [(cx + bw / 2, ys["who"] + 1.8), (sx, ys["who"] + 1.8)], "no", (cx + bw / 2 + 1.9, ys["who"] + 2.9))
    arrow(ax, [(sx + sw / 2, ys["who"] - 0.7), (sx + sw / 2, ys["pick"] + bh / 2), (x0 + bw, ys["pick"] + bh / 2)])

    box(ax, sx, ys["found"] - 0.7, sw, 5.0, "Search nearby", "scan; ask the person\nafter 60 s", size=6.8, subsize=5.6)
    arrow(ax, [(cx + bw / 2, ys["found"] + 1.8), (sx, ys["found"] + 1.8)], "no", (cx + bw / 2 + 1.9, ys["found"] + 2.9))
    arrow(ax, [(sx + sw / 2, ys["found"] - 0.7), (sx + sw / 2, ys["grasp"] + bh / 2), (x0 + bw, ys["grasp"] + bh / 2)],
          "found", (sx + sw / 2 + 3.2, ys["grasp"] + bh + 1.4))

    # re-ask loop (left)
    lx = 0.9
    arrow(ax, [(cx - bw / 2, ys["conf"] + 1.8), (lx, ys["conf"] + 1.8), (lx, ys["pick"] + bh / 2), (x0, ys["pick"] + bh / 2)])
    ax.text(lx + 0.5, ys["conf"] + 4.3, "no: ask again\n(at most twice)", ha="left", va="center", fontsize=5.6,
            style="italic", color=CHAR, linespacing=1.0)

    # back to idle (far right)
    rx = 49.4
    arrow(ax, [(x0 + bw, ys["deliver"] + bh / 2), (rx, ys["deliver"] + bh / 2), (rx, ys["idle"] + bh / 2), (x0 + bw, ys["idle"] + bh / 2)])

    # safe state
    box(ax, sx - 1.5, 30.0, sw + 1.5, 8.6, "SAFE", "from any state: E-stop,\nheartbeat lost > 200 ms,\nperson < 0.3 m while moving.\nCrouch and hold.",
        size=7.0, subsize=5.4, lw=1.6)
    save(fig, "fig_flow.pdf")


# --------------------------------------------------------------------------- Fig: labelled robot

def fig_robot():
    src = Image.open(MEDIA / "robot_xray.png").convert("RGBA")
    img = Image.new("RGBA", src.size, (255, 255, 255, 255))
    img.alpha_composite(src)
    img = img.convert("RGB")
    iw, ih = img.size
    pad_l, pad_r, pad_t, pad_b = 275, 150, 10, 0
    cw, ch = iw + pad_l + pad_r, ih + pad_t + pad_b
    fig, ax = canvas(COL, COL * ch / cw, cw, ch)
    ax.imshow(img, extent=(pad_l, pad_l + iw, pad_t + ih, pad_t), zorder=1, interpolation="lanczos")
    ax.set_xlim(0, cw)
    ax.set_ylim(ch, 0)

    def lab(text, target, at, ha="left"):
        tx, ty = pad_l + target[0] * iw, pad_t + target[1] * ih
        ax.annotate(text, xy=(tx, ty), xytext=at, ha=ha, va="center", fontsize=6.6, color=CHAR, linespacing=1.0,
                    arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.6, shrinkA=1.5, shrinkB=0), zorder=6)
        ax.add_patch(Circle((tx, ty), 8, fc="white", ec=CHAR, lw=0.7, zorder=7))

    # positions on the picture are the ones the Round I deck uses (media/callouts.json, "xray")
    lab("E-stop", (0.1581, 0.1663), (6, 110))
    lab("Safety\nmicrocontroller", (0.2702, 0.2768), (6, 270))
    lab("Abduction\nmotors", (0.4268, 0.3403), (6, 450))
    lab("Knee rod", (0.105, 0.540), (6, 640))
    lab("Knee helper\nspring", (0.105, 0.640), (6, 790))
    lab("Silicone\nfoot", (0.160, 0.730), (6, 950))
    lab("SO-101 arm", (0.800, 0.110), (pad_l + 600, 45), ha="left")
    lab("Jetson\ncomputer", (0.536, 0.3688), (pad_l + 560, 150), ha="center")
    lab("Depth camera,\nmicrophones,\nspeaker", (0.7679, 0.4385), (cw - 4, 600), ha="right")
    lab("Hip and knee\nmotors, drivers", (0.5329, 0.4332), (cw - 4, 775), ha="right")
    lab("Printed rope\nsectors", (0.5521, 0.4869), (cw - 4, 930), ha="right")
    fig.savefig(OUT / "fig_robot.jpg", dpi=400, pil_kwargs={"quality": 92})
    plt.close(fig)
    print("wrote figures/fig_robot.jpg")


# --------------------------------------------------------------------------- Fig: the rope drive

def fig_drive():
    fig = plt.figure(figsize=(COL, 1.80))
    # (a) how the ratio is set
    ax = fig.add_axes([0.0, 0.0, 0.44, 1.0])
    ax.set_xlim(-88, 88)
    ax.set_ylim(-22, 158)
    ax.set_aspect("equal")
    ax.axis("off")
    R, r = 108.55, 4.55          # groove radii, mm (hip and knee)
    th0, th1 = 50, 130
    t = np.radians(np.linspace(th0, th1, 80))
    xs_o, ys_o = R * np.cos(t), R * np.sin(t)
    xs_i, ys_i = (R - 15) * np.cos(t[::-1]), (R - 15) * np.sin(t[::-1])
    ax.add_patch(Polygon(np.column_stack([np.r_[xs_o, xs_i], np.r_[ys_o, ys_i]]), closed=True, fc=SAND, ec=CHAR, lw=0.7, zorder=2))
    for a in (th0 + 3, th1 - 3):
        ar = np.radians(a)
        ax.plot([0, (R - 15) * np.cos(ar)], [0, (R - 15) * np.sin(ar)], color=CHAR, lw=1.6, zorder=1)
    ax.add_patch(Circle((0, 0), 5.5, fc=CHAR, ec=CHAR, zorder=3))
    my = R + r + 1.3
    ax.add_patch(Circle((0, my), 13.5, fc=GREY, ec=CHAR, lw=0.7, zorder=3))      # motor behind the drum
    ax.add_patch(Circle((0, my), r + 1.3, fc=CHAR, ec=CHAR, zorder=4))           # motor drum
    ax.plot(xs_o, ys_o, color="#B08D4F", lw=1.4, zorder=3)                        # rope on the rim
    ax.annotate("motor drum,\n9.1 mm groove", xy=(4, my + 3), xytext=(46, 148), ha="center", va="center", fontsize=6.0,
                color=CHAR, linespacing=1.0, arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.5, shrinkA=1, shrinkB=0))
    ax.annotate("rope, 1.3 mm", xy=(R * np.cos(np.radians(118)), R * np.sin(np.radians(118))), xytext=(-52, 140),
                ha="center", va="center", fontsize=6.0, color=CHAR,
                arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.5, shrinkA=1, shrinkB=0))
    ax.text(0, 56, "printed sector,\ngroove radius\n108.6 mm", ha="center", va="center", fontsize=6.0, color=CHAR, linespacing=1.0)
    ax.text(0, -14, "joint axis", ha="center", va="center", fontsize=6.0, color=CHAR)
    ax.text(-86, -14, "(a)", fontsize=7.5, fontweight="bold", color=CHAR, va="center")

    # (b) the drawn carriage
    img = Image.open(MEDIA / "robot_drive.png").convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    crop = bg.convert("RGB").crop((230, 150, 1620, 1150))
    bx = fig.add_axes([0.45, 0.02, 0.55, 0.96])
    bx.imshow(crop, interpolation="lanczos")
    bx.axis("off")

    def lab(text, xy, at, ha="center"):
        bx.annotate(text, xy=xy, xytext=at, ha=ha, va="center", fontsize=6.0, color=CHAR, linespacing=1.0,
                    bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=CHAR, lw=0.6, shrinkA=0, shrinkB=0), zorder=6)
        bx.add_patch(Circle(xy, 11, fc="white", ec=CHAR, lw=0.6, zorder=7))

    lab("motor", (1050, 290), (1230, 130))
    lab("driver board\nunder cover", (300, 195), (330, 50))
    lab("motor drum", (288, 490), (190, 700))
    lab("rope sectors", (640, 330), (760, 70))
    lab("knee rod", (890, 810), (1180, 690))
    bx.text(20, 975, "(b)", fontsize=7.5, fontweight="bold", color=CHAR, va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.92))
    fig.savefig(OUT / "fig_drive.pdf", dpi=400)
    plt.close(fig)
    print("wrote figures/fig_drive.pdf")


# --------------------------------------------------------------------------- Fig: frames of the simulated fetch

def fig_sim():
    names = [("cap_go.png", "(a) walks to the table"), ("cap_grab.png", "(b) grasps the bottle"),
             ("cap_identify.png", "(c) finds the person, then delivers")]
    n = len(names)
    gap = 0.008
    w = (1 - gap * (n - 1)) / n
    fig = plt.figure(figsize=(FULL, FULL * w * 540 / 960))
    for i, (name, cap) in enumerate(names):
        img = Image.open(MEDIA / name).convert("RGB")
        ax = fig.add_axes([i * (w + gap), 0.0, w, 1.0])
        ax.imshow(img, interpolation="lanczos", aspect="auto")
        ax.axis("off")
        ax.text(0.015, 0.035, cap, transform=ax.transAxes, fontsize=7.2, color=CHAR, va="bottom",
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.92))
    fig.savefig(OUT / "fig_sim.jpg", dpi=400, pil_kwargs={"quality": 90})
    plt.close(fig)
    print("wrote figures/fig_sim.jpg")


# --------------------------------------------------------------------------- Fig: Gantt chart
def fig_gantt():
    import datetime as dt
    d = dt.date
    t0, t1 = d(2026, 10, 1), d(2027, 5, 1)
    today = d(2026, 12, 14)

    def x(day):
        return (day - t0).days

    rows = [
        ("Reports and reviews", [
            (d(2026, 10, 12), d(2026, 12, 14), "SOW, Round I, this report"),
            (d(2027, 2, 1), d(2027, 2, 21), "Round II"),
            (d(2027, 3, 8), d(2027, 3, 28), "Round III"),
            (d(2027, 3, 31), d(2027, 4, 30), "poster, video, final report")]),
        ("A. Legs and gait", [
            (d(2026, 10, 20), d(2026, 12, 14), "design, simulation, gait training"),
            (d(2026, 12, 15), d(2027, 1, 24), "one leg: order, rewind, print, bench"),
            (d(2027, 1, 25), d(2027, 2, 28), "8 joints, body printed"),
            (d(2027, 3, 1), d(2027, 3, 28), "stand, walk tethered"),
            (d(2027, 3, 29), d(2027, 4, 22), "Phase 2 if funded")]),
        ("B. Arm and hand", [
            (d(2026, 11, 20), d(2026, 12, 11), "arm built"),
            (d(2026, 12, 15), d(2027, 2, 14), "camera-to-arm calibration, grasps on the cart"),
            (d(2027, 2, 15), d(2027, 3, 21), "mount on robot"),
            (d(2027, 3, 22), d(2027, 4, 22), "grab and bring on legs")]),
        ("C. Compute, safety, power", [
            (d(2026, 11, 1), d(2026, 12, 14), "compute choice"),
            (d(2026, 12, 15), d(2027, 1, 31), "Jetson, safety MCU, E-stop, CAN"),
            (d(2027, 2, 1), d(2027, 3, 14), "test cart, tether power, safety tests"),
            (d(2027, 3, 15), d(2027, 4, 22), "battery if funded")]),
        ("D. Perception and identity", [
            (d(2026, 11, 25), d(2026, 12, 14), "simulated"),
            (d(2026, 12, 15), d(2027, 1, 31), "real camera, face + voice enrollment"),
            (d(2027, 2, 1), d(2027, 3, 14), "room map, identity tests"),
            (d(2027, 3, 15), d(2027, 4, 22), "on the legged robot")]),
        ("E. Agent and memory", [
            (d(2026, 11, 25), d(2026, 12, 14), "grammar"),
            (d(2026, 12, 15), d(2027, 1, 31), "speech on Jetson, memory schema"),
            (d(2027, 2, 1), d(2027, 3, 14), "retrieval, corrections, skill executor"),
            (d(2027, 3, 15), d(2027, 4, 22), "five-in-a-row runs")]),
    ]
    miles = [(d(2026, 12, 14), "Report", "center"), (d(2027, 1, 24), "Bench leg\ngo / no-go", "center"),
             (d(2027, 2, 15), "Round II,\nseed money", "center"),
             (d(2027, 3, 22), "Round III", "center"), (d(2027, 4, 26), "Expo", "center")]

    fig = plt.figure(figsize=(FULL, 2.3))
    ax = fig.add_axes([0.172, 0.14, 0.822, 0.72])
    n = len(rows)
    for i, (name, bars) in enumerate(rows):
        y = n - 1 - i
        if i % 2 == 0:
            ax.add_patch(Rectangle((x(t0), y - 0.5), x(t1) - x(t0), 1.0, fc="#F7F7F8", ec="none", zorder=0))
        for a, b, text in bars:
            done = b <= today
            ax.add_patch(Rectangle((x(a), y - 0.33), x(b) - x(a), 0.66, fc=CHAR if done else SAND, ec="white", lw=0.8, zorder=2))
            ax.text((x(a) + x(b)) / 2, y, text, ha="center", va="center", fontsize=5.3, color="white" if done else CHAR,
                    zorder=3, clip_on=True)
        ax.text(x(t0) - 3, y, name, ha="right", va="center", fontsize=7.0, color=CHAR)
    # months
    ticks, labels = [], []
    m = t0
    while m < t1:
        nxt = d(m.year + (m.month == 12), m.month % 12 + 1, 1)
        ticks.append(x(m))
        labels.append(((x(m) + x(nxt)) / 2, m.strftime("%b %Y") if m.month in (10, 1) else m.strftime("%b")))
        ax.axvline(x(m), color="#D5D7DB", lw=0.5, zorder=1)
        m = nxt
    for xc, lab in labels:
        ax.text(xc, -0.86, lab, ha="center", va="center", fontsize=6.8, color=CHAR)
    # milestones
    for day, lab, ha in miles:
        ax.plot([x(day)], [n - 0.28], marker="D", ms=4.2, color=CHAR, zorder=5, clip_on=False)
        ax.text(x(day) + {"center": 0, "right": 4, "left": -4}[ha], n + 0.12, lab, ha=ha, va="bottom", fontsize=6.3, color=CHAR, linespacing=1.0)
    ax.axvline(x(today), color=CHAR, lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax.set_xlim(x(t0), x(t1))
    ax.set_ylim(-0.55, n - 0.2)
    ax.axis("off")
    # legend
    lx = 0.172
    fig.patches.append(Rectangle((lx, 0.012), 0.016, 0.038, transform=fig.transFigure, fc=CHAR, ec="none"))
    fig.text(lx + 0.021, 0.031, "done by 14 December 2026", fontsize=6.3, va="center", color=CHAR)
    fig.patches.append(Rectangle((lx + 0.20, 0.012), 0.016, 0.038, transform=fig.transFigure, fc=SAND, ec="none"))
    fig.text(lx + 0.221, 0.031, "planned", fontsize=6.3, va="center", color=CHAR)
    fig.lines.append(plt.Line2D([lx + 0.31], [0.031], marker="D", ms=4.2, color=CHAR, transform=fig.transFigure))
    fig.text(lx + 0.322, 0.031, "milestone", fontsize=6.3, va="center", color=CHAR)
    fig.lines.append(plt.Line2D([lx + 0.41, lx + 0.41], [0.010, 0.052], color=CHAR, lw=0.9, ls=(0, (3, 2)), transform=fig.transFigure))
    fig.text(lx + 0.418, 0.031, "today", fontsize=6.3, va="center", color=CHAR)
    save(fig, "fig_gantt.pdf")


if __name__ == "__main__":
    fig_block()
    fig_flow()
    fig_robot()
    fig_drive()
    fig_sim()
    fig_gantt()
