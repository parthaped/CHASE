"""CHASE's body and legs: a robot dog whose twelve joints are capstan (rope) drives, every motor inside the body.

    .venv/Scripts/python cad/capstan_dog.py            # draws, checks, exports     (--quick: coarse sweeps)

The drive, drawn after reading how Aaed Musa's CARA 2.0 is made small and cheap
(https://www.aaedmusa.com/projects/cara2):
  motor      TYI 5008, rewound by hand from 335 KV to 90 KV as he does: 58.3 mm across, 38.2 long, 160 g, USD 18.50,
             1.274 N.m at stall by his measurement. An MKS XDrive Mini driver sits behind every motor.
  rope       1 mm Mastrant-M (1.3 mm across). Its core is Dyneema DM20, the low-creep grade: the rope must not
             creep, so ordinary Dyneema and SK99 are ruled out (see ROPE and ROPE_REJECTED). One rope a direction is
             loaded to 3.5 times under its breaking load at hip and knee where 5 is asked; abduction has two side by
             side (6.9 times; see ROPES). The motor drum is 9.1 mm at its grooves.
  ratios     21:1 at hip and knee, 12:1 at abduction, taken on the rope's centre line (the rope's thickness counts).
             21:1 gives the knee 25.4 N.m at its peak, which is what requirement PR-3 asks (25), and 10.8 rad/s with
             no load.
Where the drives go is taken from CARA: the two leg motors of each leg side by side in a carriage that is part
of the body, the carriage turning on a fore-and-aft axis for abduction, the abduction motors in a core in the middle,
nothing but links below. Not CARA's: the leg (a thigh and a shank, 230 and 270 mm, the shank worked by a rod beside
the thigh, not a five-bar), the ratios, the plates and the body. All four knees point back (the front legs are drawn
as copies of the rear legs), chosen for stairs and slopes; CAPSTAN_KNEES=mirror draws the front legs mirrored instead.

One leg (front left; x forward, y left, z up, z = 0 on the hip axis):
  carriage   two plates 105 mm apart. Between them, from the outside in: the knee's drum (band 2), the hip's drum
             (band 1), the two motors, then the inner plate with the driver boards behind it. Both large drums turn on
             the hip axis; the motors are 120 mm from it, 67 degrees ahead of and behind straight up (47 mm above it).
  hip        21:1. Its sector is the top of the thigh.
  knee       21:1. Its sector turns free on the thigh's hub and carries a 48 mm crank; a rod as long as the thigh
             joins the crank to a pin 48 mm down the shank, so the shank keeps the sector's angle (a parallelogram).
             The knee motor therefore sets the shank's angle to the body, not to the thigh, and the hip motor has to
             hold the knee's torque as well as its own: both have the same ratio for that reason.
  abduction  12:1. The carriage has a hub at each end on an axis 20 mm above the hip axis; the hub at the core end
             carries the sector, and the motor is in the core, above and inboard of the axis.
  knee spring  one steel extension spring behind the shank, in the shank's own plane. A 3 mm cord from its upper hook
             runs over a round heel on the back of the shank's knee end and is tied to the thigh's bridge behind the
             knee, so the spring straightens the knee with the same 28 mm lever at every angle and carries the knee's
             share of the dog's weight (sim/capstan/capstan_remedy.py: the knee motor is what runs out on this drive).
             Sized by hand formulas; no catalogue spring is chosen. The piece of cord between the heel and the bridge
             changes direction as the knee turns, so it is not a drawn solid: the twin draws it.

The body has no face: a rounded nose pod (camera behind a dark band, speaker and
microphones inside it), a red band where it meets the body, a short tail, lids and a back that rise over each pair of
hips. It is drawn again round the smaller carriages. The rope on every drum and the two tensioners of every sector are
drawn as envelopes, and every part the robot needs is test fitted (fit_check).

Not drawn: the helical grooves, screws and inserts (a mass allowance stands in for them), cables, the arm (the twin
adds it). Nothing here has been printed, wound or loaded; sim/capstan/capstan_loads.py checks the parts by hand formulas.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim", "capstan"))
import solids as D  # noqa: E402
import capstan_study as CS  # noqa: E402

# The leg layout. The main one since 2026-12-04 (stairs and slopes are a later goal): the front legs are drawn as copies
# of the rear legs, so all four knees point back, as on Ahead's Stella. It keeps its own folders (*_knees_back).
# CAPSTAN_KNEES=mirror draws the earlier layout, front legs mirroring the rear legs, to the folders without the suffix.
KNEES_BACK = os.environ.get("CAPSTAN_KNEES", "back") != "mirror"
OUT = os.path.join(HERE, "stl", "capstan_dog" + ("_knees_back" if KNEES_BACK else ""))
SIM = os.path.join(ROOT, "sim", "capstan", "assets", "dog" + ("_knees_back" if KNEES_BACK else ""))


def fold(leg):
    """+1 if this leg is drawn mirrored fore and aft (knee towards the nose), -1 if as a rear leg (knee towards the tail)."""
    return -1 if KNEES_BACK else LEGS[leg][0]
LEGS = D.LEGS
seg = 96

# ------------------------------------------------------------------ the drive (mm): motor, rope, ratios
# Seller's and Aaed Musa's figures (read 2026-12-03); the continuous torque is a guess and the rotor's inertia an estimate.
MOTOR = dict(name="TYI 5008 rewound to 90 KV", d=58.3, h=38.2, mass=160.0, peak_Nm=1.274, cont_Nm=0.45, kv=90.0, rotor_J=5.0e-5, usd=18.50)
# The rope must not creep (the user, 2026-12-03): a rope drive keeps its preload only as long as the rope keeps its length. Dyneema's
# low-creep grade is DM20: about 0.03 percent a year at a tenth of its breaking load, against about 2 for SK78 (and SK99, by its maker,
# creeps like SK78). Mastrant-M is the thinnest DM20 rope found on sale: the maker's table gives 1.3 mm across, 100 daN, 30 daN work load.
# Shops read 2026-12-03: randl.com USD 48.95 for 100 m, in stock; gigaparts.com out of stock.
ROPE = dict(name="Mastrant-M 1 mm (Dyneema DM20)", d=1.3, breaks_N=981.0, makers_work_load_N=294.0, held_share=0.20, usd_per_m=0.49,
            bought="randl.com (R&L Electronics, the maker's US outlet), 100 m for USD 48.95: in stock on 2026-12-03")
ROPE_REJECTED = dict(name="LIROS DC Pro 401, 1.55 mm (12-strand Dyneema SK99)", d=1.55, breaks_N=3924.0, strength_over_load=14.2,
                     why="drawn for a few hours on 2026-12-03 and undone: SK99 is not a low-creep grade, and its maker gives no creep figure")
ROPE_D = ROPE["d"]
SMALL_ROOT = 7.0 * ROPE_D                        # groove diameter of the motor drum: seven rope diameters, as on the test stand
PITCH = 1.9                                      # between turns of the helical groove, on every motor drum: 1.46 rope diameters. Hip and knee had 2.3 until
                                                 # 2026-12-05, when the turns were counted properly and the rope's band came out wider than the sectors' rims
GROOVE_W = round(1.1 * ROPE_D, 2)                # a round-bottomed groove 10 percent wider than the rope (rope makers' rule)
RIM_EDGE, RIM_BETWEEN = 0.6, 0.5                 # print left beside the outermost groove of a rim, and between two ropes' grooves, at the least
ROPE_OUT = 0.3                                   # the rope stands this far above a drum's land
LAND = ROPE_D - ROPE_OUT                         # and the land this far above the groove
GAP, WRAPS = 6.0, 4                              # between the two drums; turns of rope counted as holding on a leg motor's drum (one more lies in the groove)
# Abduction runs on two ropes side by side (chosen 2026-12-03): it is the joint that sits at its motor's full torque longest (about 30
# percent of a side step), and its drum's band lies along the body, so the second rope costs length and no width. Each rope has its own
# helical groove on the motor drum, cut closer (1.9 mm, 1.46 rope diameters; the test stand's 3.5 mm for a rope really 2.2 to 2.4 mm
# across is about 1.5), and its own tensioner. Hip and knee stay on one rope: two there would widen every carriage by about 10 mm a band.
ROPES = dict(collar=2, hip=1, knee=1)
# Abduction holds one turn fewer (2026-12-05): its two ropes with five turns each needed 28.7 mm of a 28 mm rim. Its ropes are the
# lightest loaded, so the extra standing tension that three counted turns ask for is affordable there and not at hip or knee.
WRAPS_OF = dict(collar=3, hip=WRAPS, knee=WRAPS)
PITCH_OF = dict(collar=PITCH, hip=PITCH, knee=PITCH)
L_BAND, L_COL = 27.0, 29.0                       # band of a leg drum across the carriage, of the abduction drum along x (18 with one rope)
TRAVEL = dict(collar=60.0, hip=105.0, knee=108.0)                    # degrees each motor's sector has to cover
RATIO = dict(collar=12.0, hip=21.0, knee=21.0)


def joint(name, ratio, travel):
    """One rope joint, sized on the rope's centre line: ratio = (D_large + d) / (D_small + d)."""
    r_s = (SMALL_ROOT + ROPE_D) / 2
    r_l = ratio * r_s
    groove = 2 * r_l - ROPE_D
    force = MOTOR["peak_Nm"] / (r_s / 1000.0)    # N in the rope from the motor's peak torque
    n_r, pitch, wraps = ROPES[name], PITCH_OF[name], WRAPS_OF[name]
    each = force / n_r                           # ... shared between the ropes, taken as shared evenly
    pre = CS.preload_needed(each, wraps)         # preload and tight side are per rope
    tight = pre + each / 2
    turns = ratio * travel / 360.0
    centre = r_l + r_s + GAP
    leaves = math.degrees(math.acos((r_l + r_s) / centre))       # where the rope leaves each drum, from the line of centres (the ropes cross)
    held = wraps + 1 - 2 * leaves / 360.0                        # turns that lie on the motor drum at any moment
    lane = (turns + held) * pitch                                # one rope's band on the motor drum, centre line to centre line
    # The rope leaves the motor drum along its groove, which is a helix: on a drum this small that is a slant of about 3 degrees.
    # If the sector's grooves sat square opposite the drum's, the rope would meet every groove at that angle (the fleet angle; 2
    # degrees is the usual limit). So each run's groove on the rim is set sideways, as far as the rim's width allows.
    span = math.sqrt(centre ** 2 - (r_l + r_s) ** 2)             # the free length between the drums
    slant = math.atan(pitch / (2 * math.pi * r_s))
    rim_w = (L_COL if name == "collar" else L_BAND) - 1.0
    room = rim_w - n_r * (lane + GROOVE_W) - 2 * RIM_EDGE - (n_r - 1) * RIM_BETWEEN
    aside = max(0.0, min(span * math.tan(slant), room / (2 * n_r)))
    fleet = math.degrees(slant - math.atan(aside / span))
    return dict(joint=name, ratio=ratio, range_deg=travel, small_drum_groove_mm=round(SMALL_ROOT, 2), large_drum_groove_mm=round(groove, 2),
                large_drum_radius_mm=round(groove / 2, 3), centre_distance_mm=round(centre, 2),
                output_peak_torque_Nm=round(MOTOR["peak_Nm"] * ratio * CS.EFF_CAPSTAN, 1), output_no_load_speed_rad_s=round(MOTOR["kv"] * CS.V_BUS * 2 * math.pi / 60 / ratio, 1),
                rope_force_at_peak_N=round(force), ropes=n_r, groove_pitch_mm=pitch, print_between_turns_mm=round(pitch - ROPE_D, 2),
                wraps_on_motor_drum=wraps, preload_N=round(pre), tight_side_N=round(tight), rope_pull_on_the_drum_N=round(2 * pre * n_r),
                strength_over_load=round(ROPE["breaks_N"] / tight, 2), motor_drum_over_rope=round(SMALL_ROOT / ROPE_D, 2),
                share_of_the_makers_work_load=round(tight / ROPE["makers_work_load_N"], 2) if ROPE["makers_work_load_N"] else None,
                rope_length_mm=round(n_r * (math.radians(travel + 60.0) * r_l + (wraps + 1) * 2 * math.pi * r_s + 2 * 80.0)),
                rope_leaves_the_drums_deg=round(leaves, 2), turns_held_on_motor_drum=round(held, 2),
                motor_turns_over_range=round(turns, 2), rope_band_mm=round(n_r * (lane + GROOVE_W), 1),
                motor_drum_length_mm=round(n_r * (lane + GROOVE_W), 1), free_length_mm=round(span, 1), groove_slant_deg=round(math.degrees(slant), 2),
                rim_groove_set_aside_mm=round(aside, 3), fleet_angle_deg=round(fleet, 2), rim_width_mm=rim_w,
                rim_band_mm=round(n_r * (lane + GROOVE_W + 2 * aside) + (n_r - 1) * RIM_BETWEEN, 1))


J = {n: joint(n, RATIO[n], TRAVEL[n]) for n in ("collar", "hip", "knee")}
C_ABD, C_LEG = J["collar"]["centre_distance_mm"], J["hip"]["centre_distance_mm"]       # motor axis from joint axis
R_ABD, R_LEG = J["collar"]["large_drum_radius_mm"] + LAND, J["hip"]["large_drum_radius_mm"] + LAND   # land of the large drums
R_PIN = SMALL_ROOT / 2 + LAND          # land of the motor drum
R_MOTOR, H_MOTOR = MOTOR["d"] / 2, MOTOR["h"]
T_PLATE, T_FLANGE, T_COVER = 7.0, 4.0, 30.0
R_FLANGE = 18.0                                  # the drum's flange on the motor's bell
R_HUB, R_BRG, R_BOSS = 15.0, 21.0, 27.0          # 30 x 42 x 7 bearings on a 30 mm printed hub
R_PB, R_PBO = 3.0, 9.5                           # 6 x 19 x 6 bearing (626) on the steel pin at the far end of a motor drum
T_SKIN = 2.0
# sized by the load check (sim/capstan/capstan_loads.py)
DRUM_PIN_R = 3.0                                 # a 6 mm hardened steel dowel through every motor drum: the print round it only carries the grooves
ROD_PIN_R = 4.0                                  # the rod's two pins, 8 mm
BUSH_R, BUSH_L = 6.0, 11.0                       # a 12 mm steel bush round each rod pin where it sits in a printed part
CHEEK_T, BRIDGE_R = 10.0, 9.0                    # the thigh's cheek outside the shank at the knee, and the bridge that carries it

# ------------------------------------------------------------------ across a carriage: v, mm inboard from its outer face
V_PLATE = (0.0, T_PLATE)
V_BAND2 = (V_PLATE[1] + 1.0, V_PLATE[1] + 1.0 + L_BAND)               # knee
V_BAND1 = (V_BAND2[1] + 1.0, V_BAND2[1] + 1.0 + L_BAND)               # hip
V_FLANGE = (V_BAND1[1], V_BAND1[1] + T_FLANGE)
V_MOTOR = (V_FLANGE[1], V_FLANGE[1] + H_MOTOR)
V_WALL = (V_MOTOR[1], V_MOTOR[1] + T_PLATE)
V_COVER = (V_WALL[1], V_WALL[1] + T_COVER)
V_SHANK = (V_BAND2[0] + V_BAND2[1]) / 2          # the shank's plane, and the knee sector's: the middle of its band
V_ROD = (V_BAND1[0] + 1.0, V_BAND1[0] + 7.0)     # the rod: 6 mm flat bar between the two planes
V_THIGH = V_ROD[1] + 1.5 + 8.0                   # the thigh's plane: its 16 mm beam clears the rod, so it is 3 mm inboard of its band's middle
V_AXIS = 90.0                                    # the abduction axis: as far outboard as lets the thigh pass the nose plate's bearing boss
ZA = 20.0                                        # ... above the hip axis
MOTOR_Z = 47.2                                   # the leg motors' height above the hip axis: any higher and their boards swing into the spine at full abduction
PHI_A = round(math.degrees(math.acos(MOTOR_Z / C_LEG)), 2)       # hip and knee motors round the hip axis, degrees ahead of straight up
PHI_B = -PHI_A
A_XZ = (C_LEG * math.sin(math.radians(PHI_A)), C_LEG * math.cos(math.radians(PHI_A)))
B_XZ = (C_LEG * math.sin(math.radians(PHI_B)), C_LEG * math.cos(math.radians(PHI_B)))
_xe = math.ceil(A_XZ[0] + R_MOTOR + 7.0)
X_CEND = (_xe, _xe + T_PLATE)                    # a carriage's end plates, from the hip axis: clear of the motors
R_SHROUD = round(R_LEG + ROPE_OUT + 4.15, 1)     # the outer plate's skin covers the drums' whole sweep
# two at the ends and two up under the lid, each outside the drums' sweep and clear of the motors
STANDOFFS = ((64.0, 98.0), (-64.0, 98.0), (X_CEND[0] + 1.0, 68.0), (-X_CEND[0] - 1.0, 68.0))
END_SPLIT = 44.0                                 # a carriage's end plates are full width above this height, inboard only below it

# ------------------------------------------------------------------ along the body, from its middle (the core)
XC_COVER = (0.0, T_COVER)
XC_WALL = (XC_COVER[1], XC_COVER[1] + T_PLATE)
XC_MOTOR = (XC_WALL[1], XC_WALL[1] + H_MOTOR)
XC_FLANGE = (XC_MOTOR[1], XC_MOTOR[1] + T_FLANGE)
XC_BAND = (XC_FLANGE[1], XC_FLANGE[1] + L_COL)
XC_BRACE = (XC_BAND[1] + 1.0, XC_BAND[1] + 1.0 + T_PLATE)
X_HIP = XC_BRACE[1] + 1.5 + X_CEND[1]            # hip axes from the middle of the body
X_ENDP = (X_HIP + X_CEND[1] + 1.5, X_HIP + X_CEND[1] + 1.5 + T_PLATE)       # nose and tail plates
YA = 101.0                                       # abduction axes from the centre line: as close as lets a board cover swing past the spine
Y_OUT = YA + V_AXIS                              # a carriage's outer face
BETA = 130.0                                     # abduction motor round its axis: degrees from straight down towards the centre line
M_YZ = (-C_ABD * math.sin(math.radians(BETA)), -C_ABD * math.cos(math.radians(BETA)))      # from the abduction axis (y outboard)
BAY = dict(half=22.0, z0=6.0, z1=104.0, t=3.0)   # the spine between the carriages: a box beam that carries the computer and joins core to end plate
TAIL_TOP = 137.0
HUMP = 22.0                                      # the lids and the back rise this much over each pair of hips: withers and croup
BACK = dict(half=74.0, edge=100.0, crown=8.0, t=2.0)    # the back over the spine, out to where a carriage lid swings up at full abduction
LID = dict(v=122.0, z=92.0, t=1.2)               # each carriage's own lid, from its outer face in over the motors and wall plate; its inner edge tucks under the back
SKIN_STEP = 40.0                                 # the core's side skin steps out above this height, for the abduction sector
DECK_Z = (103.0, 108.0)
POST = (92.0, DECK_Z[0] - 6.0)                   # the core's two tie rods, y and z
BATTERY = dict(size=(74.0, 190.0, 46.0), centre=(0.0, 0.0, -33.0))    # catalogue box, laid across the core
COMPUTER = dict(size=(103.0, 34.8, 90.5), centre=(X_HIP - 40.0, 0.0, 55.0))
X0 = X_ENDP[1]                                   # the front face of the nose plate
# The arm stands at the front of the back, on a plinth that comes up through the back over the front bay's box beam and
# the nose plate (decided 2026-12-05: from the middle of the back it reached nothing ahead of the nose, from here it
# reaches 0.29 m ahead at table height and the floor in a deep bow; docs/chase-dog/arm_front_mount). The plate over the
# core stays, as a seat for things carried on the back.
ARM_X = 390.0                                    # the middle of the arm's base, ahead of the middle of the body
ARM_SEAT = dict(x=(ARM_X - 42.0, X0), half=42.0, top=128.0)      # its top clears the back's crown where the back is highest under it
# The front of the body is a plain rounded pod with a dark sensor band, not a head: a head with eyes, muzzle and ears on a
# machine looked uncanny (the user's word, 2026-12-03). What says "dog" is the body's proportions, not a face.
HEAD = dict(box=(X0, X0 + 110.0, -60.0, 60.0, 14.0, 108.0), rear=(X0 - 14.0, X0 + 30.0, -60.0, 60.0, 14.0, 108.0),
            front=(X0 + 66.0, X0 + 110.0, -56.0, 56.0, 32.0, 94.0), r=22.0, visor=(X0 + 74.0, X0 + 110.0, -60.0, 60.0, 48.0, 80.0), t=2.0)
RUMP = (28.0, 104.0)                             # the rump cap, bottom and top
# every part the robot has to carry: name, size along x, y, z, centre, where it lives. Catalogue boxes from
# sim/chase/chase_model.py; the motors, boards, bearings, drums and rope are drawn solids.
FITTED = [
    ("battery 6S3P 21700", (74.0, 190.0, 46.0), BATTERY["centre"], "core"),
    ("BMS", (40.0, 60.0, 8.0), (0.0, 0.0, -4.5), "core"),
    ("DC-DC 12 V", (50.0, 60.0, 20.0), (0.0, 37.0, 13.0), "core"),
    ("DC-DC 5 V", (50.0, 60.0, 20.0), (0.0, -37.0, 13.0), "core"),
    ("Jetson Orin Nano Super dev kit, on edge", COMPUTER["size"], COMPUTER["centre"], "bay_front"),
    ("safety MCU Nucleo-64, on edge", (70.0, 15.0, 82.5), (-(X_HIP - 40.0), 0.0, 55.0), "bay_rear"),
    ("OAK-D Lite camera", (17.5, 91.0, 28.0), (X0 + 93.0, 0.0, 64.0), "head"),
    ("speaker 40 mm", (18.0, 40.0, 40.0), (X0 + 52.0, 0.0, 58.0), "head"),
    ("microphone array 65 mm", (6.0, 65.0, 65.0), (X0 + 8.0, 0.0, 61.0), "head"),
    ("SO-101 arm base", (80.0, 80.0, 60.0), (ARM_X, 0.0, ARM_SEAT["top"] + 30.0), "deck"),
    ("e-stop button", (40.0, 40.0, 30.0), (-ARM_X - 10.0, 0.0, 120.0 + 15.0), "deck"),          # on a boss over the croup: a hand reaches it from behind or beside, away from the arm, and the back between is free
]

# ------------------------------------------------------------------ kinematics (mm, rad), front left
L_THIGH, L_CALF = 230.0, 270.0
R_CRANK = 48.0
COLLAR = np.array([X_HIP, YA, ZA])
HIP_OFF = np.array([0.0, V_AXIS - V_THIGH, -ZA])
KNEE_OFF = np.array([0.0, V_THIGH - V_SHANK, -L_THIGH])
CRANK_OFF = np.array([0.0, V_THIGH - V_SHANK, 0.0])                   # the knee sector's frame from the thigh's
ROD_OFF = np.array([0.0, V_SHANK - (V_ROD[0] + V_ROD[1]) / 2, -R_CRANK])     # the rod's frame (its top pin) from the crank's
FOOT = np.array([0.0, 0.0, -L_CALF])
FOOT_R, FOOT_CORE_R = D.FOOT_R, D.FOOT_CORE_R
RANGE = dict(collar=(-0.5236, 0.5236), hip=(-0.1745, 1.6581), knee=(-2.4958, -0.5236))     # -30..30, -10..95, -143..-30 degrees: folded further, the shank meets the leg drums
SHANK = (-1.7104, 0.1745)             # hip + knee, the shank's angle to the body, which is what the knee motor turns: -98..10
ARC_MARGIN = 25.0                     # degrees of sector beyond the travel at each end, for the rope's anchors
COLLAR_MARGIN = 26.0                  # 20 until 2026-12-05: the rope leaves this rim 23.3 degrees from the line of centres, so over the last 3.3 degrees
                                      # of travel each way it ran off the rim's end


def stand_pose(hip_height):
    """Hip and knee angles that put the foot under the hip at a given height of the hip axis above the foot's centre."""
    a = math.acos((L_THIGH ** 2 + hip_height ** 2 - L_CALF ** 2) / (2 * L_THIGH * hip_height))
    b = math.asin(L_THIGH * math.sin(a) / L_CALF)
    return a, -(a + b)


# CHASE stands with its hip axis at 82 percent of its leg's length; the same share of this leg is 410 mm. The leg
# search's 382 mm is the height while walking. 140 mm is as low as the knee's 150 degrees of fold lets the hip come.
HIP_STANDING, HIP_WALKING, HIP_CROUCHED = 410.0, 382.0, 170.0
STAND = (0.0, *stand_pose(HIP_STANDING))
CROUCH = (0.0, *stand_pose(HIP_CROUCHED))

# ------------------------------------------------------------------ the knee's helper spring
# A spring straight from a pin on the thigh to a pin on the shank does not work: the knee turns 120 degrees, and a
# coil spring does not stretch that far. So the spring pulls a cord over a round cam: its pull times the cam's radius
# is the torque, and the spring only stretches by the cam's radius times the angle. The spring has to store about
# 12 J, which in steel is about 90 g of wire; the shank is the only link with room for that length. It lies in the
# shank's own plane: drawn first on the shank's inboard face, 20 mm to one side, its pull bent the shank sideways and
# pried the knee pin (sim/capstan/capstan_loads.py), so that position was dropped.
SPRING = dict(wire_mm=3.0, outside_mm=22.0, active_coils=26, G_MPa=79300.0, stress_allowed_MPa=750.0, cam_radius_mm=28.0,
              cord="3 mm Dyneema (Liros D-Pro Static 3 mm, 900 daN by its maker)", cord_mm=3.0, cord_breaks_N=9000.0)
SPRING_PIN = (-24.0, -224.0)                     # the spring's lower pin behind the shank (x, z from the knee): an 8 mm pin across a printed fork
SPRING_PIN_R = 4.0
CAM_LIP = 2.5                                    # the heel's two lips stand this far above the cord's centre line
CORD_ANCHOR = (-26.0, 34.0)                      # where the cord is tied to the thigh, from the knee in the thigh's frame: the low end of the bridge
CORD_PIN_R = 3.0                                 # ... round a 6 mm steel pin across a slot there: tied round the print itself the cord would dent it


def knee_spring():
    """The helper spring from its wire, coils and cam (music wire; Shigley's formulas for a close-wound extension spring)."""
    s = SPRING
    d, r = s["wire_mm"], s["cam_radius_mm"]
    mean = s["outside_mm"] - d
    index = mean / d
    wahl = (4 * index - 1) / (4 * index - 4) + 0.615 / index
    rate = s["G_MPa"] * d ** 4 / (8 * mean ** 3 * s["active_coils"])                       # N/mm
    wound_in = 231.0 / math.exp(0.105 * index) * math.pi * d ** 3 / (8 * mean)             # initial tension, the middle of what a coiler winds in
    free = (s["active_coils"] + 1) * d + 2 * (mean - d)                                    # inside the hooks
    lo, hi = RANGE["knee"]
    poses = dict(straight=hi, standing=STAND[2], crouched=CROUCH[2], folded=lo)
    force = {n: wound_in + rate * r * (hi - q) for n, q in poses.items()}
    stress = wahl * 8 * force["folded"] * mean / (math.pi * d ** 3)
    return dict(
        what="one steel extension spring a leg behind the shank, in the shank's plane; its cord runs over a round heel on the shank's knee end to the thigh's bridge",
        wire_mm=d, outside_mm=s["outside_mm"], mean_mm=mean, index=round(index, 2), active_coils=s["active_coils"], rate_N_per_mm=round(rate, 2),
        initial_tension_N=round(wound_in, 1), free_length_inside_hooks_mm=round(free, 1), cam_radius_mm=r, cord=s["cord"], cord_breaks_N=s["cord_breaks_N"],
        knee_deg={n: round(math.degrees(q), 1) for n, q in poses.items()},
        length_mm={n: round(free + r * (hi - q), 1) for n, q in poses.items()},
        pull_N={n: round(f, 1) for n, f in force.items()},
        torque_Nm={n: round(f * r / 1000.0, 2) for n, f in force.items()},
        stretch_over_the_knees_travel_mm=round(r * (hi - lo), 1),
        energy_stored_folded_J=round((force["folded"] ** 2 - wound_in ** 2) / (2 * rate) / 1000.0, 1),
        stress_folded_MPa=round(stress), stress_allowed_MPa=s["stress_allowed_MPa"], wahl_factor=round(wahl, 3),
        cord_strength_over_pull_folded=round(s["cord_breaks_N"] / force["folded"], 1),
        wire_mass_g=round(math.pi * mean * (s["active_coils"] + 2) * math.pi * d * d / 4 * D.DENSITY_STEEL),
        knee_joint=dict(stiffness_Nm_per_rad=round(rate * r * r / 1000.0, 4), springref_rad=round(hi + wound_in / (rate * r), 4),
                        note="the same spring as a torque on the knee's own angle: exact while the cord stays on the heel, which it does over the whole travel"),
        geometry=spring_geometry(free + r * (hi - STAND[2])),
    )


def spring_line():
    """In the shank's frame (knee at the origin): the lower pin, the point where the cord from the spring meets the heel,
    the unit vector from one to the other, the distance, and that point's angle from +z towards +x."""
    ax, az = SPRING_PIN
    r = SPRING["cam_radius_mm"]
    a = math.atan2(ax, az) + math.acos(r / math.hypot(ax, az))          # on the side of the shank away from the rod
    t = (r * math.sin(a), r * math.cos(a))
    length = math.hypot(t[0] - ax, t[1] - az)
    return (ax, az), t, ((t[0] - ax) / length, (t[1] - az) / length), length, math.degrees(a)


def cord_leaves(knee):
    """Angle on the heel (shank's frame, degrees from +z towards +x) where the cord leaves it for the thigh's anchor."""
    px, pz = CORD_ANCHOR
    return math.degrees(math.atan2(px, pz) - knee - math.acos(SPRING["cam_radius_mm"] / math.hypot(px, pz)))


def spring_geometry(standing_length):
    """What the twin needs to draw and pull the cord (mm, drawn as a rear left leg's, like every link)."""
    (ax, az), t, u, reach, a = spring_line()
    hook = standing_length - SPRING_PIN_R
    lo, hi = RANGE["knee"]
    r = SPRING["cam_radius_mm"]
    free_span = math.sqrt(math.hypot(*CORD_ANCHOR) ** 2 - r * r)
    return dict(shank_plane_from_thigh_plane_mm=V_THIGH - V_SHANK, anchor_on_thigh_from_knee_xz=list(CORD_ANCHOR), heel_radius_mm=r,
                cord_meets_heel_xz=[round(v, 3) for v in t], upper_hook_standing_xz=[round(ax + u[0] * hook, 3), round(az + u[1] * hook, 3)],
                cord_from_anchor_to_standing_hook_knee_straight_mm=round(free_span + r * math.radians(cord_leaves(hi) - a) + reach - hook, 3),
                cord_on_heel_deg=dict(from_the_spring=round(a, 1), to_the_thigh_knee_straight=round(cord_leaves(hi), 1), to_the_thigh_knee_folded=round(cord_leaves(lo), 1)))


def coil_spring(length):
    """The spring at one length along +z, the inside of its lower hook on the far side of a pin at the origin. Closed
    rings stand in for the helix."""
    d, n = SPRING["wire_mm"], SPRING["active_coils"] + 1
    rm, inner = (SPRING["outside_mm"] - d) / 2, SPRING["outside_mm"] - 2 * d
    ring = Manifold.revolve(CrossSection.circle(d / 2, 12).translate((rm, 0.0)), 40)
    z0 = -SPRING_PIN_R
    body0, body1 = z0 + inner, z0 + length - inner
    step = (body1 - body0 - d) / (n - 1)
    hook = ring.rotate([90.0, 0.0, 0.0])
    return D.union([ring.translate([0.0, 0.0, body0 + d / 2 + i * step]) for i in range(n)]
                   + [hook.translate([0.0, 0.0, z0 + inner / 2]), hook.translate([0.0, 0.0, z0 + length - inner / 2])])


# ================================================================== shapes
def ring_sector(r0, r1, a0, a1, n=72):
    """Part of a ring; angles in degrees from +v towards +u."""
    aa = np.radians(np.linspace(a0, a1, n))
    return Polygon([(r1 * math.sin(a), r1 * math.cos(a)) for a in aa] + [(r0 * math.sin(a), r0 * math.cos(a)) for a in aa[::-1]])


def spoke(a, r0, r1, w):
    a = math.radians(a)
    return LineString([(r0 * math.sin(a), r0 * math.cos(a)), (r1 * math.sin(a), r1 * math.cos(a))]).buffer(w / 2, cap_style=2)


def drum_sector(R, a0, a1, hub=24.0, rim=10.0, w=12.0, length=None):
    """A large drum as a sector: the rim that carries the rope, and the web (three spokes and a hub) that carries the rim."""
    e = math.degrees((w / 2) / (R - rim))
    web = unary_union([Point(0, 0).buffer(hub, resolution=32)] + [spoke(a, hub - 2, R - rim + 1, w) for a in (a0 + e, (a0 + a1) / 2, a1 - e)])
    return ring_sector(R - rim, R, a0, a1), unary_union([web, tensioner_blocks(R, a0, a1, rim, w, length)])


def tensioner_blocks(R, a0, a1, rim=10.0, w=12.0, length=None):
    """The two tensioner blocks: under the rim next to each end spoke, as wide as the rim. Each holds, in a pocket, a small
    slider that a rope end is clamped to and one M3 screw that pulls the slider (cad/capstan_leg_print.py draws them)."""
    e = math.degrees((w / 2) / (R - rim))
    d = math.degrees((length or TENSIONER[0]) / (R - rim - TENSIONER[1] / 2))
    return unary_union([ring_sector(R - rim - TENSIONER[1], R - rim + 1, a, a + d, 12) for a in (a0 + 2 * e + 1.0, a1 - 2 * e - 1.0 - d)])


TENSIONER = (23.0, 13.5)                          # mm along the rim (a 9 mm slider, 8 mm of travel, a 6 mm wall for the screw's nut) and towards the hub
TENSIONER_COLLAR = 19.0                           # the abduction sector is short: 5 mm of travel and a 5 mm wall


def lanes(band, n):
    """A drum's band shared between n ropes side by side: each rope's own strip, 1.5 mm in from the band's edges and 1 mm apart."""
    w = (band[1] - band[0] - 3.0 - (n - 1) * 1.0) / n
    return [(band[0] + 1.5 + i * (w + 1.0), band[0] + 1.5 + i * (w + 1.0) + w) for i in range(n)]


def rope_x(R, a0, a1, band, n=1):
    return D.union([D.prism_x(ring_sector(R, R + ROPE_OUT, a0 + 2.0, a1 - 2.0), x0, x1) for x0, x1 in lanes(band, n)])


def rope_y(R, a0, a1, rim_y):
    return D.prism_y(ring_sector(R, R + ROPE_OUT, a0 + 2.0, a1 - 2.0), rim_y[0] + 1.5, rim_y[1] - 1.5)


def sheet(xs, ys, top, t):
    """A skin t thick whose upper face is the surface z = top(x, y) over a grid."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = np.array([[top(x, y) for y in ys] for x in xs])
    v = np.concatenate([np.c_[X.ravel(), Y.ravel(), Z.ravel()], np.c_[X.ravel(), Y.ravel(), Z.ravel() - t]])
    n = nx * ny
    idx = lambda i, j: i * ny + j                       # noqa: E731
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, cc, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, cc), (a, cc, d), (a + n, cc + n, b + n), (a + n, d + n, cc + n)]
    for i in range(nx - 1):
        for j, flip in ((0, False), (ny - 1, True)):
            a, b = idx(i, j), idx(i + 1, j)
            q = [(a, a + n, b + n), (a, b + n, b)]
            tris += [(u, w, k) for u, k, w in q] if flip else q
    for j in range(ny - 1):
        for i, flip in ((0, True), (nx - 1, False)):
            a, b = idx(i, j), idx(i, j + 1)
            q = [(a, a + n, b + n), (a, b + n, b)]
            tris += [(u, w, k) for u, k, w in q] if flip else q
    m = Manifold(Mesh(vert_properties=np.asarray(v, np.float32), tri_verts=np.asarray(tris, np.uint32)))
    assert m.volume() > 0, "sheet is inside out"
    return m


def rbox(x0, x1, y0, y1, z0, z1, r, inset=0.0):
    """A box with every edge and corner rounded to r; inset shrinks it all round (for a shell's inside)."""
    return Manifold.batch_hull([Manifold.sphere(r - inset, 32).translate([x, y, z])
                                for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r) for z in (z0 + r, z1 - r)])


def chain(points):
    """Round beads joined into one limb: (x, y, z, r) from root to tip."""
    balls = [Manifold.sphere(r, 24).translate([x, y, z]) for x, y, z, r in points]
    return D.union([Manifold.batch_hull([a, b]) for a, b in zip(balls, balls[1:])])


def hump(x_from_hip):
    """How far the lids and the back rise over a pair of hips: HUMP at the hip axis, nothing at a carriage's ends."""
    return HUMP * max(0.0, 1.0 - (x_from_hip / X_CEND[1]) ** 2)


T_WEB = 14.0                                      # the web is thinner than the rim


def sector_x(R, a0, a1, band, n=1, length=None):
    """The tensioner blocks run across the whole rim: a rope's end comes off the rim near one of its edges."""
    rim, web = drum_sector(R, a0, a1, length=length)
    mid = (band[0] + band[1]) / 2
    m = D.prism_x(rim, band[0] + 0.5, band[1] - 0.5) + D.prism_x(web, mid - T_WEB / 2, mid + T_WEB / 2)
    return m + D.prism_x(tensioner_blocks(R, a0, a1, length=length), band[0] + 0.5, band[1] - 0.5)


def sector_y(R, a0, a1, rim_y):
    """rim_y: where the rim sits across the link; the web is in the link's own plane, y = 0."""
    rim, web = drum_sector(R, a0, a1)
    return (D.prism_y(rim, rim_y[0] + 0.5, rim_y[1] - 0.5) + D.prism_y(web, -T_WEB / 2, T_WEB / 2)
            + D.prism_y(tensioner_blocks(R, a0, a1), rim_y[0] + 0.5, rim_y[1] - 0.5))


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def hollow(x0, x1, y0, y1, z0, z1, t, open_faces):
    """A box with walls t thick, open on the named faces (x0, x1, y0, y1, z0, z1)."""
    lo, hi = [x0 + t, y0 + t, z0 + t], [x1 - t, y1 - t, z1 - t]
    for f in open_faces:
        i = "xyz".index(f[0])
        if f[1] == "0":
            lo[i] -= 2 * t
        else:
            hi[i] += 2 * t
    return box(x0, x1, y0, y1, z0, z1) - box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def ring_y(r0, r1, y0, y1, x, z):
    return D.cyl_y(r1, y0, y1, x, z, seg) - D.cyl_y(r0, y0 - 1, y1 + 1, x, z, seg)


def ring_x(r0, r1, x0, x1, y, z):
    return D.cyl_x(r1, x0, x1, y, z, seg) - D.cyl_x(r0, x0 - 1, x1 + 1, y, z, seg)


def plate_y(outline, band, holes=()):
    m = D.prism_y(outline, *band)
    for r, x, z in holes:
        m -= D.cyl_y(r, band[0] - 1, band[1] + 1, x, z, seg)
    return m


def plate_x(outline, band, holes=()):
    m = D.prism_x(outline, *band)
    for r, y, z in holes:
        m -= D.cyl_x(r, band[0] - 1, band[1] + 1, y, z, seg)
    return m


def link_bar(p, q, w, r):
    """A flat bar between two eyes, drawn in (x, z)."""
    return unary_union([LineString([p, q]).buffer(w / 2), Point(p).buffer(r), Point(q).buffer(r)])


def band_from(v, origin):
    """A band given in v (mm inboard from the carriage's outer face) as a y range in a frame whose origin is at v = origin."""
    return origin - v[1], origin - v[0]


c = D.circle


# ================================================================== a carriage and what hangs from it (front left)
def carriage():
    """The carriage in axes through the abduction axis at the hip's station (x forward, y outboard, z up).
    Returns the parts that are the same at both ends of the robot, and the ones that face the core."""
    hb = CS.BOARD
    yb = lambda v: band_from(v, V_AXIS)                 # noqa: E731
    up = [0.0, 0.0, -ZA]                                # drawn about the hip axis, then moved to the abduction axis
    plane, core_end = {}, {}
    arms = unary_union([D.hull(c(0, 0, R_BOSS), c(*A_XZ, R_PBO + 4.5)), D.hull(c(0, 0, R_BOSS), c(*B_XZ, R_PBO + 4.5)),
                        LineString([A_XZ, STANDOFFS[0], STANDOFFS[1], B_XZ]).buffer(8.0), LineString([A_XZ, STANDOFFS[2]]).buffer(8.0),
                        LineString([B_XZ, STANDOFFS[3]]).buffer(8.0)])
    crest = Polygon([(x, LID["z"] + hump(x) - 6.0) for x in np.linspace(-X_CEND[0], X_CEND[0], 41)] + [(X_CEND[0], 50.0), (-X_CEND[0], 50.0)])
    shroud = unary_union([c(0, 0, R_SHROUD), D.hull(c(*A_XZ, R_MOTOR + 4.0), c(*B_XZ, R_MOTOR + 4.0)), crest] + [c(x, z, 9.0) for x, z in STANDOFFS])
    holes = [(R_BRG, 0, 0), (R_PBO, *A_XZ), (R_PBO, *B_XZ)]
    plane["outer_plate"] = (plate_y(arms, yb(V_PLATE), holes), "frame", "legs")
    plane["outer_skin"] = (plate_y(shroud.difference(arms), yb((0.0, T_SKIN)), holes), "skin", "legs")
    half_b = hb["width"] / 2 + 4.0                     # the wall plate carries the board covers: as tall as they are, as long as the carriage
    wall = unary_union([sbox(-X_CEND[0], A_XZ[1] - half_b, X_CEND[0], A_XZ[1] + half_b), D.hull(c(0, 0, R_BOSS), c(0, 30, R_BOSS))] + [LineString([(x, z), (x, A_XZ[1])]).buffer(9.0) for x, z in STANDOFFS[:2]])
    plane["wall_plate"] = (plate_y(wall, yb(V_WALL), [(R_BRG, 0, 0), (8.0, *A_XZ), (8.0, *B_XZ), (14.0, 0, 52.0)]), "frame", "legs")
    plane["standoffs"] = (D.union([D.cyl_y(5.0, yb(V_WALL)[1], yb(V_PLATE)[0], x, z, 32) for x, z in STANDOFFS]), "aluminium", "legs")
    y0, y1, ys = V_AXIS - V_WALL[1], V_AXIS, V_AXIS - (V_FLANGE[0] - 2.0)           # an end plate: full width up high, inboard only down low
    end = unary_union([sbox(y0, END_SPLIT, y1, LID["z"]), sbox(y0, -10.0, ys, LID["z"])])
    plane["end_plates"] = (D.prism_x(end, -X_CEND[1], -X_CEND[0]) + D.prism_x(end, X_CEND[0], X_CEND[1]), "frame", "legs")
    roll = lambda y: 5.0 * (max(0.0, y - (V_AXIS - 12.0)) / 12.0) ** 2          # noqa: E731   the lid rolls down to the outer face
    plane["lid"] = (sheet(np.linspace(-X_CEND[1], X_CEND[1], 41), np.concatenate([np.linspace(V_AXIS - LID["v"], V_AXIS - 12.0, 5), np.linspace(V_AXIS - 9.0, V_AXIS, 4)]),
                          lambda x, y: LID["z"] + LID["t"] + hump(x) - roll(y), LID["t"]), "skin", "legs")
    plane["hip_bearings"] = (ring_y(R_HUB, R_BRG, *yb(V_PLATE), 0, 0) + ring_y(R_HUB, R_BRG, *yb(V_WALL), 0, 0), "bearing", "hip")
    for name, (cx, cz), tag in (("hip", A_XZ, "hip"), ("knee", B_XZ, "knee")):
        plane[name + "_motor"] = (D.cyl_y(R_MOTOR, *yb(V_MOTOR), cx, cz, seg), "motor", tag)
        plane[name + "_drum"] = (D.cyl_y(R_FLANGE, *yb(V_FLANGE), cx, cz, seg) + D.cyl_y(R_PIN, yb(V_BAND1)[0], yb(V_BAND2)[1], cx, cz, seg)
                                 + D.cyl_y(R_PB - 0.1, yb(V_BAND2)[1], yb(V_PLATE)[1], cx, cz, seg), "drum", tag)
        plane[name + "_drum_bearing"] = (ring_y(R_PB, R_PBO, *yb(V_PLATE), cx, cz), "bearing", tag)
        plane[name + "_drum_pin"] = (D.cyl_y(DRUM_PIN_R, yb(V_FLANGE)[0], yb(V_PLATE)[1], cx, cz, 24), "steel", tag)
        wraps = yb(V_BAND1 if name == "hip" else V_BAND2)
        plane[name + "_drum_rope"] = (ring_y(R_PIN, R_PIN + ROPE_OUT, wraps[0] + 1.5, wraps[1] - 1.5, cx, cz), "rope", tag)
        yc = yb(V_COVER)
        plane[name + "_board"] = (box(cx - hb["length"] / 2, cx + hb["length"] / 2, yc[1] - hb["height"] + 1.0, yc[1] - 1.0,
                                      cz - hb["width"] / 2, cz + hb["width"] / 2), "board", tag)
        plane[name + "_cover"] = (hollow(cx - hb["length"] / 2 - 2.5, cx + hb["length"] / 2 + 2.5, yc[0], yc[1],
                                         cz - hb["width"] / 2 - 2.5, cz + hb["width"] / 2 + 2.5, 2.0, ["y1"]), "cover", tag)
    plane = {k: (m.translate(up), kind, tag) for k, (m, kind, tag) in plane.items()}
    # towards the core (-x for a front leg): the long hub with the abduction sector on it; away from it, a short hub
    reach = X_HIP - XC_WALL[0]
    core_end["hubs"] = (D.cyl_x(R_HUB - 0.1, -reach, -X_CEND[1], 0, 0, seg) + D.cyl_x(R_HUB - 0.1, X_CEND[1], X_ENDP[1] - X_HIP, 0, 0, seg), "frame", "collar")
    a = math.degrees(math.atan2(M_YZ[0], M_YZ[1]))            # the motor's direction, from +z towards +y
    lo, hi = (math.degrees(v) for v in RANGE["collar"])
    band = (XC_BAND[0] - X_HIP, XC_BAND[1] - X_HIP)
    core_end["abd_sector"] = (sector_x(R_ABD, a + lo - COLLAR_MARGIN, a + hi + COLLAR_MARGIN, band, ROPES["collar"], TENSIONER_COLLAR), "sector", "collar")
    core_end["abd_rope"] = (rope_x(R_ABD, a + lo - COLLAR_MARGIN, a + hi + COLLAR_MARGIN, band, ROPES["collar"]), "rope", "collar")
    return plane, core_end


def abduction_drive():
    """What an abduction joint leaves on the body, in axes through the middle of the body on the abduction axis."""
    hb = CS.BOARD
    my, mz = M_YZ
    return dict(
        abd_motor=(D.cyl_x(R_MOTOR, *XC_MOTOR, my, mz, seg), "motor"),
        abd_drum=(D.cyl_x(R_FLANGE, *XC_FLANGE, my, mz, seg) + D.cyl_x(R_PIN, *XC_BAND, my, mz, seg) + D.cyl_x(R_PB - 0.1, XC_BAND[1], XC_BRACE[1], my, mz, seg), "drum"),
        abd_drum_pin=(D.cyl_x(DRUM_PIN_R, XC_FLANGE[0], XC_BRACE[1], my, mz, 24), "steel"),
        abd_drum_rope=(D.union([ring_x(R_PIN, R_PIN + ROPE_OUT, x0, x1, my, mz) for x0, x1 in lanes(XC_BAND, ROPES["collar"])]), "rope"),
        abd_bearings=(ring_x(R_PB, R_PBO, *XC_BRACE, my, mz) + ring_x(R_HUB, R_BRG, *XC_BRACE, 0, 0) + ring_x(R_HUB, R_BRG, *XC_WALL, 0, 0)
                      + ring_x(R_HUB, R_BRG, *X_ENDP, 0, 0), "bearing"),
        abd_board=(box(XC_COVER[1] - hb["height"] + 1.0, XC_COVER[1] - 1.0, my - hb["length"] / 2, my + hb["length"] / 2, mz - hb["width"] / 2, mz + hb["width"] / 2), "board"),
        abd_cover=(hollow(XC_COVER[0], XC_COVER[1], my - hb["length"] / 2 - 2.5, my + hb["length"] / 2 + 2.5, mz - hb["width"] / 2 - 2.5, mz + hb["width"] / 2 + 2.5,
                          2.0, ["x1"]), "cover"),
    )


def thigh():
    lo, hi = (math.degrees(v) for v in RANGE["hip"])
    yt = lambda v: band_from(v, V_THIGH)                # noqa: E731
    rim_y = yt(V_BAND1)                                 # the rim fills the hip's band; the web is in the thigh's plane
    hub = D.cyl_y(R_HUB - 0.1, yt(V_WALL)[0], yt(V_PLATE)[1], 0, 0, seg)
    beam = D.prism_y(D.hull(c(0, 0, 24.0), c(0, -L_THIGH, 16.0)), -8.0, 8.0)
    # a fork at the knee: a cheek outside the shank, joined to the beam behind the knee
    cheek_y = yt((V_SHANK - 9.0 - CHEEK_T, V_SHANK - 9.0))          # 1 mm outside the shank's 16 mm beam
    cheek = D.prism_y(D.hull(c(0, -L_THIGH, 16.0), c(-26.0, -L_THIGH + 43.0, 8.0)), *cheek_y)
    bridge = D.prism_y(D.hull(c(-26.0, -L_THIGH + 34.0, BRIDGE_R), c(-26.0, -L_THIGH + 52.0, BRIDGE_R)), -8.0, cheek_y[1])
    pin = D.cyl_y(5.0, -8.5, cheek_y[1] + 0.5, 0, -L_THIGH, 32)
    # the helper spring's cord comes up from the shank's heel into a slot in the bridge, in the shank's plane, and loops a steel pin
    px, pz, ysh = CORD_ANCHOR[0], CORD_ANCHOR[1] - L_THIGH, V_THIGH - V_SHANK
    slot = D.prism_y(D.hull(c(px, pz, 4.5), c(px - 1.0, pz - 16.0, 4.5)), ysh - 2.5, ysh + 2.5) + D.cyl_y(CORD_PIN_R + 0.1, ysh - 11.0, ysh + 11.0, px, pz, 24)
    return dict(
        cord_anchor_pin=(D.cyl_y(CORD_PIN_R, ysh - 11.0, ysh + 11.0, px, pz, 24), "steel", "knee"),
        thigh_sector=(sector_y(R_LEG, PHI_A - hi - ARC_MARGIN, PHI_A - lo + ARC_MARGIN, rim_y), "sector", "hip"),
        thigh_rope=(rope_y(R_LEG, PHI_A - hi - ARC_MARGIN, PHI_A - lo + ARC_MARGIN, rim_y), "rope", "hip"),
        thigh_beam=(beam + hub + cheek + bridge - slot - D.cyl_y(5.0, -60.0, 60.0, 0, -L_THIGH, 32), "printed", "legs"),
        knee_pin=(pin, "bearing", "knee"),
    )


def crank():
    """The knee's sector, free on the thigh's hub, with the crank that works the rod. Angles are the shank's."""
    lo, hi = (math.degrees(v) for v in SHANK)
    ys = lambda v: band_from(v, V_SHANK)                # noqa: E731
    half = L_BAND / 2
    lug_y = (ys(V_ROD)[1], ys(V_ROD)[1] + BUSH_L)       # from beside the rod out to the sector's web, and into it: as long as the bush
    body = sector_y(R_LEG, PHI_B - hi - ARC_MARGIN, PHI_B - lo + ARC_MARGIN, (-half, half)) + D.cyl_y(25.0, -half + 0.5, half - 0.5, 0, 0, seg)
    lug = D.prism_y(D.hull(c(0, -20.0, 14.0), c(0, -R_CRANK, 11.0)), *lug_y) - D.cyl_y(BUSH_R, lug_y[0] - 1.0, lug_y[1] + 1.0, 0, -R_CRANK, 32)
    bore = D.cyl_y(R_BRG, -60.0, 60.0, 0, 0, seg)
    return dict(
        knee_sector=(body + lug - bore, "sector", "knee"),
        knee_rope=(rope_y(R_LEG, PHI_B - hi - ARC_MARGIN, PHI_B - lo + ARC_MARGIN, (-half, half)), "rope", "knee"),
        crank_bearings=(ring_y(R_HUB, R_BRG, half - 8.0, half - 1.0, 0, 0) + ring_y(R_HUB, R_BRG, -half + 1.0, -half + 8.0, 0, 0), "bearing", "knee"),
        crank_pin=(D.cyl_y(ROD_PIN_R, ys(V_ROD)[0] - 0.5, lug_y[1], 0, -R_CRANK, 24), "bearing", "knee"),
        crank_bush=(ring_y(ROD_PIN_R, BUSH_R, lug_y[0], lug_y[1], 0, -R_CRANK), "steel", "knee"),
    )


def rod():
    bar = link_bar((0.0, 0.0), (0.0, -L_THIGH), 12.0, 10.0)
    m = D.prism_y(bar, -3.0, 3.0)
    for z in (0.0, -L_THIGH):
        m -= D.cyl_y(ROD_PIN_R + 0.1, -4.0, 4.0, 0, z, 24)
    return dict(rod=(m, "aluminium", "knee"))


def calf():
    ys = lambda v: band_from(v, V_SHANK)                # noqa: E731
    beam = D.prism_y(D.hull(c(0, 0, 16.0), c(0, -(L_CALF - 32.0), 11.0)), -8.0, 8.0)
    boss = D.cyl_y(10.0, ys(V_ROD)[1], -8.0, 0, -R_CRANK, 32)
    core = Manifold.sphere(FOOT_CORE_R, 48).translate(FOOT.tolist())
    foot = Manifold.sphere(FOOT_R, 64).translate(FOOT.tolist()) - Manifold.sphere(FOOT_CORE_R, 48).translate(FOOT.tolist()) - beam
    bush_y = (ys(V_ROD)[1], max(-7.5, ys(V_ROD)[1] + BUSH_L))         # the bush runs through the boss and on into the beam
    # the helper spring, all in the shank's plane: a round heel on the back of the knee end for the cord, a fork near
    # the foot for the lower hook, the spring drawn at its standing length, and the cord from its upper hook to the heel
    ks = knee_spring()
    (ax, az), t, u, reach, a_t = spring_line()
    d, cd, r = SPRING["wire_mm"], SPRING["cord_mm"], SPRING["cam_radius_mm"]
    a_end = cord_leaves(RANGE["knee"][0])                               # as far round the heel as the cord ever lies, knee folded
    root, lip = r - cd / 2, r + CAM_LIP
    heel = D.prism_y(ring_sector(10.0, lip, a_t - 6.0, a_end + 6.0, 64), -8.0, 8.0) - D.prism_y(ring_sector(root, lip + 1.0, a_t - 8.0, a_end + 8.0, 64), -cd / 2 - 0.3, cd / 2 + 0.3)
    on_heel = D.prism_y(ring_sector(root, root + cd, a_t, a_end, 64), -cd / 2, cd / 2)
    place = D.trans([ax, 0.0, az]) @ D.rot_y(math.atan2(u[0], u[1]))
    body0 = SPRING["outside_mm"] - 2 * d - SPRING_PIN_R                # where the coils start, from the lower pin
    half = SPRING["outside_mm"] / 2
    fork = (D.prism_y(D.hull(c(-4.0, az - 2.0, 7.0), c(-4.0, az + 24.0, 7.0), c(ax, az, 9.0)), -8.0, 8.0)
            - D.prism_y(D.hull(c(ax, az - 2.0, half + 1.0), c(ax + u[0] * 30.0, az + u[1] * 30.0, half + 1.0)), -d / 2 - 1.0, d / 2 + 1.0)       # a slot for the hook
            - D.tf(Manifold.cylinder(60.0, half + 1.5, circular_segments=32).translate([0.0, 0.0, body0 - 1.5]), place))                       # and room for the coils
    screw_hole = D.cyl_y(SPRING_PIN_R + 0.1, -9.0, 9.0, ax, az, 24)
    at_rest, folded = ks["length_mm"]["standing"], ks["length_mm"]["folded"]
    hook = at_rest - SPRING_PIN_R                                      # the inside of the upper hook, from the lower pin
    cord = Manifold.cylinder(reach - hook, cd / 2, circular_segments=16).translate([0.0, 0.0, hook])
    sweep = Manifold.cylinder(folded - SPRING_PIN_R + d - body0, half, circular_segments=32).translate([0.0, 0.0, body0])
    return dict(calf_beam=(beam + boss + core + heel + fork - screw_hole - D.cyl_y(5.1, -9.0, 9.0, 0, 0, 32) - D.cyl_y(BUSH_R, bush_y[0] - 1.0, bush_y[1], 0, -R_CRANK, 32),
                           "printed", "legs"),
                knee_spring=(D.tf(coil_spring(at_rest), place), "spring", "knee"),
                spring_cord=(D.tf(cord, place) + on_heel, "rope", "knee"),
                spring_pin=(D.cyl_y(SPRING_PIN_R, -8.0, 8.0, ax, az, 24), "steel", "knee"),
                spring_reach=(D.tf(sweep, place), "sweep", "knee"),           # everywhere the spring is over the knee's travel: checked, not exported, no mass
                rod_bush=(ring_y(ROD_PIN_R, BUSH_R, bush_y[0], bush_y[1], 0, -R_CRANK), "steel", "knee"),
                rod_pin=(D.cyl_y(ROD_PIN_R, ys(V_ROD)[0] - 0.5, bush_y[1], 0, -R_CRANK, 24), "bearing", "knee"),
                foot=(foot, "silicone", "legs"))


# ================================================================== the body
def body_parts():
    """The frame every leg bolts to, in body axes: name -> (solid, kind)."""
    my, mz = M_YZ
    bosses = [c(s * YA, ZA, R_BOSS) for s in (1, -1)]
    posts = [c(s * POST[0], POST[1], 7.0) for s in (1, -1)]
    parts = {}
    for name, band, r_mount, hole in (("core_wall", XC_WALL, R_MOTOR + 2.0, 8.0), ("core_brace", XC_BRACE, R_PBO + 6.5, R_PBO)):
        outline = D.hull(*bosses, *posts, *[c(s * (YA + my), ZA + mz, r_mount) for s in (1, -1)])
        outline = outline.difference(sbox(-10.0, 30.0, 10.0, POST[1] - 10.0)).difference(sbox(-70.0, 0.0, 70.0, 30.0))        # windows for cables
        holes = [(R_BRG, s * YA, ZA) for s in (1, -1)] + [(hole, s * (YA + my), ZA + mz) for s in (1, -1)]
        parts[name] = (plate_x(outline, band, holes) + plate_x(outline, (-band[1], -band[0]), holes), "frame")
    parts["core_ties"] = (D.union([D.cyl_x(4.0, -XC_BRACE[1], XC_BRACE[1], s * POST[0], POST[1], 24) for s in (1, -1)]), "aluminium")
    # the core's skin: top and sides, stepping out up high where the abduction sectors swing
    y_lo, y_hi = YA + R_BOSS, YA + R_BOSS + 15.0
    outer = Polygon([(y_hi, DECK_Z[0]), (y_hi, SKIN_STEP), (y_lo, SKIN_STEP), (y_lo, -8.0), (-y_lo, -8.0), (-y_lo, SKIN_STEP), (-y_hi, SKIN_STEP), (-y_hi, DECK_Z[0])])
    x_skin = XC_BRACE[0] - 0.5
    skin = D.prism_x(outer.difference(outer.buffer(-1.6, join_style=2)), -x_skin, x_skin) - box(-x_skin - 1, x_skin + 1, -y_lo + 1.6, y_lo - 1.6, -10.0, -6.0)
    parts["core_skin"] = (skin, "skin")
    parts["deck"] = (box(-60.0, 60.0, -60.0, 60.0, *DECK_Z), "frame")
    bx, by, bz = (v / 2 for v in BATTERY["size"])
    cz = BATTERY["centre"][2]
    parts["battery_tray"] = (hollow(-bx - 2.0, bx + 2.0, -by - 2.0, by + 2.0, cz - bz - 2.0, -8.0, 2.0, ["z1"]), "skin")
    for name, s in (("bay_front", 1), ("bay_rear", -1)):
        x0, x1 = sorted((s * XC_BRACE[1], s * X_ENDP[0]))
        parts[name] = (hollow(x0, x1, -BAY["half"], BAY["half"], BAY["z0"], BAY["z1"], BAY["t"], ["x0", "x1"]), "frame")       # closed all round: open on top it has no stiffness in twist
        crown = lambda x, y: BACK["edge"] + hump(abs(x) - X_HIP) + BACK["crown"] * (1.0 - (y / BACK["half"]) ** 2)        # noqa: E731
        back = sheet(np.linspace(x0, x1, 41), np.linspace(-BACK["half"], BACK["half"], 21), crown, BACK["t"])
        if s > 0:                                                      # the arm's plinth comes up through the back
            back = back - box(ARM_SEAT["x"][0] - 0.5, x1 + 1.0, -ARM_SEAT["half"] - 0.5, ARM_SEAT["half"] + 0.5, BAY["z1"] - 10.0, ARM_SEAT["top"] + 10.0)
        parts[name.replace("bay", "back")] = (back, "shell")
    parts["arm_plinth"] = (hollow(*ARM_SEAT["x"], -ARM_SEAT["half"], ARM_SEAT["half"], BAY["z1"], ARM_SEAT["top"], 6.0, ["z0"]), "frame")     # a tub upside down: 6 mm top for the arm's four screws, 6 mm walls down to the beam and the plate
    end = D.hull(*bosses, c(0, BAY["z1"] - 10.0, 10.0), c(0, 16.0, 10.0))
    holes = [(R_BRG, s * YA, ZA) for s in (1, -1)]
    parts["end_plates"] = (plate_x(end, X_ENDP, holes) + plate_x(end, (-X_ENDP[1], -X_ENDP[0]), holes), "frame")
    parts.update(head_parts())
    return parts


def pod(inset=0.0):
    """The nose pod's outer form: the rounded slab on the nose plate drawn out to a smaller rounded front."""
    h = HEAD
    return Manifold.batch_hull([rbox(*h["rear"], h["r"], inset), rbox(*h["front"], h["r"], inset)])


def head_parts():
    """The two ends of the body: a rounded nose pod with a dark band the camera looks through and a red band where it
    meets the body, and at the other end a rump cap and a short tail. No eyes, muzzle or ears."""
    h, t = HEAD, HEAD["t"]
    outer = pod().trim_by_plane([1.0, 0.0, 0.0], X0)
    inner = pod(t).trim_by_plane([1.0, 0.0, 0.0], X0 - 1.0)
    v = h["visor"]
    visor = (pod() - pod(t)) ^ box(v[0], v[1] + 5.0, v[2] - 5.0, v[3] + 5.0, v[4], v[5])
    rear = rbox(*h["rear"], h["r"])
    mid = (h["rear"][4] + h["rear"][5]) / 2
    band = rear.translate([0, 0, -mid]).scale([1.0, 1.05, 1.06]).translate([0, 0, mid]) ^ box(X0 + 3.0, X0 + 13.0, -80.0, 80.0, 0.0, 160.0)
    rump_o = rbox(-X0 - 26.0, -X0 + 14.0, -46.0, 46.0, *RUMP, 18.0).trim_by_plane([-1.0, 0.0, 0.0], X0)
    rump_i = rbox(-X0 - 26.0, -X0 + 14.0, -46.0, 46.0, *RUMP, 18.0, t).trim_by_plane([-1.0, 0.0, 0.0], X0 - 1.0)
    tail = chain([(-X0 - 18.0, 0.0, RUMP[1] - 16.0, 11.0), (-X0 - 38.0, 0.0, RUMP[1] + 2.0, 9.0), (-X0 - 50.0, 0.0, TAIL_TOP - 7.0, 7.0)])
    return dict(head=(outer - inner - visor, "shell"), visor=(visor, "visor"), collar=(band - pod(), "collar"),
                rump=(rump_o - rump_i, "shell"), tail=(tail - rump_o, "soft"))


def head_cavity():
    return pod(HEAD["t"]).trim_by_plane([1.0, 0.0, 0.0], X0)


# ================================================================== the dog
class Dog:
    LINKS = ("base", "scapula", "thigh", "crank", "rod", "calf")

    def __init__(self):
        self.plane, self.core_end = carriage()
        self.drive = abduction_drive()
        self.thigh, self.crank, self.rod, self.calf = thigh(), crank(), rod(), calf()
        self.body = {n: [m] for n, (m, kind) in body_parts().items()}
        self.body_kind = {n: kind for n, (m, kind) in body_parts().items()}
        self.body_bb = {n: [m.bounding_box() for m in ms] for n, ms in self.body.items()}
        self._items = {}

    @staticmethod
    def frames(leg, q):
        sx, sy = LEGS[leg]
        q1, q2, q3 = q
        side = np.array([1.0, sy, 1.0])
        T = {"base": np.eye(4)}
        q2, q3 = -fold(leg) * q2, -fold(leg) * q3                                  # a front leg is a rear leg mirrored: it turns the other way
        T["scapula"] = D.trans([sx * COLLAR[0], sy * COLLAR[1], COLLAR[2]]) @ D.rot_x(q1)
        T["thigh"] = T["scapula"] @ D.trans(HIP_OFF * side) @ D.rot_y(q2)
        T["calf"] = T["thigh"] @ D.trans(KNEE_OFF * side) @ D.rot_y(q3)
        T["crank"] = T["thigh"] @ D.trans(CRANK_OFF * side) @ D.rot_y(q3)          # the sector keeps the shank's angle
        T["rod"] = T["crank"] @ D.trans(ROD_OFF * side) @ D.rot_y(-q3)             # the rod stays parallel to the thigh
        return T

    def leg_items(self, leg):
        """Every solid of one leg: name -> (link, solid in the link's frame, kind, joint it belongs to)."""
        if leg in self._items:
            return self._items[leg]
        sx, sy = LEGS[leg]

        def flip(m, x=False):
            if x:
                m = m.mirror([1, 0, 0])
            if sy < 0:
                m = m.mirror([0, 1, 0])
            return m

        items = {}
        for name, (m, kind) in self.drive.items():                     # on the body: drawn for +x, mirrored for the rear
            items[name] = ("base", flip(m.translate([0.0, YA, ZA]).mirror([1, 0, 0]) if sx < 0 else m.translate([0.0, YA, ZA])), kind, "collar")
        for name, (m, kind, tag) in self.plane.items():                # drawn as a rear leg's: the thigh folds towards -x, away from the core
            items[name] = ("scapula", flip(m, x=fold(leg) > 0), kind, tag)
        for name, (m, kind, tag) in self.core_end.items():             # its hubs and abduction sector face the core
            items[name] = ("scapula", flip(m, x=sx < 0), kind, tag)
        for link, parts in (("thigh", self.thigh), ("crank", self.crank), ("rod", self.rod), ("calf", self.calf)):
            for name, (m, kind, tag) in parts.items():
                items[name] = (link, flip(m, x=fold(leg) > 0), kind, tag)
        self._items[leg] = items
        return items

    def link_solids(self, leg):
        """One solid per link, for the sweeps."""
        out = {}
        for name, (link, m, kind, tag) in self.leg_items(leg).items():
            out.setdefault(link, []).append(m)
        return {link: D.union(ms) for link, ms in out.items()}


def clashes(dog, leg, q, solids=None, items=False):
    """Overlaps (mm3) between a leg's links, and between the leg and the body's frame, at joint angles q."""
    T = dog.frames(leg, q)
    found = []
    if items:
        placed = {n: (link, D.tf(m, T[link])) for n, (link, m, k, t) in dog.leg_items(leg).items()}
    else:
        solids = solids or dog.link_solids(leg)
        placed = {link: (link, D.tf(m, T[link])) for link, m in solids.items()}
    names = list(placed)
    bb = {n: placed[n][1].bounding_box() for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if placed[a][0] == placed[b][0] or not D.bb_hit(bb[a], bb[b]):
                continue
            v = D.vol(placed[a][1], placed[b][1])
            if v > D.CUT:
                found.append((a, b, round(v, 1)))
    for n in names:
        for bn, ms in dog.body.items():
            for m, mb in zip(ms, dog.body_bb[bn]):
                if D.bb_hit(bb[n], mb):
                    v = D.vol(placed[n][1], m)
                    if v > D.CUT:
                        found.append((n, bn, round(v, 1)))
    return found


def limits(joint, at):
    """The range of one joint with the others held at `at` (degrees): its own stops and the knee motor's travel."""
    lo, hi = (math.degrees(v) for v in RANGE[joint])
    s_lo, s_hi = (math.degrees(v) for v in SHANK)
    if joint == "hip":
        k = math.degrees(at[2])
        lo, hi = max(lo, s_lo - k), min(hi, s_hi - k)
    elif joint == "knee":
        h = math.degrees(at[1])
        lo, hi = max(lo, s_lo - h), min(hi, s_hi - h)
    return lo, hi


def clear_span(dog, leg, joint, at, step):
    """How far one joint turns each way from the pose `at` before anything touches (degrees)."""
    solids = dog.link_solids(leg)
    k = ("collar", "hip", "knee").index(joint)
    lo, hi = limits(joint, at)
    start = math.degrees(at[k])
    span, first = [], {}
    for sign, end in ((-1, lo), (1, hi)):
        a, reach = start, start
        while True:
            q = list(at)
            q[k] = math.radians(a)
            hit = clashes(dog, leg, q, solids)
            if hit:
                first["down" if sign < 0 else "up"] = dict(at_deg=round(a, 1), between=clashes(dog, leg, q, items=True)[:4])
                break
            reach = a
            if abs(a - end) < 1e-6:
                break
            a = max(a - step, end) if sign < 0 else min(a + step, end)
        span.append(round(reach, 1))
    return dict(clear_deg=span, asked_deg=[round(lo, 1), round(hi, 1)], stops=first)


def checks(dog, quick=False):
    step = 5.0 if quick else 2.5
    rep = {}
    s_lo, s_hi = (math.degrees(v) for v in SHANK)
    for leg in ("FL", "BL"):
        r = {}
        r["standing"] = clashes(dog, leg, STAND, items=True)
        r["crouched"] = clashes(dog, leg, CROUCH, items=True)
        for joint in ("collar", "hip", "knee"):
            r[joint + "_from_standing"] = clear_span(dog, leg, joint, STAND, step)
        r["collar_from_crouch"] = clear_span(dog, leg, "collar", CROUCH, step)
        # every hip and knee angle the two motors can reach together, at three abduction angles
        solids = dog.link_solids(leg)
        d = 15.0 if quick else 7.5
        hs = np.arange(math.degrees(RANGE["hip"][0]), math.degrees(RANGE["hip"][1]) + 0.1, d)
        ks = np.arange(math.degrees(RANGE["knee"][0]), math.degrees(RANGE["knee"][1]) + 0.1, d)
        r["hip_and_knee_grid"] = {}
        for col in (0.0, -30.0, 30.0):
            bad, n = [], 0
            for h in hs:
                for k in ks:
                    if not (s_lo - 1e-6 <= h + k <= s_hi + 1e-6):
                        continue
                    n += 1
                    hit = clashes(dog, leg, (math.radians(col), math.radians(h), math.radians(k)), solids)
                    if hit:
                        bad.append(dict(hip=float(h), knee=float(k), between=sorted({f"{a} / {b}" for a, b, v in hit})))
            r["hip_and_knee_grid"][f"abduction_{col:+.0f}"] = dict(poses=n, touching=bad)
        rep[leg] = r
    return rep


def fit_check(dog):
    """Every carried part as its catalogue box: does it sit inside its housing, and does it touch any drawn solid (the
    body, the abduction drives, the four carriages at -30, 0 and +30 degrees of abduction) or another carried part?"""
    env = dict(core=box(-39.0, 39.0, -97.0, 97.0, -58.0, -8.0) + box(-XC_WALL[0], XC_WALL[0], -70.0, 70.0, -10.0, 36.0),
               bay_front=box(XC_BRACE[1], X_ENDP[0], -BAY["half"] + BAY["t"], BAY["half"] - BAY["t"], BAY["z0"] + BAY["t"], BAY["z1"] - BAY["t"]),
               bay_rear=box(-X_ENDP[0], -XC_BRACE[1], -BAY["half"] + BAY["t"], BAY["half"] - BAY["t"], BAY["z0"] + BAY["t"], BAY["z1"] - BAY["t"]),
               head=head_cavity())
    solids = [(n, ms[0]) for n, ms in dog.body.items()]
    for leg in LEGS:
        for a in (-30.0, 0.0, 30.0):
            T = Dog.frames(leg, (math.radians(a), STAND[1], STAND[2]))
            for n, (link, m, kind, tag) in dog.leg_items(leg).items():
                if link == "base" and a == 0.0 or link == "scapula":
                    solids.append((f"{leg} {n}" + (f" at {a:+.0f}" if link == "scapula" else ""), D.tf(m, T[link])))
    boxes = [(name, box(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2), where, (sx, sy, sz), (cx, cy, cz))
             for name, (sx, sy, sz), (cx, cy, cz), where in FITTED]
    rows = []
    for i, (name, b, where, size, centre) in enumerate(boxes):
        bb = b.bounding_box()
        hits = []
        for n, m in solids:
            if D.bb_hit(bb, m.bounding_box()):
                v = D.vol(b, m)
                if v > D.CUT:
                    hits.append((n, round(v, 1)))
        for other, ob, *_ in boxes[:i] + boxes[i + 1:]:
            v = D.vol(b, ob)
            if v > D.CUT:
                hits.append((other, round(v, 1)))
        inside = round(D.vol(b, env[where]) / b.volume(), 4) if where in env else None
        rows.append(dict(part=name, size_mm=list(size), centre_mm=[round(v, 1) for v in centre], lives_in=where, share_inside_its_housing=inside, touches=hits,
                         fits=bool(not hits and (inside is None or inside > 0.999))))
    return rows


def capstan_check():
    """The rope drive's own arithmetic, joint by joint, from the radii as drawn."""
    rows = {}
    d = ROPE_D
    for n, R, band, margin in (("collar", R_ABD, L_COL, COLLAR_MARGIN), ("hip", R_LEG, L_BAND, ARC_MARGIN), ("knee", R_LEG, L_BAND, ARC_MARGIN)):
        root_l, root_s = 2 * (R - LAND), 2 * (R_PIN - LAND)                    # groove diameters
        ratio = (root_l + d) / (root_s + d)
        turns = ratio * TRAVEL[n] / 360.0
        need = J[n]["rim_band_mm"]                                             # on the rim: every rope's turns held, its walk over the travel, its groove's width, and what its two grooves are set aside
        rim = band - 1.0                                                       # the sector's rim is 0.5 mm narrower than the band at each side
        past = margin - J[n]["rope_leaves_the_drums_deg"]                      # rim still under the rope on the short side at the end of travel
        rows[n] = dict(ratio_on_the_rope_centre_line=round(ratio, 3), ratio_if_rope_ignored=round(root_l / root_s, 3), sector_travel_deg=TRAVEL[n],
                       ropes_side_by_side=ROPES[n], groove_pitch_mm=PITCH_OF[n], print_between_turns_mm=J[n]["print_between_turns_mm"],
                       rope_pull_on_the_drum_N=J[n]["rope_pull_on_the_drum_N"], turns_held_on_motor_drum=J[n]["turns_held_on_motor_drum"],
                       motor_turns_over_travel=round(turns, 2), drum_length_needed_mm=need, band_drawn_mm=rim, drum_fits=bool(need <= rim),
                       band_to_spare_mm=round(rim - need, 1), band_on_the_motor_drum_mm=J[n]["rope_band_mm"],
                       groove_slant_deg=J[n]["groove_slant_deg"], rim_groove_set_aside_mm=J[n]["rim_groove_set_aside_mm"], fleet_angle_deg=J[n]["fleet_angle_deg"],
                       sector_arc_deg=TRAVEL[n] + 2 * margin, rim_beyond_travel_each_end_mm=round(math.radians(margin) * R, 1),
                       rope_leaves_the_rim_deg_from_line_of_centres=J[n]["rope_leaves_the_drums_deg"],
                       rim_under_the_rope_at_end_of_travel_deg=round(past, 2), rim_under_the_rope_at_end_of_travel_mm=round(math.radians(past) * R, 1),
                       rope_stays_on_the_rim=bool(past > 0), tensioner_mm=TENSIONER[0],
                       anchors_fit=bool(past > 0), rope_outer_radius_mm=R + ROPE_OUT,
                       clear_of_the_carriage_skin_mm=None if n == "collar" else round(R_SHROUD - R - ROPE_OUT, 1),
                       centre_distance_mm=J[n]["centre_distance_mm"], gap_between_rope_on_the_two_drums_mm=round(J[n]["centre_distance_mm"] - R - R_PIN - 2 * ROPE_OUT, 1),
                       rope_tight_side_N=J[n]["tight_side_N"], preload_N=J[n]["preload_N"], rope_strength_over_load=J[n]["strength_over_load"],
                       share_of_the_makers_work_load=J[n]["share_of_the_makers_work_load"])
    reach = HIP_STANDING + ZA
    out = math.radians(30.0)
    rows["side_step"] = dict(abduction_deg=[-30, 30], foot_swings_sideways_mm=round(reach * math.sin(out)), foot_outboard_of_the_abduction_axis_mm=round(Y_OUT - V_SHANK - YA, 1),
                             note="the foot stands this far outboard of the abduction axis, so the abduction motor holds the leg's load times that arm when the floor's friction does not")
    return rows


# ================================================================== masses
DENS = dict(printed=D.DENSITY_PLA * D.FILL_LEG, frame=D.DENSITY_PLA * D.FILL_LEG, skin=D.DENSITY_PLA, sector=D.DENSITY_PLA * D.FILL_LEG,
            drum=D.DENSITY_PLA, cover=D.DENSITY_PLA, aluminium=D.DENSITY_AL, silicone=D.DENSITY_SILICONE, bearing=D.DENSITY_STEEL * 0.7,
            steel=D.DENSITY_STEEL, spring=D.DENSITY_STEEL, shell=D.DENSITY_PLA, visor=D.DENSITY_PLA, collar=D.DENSITY_PLA, soft=1.21e-3 * 0.5, rope=0.97e-3)      # soft: TPU at half fill
PRINTED = ("printed", "frame", "skin", "sector", "drum", "cover", "shell", "visor", "collar", "soft")
LUMP = dict(motor=MOTOR["mass"], board=CS.BOARD["mass"])          # g, spread over the drawn solid
HARDWARE = 22.0                                                      # g per joint: screws and inserts (the tensioners and the rope are drawn now)
# what the body carries that is not drawn (kg, CHASE's budget lines), and where: battery under the core, the computer
# and the head's electronics in the front bay, wiring along the spine
CARRIED = dict(battery=(0.8, BATTERY["centre"]), electronics=(1.0, (X_HIP * 0.6, 0.0, 60.0)), wiring=(0.5, (0.0, 0.0, 60.0)))


def mass_of(m, kind):
    if kind in LUMP:
        v, cm, i = D.props(m, 1.0)
        k = LUMP[kind] / v
        return v * k, cm, i * k
    return D.props(m, DENS[kind])


def link_masses(dog, leg="FL"):
    per, table, joints = {}, [], {}
    items = dog.leg_items(leg)
    for name, (link, m, kind, tag) in items.items():
        if kind == "sweep":
            continue
        mass, cm, i = mass_of(m, kind)
        per.setdefault(link, []).append((mass, cm, i))
        table.append(dict(link=link, part=name, kind=kind, joint=tag, mass_g=round(mass, 1)))
        joints[tag] = joints.get(tag, 0.0) + mass
    for joint, link, name in (("collar", "base", "abd_motor"), ("hip", "scapula", "hip_motor"), ("knee", "scapula", "knee_motor")):
        cm = D.props(items[name][1], 1.0)[1]
        per[link].append((HARDWARE, cm, np.zeros((3, 3))))
        table.append(dict(link=link, part=f"{joint} joint: screws, inserts, tensioners, rope (allowance)", kind="allowance", joint=joint, mass_g=HARDWARE))
        joints[joint] += HARDWARE
    links = {}
    for link, parts in per.items():
        m, cm, i = D.combine(parts)
        links[link] = dict(mass_kg=round(m / 1000.0, 4), com_m=[round(float(v) / 1000.0, 5) for v in cm],
                           inertia_kgm2=[[round(float(v) * 1e-9, 7) for v in row] for row in i])
    return links, table, {k: round(v) for k, v in joints.items()}


def body_mass(dog):
    parts, table = [], []
    for name, ms in dog.body.items():
        mass, cm, i = mass_of(ms[0], dog.body_kind[name])
        parts.append((mass, cm, i))
        table.append(dict(part=name, kind=dog.body_kind[name], mass_g=round(mass, 1)))
    for name, (kg, at) in CARRIED.items():
        parts.append((kg * 1000.0, np.array(at, float), np.zeros((3, 3))))
        table.append(dict(part=name + " (carried, not drawn)", kind="carried", mass_g=kg * 1000.0))
    m, cm, i = D.combine(parts)
    return dict(mass_kg=round(m / 1000.0, 4), com_m=[round(float(v) / 1000.0, 5) for v in cm],
                inertia_kgm2=[[round(float(v) * 1e-9, 7) for v in row] for row in i]), table


SAND, CHARCOAL, RED = "#E3C28F", "#2B2E33", "#C8102E"       # three colours and no more: coat, structure and mechanism, what is meant to be noticed
COLOUR = dict(printed=CHARCOAL, frame=CHARCOAL, skin=SAND, sector=CHARCOAL, drum=CHARCOAL, motor=CHARCOAL, cover=RED, board=CHARCOAL,
              aluminium=CHARCOAL, bearing=CHARCOAL, silicone=CHARCOAL, shell=SAND, visor=CHARCOAL, collar=RED, soft=CHARCOAL, rope=SAND, steel=CHARCOAL, spring=CHARCOAL)


def export(dog, report):
    os.makedirs(os.path.join(OUT, "assembly"), exist_ok=True)
    os.makedirs(SIM, exist_ok=True)
    for folder in (SIM, os.path.join(OUT, "assembly")):
        for old in os.listdir(folder):
            if old.endswith(".stl"):
                os.remove(os.path.join(folder, old))
    geoms, written = [], {}

    def write(fname, solid):
        if fname not in written:
            t = D.to_tm(solid)
            t.apply_scale(0.001)
            t.export(os.path.join(SIM, fname + ".stl"))
            written[fname] = len(t.faces)

    groups = {}
    for name, ms in dog.body.items():
        groups.setdefault(dog.body_kind[name], []).append(ms[0])
    for kind, ms in groups.items():
        write(f"body_{kind}", D.union(ms))
        geoms.append(dict(leg=None, link="base", kind=kind, mesh=f"body_{kind}"))
    for leg in LEGS:
        sy = LEGS[leg][1]
        groups = {}
        for name, (link, m, kind, tag) in dog.leg_items(leg).items():
            if kind != "sweep":
                groups.setdefault((link, kind), []).append(m)
        for (link, kind), ms in groups.items():
            fname = f"{link}_{kind}_{leg}"
            write(fname, D.union(ms))
            geoms.append(dict(leg=leg, link=link, kind=kind, mesh=fname))
    # the standing dog in millimetres, feet on z = 0
    low = min(float((Dog.frames(leg, STAND)["calf"] @ np.append(FOOT, 1.0))[2]) for leg in LEGS) - FOOT_R
    groups, manifest = {}, []
    for name, ms in dog.body.items():
        groups.setdefault(dog.body_kind[name], []).append(ms[0])
    for leg in LEGS:
        T = Dog.frames(leg, STAND)
        for name, (link, m, kind, tag) in dog.leg_items(leg).items():
            if kind != "sweep":
                groups.setdefault(kind, []).append(D.tf(m, T[link]))
    for kind, ms in groups.items():
        t = D.to_tm(D.union(ms))
        t.apply_translation([0, 0, -low])
        t.export(os.path.join(OUT, "assembly", f"dog_{kind}.stl"))
        manifest.append(dict(name=f"dog_{kind}", file=f"assembly/dog_{kind}.stl", color=COLOUR[kind]))
    json.dump(manifest, open(os.path.join(OUT, "assembly", "manifest.json"), "w"), indent=1)
    report["sim_meshes"] = dict(folder=os.path.relpath(SIM, ROOT).replace("\\", "/"), files=written, geoms=geoms)
    return report


def envelope(dog):
    pts = []
    for leg in LEGS:
        T = Dog.frames(leg, STAND)
        for name, (link, m, kind, tag) in dog.leg_items(leg).items():
            b = D.tf(m, T[link]).bounding_box()
            pts += [b[:3], b[3:]]
    body = []
    for ms in dog.body.values():
        b = ms[0].bounding_box()
        pts += [b[:3], b[3:]]
        body += [b[:3], b[3:]]
    for leg in LEGS:                                   # the body with its carriages, without the links below
        for name, (link, m, kind, tag) in dog.leg_items(leg).items():
            if link in ("base", "scapula"):
                b = D.tf(m, Dog.frames(leg, STAND)[link]).bounding_box()
                body += [b[:3], b[3:]]
    p, b = np.array(pts), np.array(body)
    return ([round(float(v), 1) for v in p.min(0)], [round(float(v), 1) for v in p.max(0)],
            [round(float(v), 1) for v in b.max(0) - b.min(0)])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse range sweeps")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    a = ap.parse_args()
    dog = Dog()
    links, table = {}, None
    for leg in LEGS:
        links[leg], t, joints = link_masses(dog, leg)
        table = table or t
    body, body_table = body_mass(dog)
    lo, hi, body_box = envelope(dog)
    leg_kg = sum(links["FL"][k]["mass_kg"] for k in Dog.LINKS)
    printed_leg = sum(r["mass_g"] for r in table if r["kind"] in PRINTED)
    printed_body = sum(r["mass_g"] for r in body_table if r["kind"] in PRINTED)
    hb = CS.BOARD
    report = dict(
        what="CHASE, the capstan (rope) drive dog: rewound TYI 5008, 1 mm DM20 rope (two side by side on abduction), 21:1 hip and knee drums, 12:1 abduction, a helper spring at each knee; geometry, clearances, fit and masses as drawn; nothing built or loaded",
        drive=dict(motor=MOTOR, rope=ROPE, rope_rejected=ROPE_REJECTED, rope_to_buy_m=round(4 * sum(J[n]["rope_length_mm"] for n in J) / 1000.0, 1), motor_drum_groove_mm=round(SMALL_ROOT, 2), groove_pitch_mm=PITCH_OF, ropes_side_by_side=ROPES, driver="MKS XDrive Mini behind every motor"),
        placement_reference="Aaed Musa's CARA, https://www.aaedmusa.com/projects/cara: leg motors in a carriage, abduction motors in a core. Leg, ratios, plates and body are not CARA's.",
        joints={n: dict(ratio=J[n]["ratio"], large_drum_groove_radius_mm=J[n]["large_drum_radius_mm"], centre_distance_mm=J[n]["centre_distance_mm"],
                        peak_Nm=J[n]["output_peak_torque_Nm"], no_load_speed_rad_s=J[n]["output_no_load_speed_rad_s"], motor_drum_length_mm=J[n]["motor_drum_length_mm"],
                        sector_travel_deg=TRAVEL[n], mass_as_drawn_g=joints[n]) for n in J},
        layout=dict(collar=COLLAR.tolist(), hip_from_collar=HIP_OFF.tolist(), knee_from_hip=KNEE_OFF.tolist(), foot_from_knee=FOOT.tolist(), foot_radius=FOOT_R,
                    crank_from_thigh=CRANK_OFF.tolist(), rod_from_crank=ROD_OFF.tolist(), crank_radius_mm=R_CRANK,
                    thigh_mm=L_THIGH, calf_mm=L_CALF, wheelbase_mm=2 * X_HIP, track_mm=2 * (Y_OUT - V_SHANK),
                    stand=[round(v, 4) for v in STAND], crouch=[round(v, 4) for v in CROUCH], hip_height_standing_mm=HIP_STANDING, hip_height_walking_mm=HIP_WALKING,
                    hip_height_crouched_mm=HIP_CROUCHED, range_rad=RANGE, shank_range_rad=list(SHANK),
                    carriage=dict(width_mm=V_COVER[1], length_mm=2 * X_CEND[1], motors_from_hip_axis_mm=C_LEG, lid_mm=LID["z"], axis_from_outer_face_mm=V_AXIS, abduction_axis_above_hip_axis_mm=ZA,
                                  outer_face_from_centre_line_mm=Y_OUT),
                    core_length_mm=2 * XC_BRACE[1], core_skin=dict(step_mm=SKIN_STEP, half_width_mm=YA + R_BOSS + 15.0, lower_half_width_mm=YA + R_BOSS), body_box_mm=body_box, deck_top_mm=DECK_Z[1], arm_seat=dict(x_mm=ARM_X, top_mm=ARM_SEAT["top"], from_mm=ARM_SEAT["x"][0], to_mm=ARM_SEAT["x"][1], half_mm=ARM_SEAT["half"], stands_on_mm=BAY["z1"]), bay=BAY, belly_below_hip_axis_mm=R_SHROUD,
                    nose_front_mm=HEAD["box"][1], head=HEAD, back=BACK, hump_mm=HUMP, tail_top_mm=TAIL_TOP, end_plate_mm=X0, battery=BATTERY, computer=COMPUTER, board_mm=[hb["length"], hb["width"], hb["height"]]),
        envelope_standing_mm=dict(low=lo, high=hi, length=round(hi[0] - lo[0], 1), width=round(hi[1] - lo[1], 1)),
        links=links, body=body, mass_table_front_left=table, mass_table_body=body_table,
        one_leg_with_its_three_joints_kg=round(leg_kg, 3), printed_g=dict(one_leg=round(printed_leg), body=round(printed_body)),
        carried_not_drawn_kg={k: v[0] for k, v in CARRIED.items()},
        capstan_check=capstan_check(), fit_check=fit_check(dog), knee_spring=knee_spring(),
    )
    ks = report["knee_spring"]
    print(f"knee spring: {ks['wire_mm']} mm wire, {ks['outside_mm']} mm outside, {ks['active_coils']} coils, {ks['rate_N_per_mm']} N/mm, {ks['initial_tension_N']} N wound in, "
          f"{ks['free_length_inside_hooks_mm']} mm free, over a {ks['cam_radius_mm']} mm heel")
    for n in ks["knee_deg"]:
        print(f"   knee {ks['knee_deg'][n]:7.1f} deg ({n:9s}): {ks['length_mm'][n]:6.1f} mm long, pulls {ks['pull_N'][n]:6.1f} N, {ks['torque_Nm'][n]:5.2f} N.m at the knee")
    print(f"   stress folded {ks['stress_folded_MPa']} of {ks['stress_allowed_MPa']:.0f} MPa, {ks['energy_stored_folded_J']} J stored, wire {ks['wire_mass_g']} g, "
          f"cord {ks['cord_strength_over_pull_folded']} times its pull; in the twin {ks['knee_joint']}")
    for n, r in report["capstan_check"].items():
        if n != "side_step":
            print(f"capstan {n:6s} ratio {r['ratio_on_the_rope_centre_line']} (ignoring the rope {r['ratio_if_rope_ignored']}), {r['motor_turns_over_travel']} motor turns, "
                  f"rope band {r['drum_length_needed_mm']} of {r['band_drawn_mm']} mm of rim {'fits' if r['drum_fits'] else 'DOES NOT FIT'}, fleet angle {r['fleet_angle_deg']} deg, "
                  f"rim past the rope at the end of travel {r['rim_under_the_rope_at_end_of_travel_mm']} mm {'ok' if r['anchors_fit'] else 'ROPE RUNS OFF THE RIM'}, "
                  f"rope to skin {r['clear_of_the_carriage_skin_mm']} mm, between drums {r['gap_between_rope_on_the_two_drums_mm']} mm")
    print("side step:", report["capstan_check"]["side_step"])
    for r in report["fit_check"]:
        print(f"fit  {r['part']:42s} in {r['lives_in']:10s} inside {r['share_inside_its_housing']}  {'fits' if r['fits'] else 'DOES NOT FIT ' + str(r['touches'][:3])}")
    print(f"joints as drawn (g): {joints}")
    print(f"one leg with its three joints: {leg_kg:.3f} kg")
    for k in Dog.LINKS:
        print(f"  {k:8s} {links['FL'][k]['mass_kg']:.3f} kg")
    print(f"body frame and what it carries: {body['mass_kg']:.3f} kg, of which printed {printed_body:.0f} g;   printed per leg {printed_leg:.0f} g")
    for r in body_table:
        print(f"     {r['part']:34s} {r['mass_g']:7.1f} g")
    print(f"standing envelope: {report['envelope_standing_mm']['length']} long, {report['envelope_standing_mm']['width']} wide; body box {body_box}")
    if not a.no_checks:
        rep = checks(dog, a.quick)
        report["checks"] = rep
        for leg, r in rep.items():
            print(f"{leg}: standing {r['standing'] or 'clear'}; crouched {r['crouched'] or 'clear'}")
            for j in ("collar", "hip", "knee"):
                s = r[j + "_from_standing"]
                print(f"   {j:6s} clear {s['clear_deg']} of {s['asked_deg']} deg   {s['stops'] or ''}")
            s = r["collar_from_crouch"]
            print(f"   collar, crouched: clear {s['clear_deg']}   {s['stops'] or ''}")
            for col, g in r["hip_and_knee_grid"].items():
                print(f"   hip x knee grid, {col}: {len(g['touching'])} of {g['poses']} poses touch")
                for b in g["touching"][:8]:
                    print("      ", b)
    if not a.no_export:
        report = export(dog, report)
    os.makedirs(OUT, exist_ok=True)
    if KNEES_BACK:
        report["knees"] = "back"
        report["what"] = "All four knees point back (front legs drawn as copies of the rear legs). " + report["what"]
    json.dump(report, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("wrote", os.path.relpath(os.path.join(OUT, "summary.json"), ROOT))


if __name__ == "__main__":
    main()
