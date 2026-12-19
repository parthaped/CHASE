"""The room the demonstrations run in: floor, two walls, a shelf table (A), a coffee table (B), a sofa,
a standing person (static mannequin) and a small bottle that the arm picks up by friction.

World frame: x to the right of the establishing shot, y away from the camera, z up. Metres.
"""
import mujoco
import numpy as np

import chase_model as cm

BOX, CYL, SPH, CAP, ELL = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                           mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)
WORLD = cm.C_GEN | cm.C_HULL          # collides with legs, arm, objects and the body hull

# layout
START = (0.0, 0.0)
TABLE_A = dict(centre=(2.05, 0.49), size=(0.60, 0.40), height=0.60)     # side table, near edge at y = 0.29
TABLE_B = dict(centre=(4.45, -1.49), size=(0.80, 0.44), height=0.60)    # side table by the sofa, near edge at y = -1.27
# The arm stands at the front of the back, so the robot walks up to a table nose first and stops with its nose 0.10 m
# short of the edge (the nose is 0.544 m ahead of the middle of the body, the arm's pan axis 0.413 m). The bottle
# stands, and is set down, 0.09 m in from the edge: 0.32 m from the pan axis, where a level gripper reaches well.
STAND_A, YAW_A = (2.05, -0.354), np.pi / 2      # where the robot stands to pick: nose to table A
STAND_B, YAW_B = (4.45, -0.626), -np.pi / 2     # where it stands to place: nose to table B
TO_A = [(1.45, -0.75), (2.05, -0.90)]           # the way to each, ending on a straight run at the table
TO_B = [(3.20, -0.25), (4.40, -0.08)]
PLACE_B = (4.45, -1.36)       # where the bottle is set down
BOTTLE_R, BOTTLE_H, BOTTLE_MASS = 0.020, 0.090, 0.080
BOTTLE_START = (2.05, 0.38)
PERSON = dict(pos=(5.55, -0.55), yaw=np.pi, height=1.70, name="Partha")
ROOM = dict(x0=-1.6, x1=6.4, y0=-5.4, y1=1.6, wall_h=2.5)

COL = {
    "floor_a": (0.74, 0.66, 0.55), "floor_b": (0.70, 0.62, 0.51), "wall": (0.90, 0.89, 0.86, 1), "skirting": (0.97, 0.97, 0.96, 1),
    "wood": (0.55, 0.38, 0.24, 1), "wood_dark": (0.33, 0.23, 0.16, 1), "sofa": (0.32, 0.40, 0.47, 1), "cushion": (0.38, 0.47, 0.55, 1),
    "rug": (0.80, 0.78, 0.72, 1), "bottle": (0.95, 0.55, 0.10, 1), "cap": (0.97, 0.97, 0.97, 1), "label": (0.98, 0.98, 0.95, 1),
    "skin": (0.80, 0.62, 0.50, 1), "shirt": (0.20, 0.35, 0.55, 1), "trousers": (0.18, 0.19, 0.22, 1), "shoe": (0.08, 0.08, 0.09, 1),
    "plant": (0.20, 0.45, 0.25, 1), "pot": (0.75, 0.72, 0.68, 1), "door": (0.93, 0.92, 0.89, 1), "handle": (0.55, 0.56, 0.58, 1),
}


def _mat(spec, name, rgba, specular=0.1, shininess=0.1, reflectance=0.0):
    m = spec.add_material(name="sc_" + name, rgba=list(rgba))
    m.specular, m.shininess, m.reflectance = specular, shininess, reflectance


def _static(body, name, gtype, size, pos, mat, quat=None, collide=True):
    g = body.add_geom(name=name, type=gtype, size=list(size), pos=list(pos), material="sc_" + mat,
                      contype=WORLD if collide else 0, conaffinity=WORLD if collide else 0)
    if quat is not None:
        g.quat = list(quat)
    return g


def _table(wb, name, centre, size, height, top_mat="wood", leg_mat="wood_dark", top_t=0.03, near=0, set_back=0.16):
    """A table on four legs. near = -1 or +1: the side (in y) the robot stands at; the two legs on that side are set
    back by `set_back` from the edge, so the robot's hip actuators (0.59 m across, top 0.54 m above the floor) pass
    under the overhanging top."""
    cx, cy = centre
    sx, sy = size
    top = _static(wb, name + "_top", BOX, (sx / 2, sy / 2, top_t / 2), (cx, cy, height - top_t / 2), top_mat)
    top.friction = [0.8, 0.02, 0.001]
    top.solref, top.solimp = cm.GRIP_SOLREF, cm.GRIP_SOLIMP
    for i, (dx, dy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        inset = set_back if dy == near else 0.04
        _static(wb, f"{name}_leg{i}", BOX, (0.02, 0.02, (height - top_t) / 2),
                (cx + dx * (sx / 2 - 0.04), cy + dy * (sy / 2 - inset), (height - top_t) / 2), leg_mat)


def _person(wb, spec, name, pos, yaw, height):
    """A static mannequin with human proportions. It stands on the floor; nothing in it moves."""
    b = wb.add_body(name=name, pos=[pos[0], pos[1], 0.0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    h = height
    hip, shoulder, head_c = 0.53 * h, 0.82 * h, 0.935 * h

    def part(n, gtype, size, p, mat, quat=None, fromto=None):
        g = b.add_geom(name=f"{name}_{n}", type=gtype, material="sc_" + mat, contype=WORLD, conaffinity=WORLD)
        if fromto is not None:
            g.fromto = list(fromto)
            g.size = [size, 0, 0]
        else:
            g.size, g.pos = (list(size) + [0, 0, 0])[:3], list(p)
        if quat is not None:
            g.quat = list(quat)

    for s in (-1, 1):
        part(f"shoe{s}", BOX, (0.12, 0.045, 0.035), (0.03, s * 0.10, 0.035), None or "shoe")
        part(f"shin{s}", CAP, 0.045, None, "trousers", fromto=(0, s * 0.10, 0.09, 0, s * 0.10, 0.27 * h))
        part(f"thigh{s}", CAP, 0.065, None, "trousers", fromto=(0, s * 0.10, 0.29 * h, 0, s * 0.09, hip - 0.04))
        part(f"upper_arm{s}", CAP, 0.042, None, "shirt", fromto=(0, s * 0.20, shoulder - 0.03, 0.01, s * 0.225, shoulder - 0.30))
        part(f"forearm{s}", CAP, 0.035, None, "skin", fromto=(0.01, s * 0.225, shoulder - 0.32, 0.05, s * 0.225, shoulder - 0.56))
        part(f"hand{s}", ELL, (0.045, 0.02, 0.05), (0.06, s * 0.225, shoulder - 0.63), "skin")
    part("pelvis", ELL, (0.11, 0.17, 0.10), (0, 0, hip + 0.03), "trousers")
    part("torso", ELL, (0.115, 0.185, 0.29), (0, 0, hip + 0.30), "shirt")
    part("shoulders", CAP, 0.065, None, "shirt", fromto=(0, -0.15, shoulder - 0.02, 0, 0.15, shoulder - 0.02))
    part("neck", CYL, (0.05, 0.05), (0, 0, shoulder + 0.07), "skin")
    part("head", ELL, (0.095, 0.078, 0.115), (0.01, 0, head_c), "skin")
    part("hair", ELL, (0.097, 0.081, 0.085), (-0.012, 0, head_c + 0.04), "trousers")
    s = b.add_site(name=name + "_face", pos=[0.09, 0, head_c - 0.005], size=[0.01, 0.01, 0.01], rgba=[0, 0, 0, 0])
    return b


def add_room(spec, bottle=True, person=True, furniture=True):
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.36, 0.36, 0.36]
    spec.visual.headlight.diffuse = [0.16, 0.16, 0.16]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 60
    spec.stat.extent = 6.0
    spec.stat.center = [2.5, -0.5, 0.5]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0.93, 0.93, 0.92], rgb2=[0.93, 0.93, 0.92], width=64, height=384)
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=list(COL["floor_a"]), rgb2=list(COL["floor_b"]), mark=mujoco.mjtMark.mjMARK_EDGE,
                     markrgb=[0.60, 0.52, 0.42], width=512, height=512)
    fm = spec.add_material(name="sc_floor", texrepeat=[1.0, 1.0], texuniform=True)
    fm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    fm.reflectance, fm.specular, fm.shininess = 0.06, 0.15, 0.2
    for k, v in COL.items():
        if not k.startswith("floor"):
            _mat(spec, k, v, specular=0.35 if k in ("handle", "bottle") else 0.08, shininess=0.5 if k in ("handle", "bottle") else 0.1)
    wb = spec.worldbody
    f = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="sc_floor",
                    contype=WORLD, conaffinity=WORLD)
    f.friction = [1.0, 0.02, 0.001]
    f.solref, f.solimp = cm.GROUND_SOLREF, cm.GROUND_SOLIMP
    R = ROOM
    cx, cy = (R["x0"] + R["x1"]) / 2, (R["y0"] + R["y1"]) / 2
    hx, hy, hh = (R["x1"] - R["x0"]) / 2, (R["y1"] - R["y0"]) / 2, R["wall_h"] / 2
    _static(wb, "wall_back", BOX, (hx + 0.05, 0.05, hh), (cx, R["y1"] + 0.05, hh), "wall")
    _static(wb, "wall_right", BOX, (0.05, hy + 0.05, hh), (R["x1"] + 0.05, cy, hh), "wall")
    _static(wb, "wall_left", BOX, (0.05, hy + 0.05, hh), (R["x0"] - 0.05, cy, hh), "wall")
    _static(wb, "wall_front", BOX, (hx + 0.05, 0.05, hh), (cx, R["y0"] - 0.05, hh), "wall")
    _static(wb, "skirt_front", BOX, (hx, 0.008, 0.045), (cx, R["y0"] + 0.008, 0.045), "skirting", collide=False)
    _static(wb, "skirt_back", BOX, (hx, 0.008, 0.045), (cx, R["y1"] - 0.008, 0.045), "skirting", collide=False)
    _static(wb, "skirt_right", BOX, (0.008, hy, 0.045), (R["x1"] - 0.008, cy, 0.045), "skirting", collide=False)
    _static(wb, "skirt_left", BOX, (0.008, hy, 0.045), (R["x0"] + 0.008, cy, 0.045), "skirting", collide=False)
    # a closed interior door with a lever handle on the back wall (the stretch capability; not operated here)
    _static(wb, "door_leaf", BOX, (0.41, 0.012, 1.01), (-0.55, R["y1"] - 0.012, 1.01), "door", collide=False)
    _static(wb, "door_frame_l", BOX, (0.035, 0.02, 1.045), (-0.995, R["y1"] - 0.02, 1.045), "skirting", collide=False)
    _static(wb, "door_frame_r", BOX, (0.035, 0.02, 1.045), (-0.105, R["y1"] - 0.02, 1.045), "skirting", collide=False)
    _static(wb, "door_frame_t", BOX, (0.48, 0.02, 0.035), (-0.55, R["y1"] - 0.02, 2.055), "skirting", collide=False)
    _static(wb, "door_rose", CYL, (0.026, 0.006), (-0.21, R["y1"] - 0.030, 1.0), "handle", quat=[0.7071068, 0.7071068, 0, 0], collide=False)
    _static(wb, "door_lever", BOX, (0.055, 0.009, 0.009), (-0.255, R["y1"] - 0.050, 1.0), "handle", collide=False)
    _static(wb, "door_stem", CYL, (0.008, 0.012), (-0.21, R["y1"] - 0.042, 1.0), "handle", quat=[0.7071068, 0.7071068, 0, 0], collide=False)

    wb.add_light(name="key", pos=[2.0, -3.0, 4.0], dir=[0.15, 0.55, -1.0], diffuse=[0.55, 0.54, 0.52], specular=[0.25, 0.25, 0.25],
                 castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_light(name="fill", pos=[5.0, -3.0, 3.0], dir=[-0.5, 0.5, -0.6], diffuse=[0.16, 0.17, 0.19], specular=[0, 0, 0],
                 castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    if furniture:
        _table(wb, "table_a", TABLE_A["centre"], TABLE_A["size"], TABLE_A["height"], near=-1)
        _table(wb, "table_b", TABLE_B["centre"], TABLE_B["size"], TABLE_B["height"], near=1)
        # rug and a sofa against the right wall, facing into the room
        _static(wb, "rug", BOX, (0.85, 0.75, 0.004), (4.75, -1.75, 0.004), "rug", collide=False)
        sx, sy = 5.95, -2.05
        _static(wb, "sofa_base", BOX, (0.42, 0.95, 0.20), (sx, sy, 0.20), "sofa")
        _static(wb, "sofa_back", BOX, (0.11, 0.95, 0.22), (sx + 0.31, sy, 0.62), "sofa")
        _static(wb, "sofa_arm_l", BOX, (0.42, 0.10, 0.14), (sx, sy - 0.85, 0.54), "sofa")
        _static(wb, "sofa_arm_r", BOX, (0.42, 0.10, 0.14), (sx, sy + 0.85, 0.54), "sofa")
        for i, dy in enumerate((-0.375, 0.375)):
            _static(wb, f"sofa_cushion{i}", BOX, (0.30, 0.365, 0.05), (sx - 0.10, sy + dy, 0.45), "cushion")
        # a plant in the corner
        _static(wb, "pot", CYL, (0.16, 0.17), (5.95, 1.15, 0.17), "pot")
        for i, (dx, dy, dz, r) in enumerate(((0, 0, 0.62, 0.26), (0.10, -0.08, 0.92, 0.20), (-0.09, 0.06, 0.86, 0.18), (0.0, 0.03, 1.15, 0.15))):
            _static(wb, f"plant{i}", ELL, (r, r, r * 1.25), (5.95 + dx, 1.15 + dy, dz), "plant", collide=False)
    if person:
        _person(wb, spec, "person", PERSON["pos"], PERSON["yaw"], PERSON["height"])
    if bottle:
        add_bottle(spec, BOTTLE_START, TABLE_A["height"])


def add_bottle(spec, xy, surface_z):
    """An 80 g pill-style bottle, 40 mm across and 90 mm tall, free to move; held only by friction."""
    b = spec.worldbody.add_body(name="bottle", pos=[xy[0], xy[1], surface_z + BOTTLE_H / 2 + 0.0005])
    b.add_freejoint(name="bottle_joint")
    body_h = BOTTLE_H - 0.018
    g = b.add_geom(name="bottle_body", type=CYL, size=[BOTTLE_R, body_h / 2, 0], pos=[0, 0, -0.009], material="sc_bottle",
                   mass=BOTTLE_MASS * 0.85, contype=WORLD | cm.C_ARM, conaffinity=WORLD | cm.C_ARM)
    g.friction = [1.2, 0.05, 0.002]
    g.condim = 4
    g.solref = cm.GRIP_SOLREF
    g.solimp = cm.GRIP_SOLIMP
    c = b.add_geom(name="bottle_cap", type=CYL, size=[BOTTLE_R + 0.0015, 0.009, 0], pos=[0, 0, BOTTLE_H / 2 - 0.009], material="sc_cap",
                   mass=BOTTLE_MASS * 0.15, contype=WORLD | cm.C_ARM, conaffinity=WORLD | cm.C_ARM)
    c.friction = [1.0, 0.05, 0.002]
    b.add_geom(name="bottle_label", type=CYL, size=[BOTTLE_R + 0.0003, 0.02, 0], pos=[0, 0, -0.012], material="sc_label",
               mass=0, contype=0, conaffinity=0)
    return b
