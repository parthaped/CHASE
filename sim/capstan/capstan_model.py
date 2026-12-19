"""The capstan dog as a MuJoCo model: a draft digital twin of the robot drawn in cad/capstan_dog.py.

    .venv/Scripts/python cad/capstan_dog.py                  # the body and legs, first
    .venv/Scripts/python sim/capstan/capstan_model.py        # prints the mass table

The model is built from nothing: no MEVIUS2 file is loaded. From sim/chase/chase_model.py it borrows only helpers,
colours, the studio and the SO-101 arm with its gripper pads; nothing in that file is changed. Joint and body names
are the ones the CHASE twin uses, so the same index and controller code reads both, but the two robots are not the
same shape and CHASE's walking policy does not drive this one: a gait for it would have to be trained (on Amarel,
through SLURM).

How a leg is driven, which is what makes this model different:
  abduction  its motor turns the carriage on the body: an actuator on the collar joint.
  hip motor  in the carriage; it turns the thigh: an actuator on the hip joint.
  knee motor in the carriage too; through the crank and rod it sets the shank's angle to the carriage, which is
             hip + knee. It is an actuator on a tendon that adds the two joints, and its rotor's inertia sits on that
             tendon. So the torque at the hip joint is hip motor + knee motor, and at the knee joint the knee motor's.
The front legs are the rear legs mirrored (knees point away from the middle of the body), so their hip and knee axes
are -y: one set of joint angles means the same pose at both ends.

Each link's mass, centre of mass and inertia come from the drawn parts with the same 10 percent margin the CHASE twin
uses. The rope's stretch and the drums' friction are not modelled.
"""
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim", "chase"))
import chase_model as CM  # noqa: E402

# The leg layout (cad/capstan_dog.py has the same switch). The main one since 2026-12-04 is all four knees pointing
# back, built from its own drawing export (folders and files named *_knees_back). CAPSTAN_KNEES=mirror builds the
# earlier layout, front legs mirroring the rear legs, from the folders without the suffix.
KNEES_BACK = os.environ.get("CAPSTAN_KNEES", "back") != "mirror"
VARIANT = "_knees_back" if KNEES_BACK else ""
SUMMARY = os.path.join(ROOT, "cad", "stl", "capstan_dog" + VARIANT, "summary.json")
DOG = os.path.join(HERE, "assets", "dog" + VARIANT)
# Three colours and no more (Partha, 2026-12-03): a sand coat for every skin, charcoal for everything that is structure
# or mechanism, red for the few things that are meant to be noticed. The ropes and the spring's cord take the coat's colour.
OWN_COLOURS = dict(coat=(0.89, 0.76, 0.56, 1), dark=(0.17, 0.18, 0.20, 1), accent=(0.80, 0.0, 0.13, 1), rope=(0.89, 0.76, 0.56, 1))
MATERIAL = dict(printed="dark", frame="dark", skin="coat", sector="dark", drum="dark", motor="dark", cover="accent",
                board="unit_board", aluminium="dark", bearing="dark", silicone="dark", shell="coat", visor="dark", collar="accent",
                soft="dark", rope="rope", steel="dark", spring="dark")
COLLIDES = {("thigh", "printed"), ("calf", "printed"), ("scapula", "frame")}
LEGS, LEG_JOINTS = CM.LEGS, CM.LEG_JOINTS
SIGN = {"FR": (1, -1), "FL": (1, 1), "BR": (-1, -1), "BL": (-1, 1)}
FOLD = {leg: (-1 if KNEES_BACK else s[0]) for leg, s in SIGN.items()}   # +1: the leg is a rear leg mirrored (knee towards the nose); -1: drawn as a rear leg
HINGE = mujoco.mjtJoint.mjJNT_HINGE


def load():
    if not os.path.exists(SUMMARY):
        sys.exit("run cad/capstan_dog.py first: it draws the robot and writes its meshes and masses")
    with open(SUMMARY, encoding="utf-8") as f:
        return json.load(f)


_dog = load()
MOTOR = _dog["drive"]["motor"]                           # the motor the dog is drawn round
ROTOR_J = MOTOR["rotor_J"]                                # kg m2, an estimate
RATIO = {k: _dog["joints"][k]["ratio"] for k in ("collar", "hip", "knee")}
ARMATURE = {k: ROTOR_J * r * r for k, r in RATIO.items()}
STAND = np.array(_dog["layout"]["stand"] * 4)
CROUCH = np.array(_dog["layout"]["crouch"] * 4)
TORQUE_LIMIT = np.array([_dog["joints"][j]["peak_Nm"] for j in ("collar", "hip", "knee")] * 4)     # per motor, at its own output
KNEE_SPRING = _dog.get("knee_spring")                    # the helper spring drawn at each knee (cad/capstan_dog.py), or None
BELLY = _dog["layout"]["belly_below_hip_axis_mm"] / 1000.0                                         # lowest point of the body below base_link
STAND_Z = (_dog["layout"]["hip_height_standing_mm"] + _dog["layout"]["foot_radius"]) / 1000.0      # base_link (hip axes) above the floor


def to_motors(m):
    """Matrix that turns the twelve leg joint angles (or speeds) into what the twelve motors turn through at their
    outputs: abduction, thigh, and for the knee motor hip + knee."""
    A = np.eye(12)
    for i in range(4):
        A[3 * i + 2, 3 * i + 1] = 1.0
    return A


def _fitted(base, dog):
    """What bolts to the body, seen but without mass of its own (the body's budget lines carry it)."""
    lay = dog["layout"]
    top = lay["deck_top_mm"] / 1000.0
    v = [k / 1000.0 for k in lay["head"]["visor"]]
    cam = (v[1], 0.0, (v[4] + v[5]) / 2)
    for i, y in enumerate((-0.030, 0.0, 0.030)):                 # the camera's three lenses behind the dark band, plain: drawn as eyes they looked uncanny
        CM._vis(base, f"oakd_lens{i}", CM.CYL, (0.0045, 0.0005), (cam[0] - 0.0004, y, cam[2]), "lens", CM.Q_X)
    c = base.add_camera(name="oakd_rgb", pos=[cam[0] + 0.003, 0.0, cam[2]], fovy=54.5)
    c.quat = [0.5, 0.5, -0.5, -0.5]
    for r in dog["fit_check"]:
        size, pos = [k / 2000.0 for k in r["size_mm"]], [k / 1000.0 for k in r["centre_mm"]]
        if r["part"].startswith("e-stop"):
            z0 = pos[2] - size[2]
            CM._vis(base, "estop_ring", CM.CYL, (0.019, 0.0015), (pos[0], 0.0, z0 + 0.0015), "dark")
            CM._vis(base, "estop_neck", CM.CYL, (0.011, 0.006), (pos[0], 0.0, z0 + 0.003 + 0.006), "dark")
            CM._vis(base, "estop_cap", CM.CYL, (0.020, 0.006), (pos[0], 0.0, z0 + 0.015 + 0.006), "accent")
        elif not r["part"].startswith("SO-101"):
            mat = "battery" if "battery" in r["part"] else "jetson" if "Jetson" in r["part"] else "black" if "speaker" in r["part"] or "camera" in r["part"] else "pcb"
            CM._vis(base, "int_" + r["part"].split(",")[0].replace(" ", "_"), CM.BOX, size, pos, mat, group=4)
    # what the arm can rest on or bump into, and a hull for the floor
    half_core = lay["core_length_mm"] / 2000.0
    bay, end = lay["bay"], lay["end_plate_mm"] / 1000.0
    skin = lay["core_skin"]
    tall = (top - 0.005 - skin["step_mm"] / 1000.0) / 2
    CM._col(base, "col_core", CM.BOX, (half_core, skin["half_width_mm"] / 1000.0, tall), (0.0, 0.0, top - 0.005 - tall))
    CM._col(base, "col_deck", CM.BOX, (0.060, 0.060, 0.0025), (0.0, 0.0, top - 0.0025))
    seat = {k[:-3]: v / 1000.0 for k, v in lay["arm_seat"].items()}   # the plinth the arm stands on, at the front of the back (m)
    CM._col(base, "col_arm_seat", CM.BOX, ((seat["to"] - seat["from"]) / 2, seat["half"], (seat["top"] - seat["stands_on"]) / 2),
            ((seat["to"] + seat["from"]) / 2, 0.0, (seat["top"] + seat["stands_on"]) / 2))
    for name, s in (("front", 1), ("rear", -1)):
        mid, half = s * (half_core + end) / 2, (end - half_core) / 2
        CM._col(base, f"col_bay_{name}", CM.BOX, (half, lay["back"]["half"] / 1000.0, (bay["z1"] + 0.016 * 1000 - bay["z0"]) / 2000.0),
                (mid, 0.0, (bay["z1"] + 0.016 * 1000 + bay["z0"]) / 2000.0))
    h = [k / 1000.0 for k in lay["head"]["box"]]
    CM._col(base, "col_head", CM.BOX, ((h[1] - h[0]) / 2, (h[3] - h[2]) / 2, (h[5] - h[4]) / 2), ((h[0] + h[1]) / 2, 0.0, (h[4] + h[5]) / 2))
    for name, size, pos in (("core", (half_core, skin["lower_half_width_mm"] / 1000.0 - 0.007, (top + 0.005) / 2), (0.0, 0.0, (top - 0.015) / 2)),
                            ("spine", (end - 0.03, bay["half"] / 1000.0, (bay["z1"] - bay["z0"]) / 2000.0 - 0.004), (0.0, 0.0, (bay["z1"] + bay["z0"]) / 2000.0))):
        g = base.add_geom(name="hull_" + name, type=CM.BOX, size=list(size), pos=list(pos), rgba=[0.5, 0.5, 0.5, 0.3], contype=CM.C_HULL, conaffinity=CM.C_HULL, group=3, mass=0)
        g.solref, g.solimp = CM.GROUND_SOLREF, CM.GROUND_SOLIMP
    return seat["x"], seat["top"]


def build_spec(arm=True, pads=True, spring=True):
    """The capstan dog alone. Scenes add to spec.worldbody before compiling. spring: with the knees' helper springs,
    each a tendon from the thigh over the shank's heel to the spring's hook, so the lever is the drawn one."""
    dog = load()
    lay, links = dog["layout"], dog["links"]
    spec = mujoco.MjSpec()
    spec.modelname = "capstan_dog"
    spec.compiler.degree = False
    spec.option.timestep = CM.TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    for name, rgba in CM.COL.items():
        shiny = name in ("lens", "black", "servo", "metal")
        CM._material(spec, name, rgba, specular=0.6 if shiny else 0.25, shininess=0.7 if shiny else 0.3, reflectance=0.25 if name == "lens" else 0.0)
    for name, rgba in OWN_COLOURS.items():
        CM._material(spec, name, rgba, specular=0.2, shininess=0.25)

    base = spec.worldbody.add_body(name="base_link")
    base.add_freejoint(name="base_joint")
    lumps = [(dog["body"]["mass_kg"] * CM.MARGIN, dog["body"]["com_m"], np.asarray(dog["body"]["inertia_kgm2"]) * CM.MARGIN)]
    for leg in LEGS:
        b = links[leg]["base"]
        lumps.append((b["mass_kg"] * CM.MARGIN, b["com_m"], np.asarray(b["inertia_kgm2"]) * CM.MARGIN))
    CM._set_inertial(base, *CM._combine(lumps))
    arm_at = _fitted(base, dog)                              # the middle of the arm's base ahead of the body's middle, and the height of its seat

    col, hip, knee, foot, crank, rod = (np.array(lay[k]) / 1000.0 for k in ("collar", "hip_from_collar", "knee_from_hip", "foot_from_knee", "crank_from_thigh", "rod_from_crank"))
    for leg in LEGS:
        sx, sy = SIGN[leg]
        side = np.array([1.0, sy, 1.0])
        axis = [0.0, -float(FOLD[leg]), 0.0]               # a front leg is a rear leg mirrored (unless all knees point back)
        bodies = {}
        bodies["scapula"] = base.add_body(name=f"{leg}_scapula_link", pos=[sx * col[0], sy * col[1], col[2]])
        bodies["scapula"].add_joint(name=f"{leg}_collar_joint", type=HINGE, axis=[1, 0, 0], range=lay["range_rad"]["collar"], armature=ARMATURE["collar"])
        bodies["thigh"] = bodies["scapula"].add_body(name=f"{leg}_thigh_link", pos=(hip * side).tolist())
        bodies["thigh"].add_joint(name=f"{leg}_hip_joint", type=HINGE, axis=axis, range=lay["range_rad"]["hip"], armature=ARMATURE["hip"])
        bodies["calf"] = bodies["thigh"].add_body(name=f"{leg}_calf_link", pos=(knee * side).tolist())
        bodies["calf"].add_joint(name=f"{leg}_knee_joint", type=HINGE, axis=axis, range=lay["range_rad"]["knee"])
        bodies["crank"] = bodies["thigh"].add_body(name=f"{leg}_crank_link", pos=(crank * side).tolist())
        bodies["crank"].add_joint(name=f"{leg}_crank_joint", type=HINGE, axis=axis, armature=0.0005, damping=0.02)
        bodies["rod"] = bodies["crank"].add_body(name=f"{leg}_rod_link", pos=(rod * side).tolist())
        bodies["rod"].add_joint(name=f"{leg}_rod_joint", type=HINGE, axis=axis, armature=0.0005, damping=0.02)
        for link, body in bodies.items():
            l = links[leg][link]
            CM._set_inertial(body, l["mass_kg"] * CM.MARGIN, l["com_m"], np.asarray(l["inertia_kgm2"]) * CM.MARGIN)
        g = bodies["calf"].add_geom(name=f"{leg}_foot_link", type=CM.SPH, size=[lay["foot_radius"] / 1000.0, 0, 0], pos=foot.tolist(), material="dark", mass=0,
                                    contype=CM.C_GEN | CM.C_HULL, conaffinity=CM.C_GEN | CM.C_HULL)
        g.solref, g.solimp, g.friction = CM.GROUND_SOLREF, CM.GROUND_SOLIMP, [1.0, 0.02, 0.001]
        # the parallelogram: the knee's sector and crank keep the shank's angle, the rod stays parallel to the thigh
        for joint, k in ((f"{leg}_crank_joint", 1.0), (f"{leg}_rod_joint", -1.0)):
            e = spec.add_equality(name=joint + "_tie", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=joint, name2=f"{leg}_knee_joint")
            e.data[:5] = [0.0, k, 0.0, 0.0, 0.0]
            e.solref = [0.005, 1.0]
        # the knee motor turns hip + knee, and its rotor rides on that sum
        t = spec.add_tendon(name=f"{leg}_shank")
        t.wrap_joint(f"{leg}_hip_joint", 1.0)
        t.wrap_joint(f"{leg}_knee_joint", 1.0)
        t.armature = ARMATURE["knee"]
        t.limited, t.range = True, lay["shank_range_rad"]
        if spring and dog.get("knee_spring"):
            # the knee's helper spring: its cord from the thigh's bridge, over the round heel on the shank's knee end, to
            # the spring's upper hook. The tendon is the cord and the spring in one: it pulls with the spring's rate from
            # the length at which the spring has only its wound-in tension left.
            ks = dog["knee_spring"]
            geo, fx = ks["geometry"], -float(FOLD[leg])      # drawn as a rear leg's: a mirrored front leg's x is mirrored
            px, pz = geo["anchor_on_thigh_from_knee_xz"]
            hx, hz = geo["upper_hook_standing_xz"]
            r = geo["heel_radius_mm"] / 1000.0
            mid = np.radians((geo["cord_on_heel_deg"]["from_the_spring"] + geo["cord_on_heel_deg"]["to_the_thigh_knee_folded"]) / 2)
            bodies["thigh"].add_site(name=f"{leg}_cord_anchor", pos=(knee * side + np.array([fx * px, 0.0, pz]) / 1000.0).tolist(), size=[0.002, 0, 0], group=3)
            bodies["calf"].add_site(name=f"{leg}_cord_hook", pos=[fx * hx / 1000.0, 0.0, hz / 1000.0], size=[0.002, 0, 0], group=3)
            bodies["calf"].add_site(name=f"{leg}_cord_side", pos=[fx * 1.4 * r * float(np.sin(mid)), 0.0, 1.4 * r * float(np.cos(mid))], size=[0.002, 0, 0], group=3)
            bodies["calf"].add_geom(name=f"{leg}_heel", type=CM.CYL, size=[r, 0.004, 0], quat=[0.7071068, 0.7071068, 0, 0], rgba=[0, 0, 0, 0],
                                    contype=0, conaffinity=0, mass=0, group=3)
            cord = spec.add_tendon(name=f"{leg}_knee_cord")
            cord.wrap_site(f"{leg}_cord_anchor")
            cord.wrap_geom(f"{leg}_heel", f"{leg}_cord_side")
            cord.wrap_site(f"{leg}_cord_hook")
            rest = (geo["cord_from_anchor_to_standing_hook_knee_straight_mm"] - ks["initial_tension_N"] / ks["rate_N_per_mm"]) / 1000.0
            cord.stiffness = [ks["rate_N_per_mm"] * 1000.0, 0.0, 0.0]
            cord.springlength = [rest, rest]
            cord.width, cord.material = 0.0015, "rope"
        car = lay["carriage"]                            # a box from the hip axis to the lid, from the carriage's inner face to its outer one
        w, out, lid = car["width_mm"] / 1000.0, car["axis_from_outer_face_mm"] / 1000.0, car["lid_mm"] / 1000.0
        CM._col(bodies["scapula"], f"col_carriage_{leg}", CM.BOX, (car["length_mm"] / 2000.0, w / 2, lid / 2), (0.0, sy * (out - w / 2), lid / 2 - col[2]))

    seen = set()
    for g in dog["sim_meshes"]["geoms"]:
        mesh = "cap_" + g["mesh"]
        if mesh not in seen:
            spec.add_mesh(name=mesh, file=os.path.join(DOG, g["mesh"] + ".stl"))
            seen.add(mesh)
        body = base if g["leg"] is None else spec.body(CM.LINK_BODY[g["link"]].format(leg=g["leg"]))
        hits = g["leg"] is not None and (g["link"], g["kind"]) in COLLIDES
        bits = (CM.C_GEN | CM.C_HULL) if hits else 0
        geom = body.add_geom(name=f"{g['leg'] or 'body'}_{g['link']}_{g['kind']}", type=CM.MESH, meshname=mesh, material=MATERIAL[g["kind"]], mass=0,
                             contype=bits, conaffinity=bits, group=4 if g["kind"] == "board" else 0)
        if hits:
            geom.solref, geom.solimp = CM.GROUND_SOLREF, CM.GROUND_SOLIMP

    for leg in LEGS:
        for kind in ("collar", "hip"):
            a = spec.add_actuator(name=f"{leg}_{kind}_joint", target=f"{leg}_{kind}_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.ctrlrange = [-60, 60]
        a = spec.add_actuator(name=f"{leg}_knee_joint", target=f"{leg}_shank", trntype=mujoco.mjtTrn.mjTRN_TENDON)
        a.ctrlrange = [-60, 60]
        for b1, b2 in (("base_link", f"{leg}_scapula_link"), ("base_link", f"{leg}_thigh_link"), (f"{leg}_scapula_link", f"{leg}_thigh_link"),
                       (f"{leg}_thigh_link", f"{leg}_calf_link"), (f"{leg}_scapula_link", f"{leg}_calf_link")):
            spec.add_exclude(bodyname1=b1, bodyname2=b2)

    if arm:
        arm_spec = mujoco.MjSpec.from_file(os.path.join(CM.ASSETS, "so101", "so101_new_calib.xml"))
        arm_spec.meshdir = os.path.join(CM.ASSETS, "so101")
        for mat in arm_spec.materials:
            dark = "sts3215" in mat.name
            mat.rgba = list(OWN_COLOURS["dark"] if dark else OWN_COLOURS["coat"])        # the arm in the body's colours: sand links, charcoal servos
            mat.specular, mat.shininess = (0.6, 0.7) if dark else (0.25, 0.3)
        for g in arm_spec.geoms:
            if g.classname.name == "collision":
                g.contype, g.conaffinity = CM.C_GEN | CM.C_ARM, CM.C_GEN | CM.C_ARM
        if pads:
            CM._gripper_pads(arm_spec)
        for act in arm_spec.actuators:
            if act.name == "gripper":
                act.forcerange = [-CM.GRIP_TORQUE, CM.GRIP_TORQUE]
        frame = base.add_frame(pos=[arm_at[0] - CM.ARM_BASE_CENTRE_X, 0.0, arm_at[1] - CM.ARM_BASE_BOTTOM])
        spec.attach(arm_spec, prefix=CM.ARM_PREFIX, frame=frame)
    return spec


def sync_linkage(m, d):
    """Put every crank and rod where its knee angle says (call after setting leg joint angles by hand)."""
    CM.sync_linkage(m, d)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    spec = build_spec()
    CM.add_studio(spec)
    m = CM.compile_model(spec)
    print(f"bodies {m.nbody}, joints {m.njnt}, geoms {m.ngeom}, actuators {m.nu}, tendons {m.ntendon}, robot mass {CM.robot_mass(m):.2f} kg")
    for b in range(1, m.nbody):
        print(f"  {m.body(b).name:28s} {m.body_mass[b]:6.3f} kg")
    print("ratios", RATIO, " rotor inertia at each output", {k: round(v, 4) for k, v in ARMATURE.items()}, " motor peaks", TORQUE_LIMIT[:3].tolist(),
          " hip axes above the floor, standing", round(STAND_Z, 3))


if __name__ == "__main__":
    main()
