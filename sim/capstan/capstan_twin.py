"""The capstan dog's draft twin put through physics, measured against the CHASE twin, and drawn beside it.

    .venv/Scripts/python sim/capstan/capstan_twin.py      # writes docs/chase-dog/capstan_twin.json, capstan_dog_twin.png, capstan_dog_leg.png

Both models stand on the same floor under 9.81 m/s2, held by the same controller gains the CHASE twin stands with
(kp 150, kd 5 at each motor's output, torque clipped to each motor's peak). On CHASE every motor turns one joint. On
the capstan dog the knee motor sits in the body and turns the shank's angle to the body (hip + knee), so its
controller works on that sum and the hip motor ends up holding the knee's torque as well; the torques reported for
the capstan dog are per motor. Cases: standing, standing with 5 kg on the back, standing with the robot's own weight
again on the back, a 50 mm drop onto the feet, and for the capstan dog getting up from its lowest crouch (hip axis
140 mm above the feet). There is no walking here: the capstan dog has no trained gait.
"""
import json
import math
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capstan_model as KM  # noqa: E402

CM = KM.CM
OUT = os.path.join(KM.ROOT, "docs", "chase-dog")
KP, KD = 150.0, 5.0
ARM_STOW = np.array([0.0, -0.664, 0.985, 1.466, 0.0, 0.0])      # folded upright over its seat at the front of the back: 4 mm clear of the body, not past the nose, nothing behind the seat
W, H = 1280, 860
BG = [1.0, 1.0, 1.0]
T_CONT_MOTOR, EFF = 7.5 / 8.0, dict(capstan=0.95, chase=0.90)
# A cheaper motor to set beside the LA8308 (USD 82.69, 336 g): the Flipsky 5055 outrunner, USD 43.00 on flipsky.net
# (seen 2026-12-03). Seller: 19 A rated, 31 A maximum, 0.85 N.m rated, 420 g, 49.2 mm across and 55 mm long. Peak and
# continuous torque here are those currents times the 200 KV winding's torque constant (0.0414 N.m/A), the reading the
# seller's own 0.85 N.m agrees with; the rotor's inertia is an estimate (180 g at 22 mm). Nothing is measured.
FLIPSKY = dict(name="Flipsky 5055", usd=43.00, peak_Nm=1.28, cont_Nm=0.79, mass_g=420.0, rotor_J=9.0e-5, d_mm=49.2, h_mm=55.0)
LA8308 = dict(name="Eaglepower LA8308 KV90", usd=82.69, peak_Nm=25.0 / 12.0, cont_Nm=T_CONT_MOTOR, mass_g=336.0, rotor_J=0.014 / 64.0, d_mm=92.0, h_mm=28.5)
# The motor the capstan dog is drawn round (cad/capstan_dog.py): since the fourth draft a TYI 5008 rewound to 90 KV. Its peak
# is the stall torque Aaed Musa measured on his own rewound motors; its continuous torque is a guess and nobody rates it.
_m = KM.MOTOR
DRAWN = dict(name=_m["name"], usd=_m["usd"], peak_Nm=_m["peak_Nm"], cont_Nm=_m["cont_Nm"], mass_g=_m["mass"], rotor_J=_m["rotor_J"], d_mm=_m["d"], h_mm=_m["h"])


def studio(spec):
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.40, 0.40, 0.41]
    spec.visual.headlight.diffuse = [0.28, 0.28, 0.28]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.map.znear = 0.01
    spec.add_texture(name="sky_flat", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=BG, rgb2=BG, width=64, height=384)
    mat = spec.add_material(name="floor", rgba=[1, 1, 1, 1])
    mat.specular, mat.shininess, mat.reflectance = 0, 0, 0
    f = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor",
                                contype=CM.C_GEN | CM.C_HULL, conaffinity=CM.C_GEN | CM.C_HULL)
    f.friction = [1.0, 0.02, 0.001]
    f.solref, f.solimp = CM.GROUND_SOLREF, CM.GROUND_SOLIMP
    spec.worldbody.add_light(name="key", pos=[1.5, -2.0, 3.5], dir=[-0.35, 0.5, -1.0], diffuse=[0.55, 0.55, 0.54],
                             specular=[0.25, 0.25, 0.25], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_light(name="fill", pos=[-2.0, 2.0, 2.5], dir=[0.6, -0.5, -0.7], diffuse=[0.20, 0.21, 0.23],
                             specular=[0, 0, 0], castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)


class Twin:
    def __init__(self, kind, motor=None, ratio=None):
        """motor, ratio: the capstan dog with another motor behind other ratios. Its body stays the one that is drawn:
        only the motors' mass, torque and rotor inertia change, not the size of the drums or the carriages."""
        self.kind, self.motor = kind, motor or (DRAWN if kind == "capstan" else LA8308)
        self.ratio = ratio or (KM.RATIO if kind == "capstan" else dict(collar=8.0, hip=8.0, knee=12.0))
        if kind == "capstan":
            spec, self.stand, self.limit, self.sync = KM.build_spec(), KM.STAND.copy(), KM.TORQUE_LIMIT.copy(), KM.sync_linkage
            self.A, self.belly = KM.to_motors(None), KM.BELLY          # joints -> what each motor turns; body's lowest point below base_link
            for g in spec.geoms:                                       # the carriages' skins can be hidden for a cutaway (group 1)
                if g.name.endswith("_scapula_skin"):
                    g.group = 1
        else:
            spec, self.stand, self.limit, self.sync = CM.build_spec(), CM.STAND.copy(), CM.TORQUE_LIMIT.copy(), CM.sync_linkage
            self.A, self.belly = np.eye(12), 0.0
        studio(spec)
        self.m = CM.compile_model(spec)
        if motor is not None:
            m, r = self.m, self.ratio
            self.limit = np.array([motor["peak_Nm"] * r[j] * EFF["capstan"] for j in ("collar", "hip", "knee")] * 4)
            extra = (motor["mass_g"] - DRAWN["mass_g"]) / 1000.0 * CM.MARGIN
            m.body_mass[m.body("base_link").id] += 4 * extra
            for leg in CM.LEGS:
                m.dof_armature[m.joint(f"{leg}_collar_joint").dofadr[0]] = motor["rotor_J"] * r["collar"] ** 2
                m.dof_armature[m.joint(f"{leg}_hip_joint").dofadr[0]] = motor["rotor_J"] * r["hip"] ** 2
                m.tendon_armature[m.tendon(f"{leg}_shank").id] = motor["rotor_J"] * r["knee"] ** 2
                m.body_mass[m.body(f"{leg}_scapula_link").id] += 2 * extra
        self.cont = np.array([self.motor["cont_Nm"] * self.ratio[j] * EFF[kind] for j in ("collar", "hip", "knee")])
        self.d = mujoco.MjData(self.m)
        self.ix = CM.Index(self.m)
        self.base = self.m.body("base_link").id
        self.base_mass = float(self.m.body_mass[self.base])
        self.feet = [self.m.geom(f"{leg}_foot_link").id for leg in CM.LEGS]
        self.mass = CM.robot_mass(self.m)
        self.arm = ARM_STOW.copy()                                     # where the arm is held; capstan_strength.py stretches it out

    def place(self, pose, lift=0.0):
        """Put the robot in a leg pose with its lowest foot `lift` above the floor."""
        m, d, ix = self.m, self.d, self.ix
        self.m.body_mass[self.base] = self.base_mass
        mujoco.mj_resetData(m, d)
        d.qpos[ix.base_q:ix.base_q + 7] = [0, 0, 1.0, 1, 0, 0, 0]
        d.qpos[ix.leg_q] = pose
        self.sync(m, d)
        d.qpos[ix.arm_q] = self.arm
        d.ctrl[ix.arm_u] = self.arm
        mujoco.mj_forward(m, d)
        low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in self.feet)
        d.qpos[ix.base_q + 2] -= low - lift
        mujoco.mj_forward(m, d)

    def run(self, seconds, target, payload=0.0, record=None):
        """Hold (or follow) leg targets. Returns per-step torques and the base's height and tilt."""
        m, d, ix = self.m, self.d, self.ix
        m.body_mass[self.base] = self.base_mass + payload
        n = int(round(seconds / m.opt.timestep))
        tau_log, z_log, tilt = np.zeros((n, 12)), np.zeros(n), 0.0
        for k in range(n):
            t = k * m.opt.timestep
            goal = target(t) if callable(target) else target
            tau = np.clip(KP * (self.A @ (goal - d.qpos[ix.leg_q])) - KD * (self.A @ d.qvel[ix.leg_v]), -self.limit, self.limit)
            d.ctrl[ix.leg_u] = tau
            mujoco.mj_step(m, d)
            tau_log[k], z_log[k] = tau, d.qpos[ix.base_q + 2]
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, d.qpos[ix.base_q + 3:ix.base_q + 7])
            tilt = max(tilt, math.degrees(math.acos(max(-1.0, min(1.0, r[8])))))
            if record is not None and k in record:
                record[k] = d.qpos.copy()
        return tau_log, z_log, tilt

    def by_joint(self, tau):
        a = np.abs(tau).reshape(len(tau), 4, 3)
        return [round(float(a[:, :, j].max()), 2) for j in range(3)]

    # ---- cases
    def standing(self, payload=0.0, seconds=3.0, collar=None):
        """collar: abduction angles to stand at (FR, FL, BR, BL), for a stance shifted or spread sideways."""
        pose = self.stand.copy()
        if collar is not None:
            pose[0::3] = collar
        self.place(pose, 0.002)
        z0, y0 = float(self.d.qpos[self.ix.base_q + 2]), float(self.d.qpos[self.ix.base_q + 1])
        tau, z, tilt = self.run(seconds, pose, payload)
        last = np.abs(tau[-int(0.5 / self.m.opt.timestep):]).reshape(-1, 4, 3)
        hold, worst = last.mean(axis=(0, 1)), last.mean(axis=0).max(axis=0)
        out = dict(payload_kg=round(payload, 2), weight_N=round((self.mass + payload) * 9.81, 1), sag_mm=round((z0 - 0.002 - float(z[-1])) * 1000, 1),
                   max_tilt_deg=round(tilt, 2), upright=bool(tilt < 20 and z[-1] > 0.6 * z0),
                   holding_torque_Nm=[round(float(v), 2) for v in hold], peak_torque_Nm=self.by_joint(tau),
                   share_of_peak=[round(float(h / l), 3) for h, l in zip(hold, self.limit[:3])])
        if collar is not None:
            out.update(busiest_leg_holds_Nm=[round(float(v), 2) for v in worst], abduction_share_of_peak=round(float(worst[0] / self.limit[0]), 3),
                       body_slid_sideways_mm=round((float(self.d.qpos[self.ix.base_q + 1]) - y0) * 1000, 1))
        return out

    def trot(self, sideways_deg=0.0, cycles=8, period=0.5, lift=0.04, payload=0.0):
        """A trot with no balance control: diagonal pairs of feet lifted in turn at the walking height. With
        sideways_deg the lifted feet swing out by that much abduction while the feet on the floor push the other
        way, which is a side step. Open loop, each motor on its own controller."""
        lay = KM._dog["layout"]
        l1, l2, h0 = lay["thigh_mm"] / 1000.0, lay["calf_mm"] / 1000.0, lay["hip_height_walking_mm"] / 1000.0

        def leg(h):
            a = math.acos((l1 * l1 + h * h - l2 * l2) / (2 * l1 * h))
            return a, -(a + math.asin(l1 * math.sin(a) / l2))

        rest = np.array([0.0, *leg(h0)] * 4)
        self.place(rest, 0.002)
        y0, x0 = float(self.d.qpos[self.ix.base_q + 1]), float(self.d.qpos[self.ix.base_q])
        pair, settle = (0, 1, 1, 0), 0.6                   # FR and BL together, FL and BR together

        def target(t):
            q = rest.copy()
            if t < settle:
                return q
            amp = math.radians(sideways_deg) * min(1.0, (t - settle) / period)
            ph = ((t - settle) / period) % 1.0
            for i in range(4):
                p = (ph + 0.5 * pair[i]) % 1.0
                s = (p if p < 0.5 else p - 0.5) / 0.5
                q[3 * i] = amp * (-1 + 2 * s) if p < 0.5 else amp * (1 - 2 * s)
                q[3 * i + 1], q[3 * i + 2] = leg(h0 - lift * math.sin(math.pi * s)) if p < 0.5 else leg(h0)
            return q

        tau, z, tilt = self.run(settle + cycles * period, target, payload)
        gait = tau[int(settle / self.m.opt.timestep):].reshape(-1, 4, 3)
        rms = np.sqrt((gait ** 2).mean(axis=0)).max(axis=0)
        went = float(self.d.qpos[self.ix.base_q + 1]) - y0
        return dict(sideways_deg=sideways_deg, steps=2 * cycles, step_time_s=period / 2, foot_lift_mm=lift * 1000, hip_axis_height_mm=round((h0 + lay["foot_radius"] / 1000.0) * 1000),
                    went_sideways_mm=round(went * 1000), sideways_speed_m_s=round(abs(went) / (cycles * period), 3),
                    drifted_fore_aft_mm=round((float(self.d.qpos[self.ix.base_q]) - x0) * 1000), max_tilt_deg=round(tilt, 2),
                    upright=bool(tilt < 20 and z[-1] > 0.6 * z[0]), peak_torque_Nm=self.by_joint(tau),
                    rms_torque_Nm=[round(float(v), 2) for v in rms], rms_over_expected_continuous=[round(float(v / c), 3) for v, c in zip(rms, self.cont)],
                    share_of_time_at_a_torque_limit=round(float((np.abs(tau) >= self.limit - 1e-6).any(axis=1).mean()), 3))

    def drop(self, height=0.05, seconds=1.5):
        self.place(self.stand, height)
        z0 = float(self.d.qpos[self.ix.base_q + 2]) - height
        tau, z, tilt = self.run(seconds, self.stand)
        sat = (np.abs(tau) >= self.limit - 1e-6).any(axis=1).mean()
        return dict(height_mm=height * 1000, peak_torque_Nm=self.by_joint(tau), deepest_sag_mm=round((z0 - float(z.min())) * 1000, 1),
                    max_tilt_deg=round(tilt, 2), upright=bool(tilt < 20 and z[-1] > 0.8 * z0), share_of_time_at_a_torque_limit=round(float(sat), 3))

    def get_up(self, crouch, payload=0.0, ramp=1.5, frames=None):
        self.place(crouch, 0.002)
        goal_z = None
        t0, t1 = 0.5, 0.5 + ramp

        def target(t):
            s = min(max((t - t0) / ramp, 0.0), 1.0)
            s = s * s * (3 - 2 * s)
            return crouch + s * (self.stand - crouch)

        tau, z, tilt = self.run(t1 + 1.5, target, payload, frames)
        self_z = float(z[-1])
        self.place(self.stand, 0.0)
        goal_z = float(self.d.qpos[self.ix.base_q + 2])
        sat = (np.abs(tau) >= self.limit - 1e-6).any(axis=1).mean()
        return dict(payload_kg=round(payload, 2), reached_mm=round(self_z * 1000, 1), standing_height_mm=round(goal_z * 1000, 1),
                    up=bool(tilt < 20 and self_z > goal_z - 0.025), max_tilt_deg=round(tilt, 2), peak_torque_Nm=self.by_joint(tau),
                    share_of_time_at_a_torque_limit=round(float(sat), 3))

    # ---- what the standing robot measures
    def measure(self):
        m, d = self.m, self.d
        self.place(self.stand, 0.0)
        feet = {leg: d.geom_xpos[g].copy() for leg, g in zip(CM.LEGS, self.feet)}
        com = d.subtree_com[self.base].copy()
        lo, hi = np.full(3, 9.0), np.full(3, -9.0)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or b == 0 or m.geom_group[g] >= 3 or m.body(b).name.startswith(CM.ARM_PREFIX):
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        track = feet["FL"][1] - feet["FR"][1]
        front, rear = feet["FL"][0], feet["BL"][0]
        dof = {k: m.joint(f"FL_{k}_joint").dofadr[0] for k in ("collar", "hip", "knee")}
        inertia = {}
        if self.kind == "capstan":                    # what each motor turns when the other two hold still, with crank and rod following
            cr, ro = (m.joint(f"FL_{k}_joint").dofadr[0] for k in ("crank", "rod"))
            moves = dict(collar={dof["collar"]: 1.0}, hip={dof["hip"]: 1.0, dof["knee"]: -1.0, cr: -1.0, ro: 1.0}, knee={dof["knee"]: 1.0, cr: 1.0, ro: -1.0})
        else:                                         # the mass matrix's diagonal: the leg beyond the joint, plus the rotor
            moves = {k: {v: 1.0} for k, v in dof.items()}
        for k, mv in moves.items():
            e, res = np.zeros(m.nv), np.zeros(m.nv)
            for i, c in mv.items():
                e[i] = c
            mujoco.mj_mulM(m, d, res, e)
            inertia[k] = float(e @ res)
        legs = sum(float(m.body_mass[b]) for b in range(m.nbody) if any(m.body(b).name.startswith(l + "_") for l in CM.LEGS))
        hip_z = float(d.xpos[m.body("FL_thigh_link").id][2])
        return dict(
            mass_kg=round(self.mass, 2), moving_leg_links_kg=round(legs, 2), hip_axis_above_floor_mm=round(hip_z * 1000),
            belly_above_floor_mm=round(float(d.qpos[self.ix.base_q + 2] - self.belly) * 1000),
            centre_of_mass_above_floor_mm=round(float(com[2]) * 1000), centre_of_mass_ahead_of_the_middle_of_the_feet_mm=round(float(com[0] - (front + rear) / 2) * 1000, 1),
            track_mm=round(float(track) * 1000), wheelbase_mm=round(float(front - rear) * 1000),
            tips_sideways_at_deg=round(math.degrees(math.atan((track / 2 - abs(com[1])) / com[2])), 1),
            tips_forward_or_back_at_deg=round(math.degrees(math.atan(min(front - com[0], com[0] - rear) / com[2])), 1),
            length_mm=round(float(hi[0] - lo[0]) * 1000), width_mm=round(float(hi[1] - lo[1]) * 1000), height_without_arm_mm=round(float(hi[2]) * 1000),
            inertia_each_motor_turns_kgm2={k: round(v, 4) for k, v in inertia.items()},
            peak_torque_Nm={k: float(self.limit[i]) for i, k in enumerate(("collar", "hip", "knee"))},
            peak_acceleration_of_a_free_leg_rad_s2={k: round(float(self.limit[i]) / inertia[k]) for i, k in enumerate(("collar", "hip", "knee"))},
        )

    def shot(self, az, el, dist, lookat, qpos=None, cutaway=False):
        if qpos is not None:
            self.d.qpos[:] = qpos
            mujoco.mj_forward(self.m, self.d)
        r = mujoco.Renderer(self.m, H, W)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        opt = mujoco.MjvOption()
        if cutaway:
            opt.geomgroup[1] = 0
        r.update_scene(self.d, camera=cam, scene_option=opt)
        im = Image.fromarray(r.render().copy())
        r.close()
        return im


def font(size, bold=False):
    for name in (("arialbd.ttf",) if bold else ()) + ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


VIEWS = {"from the front left": (225, -14, 1.42, (0.02, 0.0, 0.27)), "from the left side": (270, -3, 1.42, (0.0, 0.0, 0.30)),
         "from the front": (180, -3, 1.30, (0.0, 0.0, 0.30)), "from above": (90, -89, 1.5, (0.0, 0.0, 0.2))}


def sheet(twins, measures, path):
    pad, head, label, foot = 28, 78, 40, 150
    out = Image.new("RGB", (len(twins) * W + (len(twins) + 1) * pad, head + len(VIEWS) * (H + label) + foot), "white")
    dr = ImageDraw.Draw(out)
    titles = dict(capstan="CHASE: rewound TYI 5008, 1 mm DM20 rope, 21:1 hip and knee")
    for c, kind in enumerate(twins):
        t, ms = twins[kind], measures[kind]
        t.place(t.stand, 0.0)
        x = pad + c * (W + pad)
        dr.text((x, 20), titles[kind], fill="#111111", font=font(38, True))
        for i, (view, (az, el, dist, look)) in enumerate(VIEWS.items()):
            y = head + i * (H + label)
            out.paste(t.shot(az, el, dist, look), (x, y))
            dr.rectangle([x, y, x + W - 1, y + H - 1], outline="#C8CCD0")
            dr.text((x + 8, y + H + 5), view, fill="#555555", font=font(24))
        y = head + len(VIEWS) * (H + label) + 6
        for line in (f"{ms['mass_kg']:.1f} kg with the arm.  {ms['length_mm']} long, {ms['width_mm']} wide over the legs, hip axis {ms['hip_axis_above_floor_mm']} mm above the floor.",
                     f"Feet {ms['track_mm']} mm apart side to side and {ms['wheelbase_mm']} mm front to back; centre of mass {ms['centre_of_mass_above_floor_mm']} mm up.",
                     "All twelve motors and their driver boards are inside the body; only thigh, rod and shank hang below." if kind == "capstan"
                     else "Red: driver board covers on the backs of the twelve units."):
            dr.text((x, y), line, fill="#111111", font=font(25))
            y += 34
    out.save(path)


def leg_sheet(t, frames, path):
    """Where the drives are, and the twin getting up from its lowest crouch in simulation."""
    t.place(t.stand, 0.0)
    close = [t.shot(240, -8, 0.90, (0.215, 0.15, 0.30)), t.shot(240, -8, 0.90, (0.215, 0.15, 0.30), cutaway=True), t.shot(262, -52, 0.60, (0.232, 0.125, 0.42), cutaway=True)]
    box = (int(W * 0.10), int(H * 0.06), int(W * 0.90), int(H * 0.90))
    strip = [t.shot(225, -10, 1.75, (0.0, 0.0, 0.24), q).crop(box) for k, q in sorted(frames.items())]
    pad, head, label = 24, 70, 40
    sw = (3 * W + 2 * pad) // len(strip)
    sh = int(strip[0].height * (sw - pad // 2) / strip[0].width)
    out = Image.new("RGB", (3 * W + 4 * pad, head + H + label + 60 + sh + label + 20), "white")
    dr = ImageDraw.Draw(out)
    dr.text((pad, 16), "Capstan dog, fifth draft: where the drives are, and the twin getting up from its lowest crouch (simulated)", fill="#111111", font=font(36, True))
    for i, (im, cap) in enumerate(zip(close, ("front left leg from outside: thigh, rod and shank below the carriage's outer plate",
                                              "the same with the outer skin taken off: both rope sectors turn on the hip axis; the helper spring is behind the shank",
                                              "front left carriage from above and outside, skin and lid off: two sectors, two motors, inner plate, boards under red covers"))):
        x = pad + i * (W + pad)
        out.paste(im, (x, head))
        dr.rectangle([x, head, x + W - 1, head + H - 1], outline="#C8CCD0")
        dr.text((x + 6, head + H + 5), cap, fill="#555555", font=font(23))
    y = head + H + label + 50
    dr.text((pad, y - 36), "Getting up from its lowest crouch, each motor on its own controller, torque held to each motor's peak:", fill="#111111", font=font(26, True))
    dt = t.m.opt.timestep
    for i, (im, (k, q)) in enumerate(zip(strip, sorted(frames.items()))):
        x = pad + i * (sw + pad // 2)
        out.paste(im.resize((sw - pad // 2, sh)), (x, y))
        dr.text((x + 6, y + sh + 2), f"{k * dt:.1f} s", fill="#555555", font=font(23))
    out.save(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    twins = {"capstan": Twin("capstan")}
    rep = dict(method="MuJoCo, 9.81 m/s2, kp 150 / kd 5 at each motor's output with torque clipped to each motor's peak, arm stowed; masses as drawn with a 10 percent margin. "
                      "Capstan dog: torques are per motor (abduction, hip motor, knee motor); its knee motor turns hip + knee",
               not_tested="walking, turning and pushes: those are capstan_real.py's, on the trained gait")
    measures = {}
    for kind, t in twins.items():
        ms = measures[kind] = t.measure()
        own = t.mass
        cases = dict(standing=t.standing(), with_5_kg=t.standing(5.0), with_its_own_weight_again=t.standing(own), dropped_50_mm=t.drop())
        hold = cases["standing"]["holding_torque_Nm"]
        cont = {k: round(float(v), 1) for k, v in zip(("collar", "hip", "knee"), t.cont)}
        cases["knee_holding_torque_over_expected_continuous"] = round(hold[2] / cont["knee"], 3)
        cases["hip_holding_torque_over_expected_continuous"] = round(hold[1] / cont["hip"], 3)
        rep[kind] = dict(measured=ms, expected_continuous_torque_Nm=cont, cases=cases)
        print(kind, json.dumps(ms))
        for n, c in cases.items():
            print("   ", n, c)
    t = twins["capstan"]
    a = math.radians(15.0)
    side = dict(shifted_15_deg=t.standing(collar=[a, a, a, a]), spread_15_deg=t.standing(collar=[-a, a, -a, a]),
                shifted_15_deg_with_its_own_weight_again=t.standing(t.mass, collar=[a, a, a, a]),
                trot_on_the_spot=t.trot(0.0), side_step_trot=t.trot(8.0), side_step_trot_wide=t.trot(14.0))
    rep["capstan"]["cases"].update(side)
    for k, v in side.items():
        print("   ", k, v)
    # the same dog if the hand-rewound motors come out weaker than the ones Aaed Musa measured: four fifths of the torque
    rep["motors"] = dict(drawn=DRAWN)
    weak = dict(DRAWN, name=DRAWN["name"] + ", four fifths of the measured torque", peak_Nm=0.8 * DRAWN["peak_Nm"], cont_Nm=0.8 * DRAWN["cont_Nm"])
    for key, mot, ratio in (("capstan_weaker_rewind", weak, KM.RATIO),):
        v = Twin("capstan", mot, ratio)
        c = dict(standing=v.standing(), with_5_kg=v.standing(5.0), with_its_own_weight_again=v.standing(v.mass), dropped_50_mm=v.drop(),
                 getting_up_from_a_crouch=v.get_up(KM.CROUCH), trot_on_the_spot=v.trot(0.0), side_step_trot=v.trot(8.0))
        rep[key] = dict(motor=mot["name"], ratio=ratio, mass_kg=round(v.mass, 2), peak_torque_Nm=[round(float(x), 1) for x in v.limit[:3]],
                        expected_continuous_torque_Nm=[round(float(x), 1) for x in v.cont], no_load_speed_rad_s=None, cases=c)
        print(key, rep[key]["mass_kg"], rep[key]["peak_torque_Nm"], rep[key]["expected_continuous_torque_Nm"])
        for k, x in c.items():
            print("   ", k, x)
    n = int(round(3.5 / t.m.opt.timestep))
    frames = {k: None for k in (0, int(0.9 / t.m.opt.timestep), int(1.4 / t.m.opt.timestep), int(2.0 / t.m.opt.timestep), n - 1)}
    up = t.get_up(KM.CROUCH, frames=frames)
    rep["capstan"]["cases"]["getting_up_from_a_crouch"] = up
    print("    get up", up)
    lo, hi = 0.0, 40.0
    if up["up"]:
        for _ in range(7):                                  # the heaviest load it still gets up with
            mid = (lo + hi) / 2
            if t.get_up(KM.CROUCH, payload=mid)["up"]:
                lo = mid
            else:
                hi = mid
        rep["capstan"]["cases"]["heaviest_load_it_gets_up_with_kg"] = round(lo, 1)
        print("    heaviest load it gets up with:", round(lo, 1), "kg")
    v = KM.VARIANT                                          # each leg layout keeps its own results: *_knees_back is the main one, no suffix the mirrored one
    rep["knees"] = "back" if KM.KNEES_BACK else "front legs mirror the rear legs"
    json.dump(rep, open(os.path.join(OUT, f"capstan_twin{v}.json"), "w", encoding="utf-8"), indent=1)
    sheet(twins, measures, os.path.join(OUT, f"capstan_dog_twin{v}.png"))
    leg_sheet(t, frames, os.path.join(OUT, f"capstan_dog_leg{v}.png"))
    print(f"wrote capstan_twin{v}.json, capstan_dog_twin{v}.png, capstan_dog_leg{v}.png in", os.path.relpath(OUT, KM.ROOT))


if __name__ == "__main__":
    main()
