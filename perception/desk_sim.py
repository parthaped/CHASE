"""The desk in simulation: the SO-101 from its real CAD meshes, a desk, an object and a camera with the OAK-D Lite's geometry.

Three uses, one scene:
    the 3D view of desk_panel.py   the arm as its servos say it stands, the object where the camera sees it, the
                                   camera where the calibration puts it, and a translucent second arm and a line for
                                   what a plan or the trained policy would do before anything moves
    a stand-in for the hardware    desk_panel.py --demo: the camera's pictures are rendered here and the arm is
                                   this model, so every step can be tried with nothing plugged in
    training                       arm_rl.py takes the arm's geometry from the same model file

The arm is TheRobotStudio's SO-101 model and STL meshes (sim/chase/assets/so101, Apache 2.0; SOURCE.txt there),
unchanged. Its base frame is the scene's: x forward, y left, z up, the desk top 2.4 mm below the origin.

    .venv/Scripts/python perception/desk_sim.py --out perception/out/desk_sim.png      # one picture of the scene
"""
import os
import sys
import threading
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arm_model import ASSETS, JOINTS, ArmModel  # noqa: E402
import arm_rl  # noqa: E402
from armlink import ArmError, ArmLink  # noqa: E402

DESK_Z = -0.0024                                   # the desk top in the arm's frame: the underside of the arm's base
BOX_SIZE = (0.110, 0.027, 0.051)                   # the OAK-D Lite's box standing on its long narrow side: long, short, tall (measured by the camera, 2026-12-19)
BLUE = (0.16, 0.42, 0.92)                          # the one colour for what is predicted or planned
COL = dict(printed=(0.91, 0.87, 0.76, 1), servo=(0.09, 0.09, 0.10, 1), desk=(0.90, 0.90, 0.89, 1), ghost=BLUE + (0.30,),
           path=BLUE + (0.95,), camera=(0.14, 0.15, 0.17, 1), box=(0.07, 0.07, 0.08, 1), label=(0.95, 0.95, 0.93, 1))
CAMERA_AT = dict(pos=(0.30, -0.56, 0.36), look=(0.22, 0.0, 0.02))      # the stand-in camera: off to the arm's right, looking down
CAM_FIX = np.diag([1.0, -1.0, -1.0])               # MuJoCo's camera frame (looks along -z, y up) <-> optical (looks along +z, y down)


def look_at(pos, target, up=(0, 0, 1)):
    """The rotation (columns: MuJoCo camera x, y, z in the world) of a camera at pos looking at target."""
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


class Desk:
    """The scene. set_* put things where they are believed (or, for the stand-in, where they really are); view() draws it."""

    def __init__(self, size=BOX_SIZE, ghost=True):
        A = mujoco.mjtGeom
        spec = mujoco.MjSpec.from_file(os.path.join(ASSETS, "so101_new_calib.xml"))
        spec.meshdir = ASSETS
        self._tint(spec)
        if ghost:
            twin = mujoco.MjSpec.from_file(os.path.join(ASSETS, "so101_new_calib.xml"))
            twin.meshdir = ASSETS
            spec.worldbody.add_frame().attach_body(twin.body("base"), "ghost_", "")
        g = spec.visual.global_
        g.offwidth, g.offheight = 1280, 960
        spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 4096, 8
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [0.40, 0.40, 0.41], [0.16, 0.16, 0.16], [0, 0, 0]
        spec.visual.map.znear = 0.005
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         rgb1=[0.965, 0.965, 0.97], rgb2=[0.965, 0.965, 0.97], width=64, height=384)
        for name, rgba, refl in (("desk", COL["desk"], 0.06), ("box", COL["box"], 0.0), ("label", COL["label"], 0.0), ("camera", COL["camera"], 0.0)):
            mat = spec.add_material(name=name, rgba=list(rgba))
            mat.reflectance, mat.specular, mat.shininess = refl, 0.12, 0.2
        w = spec.worldbody
        off = dict(contype=0, conaffinity=0)
        w.add_geom(name="desk", type=A.mjGEOM_BOX, size=[0.42, 0.50, 0.012], pos=[0.22, 0, DESK_Z - 0.012], material="desk", **off)
        w.add_light(name="key", pos=[0.6, -0.8, 1.6], dir=[-0.25, 0.4, -1.0], diffuse=[0.62, 0.62, 0.60], specular=[0.2, 0.2, 0.2],
                    castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        w.add_light(name="fill", pos=[-0.8, 0.8, 1.2], dir=[0.5, -0.5, -0.7], diffuse=[0.18, 0.19, 0.21], specular=[0, 0, 0],
                    castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        self.size = np.asarray(size, float)
        for name, mats in (("object", ("box", "label")), ("object_ghost", (None, None))):
            ob = w.add_body(name=name, mocap=True, pos=[0.24, 0.0, -1.0])
            kw = [dict(material=m_) if m_ else dict(rgba=list(COL["ghost"])) for m_ in mats]
            ob.add_geom(name=name, type=A.mjGEOM_BOX, size=list(self.size / 2), **kw[0], **off)
            ob.add_geom(name=name + "_label", type=A.mjGEOM_BOX, size=[self.size[0] * 0.30, self.size[1] * 0.30, 0.0004], pos=[0, 0, self.size[2] / 2], **kw[1], **off)
        cam = w.add_body(name="oak", mocap=True, pos=list(CAMERA_AT["pos"]), quat=list(quat(look_at(CAMERA_AT["pos"], CAMERA_AT["look"]))))
        cam.add_geom(name="oak_case", type=A.mjGEOM_BOX, size=[0.0455, 0.014, 0.009], pos=[0, 0, 0.011], material="camera", **off)
        cam.add_camera(name="oakd_rgb", fovy=54.0)
        pl = w.add_body(name="place", mocap=True, pos=[0, 0, -1])
        pl.add_geom(name="place", type=A.mjGEOM_BOX, size=[self.size[0] / 2 + 0.004, self.size[1] / 2 + 0.004, 0.0004], rgba=list(BLUE) + [0.45], **off)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.adr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.gadr = np.array([m.joint("ghost_" + j).qposadr[0] for j in JOINTS]) if ghost else None
        self.ghost_geoms = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith("ghost_")]
        for i in self.ghost_geoms:
            m.geom_matid[i] = -1
            m.geom_rgba[i] = (0, 0, 0, 0)
        self.mocap = {n: m.body(n).mocapid[0] for n in ("object", "object_ghost", "oak", "place")}
        self.geoms = {n: [m.geom(n).id, m.geom(n + "_label").id] for n in ("object", "object_ghost")}
        self.rgba = {n: [m.geom_rgba[i].copy() for i in ids] for n, ids in self.geoms.items()}       # a geom with a material keeps MuJoCo's 'use the material' grey
        self.oak_geom, self.place_geom = m.geom("oak_case").id, m.geom("place").id
        self.lock = threading.RLock()
        self.paths = []                              # [(points N x 3, rgba)] drawn as lines in view()
        self._r, self._cam = None, mujoco.MjvCamera()
        self.set_object(None)
        self.set_object(None, ghost=True)
        mujoco.mj_forward(m, self.d)

    @staticmethod
    def _tint(spec):
        for mat in spec.materials:
            dark = "sts3215" in mat.name
            mat.rgba = list(COL["servo"] if dark else COL["printed"])
            mat.specular, mat.shininess = (0.5, 0.6) if dark else (0.18, 0.25)

    # ---- putting things where they are
    def set_arm(self, q6):
        with self.lock:
            self.d.qpos[self.adr[:len(q6)]] = q6

    def set_ghost(self, q6=None, rgba=COL["ghost"]):
        """The second, translucent arm: a pose it is predicted to take, or None to hide it."""
        with self.lock:
            for i in self.ghost_geoms:
                self.m.geom_rgba[i] = rgba if q6 is not None and self.m.geom_group[i] != 3 else (0, 0, 0, 0)
            if q6 is not None:
                self.d.qpos[self.gadr[:len(q6)]] = q6

    def set_size(self, size):
        """The box's long side, short side and height, as the camera measured them."""
        with self.lock:
            self.size = np.asarray(size, float)
            for n, ids in self.geoms.items():
                self.m.geom_size[ids[0]] = self.size / 2
                self.m.geom_size[ids[1]] = [self.size[0] * 0.30, self.size[1] * 0.30, 0.0004]
                self.m.geom_pos[ids[1]] = [0, 0, self.size[2] / 2]
            self.m.geom_size[self.place_geom] = [self.size[0] / 2 + 0.004, self.size[1] / 2 + 0.004, 0.0004]

    def set_object(self, pos, yaw=0.0, ghost=False):
        """The box's middle (arm frame), its long side turned by yaw about the vertical; None hides it. ghost: the translucent one."""
        n = "object_ghost" if ghost else "object"
        with self.lock:
            k = self.mocap[n]
            for i, rgba in zip(self.geoms[n], self.rgba[n]):
                self.m.geom_rgba[i] = rgba if pos is not None else (0, 0, 0, 0)
            if pos is not None:
                self.d.mocap_pos[k] = pos
                self.d.mocap_quat[k] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def set_place(self, xy=None, yaw=0.0):
        """Where the box is to be put: a mark on the desk, or None to hide it."""
        with self.lock:
            k = self.mocap["place"]
            self.d.mocap_pos[k] = (xy[0], xy[1], DESK_Z + 0.0006) if xy is not None else (0, 0, -1)
            self.d.mocap_quat[k] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def set_camera(self, T_arm_cam):
        """The camera where a calibration puts it (arm <- optical frame, 4 x 4), or None to hide it."""
        with self.lock:
            self.m.geom_rgba[self.oak_geom][3] = 0.0 if T_arm_cam is None else 1.0
            if T_arm_cam is not None:
                k = self.mocap["oak"]
                self.d.mocap_pos[k] = T_arm_cam[:3, 3]
                self.d.mocap_quat[k] = quat(T_arm_cam[:3, :3] @ CAM_FIX)

    def camera_pose(self):
        """arm <- optical frame of the scene's camera as it stands (the truth, for the stand-in)."""
        with self.lock:
            mujoco.mj_forward(self.m, self.d)
            c = self.m.camera("oakd_rgb").id
            T = np.eye(4)
            T[:3, :3] = self.d.cam_xmat[c].reshape(3, 3) @ CAM_FIX
            T[:3, 3] = self.d.cam_xpos[c]
            return T

    # ---- drawing (call from one thread only: the renderer's OpenGL context belongs to the thread that made it)
    def view(self, azimuth=140.0, elevation=-24.0, distance=0.95, lookat=(0.17, 0.0, 0.07), width=960, height=720):
        with self.lock:                                      # one graphics context is made at a time (the stand-in camera makes its own under this lock)
            if self._r is None or (self._r.width, self._r.height) != (width, height):
                if self._r is not None:
                    self._r.close()
                self._r = mujoco.Renderer(self.m, height, width)
        c = self._cam
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.azimuth, c.elevation, c.distance = azimuth, elevation, distance
        c.lookat[:] = lookat
        with self.lock:
            mujoco.mj_forward(self.m, self.d)
            self._r.update_scene(self.d, camera=c)
            paths = list(self.paths)
        scn = self._r.scene
        for pts, rgba in paths:
            for a, b in zip(pts[:-1], pts[1:]):
                if scn.ngeom >= scn.maxgeom or np.linalg.norm(np.subtract(b, a)) < 1e-5:
                    continue
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0018, np.asarray(a, float), np.asarray(b, float))
                scn.ngeom += 1
        return self._r.render().copy()

    def close(self):
        if self._r is not None:
            self._r.close()
            self._r = None


# ---------------------------------------------------------------------------------------------------------------------
# The stand-in for the hardware (desk_panel.py --demo)

TRUE_ZERO_ERRORS = np.radians([0.0, 2.5, -3.0, 3.5, 0.0, 0.0])      # what a calibration has to find


class World:
    """What is really on the stand-in desk: an arm whose joint zeros are off, a camera, and a box with contact physics
    (arm_physics.Physics): it moves only if the jaws really push or carry it, and it can be knocked over."""

    def __init__(self, size=BOX_SIZE, seed=0):
        self.desk = Desk(size, ghost=False)
        self.model = ArmModel(offsets=TRUE_ZERO_ERRORS, limits=arm_rl.ARM_LIMITS)
        self.rng = np.random.default_rng(seed)
        self.env = arm_rl.GraspEnv(1, random=False)
        self.env.grab_tol = 0.003
        self.q = np.array([0.0, -1.62, 1.55, 0.95, 0.0, 0.2])        # folded back, resting
        self.cam, self.lock = None, threading.RLock()
        from arm_physics import Physics                      # here, not at the top: arm_physics imports this module
        self.phys, self.quat = Physics(self.desk.size, 0.06), None
        self.place((0.235, 0.09), yaw=0.35)

    def _teleport(self):
        """The arm posed by hand or the box put down by hand: the physics takes both as they are, at rest."""
        p, e = self.phys, self.env
        yaw = float(e.yaw[0])
        mujoco.mj_resetData(p.m, p.d)
        p.d.qpos[p.adr] = self.q
        p.d.ctrl[p.act] = self.q
        p.d.qpos[p.box_adr:p.box_adr + 3] = [e.box[0, 0], e.box[0, 1], DESK_Z + self.desk.size[2] / 2 + 0.0003]
        p.d.qpos[p.box_adr + 3:p.box_adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(p.m, p.d)
        self.quat = None

    def place(self, xy=None, yaw=None):
        """Put the box down somewhere the arm can get to (or at xy), standing on its long narrow side."""
        e = self.env
        if xy is None:
            r, a = self.rng.uniform(0.19, 0.25), self.rng.uniform(-0.5, 0.5)
            xy = (r * np.cos(a), r * np.sin(a))
        with self.lock:
            e.dims[0] = self.desk.size
            e.box[0] = [xy[0], xy[1], DESK_Z + self.desk.size[2] / 2]
            e.yaw[0] = float(np.arctan2(xy[1], xy[0]) + self.rng.uniform(-0.5, 0.5) if yaw is None else yaw)
            e.held[0] = False
            e.q[0] = self.q
            self._teleport()
            self.sync()

    def pose_by_hand(self):
        """Stand-in for moving the unpowered arm by hand: the jaw's tip set down somewhere on or above the desk."""
        nominal = ArmModel(limits=arm_rl.ARM_LIMITS)
        for _ in range(300):
            r, a, z = self.rng.uniform(0.14, 0.36), self.rng.uniform(-0.7, 0.7), self.rng.choice([0.0, 0.0, 0.05, 0.10, 0.16])
            q, e, _ = nominal.ik([r * np.cos(a), r * np.sin(a), DESK_Z + 0.003 + z], which="tip", grasp=None, q0=self.rng.uniform([-0.5, -1.0, 0.2, 0.0, -0.3], [0.5, 0.2, 1.4, 1.0, 0.3]))
            if e < 0.003 and np.linalg.norm(nominal.point(q)[:2] - self.env.box[0, :2]) > 0.09:        # not with the hand in the box
                with self.lock:
                    self.q[:5] = q + TRUE_ZERO_ERRORS[:5]
                    self._teleport()
                    self.sync()
                return True
        return False

    def advance(self, q, dt):
        """The servos are asked for joint angles q (true) and dt seconds pass: the arm and the box go where the physics takes them."""
        p, e = self.phys, self.env
        with self.lock:
            n, was = max(1, int(round(dt / p.m.opt.timestep))), p.d.ctrl[p.act].copy()
            for k in range(n):
                p.d.ctrl[p.act] = was + (np.asarray(q, float) - was) * (k + 1) / n
                mujoco.mj_step(p.m, p.d)
            self.q = p.q
            R = p.d.xmat[p.box_id].reshape(3, 3)
            e.box[0], e.yaw[0] = p.d.xpos[p.box_id], np.arctan2(R[1, 0], R[0, 0])
            e.held[0] = bool(e.box[0, 2] - (DESK_Z + self.desk.size[2] / 2) > 0.003)      # off the desk
            self.quat = p.d.xquat[p.box_id].copy()
            self.sync()

    def sync(self):
        self.desk.set_arm(self.q)
        self.desk.set_object(self.env.box[0], float(self.env.yaw[0]))
        if self.quat is not None:                              # a box that has been tipped is drawn tipped
            self.desk.d.mocap_quat[self.desk.mocap["object"]] = self.quat

    def frame(self):
        """A colour and a depth picture from the stand-in's camera, as OakCamera.frame() gives them."""
        from sim_camera import SimCamera
        with self.desk.lock:                                 # one graphics context is made at a time: the 3D view's thread makes its own under the same lock
            if self.cam is None:
                self.cam = SimCamera(self.desk.m, self.desk.d, 1024, 768, seed=3)
                self.K = self.cam.K
        with self.lock, self.desk.lock:
            self.sync()
            mujoco.mj_forward(self.desk.m, self.desk.d)
            return self.cam.colour(), self.cam.depth()

    def _tip_cam(self):
        T = np.linalg.inv(self.desk.camera_pose())
        return T[:3, :3] @ self.model.point(self.q[:5], "tip") + T[:3, 3]

    def tip_pixel(self):
        """Where the fixed jaw's tip is in the camera's picture (for the stand-in's 'click')."""
        p = self._tip_cam()
        return float(self.K[0, 0] * p[0] / p[2] + self.K[0, 2]), float(self.K[1, 1] * p[1] / p[2] + self.K[1, 2])

    def tip_depth(self):
        return float(self._tip_cam()[2])


# How far from what was asked the real servos came to rest in the first real run (2026-12-20, hand over the box): the elbow
# 2.1 deg short under the arm's weight. The stand-in's servos stop short by the same, so a path that waits for a joint to be
# within a hair of its target is caught here and not on the arm.
SHORT = np.radians([0.4, 0.2, 2.1, -0.2, 0.4, 0.0])


class SimArm(ArmLink):
    """The stand-in arm behind ArmLink's own calls (state, on, off, hold, speed, goto): the servos' speed limit, a
    power-on that takes a second, and readings in servo counts through joint zeros that are a few degrees off."""

    def __init__(self, world, speed=20.0):
        self.w, self.limits = world, {j: tuple(v) for j, v in arm_rl.ARM_LIMITS.items()}
        self.mode, self.msg, self.deg_s = "off", "Torque off. The sliders follow the arm.", float(speed)
        self.target, self.cmd, self.t, self.t_on, self.home = None, None, time.time(), 0.0, None
        self.lock = threading.RLock()
        self.last = self.ask(cmd="state")

    def _counts(self):
        return {j: float(v) for j, v in self.w.model.to_counts(self.w.q).items()}

    def _advance(self):
        now = time.time()
        dt, self.t = min(0.5, now - self.t), now
        if self.mode == "starting" and now >= self.t_on:
            self.mode, self.msg = "on", "Holding. Torque on."
            self.target = self._counts()
            self.cmd = dict(self.target)
        if self.mode == "on":
            step = self.deg_s * dt * 4096.0 / 360.0             # what each servo is asked for moves towards its target at the speed limit
            for j in JOINTS:                                    # as arm_panel.py's Core does it: every servo's goal, the gripper's too, at the one speed limit
                self.cmd[j] += float(np.clip(self.target[j] - self.cmd[j], -step, step))
            self.w.advance(self.w.model.to_rad(self.cmd) + SHORT, dt)

    def ask(self, **req):
        with self.lock:
            self._advance()
            cmd = req.get("cmd")
            if cmd == "on" and self.mode == "off":
                self.mode, self.msg, self.t_on = "starting", "Powering the joints one at a time ...", time.time() + 1.0
                self.home = self._counts()
            elif cmd == "off":
                self.mode, self.msg, self.target = "off", "Torque off.", None
            elif cmd == "hold" and self.mode == "on":
                self.target = self._counts()
                self.cmd = dict(self.target)
            elif cmd == "home" and self.mode == "on":
                self.target = dict(self.home)
            elif cmd == "speed":
                self.deg_s = float(np.clip(req["deg_s"], 5.0, 60.0))
            elif cmd == "goto":
                if self.mode != "on":
                    raise ArmError("The arm is not powered: ask for \"on\" first.")
                for j, v in req["counts"].items():
                    lo, hi = self.limits[j]
                    self.target[j] = float(np.clip(v, lo + 8, hi - 8))
            pos = {j: int(round(v)) for j, v in self._counts().items()}
            self.last = dict(mode=self.mode, msg=self.msg, pos=pos, target=dict(self.target or pos), limits={j: list(v) for j, v in self.limits.items()}, speed=self.deg_s,
                             stat={j: dict(load=0.0, temp=31, volts=12.1) for j in JOINTS})
            return self.last

    def close(self):
        self.ask(cmd="off")


def main():
    import argparse
    import imageio.v3 as iio
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "out", "desk_sim.png"))
    a = ap.parse_args()
    w = World()
    w.q[:] = [0.2, -0.5, 0.8, 0.6, 0.0, 1.2]
    w.sync()
    view = Desk()
    view.set_arm(w.q)
    view.set_object(w.env.box[0], float(w.env.yaw[0]))
    view.set_ghost([-0.35, 0.3, 0.55, 1.0, 0.3, 0.9])
    view.set_place((0.2, -0.1), 0.2)
    view.set_object((0.2, -0.1, 0.06), 0.2, ghost=True)
    view.set_camera(w.desk.camera_pose())
    view.paths = [(np.array([[0.2, 0.1, 0.2], [0.24, 0.05, 0.12], [0.2, -0.1, 0.06]]), COL["path"])]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    iio.imwrite(a.out, view.view())
    rgb, depth = w.frame()
    iio.imwrite(a.out.replace(".png", "_camera.png"), rgb)
    print("wrote", a.out, "and the stand-in camera's view; depth valid on", round(float((depth > 0).mean()), 2), "; the jaw tip is at pixel", [round(v) for v in w.tip_pixel()])


if __name__ == "__main__":
    main()
