"""The simulated dog walks to a named object using only what its camera shows.

    request (text, or audio through voice.py) -> command.parse -> the object's name
    colour image -> detector -> a box        depth image + box -> the object's position in the body's frame (locate.py)
    depth image under the box -> the edge of the table the object stands behind, and which way it faces
    position and edge -> forward, sideways and turning speed -> the trained walk kbr_trote2_1r on the non-ideal drive

The scene, the dog, the drive and the walk are sim/capstan's, imported and not edited. The fetch demonstration there
steers by the body's position from the simulator and is told where the bottle is; here the simulator's truth is used
only to score the run afterwards.

What the robot is given, and nothing else:
    the camera's colour and depth images, ten a second, each acted on LATENCY seconds after it was taken
    its own turn rate, as a gyro gives it (noise and a bias, GYRO_*)
    the speed it asked the walk for. It has no measurement of the speed it got: between sightings it assumes the walk
    did what it was told (the walk is trained without a body-speed reading too). Leg odometry would do better and is
    not written.

How it moves:
    search     turn on the spot until the object is seen in 3 of 5 frames
    approach   keep facing the object, and walk (forward and sideways together) to a point square in front of the
               table edge, STAGE metres back from where it will stand
    final      straight in to the standing point, nose NOSE_GAP short of the edge, object dead ahead; small commands
               like capstan_demo's dock. The object leaves the camera's view in the last 0.2 to 0.4 m (the lens is
               level, 0.5 m above the floor, and the table top is higher): from there the robot goes on what it remembers.
    stand      legs to the standing pose, as the demonstration does before the arm works

With --pick the arm then picks the object up from where the robot believes it is (the demonstration's own arm motion,
given the estimate in place of the simulator's position).

    .venv/Scripts/python perception/sim_fetch.py "bring me my medicine" --pick --out perception/out/fetch.npz
    .venv/Scripts/python perception/sim_fetch.py "find the bottle" --detector model     # the pretrained detector (needs perception-env)
"""
import argparse
import json
import os
import sys
from collections import deque
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim", "capstan"))
import capstan_demo as cd  # noqa: E402
from capstan_gait import ct, sc  # noqa: E402
import command  # noqa: E402
import locate  # noqa: E402
from objects import BY_NAME  # noqa: E402
from sim_camera import POLICY, SimCamera, _renderer  # noqa: E402

FRAME_EVERY = 5            # policy steps between camera frames: 10 a second (requirement FR-9)
LATENCY = 0.10             # s from a frame being taken to its detection being acted on
DETECT_SCALE = 1           # with a pretrained detector, the colour image it is given is this many times the working size each way
                           # (2 was tried: 13 detector passes a searched frame instead of 5, and it arrived no more often)
TILE_EVERY = 2             # searching with tiles, a frame is taken every FRAME_EVERY x this many policy steps (5 a second)
TILE_LATENCY = 0.30        # s from frame to action when the whole image is searched in tiles (5 detector passes; 13 at twice the size)
FOLLOW_FOR = 1.5           # s without a sighting before the robot stops looking only where it believes the object is
GYRO_NOISE = 0.02          # rad/s, one standard deviation a reading (a small MEMS gyro; the walk itself is trained under +-0.2)
GYRO_BIAS = 0.005          # rad/s, the largest constant error
SPEED_LAG = 0.25           # s: the walk reaches a commanded speed about this long after it is asked
NOSE = 0.544               # m from the middle of the body to the nose (sim/chase/scene.py)
NOSE_GAP = 0.10            # m the nose stops short of the table edge
STAGE = 0.35               # m behind the standing point where the robot squares up
NO_EDGE_STANDOFF = 0.734   # m from the middle of the body to the object when no table edge is found
REACH = (0.20, 0.36)       # m from the arm's pan axis to the object that the arm picks at (the demonstration's is 0.32)
MAX_INSET = 0.14           # m: an object further than this behind an edge is out of the arm's reach from that side of the table
ORBIT = (1.15, 1.6)        # m: the distance kept from the object while walking round to another side of the table
PAN_AHEAD = 0.413          # m from the middle of the body to the arm's pan axis
ARRIVED = dict(along_m=0.05, across_m=0.05, heading_deg=10.0)       # what counts as having arrived


@dataclass
class Layout:
    """One room: where the table and the object are and where the dog starts. The table's near edge faces -y."""
    table: tuple = sc.TABLE_A["centre"]
    bottle: tuple = sc.BOTTLE_START
    start: tuple = sc.START
    yaw: float = 0.0

    @property
    def edge_y(self):
        return self.table[1] - sc.TABLE_A["size"][1] / 2

    def ideal(self):
        """Where the body's middle should end, and its heading: nose NOSE_GAP short of the edge, the object dead ahead."""
        return np.array([self.bottle[0], self.edge_y - NOSE_GAP - NOSE]), np.pi / 2


def random_layout(rng):
    """A table against the back wall somewhere along it, the bottle somewhere along its near edge, the dog 1.3 to 3 m
    in front, up to 50 degrees to either side of square, facing any way."""
    tx, ty = rng.uniform(0.6, 3.2), rng.uniform(0.35, 0.9)
    bx = tx + rng.uniform(-0.18, 0.18)
    by = ty - sc.TABLE_A["size"][1] / 2 + rng.uniform(0.07, 0.11)
    while True:
        dist, side = rng.uniform(1.3, 3.0), np.radians(rng.uniform(-50, 50))
        sx, sy = bx + dist * np.sin(side), by - dist * np.cos(side)
        if sc.ROOM["x0"] + 0.9 < sx < 3.6 and sc.ROOM["y0"] + 0.9 < sy:          # clear of the walls, the other table and the sofa
            return Layout((tx, ty), (bx, by), (sx, sy), float(rng.uniform(-np.pi, np.pi)))


@dataclass
class Sighting:
    step: int                  # the policy step its frame was taken at
    p: np.ndarray              # the object in the body's frame, metres
    box: tuple
    score: float
    edge: tuple | None         # (a point on the table's edge, the direction square into the table, which end is nearer), body frame, or None
    late: int = 5              # policy steps from its frame to its being acted on


def find_edge(depth, box, K, z_obj, to_body, obj_xy, half_width_m=0.28):
    """The table edge under a detection box, from the depth image: a point on it, the direction square into the
    table (both on the floor plane of the body's frame), and which way along the edge its nearer end lies as seen
    from the object (+1 to the robot's left, -1 to its right, 0 if it runs on past the strip both ways). None if there
    is no straight near surface there.

    Under the object the camera sees the front of the surface it stands on. In a strip below the box, each column's
    near depth is a point on that front; a straight line through those points (outliers dropped twice) is the edge.
    Written for a surface the camera looks up at or level with (the fetch scene's table is 0.1 m above the lens)."""
    x0, y0, x1, y1 = box[:4]
    H, W = depth.shape
    r0, r1 = int(np.clip(y1 - 1, 0, H - 1)), int(np.clip(y1 + max(8.0, 0.6 * (y1 - y0)), 0, H))
    half = half_width_m * K[0, 0] / z_obj
    c0, c1 = int(np.clip((x0 + x1) / 2 - half, 0, W - 1)), int(np.clip((x0 + x1) / 2 + half, 0, W))
    if r1 - r0 < 3 or c1 - c0 < 30:
        return None
    strip = depth[r0:r1, c0:c1].astype(float)
    strip[(strip <= 0) | (strip > z_obj + 0.03) | (strip < z_obj - 0.40)] = np.nan       # the edge is no further than the object and not far in front of it
    enough = np.sum(np.isfinite(strip), axis=0) >= 2
    if enough.sum() < 30:
        return None
    with np.errstate(all="ignore"):
        z = np.nanpercentile(strip[:, enough], 20, axis=0)
    u = np.arange(c0, c1)[enough] + 0.5
    v = (r0 + r1) / 2.0
    pts = np.array([to_body(locate.deproject(ui, v, zi, K))[:2] for ui, zi in zip(u, z)])
    keep = np.ones(len(pts), bool)
    cut = _corner(pts)
    if cut is not None:                                          # the strip runs round a corner of the table: keep the face under the object
        mine = int(np.argmin(np.abs(u - (x0 + x1) / 2)))
        keep = np.arange(len(pts)) < cut if mine < cut else np.arange(len(pts)) >= cut
    for _ in range(3):                                           # x = a y + b, dropping what lies off the line
        if keep.sum() < 30:
            return None
        a, b = np.polyfit(pts[keep, 1], pts[keep, 0], 1)
        res = pts[:, 0] - (a * pts[:, 1] + b)
        s = max(0.006, 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))))
        keep = np.abs(res) < 2.5 * s
    if np.ptp(pts[keep, 1]) < 0.2:                               # a line fixed over less than 0.2 m says little about which way the edge faces
        return None
    n = np.array([1.0, -a]) / np.hypot(1.0, a)                   # square to the edge, away from the robot
    along = pts[keep] @ np.array([-n[1], n[0]]) - float(obj_xy @ np.array([-n[1], n[0]]))      # each edge point, along the edge from the object, left positive
    left, right = float(np.percentile(along, 98)), float(-np.percentile(along, 2))
    side = 0 if min(left, right) > half_width_m - 0.05 else (1 if left < right else -1)
    return np.array([b, 0.0]), n, side


def _misfit(pts):
    """A straight line through points by total least squares: (sum of squared distances off it, its direction)."""
    c = pts - pts.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    return float(w[0]), v[:, 1]


def _corner(pts, least=24, step=4):
    """If points in order along a strip lie on two straight lines meeting at a corner far better than on one, the
    index where the second line starts; otherwise None. Seen from a diagonal, the strip under an object near the
    table's corner holds the front of the table and its side; one line through both is a face the table does not have."""
    n = len(pts)
    if n < 3 * least:
        return None
    one, _ = _misfit(pts)
    best = None
    for k in range(least, n - least + 1, step):
        (a, da), (b, db) = _misfit(pts[:k]), _misfit(pts[k:])
        if best is None or a + b < best[0]:
            best = (a + b, k, da, db)
    two, k, da, db = best
    turn = np.degrees(np.arccos(min(1.0, abs(float(da @ db)))))
    if np.sqrt(one / n) > 0.008 and two < 0.35 * one and turn > 25.0:
        return k
    return None


class Track:
    """What the robot believes: where the object and the table edge are in its own frame. Moved every policy step by
    the robot's own motion as it estimates it, pulled toward each new sighting."""

    def __init__(self):
        self.p = None                  # object, body frame (x forward, y left, z up)
        self.n = None                  # unit vector square into the table, body frame, floor plane
        self.inset = None              # m from the edge to the object, along n
        self.side = 0                  # which way along the edge its nearer end is: +1 left, -1 right
        self.other = 0                 # sightings in a row of an edge facing another way than the one believed
        self.sightings = 0
        self.since = 1e9               # s since the last sighting

    def move(self, v, w, dt):
        """The body moved at v (forward, left) and turned at w for dt: everything fixed in the room moves the other way."""
        self.since += dt
        if self.p is None:
            return
        c, s = np.cos(-w * dt), np.sin(-w * dt)
        R = np.array([[c, -s], [s, c]])
        self.p[:2] = R @ (self.p[:2] - np.asarray(v) * dt)
        if self.n is not None:
            self.n = R @ self.n

    def shift(self, T):
        """The body moved by a known amount (T carries a point fixed in the room from the old body frame to the new)."""
        if self.p is not None:
            self.p = locate.apply(T, self.p)
            if self.n is not None:
                self.n = T[:2, :2] @ self.n
                self.n /= np.linalg.norm(self.n)

    def see(self, p, edge, gain=0.35):
        first = self.p is None or self.since > 1.5 or np.linalg.norm(p[:2] - self.p[:2]) > 0.25
        self.p = np.array(p, float) if first else self.p + gain * (np.asarray(p) - self.p)
        if edge is not None:
            e, n, side = edge
            inset = float((self.p[:2] - e) @ n)
            if 0.0 < inset < 0.7:                                # an object further in than that is not standing behind this edge
                turned = self.n is not None and float(self.n @ n) < np.cos(np.radians(25.0))
                self.other = self.other + 1 if turned else 0
                if self.n is None or first or self.other >= 2:   # a new edge, or the robot has come round to another side of the table
                    self.n, self.inset, self.side, self.other = n, inset, side, 0
                elif not turned:
                    self.n = self.n + 0.25 * (n - self.n)
                    self.n /= np.linalg.norm(self.n)
                    self.inset += 0.25 * (inset - self.inset)
                    self.side = side or self.side
        self.sightings += 1
        self.since = 0.0

    def reachable(self):
        """Can the arm reach the object from the side of the table whose edge is believed?"""
        return self.n is None or self.inset <= MAX_INSET

    def goal(self):
        """Where the body's middle should stand and which way it should face, in the body's own frame now."""
        if self.n is not None:
            n, dist = self.n, self.inset + NOSE_GAP + NOSE
        else:
            n, dist = self.p[:2] / np.linalg.norm(self.p[:2]), NO_EDGE_STANDOFF
        return self.p[:2] - dist * n, float(np.arctan2(n[1], n[0])), n


class Fetch(cd.Demo):
    def __init__(self, layout=None, detector="oracle", thing="bottle", policy=POLICY, world="typical", seed=0, verbose=True,
                 size=(1024, 768), camera=None, film=None):
        self.layout = layout or Layout()
        keep = dict(TABLE_A=sc.TABLE_A, BOTTLE_START=sc.BOTTLE_START, START=sc.START)
        sc.TABLE_A = dict(sc.TABLE_A, centre=tuple(self.layout.table))
        sc.BOTTLE_START, sc.START = tuple(self.layout.bottle), tuple(self.layout.start)
        try:
            super().__init__(verbose=verbose, policy=policy, world=world)
        finally:
            for k, v in keep.items():
                setattr(sc, k, v)
        if self.layout.yaw:
            self.r.reset(xy=self.layout.start, yaw=self.layout.yaw)
            for _ in range(round(0.6 / self.m.opt.timestep)):
                self.r.step()
            self.d.time, self.r.k, self.r.at_limit = 0.0, 0, 0
        self.thing = BY_NAME[thing]
        self.cam = SimCamera(self.m, self.d, size[0], size[1], seed=seed, **dict(dict(colour_scale=1 if detector == "oracle" else DETECT_SCALE), **(camera or {})))
        self.detector = detector
        self.rng = np.random.default_rng(100 + seed)
        self.gyro_bias = float(self.rng.uniform(-GYRO_BIAS, GYRO_BIAS))
        self.track = Track()
        self.pending = deque()                      # sightings waiting out the latency
        self.twists = deque(maxlen=64)              # (v, w, dt) for each policy step, newest last
        self.v_est = np.zeros(2)
        self.steps = 0
        self.log = dict(frames=0, detections=0, edges=0, wrong=0, lost_at_m=None, views=[], tiled_frames=0, detector_passes=0)
        self.mode = "all"                           # how the last frame was searched: "all", "tile" (one tile where the object is believed to be) or "none"
        self.touched = set()
        self.film, self.view, self.said = None, None, ""
        if film:                                     # a picture 15 times a second: the room from outside, what the camera sees, what the robot believes
            import mujoco
            import imageio
            os.makedirs(os.path.dirname(os.path.abspath(film)), exist_ok=True)
            self.film = dict(path=film, n=0, next=0.0, r=_renderer(self.m, 960, 720), cam=mujoco.MjvCamera(),
                             w=imageio.get_writer(film, fps=15, codec="libx264", quality=None, macro_block_size=2,
                                                  ffmpeg_params=["-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]))
        robot = {b for b in range(self.m.nbody) if self.m.body_rootid[b] == self.m.body_rootid[self.m.body("base_link").id]}
        self._robot_geoms = np.array([self.m.geom_bodyid[g] in robot for g in range(self.m.ngeom)])
        self._floor, self._feet = self.m.geom("floor").id, {self.m.geom(f"{leg}_foot_link").id for leg in ("FL", "FR", "BL", "BR")}
        self._bottle_geoms = set(np.nonzero(self.m.geom_bodyid == self.bottle)[0])

    # ---- what the robot senses
    def believed_pixel(self):
        """Where in the working image the object is believed to be, or None if that is outside it."""
        T, K = self.cam.T_body_cam, self.cam.K
        c = T[:3, :3].T @ (self.track.p - T[:3, 3])
        if c[2] < 0.05:
            return None
        u, v = K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]
        return (float(u), float(v)) if -40 < u < self.cam.w + 40 and -40 < v < self.cam.h + 40 else None

    def how_to_look(self):
        """"all": search the whole image; ("tile", pixel): only round where the object is believed to be; "none": it is
        believed to be out of view, so nothing."""
        if self.detector == "oracle" or self.track.p is None:
            return "all"
        at = self.believed_pixel()
        if at is None:
            return "none"
        return ("tile", at) if self.track.since < FOLLOW_FOR else "all"

    @property
    def frame_every(self):
        """Policy steps between camera frames."""
        return FRAME_EVERY * TILE_EVERY if self.detector != "oracle" and self.how_to_look() == "all" else FRAME_EVERY

    def detect(self):
        """Boxes for the wanted object in the working image: (x0, y0, x1, y1, score), best first.

        With a pretrained detector the colour image is DETECT_SCALE times the working one's size. Until the
        object is seen, that image is searched whole and in tiles (5 passes; 13 at twice the size). Once it is being
        followed, only one tile at full size round where it is believed to be is looked at (one pass). If it is
        believed to be out of view, nothing is looked at; if it should be in view and has not been seen for
        FOLLOW_FOR, the tiles again."""
        if self.detector == "oracle":                # the box round the pixels that really are the object: a detector that never errs
            b = self.cam.box_of("bottle")
            self.mode = "all"
            return [(*b[:4], 1.0)] if b else []
        k, how = self.cam.cs, self.how_to_look()
        self.mode = how if isinstance(how, str) else "tile"
        if how == "none":
            return []
        rgb = self.cam.colour(big=True)
        if self.mode == "tile":
            found = self.detector.detect(rgb, self.thing.name, roi=(how[1][0] * k, how[1][1] * k))
            self.log["detector_passes"] += 1
        else:
            found = self.detector.detect(rgb, self.thing.name, tiles=True)
            self.log["tiled_frames"] += 1
            self.log["detector_passes"] += self.detector.passes
        return [(*(x / k for x in d["box"]), d["score"]) for d in found]

    def look(self):
        """Take a frame; queue what it shows to be acted on LATENCY later."""
        cam, K = self.cam, self.cam.K
        boxes = self.detect()
        depth = cam.depth()
        rgb = cam.colour() if self.film else None                # only the film needs the working-size colour image
        self.log["frames"] += 1
        late = round((TILE_LATENCY if self.detector != "oracle" and self.mode == "all" else LATENCY) / (ct.DECIMATION * self.m.opt.timestep))
        truth = cam.box_of("bottle") if self.detector != "oracle" else None
        for box in boxes:
            got = locate.locate(depth, box, K, self.thing.thick_m)
            if got is None:
                continue
            p_cam, _ = got
            w, h = locate.box_size_m(box, p_cam[2], K)
            if not (0.5 * self.thing.size_m[0] <= max(w, h) <= 1.5 * self.thing.size_m[1]):
                continue                                         # the wrong size to be the object
            if truth is None and self.detector != "oracle" or (truth is not None and not _overlap(box, truth)):
                self.log["wrong"] += 1                           # scored, not used: the robot acts on it all the same
            edge = find_edge(depth, box, K, p_cam[2], cam.to_body, cam.to_body(p_cam)[:2])
            self.log["detections"] += 1
            self.log["edges"] += edge is not None
            self.pending.append(Sighting(self.steps, cam.to_body(p_cam), tuple(box), box[4], edge, late))
            self.view = (rgb, depth, box)
            return rgb, depth, box
        self.view = (rgb, depth, None)
        return rgb, depth, None

    def sense(self):
        """One policy step of the robot's own bookkeeping: move what it believes by its own motion, take in what the
        camera showed LATENCY ago."""
        dt = ct.DECIMATION * self.m.opt.timestep
        gyro = float(self.d.qvel[self.r.ix.base_v + 5]) + self.gyro_bias + self.rng.normal(0.0, GYRO_NOISE)
        self.v_est += (np.asarray(self.r.cmd[:2]) - self.v_est) * min(1.0, dt / SPEED_LAG)
        self.twists.append((self.v_est.copy(), gyro, dt))
        self.track.move(self.v_est, gyro, dt)
        if self.steps % self.frame_every == 0:
            self.look()
        while self.pending and self.steps - self.pending[0].step >= self.pending[0].late:
            s = self.pending.popleft()
            ghost = Track()                                      # carry the sighting forward over the motion since its frame
            ghost.p = np.array(s.p, float)
            if s.edge is not None:
                ghost.n = np.array(s.edge[1], float)
                e = np.array([*s.edge[0], 0.0])
            for v, w, dt_ in list(self.twists)[len(self.twists) - (self.steps - s.step):]:
                if s.edge is not None:
                    c, sn = np.cos(-w * dt_), np.sin(-w * dt_)
                    e[:2] = np.array([[c, -sn], [sn, c]]) @ (e[:2] - v * dt_)
                ghost.move(v, w, dt_)
            self.track.see(ghost.p, (e[:2], ghost.n, s.edge[2]) if s.edge is not None else None)
        self.steps += 1

    def go(self, cmd):
        """One policy step: sense, command, simulate."""
        self.sense()
        self.r.cmd[:] = cmd
        self.tick(steps=ct.DECIMATION)
        for c in self.d.contact[:self.d.ncon]:                   # scoring only: what the robot touched besides the floor with its feet
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if self._robot_geoms[a] and not self._robot_geoms[b] and not (a in self._feet and b == self._floor) and c.dist < 0:
                    if b not in self._bottle_geoms or self.phase[0] != "grab":
                        self.touched.add(self.m.geom(b).name)

    def tick(self, seconds=None, steps=None):
        n = steps if steps is not None else max(1, round(seconds / self.m.opt.timestep))
        while n > 0:
            k = min(n, ct.DECIMATION)
            super().tick(steps=k)
            n -= k
            if self.film and self.t >= self.film["next"]:
                self.film["next"] += 1.0 / 15.0
                self.film["w"].append_data(self.picture())
                self.film["n"] += 1

    def picture(self):
        """One film frame: the room, the camera's last colour and depth images with the detection, and the robot's belief in words."""
        import mujoco
        from PIL import Image, ImageDraw
        from capstan_gait import rd
        from sim_camera import depth_picture
        f = self.film
        p = self.d.xpos[self.cam.body]
        c = f["cam"]
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [0.5 * (p[0] + self.layout.bottle[0]), 0.5 * (p[1] + self.layout.bottle[1]), 0.45]
        c.distance, c.azimuth, c.elevation = 3.4, 55, -28
        f["r"].update_scene(self.d, camera=c)
        im = Image.new("RGB", (1440, 720), (245, 245, 243))
        im.paste(Image.fromarray(f["r"].render()), (0, 0))
        dr = ImageDraw.Draw(im)
        if self.view is None or self.view[0] is None:            # before the first frame is asked for
            self.view = (self.cam.colour(), self.cam.depth(), None)
        rgb, depth, box = self.view
        for k, pic in enumerate((rgb, depth_picture(depth))):
            small = Image.fromarray(pic).resize((480, 360))
            im.paste(small, (960, 360 * k))
            if box is not None:
                sx, sy = 480 / self.cam.w, 360 / self.cam.h
                dr.rectangle([960 + box[0] * sx - 2, 360 * k + box[1] * sy - 2, 960 + box[2] * sx + 2, 360 * k + box[3] * sy + 2], outline=(220, 40, 40), width=2)
        dr.text((970, 8), "the dog's camera (colour)", fill=(255, 255, 255), font=rd.font(16, True))
        dr.text((970, 368), "depth (red: none)", fill=(255, 255, 255), font=rd.font(16, True))
        dr.text((16, 12), self.phase[1], fill=(20, 20, 20), font=rd.font(24, True))
        tr = self.track
        if tr.p is not None:
            line = f"believes the {self.thing.name} is {tr.p[0]:.2f} m ahead, {abs(tr.p[1]):.2f} m to the {'left' if tr.p[1] > 0 else 'right'}"
            line += "" if tr.since < 0.3 else f"   (last seen {tr.since:.1f} s ago)"
        else:
            line = f"has not seen the {self.thing.name} yet"
        dr.text((16, 46), line, fill=(40, 40, 40), font=rd.font(18))
        dr.text((16, 72), f"walk command  forward {self.r.cmd[0]:+.2f} m/s   sideways {self.r.cmd[1]:+.2f} m/s   turn {self.r.cmd[2]:+.2f} rad/s",
                fill=(40, 40, 40), font=rd.font(18))
        dr.text((16, 688), f"t = {self.t:5.1f} s    simulated; detector: {'the true box from the simulator' if self.detector == 'oracle' else 'pretrained, ' + self.detector.name}",
                fill=(70, 70, 70), font=rd.font(16))
        return np.asarray(im)

    def close(self):
        """Give back the renderers' memory (each holds an off-screen picture buffer of its own)."""
        self.cam.close()
        if self.film:
            self.film["r"].close()

    def write_film(self):
        self.film["w"].close()
        return self.film["n"]

    # ---- the three stages
    def search(self, timeout=20.0, rate=0.5):
        self.r.policy_on = True
        t_end, recent = self.t + timeout, deque(maxlen=5)
        seen0 = self.track.sightings
        while self.t < t_end:
            self.go([0.0, 0.0, rate])
            if self.steps % self.frame_every == 1:
                recent.append(self.track.sightings > seen0)
                seen0 = self.track.sightings
            if sum(recent) >= 3:
                return True
        return False

    def approach(self, timeout=45.0):
        """Face the object and walk to the staging point; then straight in. Returns 'stood', 'lost' or 'timeout'."""
        tr, t_end, final, good = self.track, self.t + timeout, False, 0

        def push(e, tol, gain, lo, hi):                          # as capstan_demo.dock: an error outside its tolerance gets at least a command the walk acts on
            return 0.0 if abs(e) < tol else float(np.sign(e) * np.clip(gain * abs(e), lo, hi))

        while self.t < t_end:
            if tr.p is None or (tr.since > 6.0 and not final):
                return "lost"
            stand, heading, n = tr.goal()
            bearing = float(np.arctan2(tr.p[1], tr.p[0]))
            if not final and not tr.reachable():                 # the object stands too far in from this side: keep facing it and walk round toward the nearer corner
                self.log["orbit_s"] = round(self.log.get("orbit_s", 0.0) + ct.DECIMATION * self.m.opt.timestep, 2)
                rng_ = float(np.hypot(*tr.p[:2]))
                if abs(bearing) > 0.45:
                    cmd = [0.0, 0.0, float(np.sign(bearing) * np.clip(2.0 * abs(bearing), 0.3, 0.7))]
                else:
                    vx = float(np.clip(0.8 * (rng_ - np.clip(rng_, *ORBIT)), -0.25, 0.3))
                    vy = 0.2 * (tr.side or 1)
                    cmd = [vx, vy, float(np.clip(1.8 * bearing - vy / rng_, -0.6, 0.6))]      # the turn that keeps a sideways walk on a circle, plus the correction
                self.go(cmd)
                continue
            if not final:
                stage = stand - STAGE * n
                final = bool(np.hypot(*stage) < 0.10 and abs(heading) < 0.12 and tr.n is not None) or \
                    bool(tr.n is None and np.hypot(*stand) < 0.10)
            if not final:
                if abs(bearing) > 0.45:                          # the object is near the side of the view or out of it: turn to it first
                    cmd = [0.0, 0.0, float(np.sign(bearing) * np.clip(2.0 * abs(bearing), 0.3, 0.7))]
                else:
                    k = min(1.0, 0.45 / max(1e-6, abs(1.2 * stage[0])), 0.22 / max(1e-6, abs(1.2 * stage[1])))     # both speeds inside what the walk was tested at, direction kept
                    vx, vy = 1.2 * stage[0] * k, 1.2 * stage[1] * k
                    if 1e-3 < np.hypot(vx, vy) < 0.13:           # not less than the walk acts on
                        vx, vy = np.array([vx, vy]) * 0.13 / np.hypot(vx, vy)
                    cmd = [vx, vy, float(np.clip(1.8 * bearing, -0.6, 0.6))]
            else:
                ex, ey, ew = stand[0], stand[1], heading
                inside = abs(ex) < 0.02 and abs(ey) < 0.02 and abs(ew) < 0.04
                good = good + 1 if inside else 0
                if good >= 20:
                    self.r.cmd[:] = 0
                    return "stood"
                cmd = [0.0, 0.0, 0.0] if inside else [push(ex, 0.012, 2.0, 0.12, 0.25), push(ey, 0.012, 2.0, 0.12, 0.15), push(ew, 0.02, 2.5, 0.25, 0.6)]
                if self.log["lost_at_m"] is None and tr.since > 0.5:
                    self.log["lost_at_m"] = round(float(np.hypot(*tr.p[:2]) - self.cam.T_body_cam[0, 3]), 3)
            self.go(cmd)
        self.r.cmd[:] = 0
        return "timeout"

    def feet_in_body(self):
        """The four feet in the body's frame, as the leg joints' angles give them (here read from the simulator's own
        kinematics; on the robot, forward kinematics from the encoders, each off by its zero error)."""
        return np.array([self.cam.world_to_body(self.d.geom_xpos[g]) for g in sorted(self._feet)])

    # ---- scoring, with the simulator's truth
    def score(self):
        r, lay = self.r, self.layout
        ideal_xy, ideal_yaw = lay.ideal()
        c, s = np.cos(ideal_yaw), np.sin(ideal_yaw)
        d = r.pos[:2] - ideal_xy
        true_body = self.cam.world_to_body(self.bottle_pos())
        out = dict(along_m=round(float(c * d[0] + s * d[1]), 4), across_m=round(float(-s * d[0] + c * d[1]), 4),
                   heading_deg=round(float(np.degrees(ct.wrap(r.yaw - ideal_yaw))), 2),
                   object_from_pan_axis_m=round(float(np.hypot(true_body[0] - PAN_AHEAD, true_body[1])), 3),
                   tilt_max_deg=round(self.stats["max_tilt"], 2), touched=sorted(self.touched))
        if self.track.p is not None:
            e = self.track.p - true_body
            out.update(estimate_error_mm=[round(1000 * float(x), 1) for x in e], estimate_error_floor_mm=round(1000 * float(np.hypot(e[0], e[1])), 1))
        out["arrived"] = bool(abs(out["along_m"]) <= ARRIVED["along_m"] and abs(out["across_m"]) <= ARRIVED["across_m"]
                              and abs(out["heading_deg"]) <= ARRIVED["heading_deg"] and not self.touched)
        return out

    def pick_at(self, p_world):
        """The demonstration's pick, told the object is at p_world (the robot's estimate) instead of where it really is."""
        true, calls = self.bottle_pos, [0]

        def believed():
            calls[0] += 1
            return np.array(p_world, float) if calls[0] == 1 else true()

        self.bottle_pos = believed
        try:
            self.pick()
        finally:
            del self.bottle_pos

    def run(self, request="bring me the bottle", pick=False):
        res = dict(request=request, layout=dict(table=self.layout.table, bottle=self.layout.bottle, start=self.layout.start,
                                                yaw_deg=round(float(np.degrees(self.layout.yaw)), 1)))
        cmd = command.parse(request)
        res["command"] = dict(action=cmd.action, thing=cmd.thing, why=cmd.why)
        if not cmd.ok or cmd.thing is None:
            res["outcome"] = "request not understood" if not cmd.ok else "no object in the request"
            return res
        self.thing = BY_NAME[cmd.thing]
        self.set_phase("request", f"Request: {request}")
        self.tick(1.0)
        self.resume()
        outcome = None
        try:
            self.set_phase("search", f"Looking for the {self.thing.name}")
            if not self.search():
                outcome = "never saw it"
            else:
                res["seen_after_s"] = round(self.t, 2)
                self.set_phase("go", f"Walking to the {self.thing.name}")
                outcome = self.approach()
                if outcome == "lost" and self.search():
                    outcome = self.approach()
        except RuntimeError as e:                                # Demo.tick raises when the body tilts past 35 degrees
            outcome = "fell" if "fell" in str(e) else str(e)
        res["outcome"], res["time_s"] = outcome, round(self.t, 2)
        if outcome == "stood":
            before = self.feet_in_body()
            self.stand()
            T, left = locate.fit_rigid(before, self.feet_in_body())      # the feet stayed where they were; the body rose and settled
            self.track.shift(T)
            res["settled_by_mm"] = [round(1000 * float(x), 1) for x in T[:3, 3]]
        res.update(self.score() if outcome != "fell" else dict(arrived=False))
        if outcome != "stood":
            res["arrived"] = False
        res["camera"] = {k: v for k, v in self.log.items() if k != "views"}
        res["share_of_time_a_motor_is_at_its_limit"] = round(self.r.at_limit / max(1, self.r.k), 4)
        if pick and outcome == "stood" and cmd.action == "fetch":
            self.set_phase("grab", f"Picking up the {self.thing.name} where the camera put it")
            try:
                self.pick_at(self.cam.body_to_world(self.track.p))
                res["lift_mm"] = self.checks.get("lift_mm")
                res["picked"] = bool(self.bottle_pos()[2] - (sc.TABLE_A["height"] + sc.BOTTLE_H / 2) > 0.04)
            except Exception as e:
                res["picked"], res["pick_error"] = False, str(e)
            self.tick(0.8)
        return res


def _overlap(a, b):
    """Do two boxes share at least a third of the smaller one?"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h >= small / 3.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("request", nargs="?", default="bring me my medicine")
    ap.add_argument("--detector", default="oracle", choices=("oracle", "model"), help="oracle: the true box from the simulator (tests everything but the detector)")
    ap.add_argument("--seed", type=int, default=None, help="a random room (see random_layout); without it, the demonstration's own room")
    ap.add_argument("--world", default="typical")
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--out", default=None, help="save the run's states (as capstan_demo does) for rendering")
    ap.add_argument("--film", default=None, help="write a video of the run here (.mp4)")
    a = ap.parse_args()
    layout = random_layout(np.random.default_rng(a.seed)) if a.seed is not None else Layout()
    det = "oracle"
    if a.detector == "model":
        import detect
        det = detect.Detector()
    f = Fetch(layout, detector=det, world=a.world, seed=a.seed or 0, film=a.film)
    res = f.run(a.request, pick=a.pick)
    print(json.dumps(res, indent=1, default=float))
    if a.film:
        print("wrote", a.film, f.write_film(), "frames")
    if a.out:
        f.save(a.out)
        print("saved", a.out, len(f.frames), "frames")


if __name__ == "__main__":
    main()
