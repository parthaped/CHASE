"""An OAK-D Lite on the simulated dog: colour and depth images of the fetch scene as the real camera would give them.

The scene, the dog and its walk are sim/capstan's, imported and not edited. The dog's model already carries a camera
on its head where the OAK-D Lite is drawn ("oakd_rgb"); this file gives that camera the OAK-D Lite's field of view
(perception/oak.py, from Luxonis's figures) in the compiled model held in memory, renders from it, and spoils the
depth the way a stereo pair does:

    what is modelled in the depth      how
    --------------------------------   ----------------------------------------------------------------------------
    error growing with distance        the depth is turned into disparity (focal length x baseline / depth), given
                                       noise of a fraction of a pixel, cut to the 1/8 pixel steps the camera
                                       reports with subpixel on, and turned back: the error grows with distance squared
    nearest and furthest depth         nothing nearer than the largest disparity searched (95 pixels: about 0.35 m,
                                       about 0.2 m with extended disparity), nothing beyond `far`
    shadows beside near objects        the right camera does not see what the left one sees beside a near edge: a
                                       strip to the left of every near-to-far step, as wide as the disparity step, is invalid
    holes                              a small share of pixels dropped at random

    what is not                        plain surfaces without texture (a painted wall) give a real passive stereo pair
                                       holes or wrong depth; here they are as good as textured ones. Motion blur,
                                       rolling shutter, exposure, lens distortion and the 20 to 40 mm between the
                                       colour lens and the left one are not modelled either.

    .venv/Scripts/python perception/sim_camera.py --out docs/perception/sim_view     # writes a colour and a depth picture
"""
import argparse
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim", "capstan"))
import oak  # noqa: E402
from locate import transform  # noqa: E402

POLICY = os.path.join(ROOT, "sim", "policies", "kbr_trote2_1r_policy.pt")


class SimCamera:
    """The dog's head camera as an OAK-D Lite. m, d: the compiled scene and its state."""

    def __init__(self, m, d, width=1280, height=720, name="oakd_rgb", seed=0, disparity_noise_px=oak.DISPARITY_NOISE_PX,
                 extended=False, far=oak.DEPTH_FAR_M, holes=0.02, ideal_depth=False, colour_scale=1):
        """width, height: the size of the depth image, and of the colour image the positions are worked out in.
        colour_scale: the colour image handed to the detector is this many times larger each way (the OAK-D Lite's
        colour sensor has 4208 x 3120 pixels, its stereo pair 640 x 480: the colour image can be far finer than the depth)."""
        self.m, self.d, self.w, self.h, self.cs = m, d, width, height, int(colour_scale)
        self.cid = m.camera(name).id
        # the colour camera's field of view, for the part of the sensor an image of this shape uses
        self.K = oak.rgb_intrinsics(width, height)
        m.cam_fovy[self.cid] = np.degrees(2.0 * np.arctan((height / 2.0) / self.K[1, 1]))
        # MuJoCo's camera looks along its -z with y up; the optical frame looks along +z with y down
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[self.cid])
        self.T_body_cam = transform(R.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), m.cam_pos[self.cid])
        self.body = m.cam_bodyid[self.cid]
        self.renderer = _renderer(m, width, height)
        self.big = _renderer(m, width * self.cs, height * self.cs) if self.cs > 1 else self.renderer
        self.rng = np.random.default_rng(seed)
        self.noise, self.far, self.holes, self.ideal = disparity_noise_px, far, holes, ideal_depth
        # the stereo pair's focal length at the size the depth is computed at, scaled to this image's width
        self.fB = oak.stereo_focal_px() * oak.BASELINE_M                       # pixels x metres, at the stereo pair's own resolution
        self.max_disp = oak.MAX_DISPARITY_PX * (2 if extended else 1)
        self.near = self.fB / self.max_disp

    def colour(self, big=False):
        """The colour image at the working size, or (big) at the size the detector is given."""
        r = self.big if big else self.renderer
        r.update_scene(self.d, camera=self.cid)
        return r.render().copy()

    def close(self):
        self.renderer.close()
        if self.big is not self.renderer:
            self.big.close()

    def true_depth(self):
        """Metres along the lens axis, exact."""
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=self.cid)
        z = r.render().copy()
        r.disable_depth_rendering()
        return z

    def segments(self):
        """For each pixel, the id of the geom seen there (-1 for none)."""
        r = self.renderer
        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=self.cid)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        return np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)

    def depth(self, z=None):
        """The depth image as the stereo pair would give it: metres along the lens axis, 0 where it has none."""
        z = self.true_depth() if z is None else z
        if self.ideal:
            return z
        ok = (z > self.near) & (z < self.far)
        disp = np.where(ok, self.fB / np.maximum(z, 1e-6), 0.0)
        # the strip the right camera cannot see: left of a step from near (large disparity) to far, as wide as the step,
        # in pixels of this image (the disparity is in pixels of the stereo pair's own width)
        scale = self.w / oak.STEREO_W
        step = np.zeros_like(disp)
        step[:, :-1] = disp[:, 1:] - disp[:, :-1]                      # > 0: the pixel to the right is nearer
        ys, xs = np.nonzero(step > 1.0)
        shadow = np.zeros(disp.shape, bool)
        for y, x, s in zip(ys, xs, step[ys, xs]):
            shadow[y, max(0, x - int(round(s * scale)) + 1):x + 1] = True
        noisy = disp + self.rng.normal(0.0, self.noise, disp.shape)
        noisy = np.round(noisy * oak.SUBPIXEL_STEPS) / oak.SUBPIXEL_STEPS
        ok &= ~shadow & (noisy >= 1.0) & (noisy <= self.max_disp) & (self.rng.random(disp.shape) >= self.holes)
        return np.where(ok, self.fB / np.maximum(noisy, 1e-6), 0.0).astype(np.float32)

    def frame(self):
        """One colour image and the depth image aligned to it."""
        return self.colour(), self.depth()

    def to_body(self, p_cam):
        """A point in the camera's frame, in the body's."""
        return self.T_body_cam[:3, :3] @ np.asarray(p_cam, float) + self.T_body_cam[:3, 3]

    def body_to_world(self, p_body):
        return self.d.xpos[self.body] + self.d.xmat[self.body].reshape(3, 3) @ np.asarray(p_body, float)

    def world_to_body(self, p_world):
        return self.d.xmat[self.body].reshape(3, 3).T @ (np.asarray(p_world, float) - self.d.xpos[self.body])

    def box_of(self, body_name, seg=None):
        """The box round the visible pixels of a body (the detection a perfect detector would give), or None."""
        seg = self.segments() if seg is None else seg
        b = self.m.body(body_name).id
        geoms = np.nonzero(self.m.geom_bodyid == b)[0]
        ys, xs = np.nonzero(np.isin(seg, geoms))
        if ys.size < 12:
            return None
        return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1), int(ys.size)


def _renderer(m, width, height):
    """An off-screen renderer of this size. MuJoCo sizes each renderer's off-screen buffer from the model at the moment
    the renderer is made, so the model's figure is set to just this size for that moment and put back (the scene asks
    for a far larger buffer than these images need, and every renderer would hold one)."""
    g = m.vis.global_
    keep = g.offwidth, g.offheight
    g.offwidth, g.offheight = width, height
    try:
        return mujoco.Renderer(m, height, width)
    finally:
        g.offwidth, g.offheight = keep


def depth_picture(z, far=4.0):
    """A depth image as a picture: near bright, far dark, no depth red."""
    g = np.clip(1.0 - z / far, 0.0, 1.0)
    img = np.stack([g, g, g], -1)
    img[z <= 0] = [0.75, 0.1, 0.1]
    return (255 * img).astype(np.uint8)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "perception", "sim_view"))
    ap.add_argument("--at", type=float, nargs=3, default=[2.05, -1.6, 90.0], help="where the dog stands: x, y in metres and heading in degrees")
    a = ap.parse_args()
    import imageio.v3 as iio
    import capstan_demo as cd
    demo = cd.Demo(verbose=False, policy=POLICY)
    demo.r.reset(xy=a.at[:2], yaw=np.radians(a.at[2]))
    for _ in range(200):
        demo.r.step()
    cam = SimCamera(demo.m, demo.d)
    rgb, z_true = cam.colour(), cam.true_depth()
    z = cam.depth(z_true)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    iio.imwrite(a.out + "_colour.png", rgb)
    iio.imwrite(a.out + "_depth.png", depth_picture(z))
    seen = z > 0
    err = np.abs(z - z_true)[seen]
    box = cam.box_of("bottle")
    print(f"image {cam.w} x {cam.h}, focal length {cam.K[0, 0]:.0f} px, vertical field of view {cam.m.cam_fovy[cam.cid]:.1f} deg")
    print(f"depth: nearest {cam.near:.2f} m, valid on {100 * seen.mean():.0f} % of the image, median error {1000 * np.median(err):.0f} mm, "
          f"95th percentile {1000 * np.percentile(err, 95):.0f} mm")
    if box:
        print(f"the bottle covers {box[2] - box[0]:.0f} x {box[3] - box[1]:.0f} pixels ({box[4]} visible), true distance along the lens axis "
              f"{cam.T_body_cam[:3, :3].T @ (cam.world_to_body(demo.bottle_pos()) - cam.T_body_cam[:3, 3])}")
    print("wrote", a.out + "_colour.png", "and _depth.png")


if __name__ == "__main__":
    main()
