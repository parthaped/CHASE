"""The OAK-D Lite: its geometry as Luxonis states it, for the simulated camera and for checking the real one.

Figures and where they were read (2026-12-12):
    colour camera   Sony IMX214, 4208 x 3120 (13 MP), rolling shutter, field of view 69 deg across, 54 deg up and down,
                    81 deg corner to corner; auto-focus or fixed-focus variant
    stereo pair     two OmniVision OV7251, 640 x 480, global shutter, fixed focus, 73 / 58 / 86 deg, 75 mm apart
                    https://docs.luxonis.com/hardware/products/OAK-D%20Lite
    depth           depth = focal length in pixels x baseline / disparity; 96 disparities searched, 191 with extended
                    disparity https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth/
    accuracy        for this camera (480P, 75 mm): under 2 % of the distance below 3 m, under 4 % from 3 to 6 m,
                    under 6 % from 6 to 8 m https://docs.luxonis.com/hardware/platform/depth/depth-accuracy/
                    (the product page says 2 % under 4 m, 4 % to 7 m, 6 % to 10 m; the stricter page is used here)
    nearest depth   about 0.2 m with extended disparity, about 0.4 m without (product page); from the formula with the
                    figures above: 0.34 m and 0.17 m
    processor       RVC2 (Intel Movidius Myriad X), 1.4 TOPS for neural networks
                    https://docs.luxonis.com/hardware/platform/rvc/rvc2/
    IMU             BMI270, 6 axes (not on the early Kickstarter units)

Luxonis gives no formula for the depth error. The usual one for a stereo pair follows from the depth formula: an error
of e pixels in the disparity is an error of  depth^2 x e / (focal length x baseline)  in the depth. With the figures
above, Luxonis's 2 % at 3 m is e = 0.22 pixel. The simulated camera uses DISPARITY_NOISE_PX below, a little worse.
"""
import numpy as np

RGB_W, RGB_H = 4208, 3120
RGB_HFOV_DEG, RGB_VFOV_DEG, RGB_DFOV_DEG = 69.0, 54.0, 81.0
STEREO_W, STEREO_H = 640, 480
STEREO_HFOV_DEG, STEREO_VFOV_DEG, STEREO_DFOV_DEG = 73.0, 58.0, 86.0
BASELINE_M = 0.075
MAX_DISPARITY_PX = 95                 # 96 disparities searched: 0 to 95 (191 with extended disparity)
SUBPIXEL_STEPS = 8                    # disparity reported in eighths of a pixel with subpixel on (3 fractional bits)
DISPARITY_NOISE_PX = 0.25             # one standard deviation; 0.22 is Luxonis's 2 % at 3 m
DEPTH_FAR_M = 8.0                     # the furthest distance Luxonis states an accuracy for
ACCURACY = ((3.0, 0.02), (6.0, 0.04), (8.0, 0.06))       # (up to this many metres, error under this share of the distance)


def rgb_intrinsics(width, height):
    """The colour camera's intrinsic matrix for an image of this size, for an ideal lens with Luxonis's field of view.
    A 4:3 image uses the whole sensor; a wider one (16:9) keeps the full width and loses rows; a narrower one keeps the height."""
    if width * RGB_H >= height * RGB_W:
        f = (width / 2.0) / np.tan(np.radians(RGB_HFOV_DEG) / 2.0)
    else:
        f = (height / 2.0) / np.tan(np.radians(RGB_VFOV_DEG) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def stereo_focal_px():
    """The stereo cameras' focal length in their own pixels."""
    return (STEREO_W / 2.0) / np.tan(np.radians(STEREO_HFOV_DEG) / 2.0)


def nearest_depth_m(extended=False):
    return stereo_focal_px() * BASELINE_M / (MAX_DISPARITY_PX * (2 if extended else 1) + (1 if extended else 0))


def depth_error_m(z, disparity_error_px=DISPARITY_NOISE_PX):
    """The depth error at distance z for a given disparity error."""
    return np.asarray(z, float) ** 2 * disparity_error_px / (stereo_focal_px() * BASELINE_M)


def stated_error_m(z):
    """Luxonis's stated bound at distance z, or None beyond what it states."""
    for upto, share in ACCURACY:
        if z <= upto:
            return share * z
    return None


class OakCamera:
    """The real camera over USB: a colour image and the depth image aligned to it, pixel for pixel.

        with OakCamera() as cam:
            rgb, depth = cam.frame()      # rgb: height x width x 3; depth: metres along the lens axis, 0 where there is none
            cam.K                         # the colour image's intrinsic matrix, from the camera's own factory calibration

    The depth is computed on the camera (its stereo pair at 640 x 480, subpixel and left-right check on) and warped
    there onto the colour camera's view. extended=True halves the nearest distance (0.34 m to 0.17 m).
    Needs the depthai package (perception-env), and on Windows nothing else."""

    def __init__(self, size=(1024, 768), fps=15, extended=False):
        import depthai as dai
        self.size = size
        p = self.p = dai.Pipeline()
        colour = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        rgb = colour.requestOutput(size=size, fps=fps, enableUndistortion=True)
        stereo = p.create(dai.node.StereoDepth)
        left.requestOutput(size=(STEREO_W, STEREO_H), fps=fps).link(stereo.left)
        right.requestOutput(size=(STEREO_W, STEREO_H), fps=fps).link(stereo.right)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        stereo.setExtendedDisparity(bool(extended))
        rgb.link(stereo.inputAlignTo)
        sync = p.create(dai.node.Sync)
        rgb.link(sync.inputs["rgb"])
        stereo.depth.link(sync.inputs["depth"])
        self.q = sync.out.createOutputQueue()
        self.device = p.getDefaultDevice()
        self.calibration = self.device.readCalibration()
        self.K = np.array(self.calibration.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, size[0], size[1]), float)
        self.dai = dai
        p.start()

    def frame(self):
        g = self.q.get()
        bgr = g["rgb"].getCvFrame()
        depth = g["depth"].getFrame().astype(np.float32) / 1000.0           # the camera reports millimetres
        return np.ascontiguousarray(bgr[:, :, ::-1]), depth

    def facts(self):
        """What this very camera says about itself, to set beside Luxonis's figures."""
        dai, cal = self.dai, self.calibration
        out = dict(name=self.device.getDeviceName(), usb=str(self.device.getUsbSpeed()).split(".")[-1])
        for label, sock in (("colour", dai.CameraBoardSocket.CAM_A), ("left", dai.CameraBoardSocket.CAM_B), ("right", dai.CameraBoardSocket.CAM_C)):
            try:
                out[label + "_hfov_deg"] = round(float(cal.getFov(sock)), 1)
            except Exception as e:
                out[label + "_hfov_deg"] = f"not read ({e})"
        try:
            out["baseline_mm"] = round(10.0 * float(cal.getBaselineDistance()), 1)
        except Exception as e:
            out["baseline_mm"] = f"not read ({e})"
        out["colour_focal_px_at_this_size"] = round(float(self.K[0, 0]), 1)
        out["colour_hfov_from_focal_deg"] = round(float(np.degrees(2 * np.arctan(self.size[0] / 2 / self.K[0, 0]))), 1)
        return out

    def close(self):
        try:
            self.p.stop()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    import argparse
    import json
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="The OAK-D Lite's figures; with --snap, a colour and a depth picture from the real camera.")
    ap.add_argument("--snap", default=None, help="write <this>_colour.png and <this>_depth.png from the camera, and print what it reports about itself")
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--still", type=int, default=0, help="with --snap, camera and scene standing still: take this many frames and report the frame rate "
                    "and how much each pixel's depth wanders from frame to frame, by distance")
    ap.add_argument("--out", default=None, help="write what the camera reports (and the --still figures) to this JSON file")
    a = ap.parse_args()
    K = rgb_intrinsics(1024, 768)
    print(f"colour 1024 x 768: focal length {K[0, 0]:.0f} px; stereo focal length {stereo_focal_px():.1f} px at 640 wide")
    print(f"nearest depth {nearest_depth_m():.2f} m, {nearest_depth_m(True):.2f} m with extended disparity")
    for z in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        print(f"  at {z:.1f} m: model {1000 * depth_error_m(z):6.0f} mm ({100 * depth_error_m(z) / z:.1f} %), Luxonis states under {1000 * stated_error_m(z):.0f} mm")
    if a.snap:
        import cv2
        with OakCamera(extended=a.extended) as cam:
            for _ in range(20):                                            # let the exposure settle
                rgb, depth = cam.frame()
            print(json.dumps(cam.facts(), indent=1))
            seen = depth > 0
            print(f"depth: valid on {100 * seen.mean():.0f} % of the image, from {depth[seen].min():.2f} to {np.percentile(depth[seen], 99):.2f} m")
            cv2.imwrite(a.snap + "_colour.png", rgb[:, :, ::-1])
            g = np.clip(1.0 - depth / 4.0, 0.0, 1.0)
            pic = (255 * np.stack([g, g, g], -1)).astype(np.uint8)
            pic[~seen] = (25, 25, 190)
            cv2.imwrite(a.snap + "_depth.png", pic)
            print("wrote", a.snap + "_colour.png", "and _depth.png")
            report = dict(what="perception/oak.py --snap: what the OAK-D Lite on the desk reports about itself", camera=cam.facts(),
                          luxonis=dict(colour_hfov_deg=RGB_HFOV_DEG, stereo_hfov_deg=STEREO_HFOV_DEG, baseline_mm=1000 * BASELINE_M),
                          image=f"{depth.shape[1]}x{depth.shape[0]}", depth_valid_share=round(float(seen.mean()), 3))
            if a.still:
                import time
                t0, stack = time.perf_counter(), []
                for _ in range(a.still):
                    stack.append(cam.frame()[1])
                fps = a.still / (time.perf_counter() - t0)
                stack = np.array(stack)
                often = (stack > 0).mean(axis=0) >= 0.9
                z = np.where(stack > 0, stack, np.nan)
                with np.errstate(all="ignore"):
                    mid = np.nanmedian(z, axis=0)
                    wander = 1.4826 * np.nanmedian(np.abs(z - mid), axis=0)        # a robust standard deviation for each pixel
                print(f"{a.still} frames at {fps:.1f} a second; depth present in 9 frames of 10 on {100 * often.mean():.0f} % of the image")
                rows = []
                for lo, hi in ((0.3, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0)):
                    pick = often & (mid >= lo) & (mid < hi)
                    if pick.sum() < 500:
                        continue
                    zc = float(np.median(mid[pick]))
                    rows.append(dict(from_m=lo, to_m=hi, pixels=int(pick.sum()), median_wander_mm=round(1000 * float(np.median(wander[pick])), 1),
                                     p90_wander_mm=round(1000 * float(np.percentile(wander[pick], 90)), 1), model_mm=round(1000 * depth_error_m(zc), 1),
                                     luxonis_accuracy_bound_mm=round(1000 * stated_error_m(zc))))
                    print(f"  {lo:.2f} to {hi:.2f} m: {pick.sum():7d} pixels, frame-to-frame wander median {rows[-1]['median_wander_mm']:.1f} mm, "
                          f"90th percentile {rows[-1]['p90_wander_mm']:.1f} mm   (the simulation's noise model {rows[-1]['model_mm']:.1f} mm; "
                          f"Luxonis's accuracy bound {rows[-1]['luxonis_accuracy_bound_mm']} mm)")
                report.update(frames=a.still, frames_per_second=round(fps, 1), depth_steady_share=round(float(often.mean()), 3), wander_by_distance=rows,
                              note="wander is repeatability with everything still (a robust standard deviation for each pixel over the frames), "
                                   "not accuracy: an error that is the same in every frame does not show in it")
            if a.out:
                import os
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump(report, fh, indent=1)
                print("wrote", a.out)


if __name__ == "__main__":
    main()
