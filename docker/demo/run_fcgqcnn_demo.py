#!/usr/bin/env python3
"""Headless FC-GQ-CNN demo (RAL 2019, Satish et al.).

Runs the released pretrained FC-GQCNN-4.0-PJ (parallel jaw) and
FC-GQCNN-4.0-SUCTION policies from BerkeleyAutomation/gqcnn on the bundled
PhoXi clutter samples (data/examples/clutter/phoxi/fcgqcnn/depth_{0..4}.npy),
following examples/policy.py --fully_conv, but without interactive windows:
the planned grasp is drawn on the depth image and saved as PNG.
Prints one line per plan and a final "[demo] RESULT: PASS|FAIL".
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from autolab_core import (YamlConfig, BinaryImage, CameraIntrinsics,  # noqa
                          ColorImage, DepthImage, RgbdImage)
from visualization import Visualizer2D as vis  # noqa: E402

from gqcnn.grasping import (RgbdImageState,  # noqa: E402
                            FullyConvolutionalGraspingPolicyParallelJaw,
                            FullyConvolutionalGraspingPolicySuction)

GQ = os.environ.get("GQCNN_DIR", "/opt/gqcnn")
MODELS = {
    "FC-GQCNN-4.0-PJ": ("cfg/examples/fc_gqcnn_pj.yaml",
                        FullyConvolutionalGraspingPolicyParallelJaw),
    "FC-GQCNN-4.0-SUCTION": ("cfg/examples/fc_gqcnn_suction.yaml",
                             FullyConvolutionalGraspingPolicySuction),
}


def load_state(idx, camera_intr, inpaint_rescale_factor):
    d = os.path.join(GQ, "data/examples/clutter/phoxi/fcgqcnn")
    depth_im = DepthImage(np.load(os.path.join(d, "depth_%d.npy" % idx)),
                          frame=camera_intr.frame)
    color_im = ColorImage(np.zeros([depth_im.height, depth_im.width, 3],
                                   dtype=np.uint8), frame=camera_intr.frame)
    segmask = BinaryImage.open(os.path.join(d, "segmask_%d.png" % idx))
    segmask = segmask.mask_binary(depth_im.invalid_pixel_mask().inverse())
    depth_im = depth_im.inpaint(rescale_factor=inpaint_rescale_factor)
    rgbd = RgbdImage.from_color_and_depth(color_im, depth_im)
    return RgbdImageState(rgbd, camera_intr, segmask=segmask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=os.path.join(GQ, "models"))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--images", default="0,1,2,3,4")
    ap.add_argument("--require_gpu", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    idxs = [int(i) for i in args.images.split(",")]

    gpus = [d.name for d in
            __import__("tensorflow.python.client.device_lib",
                       fromlist=["x"]).list_local_devices()
            if d.device_type == "GPU"]
    print("[demo] TensorFlow %s, GPUs: %s" % (tf.__version__, gpus or "none"),
          flush=True)
    if args.require_gpu and not gpus:
        print("[demo] RESULT: FAIL (no GPU visible to TensorFlow)")
        return 1

    camera_intr = CameraIntrinsics.load(
        os.path.join(GQ, "data/calib/phoxi/phoxi.intr"))
    results, ok = [], True
    for model_name, (cfg_file, cls) in MODELS.items():
        config = YamlConfig(os.path.join(GQ, cfg_file))
        pcfg = config["policy"]
        pcfg["metric"]["gqcnn_model"] = os.path.join(args.model_dir,
                                                     model_name)
        json.load(open(os.path.join(pcfg["metric"]["gqcnn_model"],
                                    "config.json")))
        states = [load_state(i, camera_intr,
                             config["inpaint_rescale_factor"]) for i in idxs]
        h, w = states[0].rgbd_im.depth.shape[:2]
        pcfg["metric"]["fully_conv_gqcnn_config"]["im_height"] = h
        pcfg["metric"]["fully_conv_gqcnn_config"]["im_width"] = w
        policy = cls(pcfg)
        for i, state in zip(idxs, states):
            t0 = time.time()
            action = policy(state)
            dt = time.time() - t0
            g = action.grasp
            q = float(action.q_value)
            good = np.isfinite(q) and 0.0 <= q <= 1.0 and g.depth > 0
            ok &= bool(good)
            extra = ("angle=%.1fdeg width=%.3fm" % (np.rad2deg(g.angle),
                                                   g.width)
                     if hasattr(g, "angle") and hasattr(g, "width")
                     else "approach_axis=%s" % np.round(g.axis, 3))
            print("[demo] %-21s depth_%d: grasp center=(%.1f, %.1f)px "
                  "depth=%.3fm %s Q=%.3f plan_time=%.3fs"
                  % (model_name, i, g.center.x, g.center.y, g.depth, extra,
                     q, dt), flush=True)
            results.append((model_name, i, q, dt))
            vis.figure(size=(10, 10))
            vis.imshow(state.rgbd_im.depth,
                       vmin=pcfg["vis"]["vmin"], vmax=pcfg["vis"]["vmax"])
            vis.grasp(g, scale=2.5, show_center=False, show_axis=True)
            vis.title("%s depth_%d: Q=%.3f" % (model_name, i, q))
            fn = os.path.join(args.out, "%s_depth_%d.png" % (model_name, i))
            vis.savefig(fn)
            plt.close("all")

    n = len(results)
    print("[demo] planned %d grasps (%d models x %d images); mean Q=%.3f; "
          "median plan time (excluding first per model)=%.3fs; PNGs in %s"
          % (n, len(MODELS), len(idxs), np.mean([r[2] for r in results]),
             float(np.median([r[3] for k, r in enumerate(results)
                              if k % len(idxs) != 0] or [0])), args.out))
    print("[demo] RESULT: %s" % ("PASS" if ok and n == 2 * len(idxs)
                                 else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
