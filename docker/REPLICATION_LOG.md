---
venue: RAL
year: 2019
repo: BerkeleyAutomation__fcgqcnn
url: https://github.com/BerkeleyAutomation/fcgqcnn
commit: f1dbd16
paper: On-Policy Dataset Synthesis for Learning Robot Grasping Policies Using Fully Convolutional Deep Networks
languages: "HTML/JS (project page only); code in BerkeleyAutomation/gqcnn: Python (TensorFlow 1.x)"
ros: none
upstream_docker: "none (project page repo); gqcnn's docker/gpu (CUDA 10.0, Ubuntu 16.04) not used: no Ampere support"
replication_files: CLAUDE.md, Dockerfile, docker/demo/run_fcgqcnn_demo.py
base_image: ubuntu:20.04
gpu_required: optional
data: bundled in gqcnn (PhoXi clutter depth_0..4 + segmasks); downloaded pretrained FC-GQCNN-4.0-PJ/SUCTION (model_zoo.zip 1.19 GB Google Drive mirror, 2x2.4 MB kept)
demo: pretrained FC-GQ-CNN parallel-jaw and suction policies plan one grasp on each of 5 bundled PhoXi clutter depth images (GPU), print grasp + Q and save PNGs
run_command: docker build --progress=plain -t osrr/berkeleyautomation__fcgqcnn:demo . && docker run --rm --gpus all --name osrr_fcgqcnn -v $PWD/out:/out osrr/berkeleyautomation__fcgqcnn:demo
result: success
result_detail: "FC-GQCNN-4.0-PJ + SUCTION on 5 PhoXi clutter images: 10/10 grasps planned on RTX 3090, Q 0.94-0.999 (mean 0.981), ~0.11 s/plan GPU, ~2.2 s CPU; RESULT: PASS"
fixes: repo is project page only -> code from BerkeleyAutomation/gqcnn@499a609; dead Box model links -> Google Drive model_zoo mirror + sha256 check; TF 1.15 for Ampere -> nvidia-tensorflow 1.15.5+nv22.12; numpy pinned 1.23.5 (np.object); ruamel.yaml pinned 0.17.21 (YamlConfig load()); PYTHONPATH for gqcnn; headless Agg demo script instead of interactive examples/policy.py
image_size: 11.3 GB
build_minutes: 17
work_minutes: 60
date: "2026-12-05"
---

## Summary

`BerkeleyAutomation/fcgqcnn` is only the GitHub Pages site of the paper (index.html, theme CSS/JS, paper PDF and BibTeX in `docs/`). Its "Code" link points to the gqcnn docs. The FC-GQ-CNN implementation and the pretrained networks are released in **https://github.com/BerkeleyAutomation/gqcnn** (`gqcnn/model/tf/fc_network_tf.py`, `gqcnn/grasping/policy/fc_policy.py`, `examples/policy.py --fully_conv`, models `FC-GQCNN-4.0-PJ` and `FC-GQCNN-4.0-SUCTION`). The Dockerfile added here clones gqcnn at v1.3.0 (`499a609`), installs it on NVIDIA's TF 1.15 build (CUDA 11.8, works on the RTX 3090), fetches the pretrained FC models from a Google Drive mirror (the official Box links are 404), and runs both FC-GQ-CNN policies on the 5 bundled PhoXi clutter depth images. All 10 grasps planned, with high predicted quality. Inference only, no training. The on-policy dataset synthesis (Dex-Net simulator, the paper's training-data contribution) is not released.

## Repository

- Clone: gh-pages content only, HEAD `f1dbd16` ("Updating video link."). Files: `index.html`, `params.json`, CSS/JS, `images/`, `docs/on_policy_dataset_synth_fcgqcnn.pdf`, `docs/fcgqcnn_ral2019.bib`. Triage "JS:3" is just the theme scripts.
- External code location: https://github.com/BerkeleyAutomation/gqcnn (docs https://berkeleyautomation.github.io/gqcnn/). Also cloned locally at `/data/ecervera/OSRR/ICRA/2018/repos/BerkeleyAutomation__gqcnn` (same commit 499a609).
- Pretrained models: official `scripts/downloads/models/download_models.sh` uses `berkeley.box.com/shared/static/...zip`, all HTTP 404 now (open issues #133/#140 in gqcnn). Working mirror: Google Drive file id `1fbC0sGtVEUmAy7WPT_J-50IuIInMR9oO` (`model_zoo.zip`, 1.19 GB, contains `model_zoo/FC-GQCNN-4.0-PJ.zip` and `FC-GQCNN-4.0-SUCTION.zip` dated 2018-11-20 and the GQCNN-2.x/3.0 models), found in github.com/JoseAlexChandy/grasping_benchmarks_panda `docker/dexnet/Dockerfile`. sha256 FC-GQCNN-4.0-PJ.zip 3653da2a..., FC-GQCNN-4.0-SUCTION.zip fb8226c7... (checked in the Dockerfile).

## Steps

1. Read the project page and confirmed there is no code. Followed the Code link to gqcnn. Its `examples/policy.py --fully_conv` with `cfg/examples/fc_gqcnn_{pj,suction}.yaml` and the bundled `data/examples/clutter/phoxi/fcgqcnn/` images is the paper's inference example.
2. Model download: `wget` of the Box links gave 0-byte files, `curl -I` returned `HTTP/2 404`. Searched GitHub code and found the Google Drive `model_zoo.zip` mirror. It downloads with `gdown`, and the FC zips inside unpack to `architecture.json, config.json, model.ckpt.*, im_depth_sub_mean/std.npy` (PJ) and `im_mean/std.npy` (SUCTION).
3. Stack choice: gqcnn requires `tensorflow-gpu<=1.15`. Its own GPU Dockerfile is CUDA 10.0 + cuDNN 7, which has no sm_86 kernels. Used `ubuntu:20.04` + Python 3.8 + `nvidia-tensorflow==1.15.5+nv22.12` from pypi.nvidia.com (pulls CUDA 11.8/cuDNN 8.9/TensorRT wheels, the main reason the image is 11.3 GB), and `autolab-core 1.1.1`, `autolab-perception 1.0.0`, `visualization 1.0.0`.
4. Wrote `docker/demo/run_fcgqcnn_demo.py`. It follows `examples/policy.py` (inpaint depth, mask segmask with valid pixels, set FC input size to the image size, build `FullyConvolutionalGraspingPolicy{ParallelJaw,Suction}`, query), runs headless with Agg, saves PNGs, and prints `[demo] RESULT`.
5. First run: `AttributeError: module 'numpy' has no attribute 'object'` (nvidia-tensorflow pulled numpy 1.24.4). Fix: constraint `numpy==1.23.5`.
6. `ModuleNotFoundError: No module named 'gqcnn'`: gqcnn's custom `setup.py develop` does not register the package under `pip install -e`. Fix: `ENV PYTHONPATH=/opt/gqcnn` (as upstream's docker does).
7. `AttributeError: "load()" has been removed` from ruamel.yaml 0.18 in autolab_core `YamlConfig`. Fix: constraint `ruamel.yaml==0.17.21`.
8. My script bug: `Visualizer2D.close` does not exist. Replaced it with `plt.close("all")`. Then got a full PASS on the GPU, a PASS for the default `docker run` command, and a PASS on CPU (no `--gpus`).

## Result

GPU run (RTX 3090, default container command):
```
[demo] TensorFlow 1.15.5, GPUs: ['/device:GPU:0']
[demo] FC-GQCNN-4.0-PJ       depth_0: grasp center=(356.0, 272.0)px depth=0.773m angle=-84.4deg width=0.050m Q=0.998 plan_time=5.887s
[demo] FC-GQCNN-4.0-PJ       depth_1: grasp center=(272.0, 88.0)px depth=0.798m angle=-5.6deg width=0.050m Q=0.999 plan_time=0.110s
[demo] FC-GQCNN-4.0-PJ       depth_2: grasp center=(328.0, 176.0)px depth=0.784m angle=-16.9deg width=0.050m Q=0.997 plan_time=0.105s
[demo] FC-GQCNN-4.0-PJ       depth_3: grasp center=(316.0, 244.0)px depth=0.753m angle=-61.9deg width=0.050m Q=0.992 plan_time=0.104s
[demo] FC-GQCNN-4.0-PJ       depth_4: grasp center=(316.0, 136.0)px depth=0.787m angle=16.9deg width=0.050m Q=0.994 plan_time=0.107s
[demo] FC-GQCNN-4.0-SUCTION  depth_0: grasp center=(160.0, 208.0)px depth=0.792m approach_axis=[-0.349 -0.004  0.937] Q=0.939 plan_time=0.210s
[demo] FC-GQCNN-4.0-SUCTION  depth_1: grasp center=(220.0, 132.0)px depth=0.713m approach_axis=[0.671 0.005 0.741] Q=0.989 plan_time=0.115s
[demo] FC-GQCNN-4.0-SUCTION  depth_2: grasp center=(200.0, 208.0)px depth=0.730m approach_axis=[ 0.306 -0.046  0.951] Q=0.988 plan_time=0.110s
[demo] FC-GQCNN-4.0-SUCTION  depth_3: grasp center=(200.0, 240.0)px depth=0.756m approach_axis=[-0.285  0.155  0.946] Q=0.972 plan_time=0.115s
[demo] FC-GQCNN-4.0-SUCTION  depth_4: grasp center=(228.0, 148.0)px depth=0.787m approach_axis=[ 0.175 -0.428  0.886] Q=0.943 plan_time=0.114s
[demo] planned 10 grasps (2 models x 5 images); mean Q=0.981; median plan time (excluding first per model)=0.110s; PNGs in /out
[demo] RESULT: PASS
```
CPU run: same grasps and mean Q 0.981, median 2.202 s/plan, `RESULT: PASS`. I inspected `FC-GQCNN-4.0-PJ_depth_0.png`: the jaw grasp lies across a cylindrical object in the bin. The ~0.1 s GPU planning time is consistent with the paper's reported FC-GQ-CNN speed-up (sub-second planning over the dense grasp grid). Logs: `/data/ecervera/replication_scratch/BerkeleyAutomation__fcgqcnn/{build*.log,run_gpu.log,run_default.log,run_cpu.log,out/}`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__fcgqcnn.git
cd BerkeleyAutomation__fcgqcnn
docker build --progress=plain -t osrr/berkeleyautomation__fcgqcnn:demo .
docker run --rm --gpus all --name osrr_fcgqcnn -v $PWD/out:/out osrr/berkeleyautomation__fcgqcnn:demo
# CPU only:
docker run --rm --name osrr_fcgqcnn osrr/berkeleyautomation__fcgqcnn:demo python3 /opt/demo/run_fcgqcnn_demo.py --out /tmp/o
```

## Limitations / notes

- Only inference with the released pretrained FC-GQ-CNNs is replicated. The paper's on-policy dataset synthesis and the training of the FC-GQ-CNN are out of scope (training) and the synthesis code is not public. Physical-robot grasp success rates cannot be reproduced.
- The model download depends on a third-party Google Drive mirror (1.19 GB, of which only 4.8 MB is kept). If it disappears, the build fails at the gdown step. The sha256 checks make sure the mirror content is the original 2018 model zips.
- TF prints many deprecation/contrib warnings. They are harmless.
- The image is 11.3 GB, mostly the CUDA/cuDNN/TensorRT wheels pulled in by nvidia-tensorflow.
