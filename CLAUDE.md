# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The GitHub Pages project site (gh-pages branch content) for the RAL 2019 paper "On-Policy Dataset Synthesis for Learning Robot Grasping Policies Using Fully Convolutional Deep Networks" (Satish, Mahler, Goldberg; DOI 10.1109/LRA.2019.2895878). It holds only `index.html`, CSS/JS of the GitHub Pages theme, `params.json`, `images/` and `docs/` (paper PDF + BibTeX). **There is no source code here.** The page's "Code" section links to https://berkeleyautomation.github.io/gqcnn/.

The FC-GQ-CNN implementation lives in **https://github.com/BerkeleyAutomation/gqcnn** (v1.3.0, commit `499a609`):
- `gqcnn/model/tf/fc_network_tf.py` — `FCGQCNNTF`, the fully convolutional GQ-CNN (convolutionalised GQ-CNN that evaluates a dense grid of grasps (stride 4, 96x96 receptive field) for 16 depth bins (PJ) or one (suction) in a single forward pass).
- `gqcnn/grasping/policy/fc_policy.py` — `FullyConvolutionalGraspingPolicyParallelJaw` / `...Suction`: run the network on the whole depth image, mask by the segmask, take the top-k grasp (`sampling_method: top_k`).
- `examples/policy.py <MODEL> --fully_conv --depth_image ... --segmask ... --camera_intr ...` — the upstream example.
- `cfg/examples/fc_gqcnn_{pj,suction}.yaml` — policy configs; `cfg/train_fc.yaml` etc. are for training (out of scope here).
- Models `FC-GQCNN-4.0-PJ`, `FC-GQCNN-4.0-SUCTION` (Dex-Net 4.0 FC networks, trained on PhoXi-like synthetic clutter). The on-policy dataset synthesis itself (Dex-Net simulator) is not released.

## Build / run

Everything is in Docker (no local install needed):

```bash
docker build --progress=plain -t osrr/berkeleyautomation__fcgqcnn:demo .
docker run --rm --gpus all --name osrr_fcgqcnn -v $PWD/out:/out osrr/berkeleyautomation__fcgqcnn:demo
```

The default command runs `docker/demo/run_fcgqcnn_demo.py`: both FC models on the 5 bundled PhoXi clutter depth images (`data/examples/clutter/phoxi/fcgqcnn/depth_{0..4}.npy` + segmasks, `data/calib/phoxi/phoxi.intr`), prints the planned grasp (pixel centre, depth, angle/width or approach axis, Q value, planning time) per image, saves `/out/<model>_depth_<i>.png`, and ends with `[demo] RESULT: PASS|FAIL`. Without `--gpus` it runs on CPU (slower).

## Docker section

- `Dockerfile` (root): `ubuntu:20.04` + Python 3.8 + `nvidia-tensorflow==1.15.5+nv22.12` (TF1 built by NVIDIA with CUDA 11.8, needed for Ampere GPUs; upstream gqcnn's `docker/gpu` uses CUDA 10.0 / TF 1.x, which has no sm_86 support) + `autolab-core 1.1.1`, `autolab-perception 1.0.0`, `visualization 1.0.0`; gqcnn cloned at `499a609` into `/opt/gqcnn` and installed editable.
- Models: gqcnn's `scripts/downloads/models/download_models.sh` Box links are 404. The build downloads the Google Drive `model_zoo.zip` mirror (1.19 GB, id `1fbC0sGtVEUmAy7WPT_J-50IuIInMR9oO`) with `gdown`, checks the sha256 of the two FC zips and keeps only those (`/opt/gqcnn/models/FC-GQCNN-4.0-{PJ,SUCTION}`).
- `MPLBACKEND=Agg`, `PYOPENGL_PLATFORM=egl` so that `visualization` (imports pyrender) works headless.
- `docker/demo/run_fcgqcnn_demo.py`: the headless demo (same steps as `examples/policy.py --fully_conv`: inpaint depth, mask segmask by valid pixels, set FC input size to the image size, query the policy).
- Pins needed for the 2019/2022 stack: `numpy==1.23.5` (numpy 1.24 removed `np.object`, TF 1.15 import fails), `ruamel.yaml==0.17.21` (autolab-core 1.1.1 `YamlConfig` calls `ruamel.yaml.load()`, removed in 0.18). `PYTHONPATH=/opt/gqcnn` because gqcnn's custom `setup.py develop` does not make the package importable via `pip install -e`.
- Measured on an RTX 3090: ~0.11 s per FC-GQ-CNN plan on GPU (first call ~6 s incl. cuDNN autotune), ~2.2 s on CPU; mean Q 0.981 over the 10 plans.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/berkeleyautomation__fcgqcnn:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/berkeleyautomation__fcgqcnn:demo osrr/berkeleyautomation__fcgqcnn:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
