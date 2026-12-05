# =============================================================================
# FC-GQ-CNN (RAL 2019, "On-Policy Dataset Synthesis for Learning Robot Grasping
# Policies Using Fully Convolutional Deep Networks", Satish, Mahler, Goldberg)
# =============================================================================
# This repository (BerkeleyAutomation/fcgqcnn) is only the GitHub Pages project
# site (index.html + paper PDF). The FC-GQ-CNN code and the pretrained
# FC-GQCNN-4.0-PJ / FC-GQCNN-4.0-SUCTION models are released in
#   https://github.com/BerkeleyAutomation/gqcnn  (v1.3.0, commit 499a609)
# This image clones that code, installs it on TensorFlow 1.15 and runs the
# released FC-GQ-CNN policies on the PhoXi clutter depth images bundled with
# gqcnn (inference only, no training).
#
# Rot fixed here (not in upstream files):
#  * gqcnn's model links (berkeley.box.com/shared/static/...) return 404.
#    The models come from the Google Drive "model_zoo.zip" mirror (1.19 GB,
#    id 1fbC0sGtVEUmAy7WPT_J-50IuIInMR9oO, used by
#    github.com/JoseAlexChandy/grasping_benchmarks_panda docker/dexnet/Dockerfile); only the two FC
#    model zips (~2.4 MB each) are kept.
#  * gqcnn's own docker/gpu image (CUDA 10.0, tensorflow-gpu 1.x, Ubuntu 16.04)
#    has no kernels/cuDNN for Ampere GPUs (RTX 30xx). NVIDIA's maintained
#    TF1 build nvidia-tensorflow==1.15.5+nv22.12 (CUDA 11.8, Python 3.8) is
#    used instead, on ubuntu:20.04.
#
# BUILD (from this repo root):
#   docker build --progress=plain -t osrr/berkeleyautomation__fcgqcnn:demo .
# RUN (GPU; prints one line per planned grasp and "[demo] RESULT: PASS|FAIL",
# PNGs of the planned grasps are written to /out):
#   docker run --rm --gpus all --name osrr_fcgqcnn \
#       -v $PWD/out:/out osrr/berkeleyautomation__fcgqcnn:demo
# CPU-only (same image, no --gpus): works as well, just slower.
#   docker run --rm --name osrr_fcgqcnn osrr/berkeleyautomation__fcgqcnn:demo \
#       python3 /opt/demo/run_fcgqcnn_demo.py
# The upstream example also works:
#   docker run --rm --gpus all osrr/berkeleyautomation__fcgqcnn:demo \
#       python3 examples/policy.py FC-GQCNN-4.0-PJ --fully_conv \
#       --depth_image data/examples/clutter/phoxi/fcgqcnn/depth_0.npy \
#       --segmask data/examples/clutter/phoxi/fcgqcnn/segmask_0.png \
#       --camera_intr data/calib/phoxi/phoxi.intr     (MPLBACKEND=Agg: no window)
# =============================================================================
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYOPENGL_PLATFORM=egl \
    TF_CPP_MIN_LOG_LEVEL=1 \
    GQCNN_DIR=/opt/gqcnn

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python3-tk git unzip ca-certificates \
        libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libspatialindex-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade "pip<24" "setuptools<70" wheel

# TensorFlow 1.15 with Ampere support (NVIDIA build, bundles CUDA 11.8 / cuDNN 8).
RUN python3 -m pip install --extra-index-url https://pypi.nvidia.com \
        "nvidia-tensorflow==1.15.5+nv22.12"

# gqcnn (code of the FC-GQ-CNN paper), pinned.
ARG GQCNN_COMMIT=499a609
RUN git clone https://github.com/BerkeleyAutomation/gqcnn.git ${GQCNN_DIR} \
    && cd ${GQCNN_DIR} && git checkout ${GQCNN_COMMIT}

# gqcnn runtime deps (gpu_requirements.txt minus tensorflow-gpu, already
# provided by nvidia-tensorflow). nvidia-tensorflow pulls numpy 1.24, whose
# removal of np.object breaks TF 1.15 import -> pin numpy 1.23.5.
# autolab-core 1.1.1 YamlConfig uses ruamel.yaml.load(), removed in 0.18.
RUN printf "numpy==1.23.5\nruamel.yaml==0.17.21\n" > /tmp/constraints.txt \
    && cat /tmp/constraints.txt \
    && python3 -m pip install -c /tmp/constraints.txt \
        "autolab-core==1.1.1" "autolab-perception==1.0.0" "visualization==1.0.0" \
        "opencv-python-headless<4.9" scipy matplotlib scikit-learn scikit-image \
        gputil psutil gdown \
    && cd ${GQCNN_DIR} && python3 -m pip install -c /tmp/constraints.txt --no-deps -e .

# Pretrained FC-GQ-CNN models (Box links are dead -> Google Drive mirror).
RUN cd /tmp && gdown "https://drive.google.com/uc?id=1fbC0sGtVEUmAy7WPT_J-50IuIInMR9oO" \
        -O model_zoo.zip --quiet \
    && unzip -j model_zoo.zip model_zoo/FC-GQCNN-4.0-PJ.zip model_zoo/FC-GQCNN-4.0-SUCTION.zip -d /tmp/fc \
    && rm model_zoo.zip \
    && echo "3653da2a2f772ddebe801501526d0be9cef9e59f8e9fae821f9f436709f55a61  /tmp/fc/FC-GQCNN-4.0-PJ.zip" | sha256sum -c \
    && echo "fb8226c7212381a91cf6bc16c71df7fa33a0f18a2dbc28e1cdf933eb1c53e48d  /tmp/fc/FC-GQCNN-4.0-SUCTION.zip" | sha256sum -c \
    && mkdir -p ${GQCNN_DIR}/models && cd ${GQCNN_DIR}/models \
    && unzip -q /tmp/fc/FC-GQCNN-4.0-PJ.zip && unzip -q /tmp/fc/FC-GQCNN-4.0-SUCTION.zip \
    && rm -rf /tmp/fc && ls ${GQCNN_DIR}/models

COPY docker/demo /opt/demo
# gqcnn's custom setup.py develop does not register the package for pip -e;
# upstream docker/gpu also relies on PYTHONPATH.
ENV PYTHONPATH=/opt/gqcnn
WORKDIR ${GQCNN_DIR}
CMD ["python3", "/opt/demo/run_fcgqcnn_demo.py", "--out", "/out"]
