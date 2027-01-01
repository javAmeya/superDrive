# superDrive

# Dreamer V1 + CARLA

Small-scale Dreamer V1 for urban driving with traffic and turns, built from scratch in PyTorch.

## Setup (CARLA 0.9.15 server required)

    conda create -n carla_env python=3.8 -y
    conda activate carla_env
    pip install -r requirements.txt

## Test

    ./CarlaUE4.sh -RenderOffScreen     # in the CARLA folder
    python test_env.py                 # in this repo

## Train

    python collect.py                  # first episodes (CARLA server running)
    python train.py --offline --steps 5000    # optional: check without CARLA
    python train.py                    # full training (CARLA server running)

Use `--data` and `--out` to change the folders. Training resumes from `latest.pt`.