"""Save and load checkpoints and replay episodes."""
import glob
import os
import time

import numpy as np
import torch


def save_checkpoint(path, step, models, optimizers):
    """models and optimizers are dicts, e.g. {"rssm": rssm}."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "step": step,
        "models": {k: m.state_dict() for k, m in models.items()},
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
    }
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # keeps the old file if saving is cut off


def load_checkpoint(path, models, optimizers, device="cuda"):
    """Returns the saved step, or 0 if there is no checkpoint yet."""
    if not os.path.exists(path):
        return 0
    state = torch.load(path, map_location=device)
    for k, m in models.items():
        m.load_state_dict(state["models"][k])
    for k, o in optimizers.items():
        o.load_state_dict(state["optimizers"][k])
    return state["step"]


def save_episode(folder, episode):
    """episode is a dict of equal-length lists: image, vector, action,
    reward, terminated, truncated. Use one file per episode."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"episode_{time.time_ns()}.npz")
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in episode.items()})
    os.replace(path + ".tmp", path)


def load_episodes(folder):
    episodes = []
    for path in sorted(glob.glob(os.path.join(folder, "episode_*.npz"))):
        with np.load(path) as data:
            episodes.append({k: data[k] for k in data.files})
    return episodes