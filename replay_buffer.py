"""Replay buffer: load driving episodes and sample continuous sequences."""
import glob
import os

import numpy as np

KEYS = ("image", "vector", "action", "reward", "terminated")


class ReplayBuffer:
    def __init__(self, folder, length=50):
        self.length = length
        self.train, self.val = [], []
        self.count = 0
        self._load(folder)

    def _load(self, folder):
        """Load all episodes. Images stay uint8 to save memory."""
        for path in sorted(glob.glob(os.path.join(folder, "episode_*.npz"))):
            with np.load(path) as data:
                self.add_episode({k: data[k] for k in KEYS})
        print(f"{len(self.train)} training, {len(self.val)} validation episodes")

    def add_episode(self, episode):
        """Add one episode (dict of lists or arrays). Every 10th is validation."""
        episode = {k: np.asarray(episode[k]) for k in KEYS}
        if len(episode["reward"]) < self.length:
            return  # too short to give a full sequence
        self.count += 1
        (self.val if self.count % 10 == 0 else self.train).append(episode)

    def _sample_sequence(self, episode):
        """Random start, then `length` frames in a row from this episode only."""
        last_start = len(episode["reward"]) - self.length
        # clipping makes episode endings (crashes) show up more often,
        # and start + length can never pass the end of this episode
        start = min(np.random.randint(0, len(episode["reward"])), last_start)
        return {k: episode[k][start:start + self.length] for k in KEYS}

    def sample(self, batch_size=16, validation=False):
        """Returns a dict of float32 arrays shaped (batch_size, length, ...)."""
        episodes = self.val if validation else self.train
        if not episodes:
            raise RuntimeError("No episodes to sample from")

        # different episodes when there are enough of them
        chosen = np.random.choice(len(episodes), batch_size,
                                  replace=len(episodes) < batch_size)
        sequences = [self._sample_sequence(episodes[i]) for i in chosen]

        batch = {k: np.stack([s[k] for s in sequences]).astype(np.float32)
                 for k in KEYS}
        batch["image"] /= 255.0
        return batch