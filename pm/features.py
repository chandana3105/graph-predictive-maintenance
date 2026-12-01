"""Turn a rolling window of sensor readings into per-asset node features."""

from collections import deque

import numpy as np

from pm.plant import UTILITY, Plant

WINDOW = 8
# current (3) + window mean (3) + window slope (3) + since-maintenance + is-utility + is-down
N_FEATURES = 12


class FeatureTracker:
    """Keeps the last WINDOW sensor frames for every asset."""

    def __init__(self, plant: Plant, window: int = WINDOW):
        self.plant = plant
        self.window = window
        self.frames: deque[np.ndarray] = deque(maxlen=window)

    def reset(self, first_frame: np.ndarray):
        self.frames.clear()
        for _ in range(self.window):
            self.frames.append(first_frame.copy())

    def push(self, frame: np.ndarray):
        self.frames.append(frame.copy())

    def features(self) -> np.ndarray:
        stack = np.stack(self.frames)                    # (W, n, 3)
        current = stack[-1]
        mean = stack.mean(axis=0)
        t = np.arange(self.window) - (self.window - 1) / 2
        slope = np.tensordot(t, stack - mean, axes=(0, 0)) / (t ** 2).sum()
        since = np.minimum(self.plant.since_maintenance, 200)[:, None] / 200.0
        is_utility = (self.plant.kind == UTILITY).astype(float)[:, None]
        is_down = (self.plant.down_for > 0).astype(float)[:, None]
        return np.concatenate([current, mean, slope * 10, since, is_utility, is_down], axis=1).astype(np.float32)
