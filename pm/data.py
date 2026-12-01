"""Generate labelled graph snapshots from the simulator.

Each snapshot is one PyTorch Geometric ``Data`` object: node features from the
sensor window, the plant's edges, and a label per asset saying whether it
fails within the next ``horizon`` steps. The plant runs with a light random
maintenance policy so the data covers both worn and fresh assets.
"""

import numpy as np
import torch
from torch_geometric.data import Data

from pm.features import FeatureTracker
from pm.plant import Plant, PlantConfig

HORIZON = 15


def simulate(seed: int, steps: int, cfg: PlantConfig | None = None, maint_prob: float = 0.01):
    """Run the plant and return per-step features, failure flags and the graph."""
    plant = Plant(cfg or PlantConfig(), seed=seed)
    tracker = FeatureTracker(plant)
    tracker.reset(plant.reset())
    rng = np.random.default_rng(seed + 10_000)

    feats, fails, up = [], [], []
    for _ in range(steps):
        feats.append(tracker.features())
        maintain = [i for i in range(plant.n) if rng.random() < maint_prob]
        res = plant.step(maintain)
        tracker.push(res.sensors)
        fails.append(res.failed.copy())
        up.append(res.up.copy())
    return np.stack(feats), np.stack(fails), np.stack(up), plant


def label_failures(fails: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """y[t, i] = 1 if asset i fails during the next ``horizon`` steps.

    feats[t] is observed before step t runs and fails[t] is the outcome of
    step t, so the window is fails[t : t + horizon].
    """
    steps, n = fails.shape
    y = np.zeros((steps, n), dtype=np.float32)
    for t in range(steps):
        y[t] = fails[t:t + horizon].any(axis=0)
    return y


def make_dataset(seeds: list[int], steps: int = 600, horizon: int = HORIZON, warmup: int = 10,
                 cfg: PlantConfig | None = None) -> list[Data]:
    """Snapshots from several independently seeded plants (different wear rates and wiring)."""
    data = []
    for seed in seeds:
        feats, fails, up, plant = simulate(seed, steps, cfg)
        y = label_failures(fails, horizon)
        edge_index = torch.from_numpy(plant.edge_index())
        # The last `horizon` steps have incomplete labels; skip them.
        for t in range(warmup, steps - horizon):
            running = torch.from_numpy(feats[t][:, -1] == 0)   # only score assets that are running
            data.append(Data(x=torch.from_numpy(feats[t]), edge_index=edge_index,
                             y=torch.from_numpy(y[t]), mask=running))
    return data
