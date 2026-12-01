"""Gymnasium environment for maintenance decisions on the simulated plant.

Gymnasium is the maintained successor of OpenAI Gym, with the same API.

Observation: per-asset sensor-window features, shape (n_assets, N_FEATURES).
Action:      Discrete(n_assets + 1). 0 = do nothing, i = maintain asset i-1.
Reward:      production from running lines, minus maintenance and failure costs.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pm.features import N_FEATURES, FeatureTracker
from pm.plant import Plant, PlantConfig


class MaintenanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, plant_seed: int = 0, episode_steps: int = 400, cfg: PlantConfig | None = None,
                 line_value: float = 1.0, maintenance_cost: float = 3.0, failure_cost: float = 20.0):
        self.plant_seed = plant_seed
        self.cfg = cfg or PlantConfig()
        self.episode_steps = episode_steps
        self.line_value = line_value
        self.maintenance_cost = maintenance_cost
        self.failure_cost = failure_cost
        self.plant = Plant(self.cfg, seed=plant_seed)
        n = self.plant.n
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n, N_FEATURES), dtype=np.float32)
        self.action_space = spaces.Discrete(n + 1)
        self.tracker = FeatureTracker(self.plant)

    @property
    def edge_index(self) -> np.ndarray:
        return self.plant.edge_index()

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        # The plant layout stays fixed; the episode seed changes initial wear and noise.
        self.plant.rng = np.random.default_rng(seed if seed is not None else self.np_random.integers(1 << 31))
        self.tracker.reset(self.plant.reset())
        self.steps = 0
        self.totals = {"failures": 0, "maintenance": 0, "line_steps": 0}
        return self.tracker.features(), {}

    def step(self, action: int):
        maintain = [int(action) - 1] if action > 0 else []
        did_maintain = bool(maintain) and self.plant.down_for[maintain[0]] == 0
        res = self.plant.step(maintain)
        self.tracker.push(res.sensors)
        self.steps += 1

        n_failed = int(res.failed.sum())
        reward = (self.line_value * res.lines_running
                  - self.maintenance_cost * did_maintain
                  - self.failure_cost * n_failed)
        self.totals["failures"] += n_failed
        self.totals["maintenance"] += int(did_maintain)
        self.totals["line_steps"] += res.lines_running

        truncated = self.steps >= self.episode_steps
        info = {"failed": res.failed, "lines_running": res.lines_running, **self.totals}
        return self.tracker.features(), float(reward), False, truncated, info
