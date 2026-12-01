"""Maintenance policies: rule-based baselines and model-driven policies.

Every policy maps (observation, env) to an action and maintains at most one
asset per step (one maintenance crew).
"""

import numpy as np
import torch

from pm.env import MaintenanceEnv

VIBRATION, IS_DOWN = 0, 11


def _running(obs):
    return obs[:, IS_DOWN] == 0


class RunToFailure:
    name = "run_to_failure"

    def __call__(self, obs, env: MaintenanceEnv) -> int:
        return 0


class Scheduled:
    """Time-based preventive maintenance: every `interval` steps, service the
    asset that has gone longest without maintenance."""

    def __init__(self, interval: int):
        self.interval = interval
        self.name = f"scheduled(every {interval})"

    def __call__(self, obs, env: MaintenanceEnv) -> int:
        if env.steps % self.interval:
            return 0
        since = np.where(_running(obs), env.plant.since_maintenance, -1)
        return int(np.argmax(since)) + 1


class VibrationThreshold:
    """Condition-based rule: service the highest-vibration asset once it crosses a threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.name = f"vibration>{threshold:g}"

    def __call__(self, obs, env: MaintenanceEnv) -> int:
        vib = np.where(_running(obs), obs[:, VIBRATION], -np.inf)
        i = int(np.argmax(vib))
        return i + 1 if vib[i] > self.threshold else 0


class ModelRisk:
    """Predictive: service the asset with the highest predicted fault risk once it crosses a threshold."""

    def __init__(self, model, threshold: float, label: str):
        self.model = model.eval()
        self.threshold = threshold
        self.name = f"{label} risk>{threshold:g}"
        self._edges = None

    @torch.no_grad()
    def __call__(self, obs, env: MaintenanceEnv) -> int:
        if self._edges is None:
            self._edges = torch.from_numpy(env.edge_index)
        risk = torch.sigmoid(self.model(torch.from_numpy(obs), self._edges)).numpy()
        risk = np.where(_running(obs), risk, -1.0)
        i = int(np.argmax(risk))
        return i + 1 if risk[i] > self.threshold else 0


def run_episode(env: MaintenanceEnv, policy, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    total, done, info = 0.0, False, {}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs, env))
        total += reward
        done = terminated or truncated
    return {"reward": total, "failures": info["failures"], "maintenance": info["maintenance"],
            "availability": info["line_steps"] / (env.episode_steps * env.cfg.n_lines)}
