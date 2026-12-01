"""Compare maintenance policies in the Gym simulation.

    python -m pm.evaluate          (after python -m pm.train)

Each policy's threshold or interval is tuned on validation plants, then every
policy is scored on the same unseen test plants and episode seeds.
"""

import json

import numpy as np
import torch

from pm.env import MaintenanceEnv
from pm.features import N_FEATURES
from pm.models import FaultRiskGNN, FaultRiskMLP
from pm.policies import ModelRisk, RunToFailure, Scheduled, VibrationThreshold, run_episode
from pm.plant import SCENARIOS
from pm.train import MODEL_DIR, RESULTS_DIR, TEST_SEEDS, VAL_SEEDS, parse_scenario

EPISODES_PER_PLANT = 5


CFG = SCENARIOS["clean"]


def score(policy, plant_seeds, episodes=EPISODES_PER_PLANT) -> dict:
    runs = [run_episode(MaintenanceEnv(plant_seed=p, cfg=CFG), policy, seed=1000 * p + e)
            for p in plant_seeds for e in range(episodes)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]} | {
        "reward_std": float(np.std([r["reward"] for r in runs]))}


def tune(make, grid):
    """Pick the grid value with the best mean validation reward."""
    best = max(grid, key=lambda g: score(make(g), VAL_SEEDS, episodes=3)["reward"])
    return make(best)


def load(model_cls, name, scenario):
    model = model_cls(N_FEATURES)
    model.load_state_dict(torch.load(MODEL_DIR / scenario / f"{name}.pt"))
    return model


def main():
    global CFG
    scenario = parse_scenario()
    CFG = SCENARIOS[scenario]
    print(f"Scenario: {scenario}")
    gnn, mlp = load(FaultRiskGNN, "gnn", scenario), load(FaultRiskMLP, "mlp", scenario)
    # Grids are wide enough that no tuned value sits on an edge (checked in the README results).
    risk_grid = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
    policies = [
        RunToFailure(),
        tune(Scheduled, [2, 3, 5, 10, 20]),
        tune(VibrationThreshold, [1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0]),
        tune(lambda t: ModelRisk(mlp, t, "MLP"), risk_grid),
        tune(lambda t: ModelRisk(gnn, t, "GNN"), risk_grid),
    ]

    results = {}
    print(f"{'policy':<24}{'reward':>9}{'± sd':>7}{'failures':>10}{'maint.':>8}{'avail.':>8}")
    for policy in policies:
        r = score(policy, TEST_SEEDS)
        results[policy.name] = r
        print(f"{policy.name:<24}{r['reward']:>9.1f}{r['reward_std']:>7.1f}{r['failures']:>10.1f}"
              f"{r['maintenance']:>8.1f}{r['availability']:>8.1%}")

    (RESULTS_DIR / scenario).mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / scenario / "policy_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
