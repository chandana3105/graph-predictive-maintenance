import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

from pm.data import label_failures, make_dataset
from pm.env import MaintenanceEnv
from pm.features import N_FEATURES
from pm.models import FaultRiskGNN, FaultRiskMLP
from pm.plant import UTILITY, Plant, PlantConfig
from pm.policies import RunToFailure, Scheduled, VibrationThreshold, run_episode


def test_graph_structure():
    plant = Plant(PlantConfig(), seed=0)
    cfg = plant.cfg
    assert plant.n == cfg.n_utilities + cfg.n_lines * cfg.stages_per_line
    for line in plant.line_nodes:
        first = line[0]
        assert len(plant.parents[first]) == cfg.utilities_per_line
        assert all(plant.kind[p] == UTILITY for p in plant.parents[first])
        for a, b in zip(line, line[1:]):
            assert plant.parents[b] == [a]


def test_supplier_stress_accelerates_wear():
    """The graph coupling the GNN is meant to exploit actually exists."""
    cfg = PlantConfig(wear_noise=0.0)
    healthy, stressed = Plant(cfg, seed=3), Plant(cfg, seed=3)
    for p in (healthy, stressed):
        p.health[:] = 1.0
    child = stressed.line_nodes[0][1]
    parent = stressed.parents[child][0]
    stressed.health[parent] = 0.1
    healthy.step()
    stressed.step()
    assert (1 - stressed.health[child]) > 2 * (1 - healthy.health[child])


def test_failure_then_repair_restores_asset():
    plant = Plant(PlantConfig(), seed=1)
    plant.health[5] = 0.0001
    res = plant.step()
    assert res.failed[5] and not res.up[5]
    for _ in range(plant.cfg.repair_steps):
        res = plant.step()
    assert res.up[5] and plant.health[5] > 0.9


def test_maintenance_prevents_failure():
    plant = Plant(PlantConfig(), seed=1)
    plant.health[5] = 0.0001
    res = plant.step(maintain=[5])
    assert not res.failed[5]
    res = plant.step()
    assert res.up[5]


def test_labels_look_ahead_horizon():
    fails = np.zeros((10, 2), dtype=bool)
    fails[6, 0] = True
    y = label_failures(fails, horizon=3)
    assert y[:, 0].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert y[:, 1].sum() == 0


def test_dataset_and_models_shapes():
    data = make_dataset([0], steps=60)
    d = data[0]
    assert d.x.shape == (d.num_nodes, N_FEATURES)
    for model in (FaultRiskGNN(N_FEATURES), FaultRiskMLP(N_FEATURES)):
        out = model(d.x, d.edge_index)
        assert out.shape == (d.num_nodes,) and torch.isfinite(out).all()


def test_env_follows_gym_api():
    check_env(MaintenanceEnv(plant_seed=0, episode_steps=20), skip_render_check=True)


def test_episode_accounting():
    env = MaintenanceEnv(plant_seed=0, episode_steps=100)
    r = run_episode(env, RunToFailure(), seed=0)
    assert r["maintenance"] == 0
    assert r["failures"] > 0
    assert 0 <= r["availability"] <= 1


def test_rule_based_policies_act():
    env = MaintenanceEnv(plant_seed=0, episode_steps=100)
    assert run_episode(env, Scheduled(10), seed=0)["maintenance"] >= 9
    assert run_episode(env, VibrationThreshold(0.8), seed=0)["maintenance"] > 0
