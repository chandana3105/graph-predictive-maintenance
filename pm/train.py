"""Train and evaluate the fault-risk models.

    python -m pm.train

Train, validation and test snapshots come from different simulated plants
(different seeds, so different wear rates and utility wiring), so the test
score measures generalisation to an unseen plant, not memorised assets.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

from pm.data import make_dataset
from pm.features import N_FEATURES
from pm.models import FaultRiskGNN, FaultRiskMLP
from pm.plant import SCENARIOS

TRAIN_SEEDS = list(range(0, 12))
VAL_SEEDS = [100, 101]
TEST_SEEDS = [200, 201, 202, 203]
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")


def train_model(model, train, val, epochs: int = 25, lr: float = 2e-3, seed: int = 0):
    torch.manual_seed(seed)
    pos = sum(float(d.y[d.mask].sum()) for d in train)
    neg = sum(float((1 - d.y[d.mask]).sum()) for d in train)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(train, batch_size=64, shuffle=True)

    best_state, best_ap = None, -1.0
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index)
            loss = loss_fn(logits[batch.mask], batch.y[batch.mask])
            loss.backward()
            opt.step()
        ap = evaluate(model, val)["pr_auc"]
        if ap > best_ap:
            best_ap, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, data):
    model.eval()
    return [torch.sigmoid(model(d.x, d.edge_index)) for d in data]


def ranking_metrics(scores: list[torch.Tensor], data, k: int = 3) -> dict:
    """ROC-AUC, PR-AUC, and precision@k: of the k assets ranked riskiest in a
    snapshot, how many actually fail within the horizon."""
    ys, ss, hits, slots = [], [], 0, 0
    for s, d in zip(scores, data):
        m = d.mask
        y, s = d.y[m].numpy(), s[m].numpy()
        ys.append(y)
        ss.append(s)
        if y.sum() > 0:                       # only snapshots where something fails
            top = np.argsort(-s)[:k]
            hits += y[top].sum()
            slots += min(k, len(top))
    y, s = np.concatenate(ys), np.concatenate(ss)
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        f"precision_at_{k}": float(hits / max(slots, 1)),
        "positive_rate": float(y.mean()),
    }


def evaluate(model, data):
    return ranking_metrics(predict(model, data), data)


def vibration_rule_scores(data):
    """Rule-based baseline: rank by current vibration (feature 0)."""
    return [d.x[:, 0] for d in data]


def parse_scenario() -> str:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="clean")
    return parser.parse_args().scenario


def main():
    scenario = parse_scenario()
    cfg = SCENARIOS[scenario]
    print(f"Scenario: {scenario}. Generating data...")
    train, val, test = (make_dataset(s, cfg=cfg) for s in (TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS))
    print(f"  {len(train)} train / {len(val)} val / {len(test)} test snapshots")

    results = {"vibration_rule": ranking_metrics(vibration_rule_scores(test), test)}
    model_dir, results_dir = MODEL_DIR / scenario, RESULTS_DIR / scenario
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in [("mlp", FaultRiskMLP(N_FEATURES)), ("gnn", FaultRiskGNN(N_FEATURES))]:
        print(f"Training {name}...")
        train_model(model, train, val)
        torch.save(model.state_dict(), model_dir / f"{name}.pt")
        results[name] = evaluate(model, test)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "risk_model_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\n{'model':<16}{'ROC-AUC':>9}{'PR-AUC':>9}{'P@3':>8}")
    for name, m in results.items():
        print(f"{name:<16}{m['roc_auc']:>9.3f}{m['pr_auc']:>9.3f}{m['precision_at_3']:>8.3f}")
    print(f"(positive rate {results['gnn']['positive_rate']:.3f})")


if __name__ == "__main__":
    main()
