# Graph-Based Predictive Maintenance

Industrial assets are modelled as nodes in a dependency graph, a **graph neural network** (PyTorch Geometric) ranks each asset's risk of failing soon, and maintenance policies driven by that risk are compared against **rule-based baselines** in a **Gym** simulation of the plant.

## The plant

`pm/plant.py` simulates a plant built with **NetworkX**: 4 shared utilities (compressors, power units) feed the first stage of 5 production lines, and each line is a chain of 5 stages (29 assets). Each plant seed wires the utilities differently and gives every asset its own wear rate.

- **Hidden health** decays every step. An asset whose suppliers are worn or down runs under stress and wears up to 3.5× faster. That coupling through the graph is the signal a GNN can use and a per-asset model can't.
- **Sensors** (vibration, temperature, motor current) are noisy functions of health and supplier stress. Health itself is never observed.
- **Failure** takes an asset down for 6 steps. **Planned maintenance** takes it down for 1 step and restores it to new. A line produces only while every stage and its utilities are up.

## Fault-risk models

Each snapshot is a PyG `Data` graph: 12 features per asset from an 8-step sensor window (current value, window mean, trend, time since maintenance, asset type, down flag). The label is whether the asset fails within the next 15 steps.

| Model | What it sees |
|-------|--------------|
| **GNN** (`FaultRiskGNN`) | 3 residual GraphSAGE layers over the undirected asset graph, then a per-node head |
| **MLP** (`FaultRiskMLP`) | The same features, no edges. This ablation measures what the graph adds |
| **Vibration rule** | Ranks assets by current vibration |

Training, validation and test data come from **different plants** (seeds 0-11 / 100-101 / 200-203), so test scores measure generalisation to unseen wiring, not memorised assets.

## Maintenance policies (Gym environment)

`pm/env.py` is a Gymnasium environment (the maintained successor of OpenAI Gym, same API) with one maintenance crew. Observation: per-asset features. Action: `Discrete(30)`, either do nothing or maintain one asset. Reward per step: +1 per running line, −3 per maintenance, −20 per failure, over 400-step episodes.

Policies: **run-to-failure**; **scheduled** (service the asset longest since maintenance every *k* steps); **vibration threshold**; **MLP risk** and **GNN risk** (service the riskiest asset once its predicted risk crosses a threshold). Every interval and threshold is tuned on validation plants, then all policies are scored on the same 4 test plants × 5 episodes.

## Results

Reproduce with `python -m pm.train --scenario <name>` then `python -m pm.evaluate --scenario <name>`. Raw numbers are in `results/`.

### Fault-risk ranking (test plants)

P@3 is precision@3: of the 3 assets ranked riskiest in a snapshot, the share that fail within the horizon (snapshots with at least one failure).

| Scenario | Model | ROC-AUC | PR-AUC | P@3 |
|----------|-------|--------:|-------:|----:|
| clean sensors | vibration rule | 0.981 | 0.899 | 0.839 |
| | MLP | 0.987 | 0.924 | 0.856 |
| | **GNN** | **0.990** | **0.935** | **0.870** |
| noisy sensors | vibration rule | 0.966 | 0.838 | 0.793 |
| | MLP | 0.981 | 0.898 | 0.835 |
| | **GNN** | **0.985** | **0.915** | **0.854** |

The GNN ranks risk best in both scenarios, ahead of the MLP that sees the same features without edges. With noisy sensors its PR-AUC lead over the vibration rule grows from +0.036 to +0.077.

### Maintenance policies (mean over 20 test episodes)

| Scenario | Policy | Reward (± sd) | Failures | Maintenance actions | Line availability |
|----------|--------|--------------:|---------:|--------:|------:|
| both | run to failure | −2101.8 ± 118.1 | 164.5 | 0 | 59.4% |
| both | scheduled (every 2 steps) | 662.8 ± 89.1 | 19.6 | 200.0 | 82.8% |
| clean | vibration > 1.6 | 1247.0 ± 29.4 | 0.1 | 184.2 | 90.0% |
| clean | MLP risk > 0.99 | 1246.9 ± 29.6 | 0.5 | 181.7 | 90.1% |
| clean | GNN risk > 0.99 | 1239.1 ± 26.2 | 0.1 | 185.4 | 89.9% |
| noisy | vibration > 1.6 | 1211.7 ± 29.8 | 0.1 | 191.9 | 89.5% |
| noisy | MLP risk > 0.95 | 1222.6 ± 30.7 | 0.1 | 189.5 | 89.7% |
| noisy | GNN risk > 0.98 | 1210.3 ± 32.9 | 0.5 | 190.4 | 89.5% |

### What the results say

- **Condition-based maintenance is the big win.** Any policy that watches the sensors cuts failures from 164 to under 1 per episode and lifts line availability from 59% to about 90%. Fixed schedules can't keep up with 29 assets on one crew.
- **Better risk ranking did not turn into lower cost here.** The vibration rule, MLP and GNN policies are within one standard deviation of each other in both scenarios. Once failures are near zero, the only thing left to optimise is how late each asset can be serviced, and this simulator's vibration signal (which grows with the square of wear) already tracks that well. A tuned threshold on it is a strong baseline.
- **Where the GNN would matter more:** settings where a single asset's sensors are a weak signal (sparser sensing, more noise, slower-developing faults) or where the decision has to weigh downstream impact. The current policies maintain the riskiest asset but don't value how many lines its failure would stop. Both are natural next steps.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pm.train --scenario clean       # ~4 min on CPU; writes models/ and results/
python -m pm.evaluate --scenario clean    # ~3 min
pytest
```

## Layout

| File | Purpose |
|------|---------|
| `pm/plant.py` | Asset graph (NetworkX), degradation with graph coupling, sensors, failures |
| `pm/features.py` | Sensor-window node features |
| `pm/data.py` | Labelled PyG graph snapshots from simulation |
| `pm/models.py` | GraphSAGE GNN and MLP ablation |
| `pm/train.py` | Training, ranking metrics (ROC-AUC, PR-AUC, precision@k) |
| `pm/env.py` | Gymnasium maintenance environment |
| `pm/policies.py` | Run-to-failure, scheduled, vibration-threshold and model-risk policies |
| `pm/evaluate.py` | Tune on validation plants, compare on test plants |
| `tests/` | Graph structure, stress coupling, failure/repair, labels, model shapes, Gym API check |

## Stack

Python · PyTorch · PyTorch Geometric · NetworkX · Gymnasium (OpenAI Gym API) · NumPy · scikit-learn · pytest
