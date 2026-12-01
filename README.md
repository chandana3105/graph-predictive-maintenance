# Graph-Based Predictive Maintenance

In a factory, machines depend on each other. If a compressor starts wearing out, the machines it supplies run under stress and wear out faster too. This project models a plant as a graph of connected machines, trains a graph neural network to rank which machines are most likely to fail soon, and then tests maintenance strategies built on that ranking against simpler rule-based ones in a Gym simulation.

## The simulated plant

The plant is built with NetworkX. Four shared utilities (think compressors and power units) feed the first stage of five production lines, and each line is a chain of five stages, for 29 machines in total. Every random seed wires the utilities a little differently and gives each machine its own wear rate, so different seeds behave like different plants.

Each machine has a health value that drops a little every step. The key part is that a machine whose suppliers are worn or broken down wears faster, up to 3.5 times the normal rate. That link between connected machines is information a graph model can pick up and a model looking at one machine at a time cannot.

The models never see health directly. They only see three noisy sensors per machine: vibration, temperature and motor current. When a machine fails it is down for 6 steps. Planned maintenance takes it down for just 1 step and resets it to new. A production line only produces while every one of its stages and the utilities feeding it are running.

## Predicting failures

Each snapshot of the plant becomes a PyTorch Geometric graph. Every machine gets 12 features from its last 8 sensor readings: the latest values, the averages, the trends, how long since it was last maintained, whether it is a utility, and whether it is currently down. The label is whether the machine fails in the next 15 steps.

I compared three ways of ranking risk:

| Approach | What it uses |
|----------|--------------|
| GNN | Three GraphSAGE layers with residual connections over the machine graph, then a prediction for each machine |
| MLP | The exact same features but no graph, to measure what the connections add |
| Vibration rule | Ranks machines by their current vibration reading |

Training, validation and test data come from different plants (seeds 0 to 11, 100 and 101, and 200 to 203). That way the test results show how well the models handle a plant they have never seen, not how well they remember specific machines.

## Choosing maintenance actions

`pm/env.py` is a Gymnasium environment. Gymnasium is the maintained version of OpenAI Gym and uses the same interface. There is one maintenance crew, so each step the policy can either do nothing or service one machine. The reward each step is plus 1 for every line that is running, minus 3 for a maintenance job, and minus 20 for a failure. Episodes are 400 steps long.

The policies I compared:

- Run to failure: never do planned maintenance.
- Scheduled: every few steps, service whichever machine has gone longest without it.
- Vibration threshold: service the machine with the highest vibration once it passes a threshold.
- MLP risk and GNN risk: service the machine with the highest predicted risk once it passes a threshold.

Each policy's threshold or interval was tuned on the validation plants. Then every policy was scored on the same 4 test plants, 5 episodes each.

## Results

To reproduce these, run `python -m pm.train --scenario clean` and then `python -m pm.evaluate --scenario clean`, and the same with `--scenario noisy`. The raw numbers are saved in `results/`.

I ran two versions of the plant. In the clean one the sensors have very little noise. In the noisy one the sensor noise is four times higher, which is closer to real equipment.

### How well each model ranks risk on the test plants

Precision at 3 means: of the three machines ranked riskiest at a given moment, how many actually failed within the next 15 steps.

| Sensors | Model | ROC-AUC | PR-AUC | Precision at 3 |
|----------|-------|--------:|-------:|----:|
| Clean | Vibration rule | 0.981 | 0.899 | 0.839 |
| Clean | MLP | 0.987 | 0.924 | 0.856 |
| Clean | GNN | 0.990 | 0.935 | 0.870 |
| Noisy | Vibration rule | 0.966 | 0.838 | 0.793 |
| Noisy | MLP | 0.981 | 0.898 | 0.835 |
| Noisy | GNN | 0.985 | 0.915 | 0.854 |

The GNN ranks risk best in both versions, and it beats the MLP that has the same features without the graph. Its lead over the vibration rule roughly doubles when the sensors get noisy, from 0.036 to 0.077 in PR-AUC.

### How each maintenance policy performs on the test plants

These are averages over 20 test episodes. The number in brackets is the standard deviation of the reward.

| Sensors | Policy | Reward | Failures | Maintenance jobs | Line uptime |
|----------|--------|--------------:|---------:|--------:|------:|
| Both | Run to failure | -2101.8 (118.1) | 164.5 | 0 | 59.4% |
| Both | Scheduled, every 2 steps | 662.8 (89.1) | 19.6 | 200.0 | 82.8% |
| Clean | Vibration over 1.6 | 1247.0 (29.4) | 0.1 | 184.2 | 90.0% |
| Clean | MLP risk over 0.99 | 1246.9 (29.6) | 0.5 | 181.7 | 90.1% |
| Clean | GNN risk over 0.99 | 1239.1 (26.2) | 0.1 | 185.4 | 89.9% |
| Noisy | Vibration over 1.6 | 1211.7 (29.8) | 0.1 | 191.9 | 89.5% |
| Noisy | MLP risk over 0.95 | 1222.6 (30.7) | 0.1 | 189.5 | 89.7% |
| Noisy | GNN risk over 0.98 | 1210.3 (32.9) | 0.5 | 190.4 | 89.5% |

### What I take from this

Watching the sensors is what matters most. Every policy that does it cuts failures from about 164 per episode to less than one, and raises line uptime from 59% to about 90%. A fixed schedule can't keep up with 29 machines and one crew.

The better ranking from the GNN did not make maintenance cheaper here. The vibration rule, the MLP and the GNN policies all land within one standard deviation of each other in both versions. Once failures are close to zero, the only thing left to improve is how late you can safely service each machine, and in this simulator the vibration reading, which grows with the square of the wear, already tracks that very well. A well-tuned threshold on it is a hard baseline to beat.

I'd expect the graph to matter more in settings where one machine's sensors say less about its condition, such as sparser sensors, more noise, or faults that build up slowly, or where a decision should account for how many lines a failure would stop. The current policies only look at which machine is riskiest, not at how much damage its failure would cause. Both of those are the next things I'd try.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate       # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pm.train --scenario clean       # about 4 minutes on a CPU
python -m pm.evaluate --scenario clean    # about 3 minutes
pytest
```

## Files

| File | Purpose |
|------|---------|
| `pm/plant.py` | The machine graph, wear that spreads through connections, sensors and failures |
| `pm/features.py` | Builds each machine's features from its recent sensor readings |
| `pm/data.py` | Generates labelled graph snapshots from the simulator |
| `pm/models.py` | The GraphSAGE GNN and the MLP comparison model |
| `pm/train.py` | Training and the ranking metrics |
| `pm/env.py` | The Gymnasium maintenance environment |
| `pm/policies.py` | Run to failure, scheduled, vibration threshold and model-based policies |
| `pm/evaluate.py` | Tunes each policy on validation plants and compares them on test plants |
| `tests/` | Checks the graph layout, the wear coupling, failure and repair, labels, model outputs and the Gym interface |

## Built with

Python, PyTorch, PyTorch Geometric, NetworkX, Gymnasium, NumPy, scikit-learn and pytest.
