"""Simulated industrial plant: assets on a dependency graph that degrade and fail.

Assets are graph nodes. Edges point from a supplier to the assets it feeds:
shared utilities (compressors, power units) feed the first stage of several
production lines, and each line is a chain of stages. Degradation is coupled
through the graph: an asset whose suppliers are worn or down runs under stress
(pressure swings, voltage dips) and wears faster. That coupling is why a model
that sees the graph should forecast failures better than one that looks at
each asset alone.

Health is hidden. The model only sees noisy sensors: vibration, temperature
and motor current.
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

UTILITY, STAGE = 0, 1
SENSORS = ("vibration", "temperature", "current")


@dataclass
class PlantConfig:
    n_lines: int = 5
    stages_per_line: int = 5
    n_utilities: int = 4
    utilities_per_line: int = 2
    base_wear: tuple[float, float] = (0.004, 0.010)   # per-step wear range, sampled per asset
    stress_coupling: float = 2.5                       # extra wear multiplier at full supplier stress
    wear_noise: float = 0.002
    repair_steps: int = 6                              # downtime after a failure
    maintenance_steps: int = 1                         # downtime for planned maintenance
    sensor_noise: float = 0.05


SCENARIOS = {
    # Near-ideal sensors: vibration alone is a strong health readout.
    "clean": PlantConfig(),
    # Realistic noisy sensors: a single reading is a weak health signal, so
    # context from connected assets has more to add.
    "noisy": PlantConfig(sensor_noise=0.2),
}


def build_plant_graph(cfg: PlantConfig, rng: np.random.Generator) -> nx.DiGraph:
    g = nx.DiGraph()
    utilities = []
    for u in range(cfg.n_utilities):
        node = len(g)
        g.add_node(node, kind=UTILITY, name=f"utility_{u}", line=-1, stage=-1)
        utilities.append(node)
    for line in range(cfg.n_lines):
        prev = None
        for stage in range(cfg.stages_per_line):
            node = len(g)
            g.add_node(node, kind=STAGE, name=f"line{line}_stage{stage}", line=line, stage=stage)
            if prev is None:
                for u in rng.choice(utilities, size=cfg.utilities_per_line, replace=False):
                    g.add_edge(int(u), node)
            else:
                g.add_edge(prev, node)
            prev = node
    return g


@dataclass
class StepResult:
    sensors: np.ndarray          # (n_assets, 3)
    failed: np.ndarray           # bool (n_assets,): failed this step
    up: np.ndarray               # bool (n_assets,): operational after this step
    lines_running: int


@dataclass
class Plant:
    cfg: PlantConfig = field(default_factory=PlantConfig)
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.graph = build_plant_graph(self.cfg, self.rng)
        self.n = self.graph.number_of_nodes()
        self.kind = np.array([self.graph.nodes[i]["kind"] for i in range(self.n)])
        self.parents = [list(self.graph.predecessors(i)) for i in range(self.n)]
        self.line_nodes = [
            [i for i in range(self.n) if self.graph.nodes[i]["line"] == line]
            for line in range(self.cfg.n_lines)
        ]
        self.base_wear = self.rng.uniform(*self.cfg.base_wear, size=self.n)
        # Utilities are sturdier but their failure hits several lines.
        self.base_wear[self.kind == UTILITY] *= 0.7
        self.reset()

    def reset(self):
        # Start at mixed ages so failures are spread out from the beginning.
        self.health = self.rng.uniform(0.35, 1.0, size=self.n)
        self.down_for = np.zeros(self.n, dtype=int)
        self.since_maintenance = self.rng.integers(0, 80, size=self.n)
        self.t = 0
        return self.read_sensors()

    def edge_index(self) -> np.ndarray:
        return np.array(list(self.graph.edges), dtype=np.int64).T

    def stress(self) -> np.ndarray:
        """Per-asset stress in [0, 1] from worn or down suppliers."""
        s = np.zeros(self.n)
        for i, ps in enumerate(self.parents):
            if ps:
                s[i] = np.mean([1.0 if self.down_for[p] > 0 else 1.0 - self.health[p] for p in ps])
        return s

    def read_sensors(self) -> np.ndarray:
        wear = 1.0 - self.health
        stress = self.stress()
        noise = self.rng.normal(0, self.cfg.sensor_noise, size=(self.n, 3))
        vibration = 0.2 + 1.6 * wear ** 2 + 0.3 * stress + noise[:, 0]
        temperature = 0.4 + 0.6 * wear + 0.2 * stress + noise[:, 1]
        current = 0.5 + 0.4 * wear + 0.4 * stress * wear + noise[:, 2]
        readings = np.stack([vibration, temperature, current], axis=1)
        readings[self.down_for > 0] = 0.0     # stopped machine: sensors read idle
        return readings

    def step(self, maintain: list[int] | None = None) -> StepResult:
        maintain = maintain or []
        self.t += 1

        stress = self.stress()
        running = self.down_for == 0
        wear = self.base_wear * (1 + self.cfg.stress_coupling * stress)
        wear += np.abs(self.rng.normal(0, self.cfg.wear_noise, size=self.n))
        self.health[running] -= wear[running]

        maintained = np.zeros(self.n, dtype=bool)
        for i in maintain:
            if self.down_for[i] == 0:
                maintained[i] = True
                self.health[i] = 1.0
                self.down_for[i] = self.cfg.maintenance_steps
                self.since_maintenance[i] = 0

        failed = running & ~maintained & (self.health <= 0)
        self.down_for[failed] = self.cfg.repair_steps

        # Repairs in progress tick down; a repaired asset comes back as new.
        repairing = (self.down_for > 0) & ~failed & ~maintained
        self.down_for[repairing] -= 1
        finished = repairing & (self.down_for == 0)
        self.health[finished] = 1.0
        self.since_maintenance[finished] = 0
        self.since_maintenance[self.down_for == 0] += 1

        up = self.down_for == 0
        return StepResult(self.read_sensors(), failed, up, self.lines_running(up))

    def lines_running(self, up: np.ndarray) -> int:
        count = 0
        for nodes in self.line_nodes:
            feeders = {p for n in nodes for p in self.parents[n]}
            if all(up[n] for n in nodes) and all(up[p] for p in feeders):
                count += 1
        return count
