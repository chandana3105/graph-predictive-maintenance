"""Fault-risk models: a GNN over the asset graph, and a per-asset MLP baseline.

Both output one logit per asset: the risk it fails within the horizon. The
MLP sees exactly the same features but no edges, so the gap between them
measures what the graph structure adds.
"""

import torch
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected


class FaultRiskGNN(nn.Module):
    """GraphSAGE encoder + per-node head.

    Messages flow both ways: an asset learns from its suppliers (stress it is
    under) and from what it feeds (load it carries).
    """

    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden + in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.dropout = dropout

    def forward(self, x, edge_index):
        edge_index = to_undirected(edge_index, num_nodes=x.size(0))
        h = torch.relu(self.inp(x))
        for conv, norm in zip(self.convs, self.norms):
            h = h + torch.relu(norm(conv(h, edge_index)))      # residual: keep each asset's own signal
            h = nn.functional.dropout(h, self.dropout, self.training)
        return self.head(torch.cat([h, x], dim=-1)).squeeze(-1)


class FaultRiskMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index=None):
        return self.net(x).squeeze(-1)
