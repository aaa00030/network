"""Graph Transformer and feature representation for swap ranking."""

import numpy as np
import torch
from torch import nn


class GraphTransformer(nn.Module):
    """Local attention along edges followed by global attention."""

    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Linear(4, width)
        self.local = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.05, batch_first=True)
        self.global_attention = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.05, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width * 5 + 6, width * 2), nn.GELU(), nn.Linear(width * 2, 3))

    def forward(self, nodes, mask, edits, features):
        nodes = self.global_attention(self.local(self.embed(nodes), src_mask=mask))
        graph = nodes.mean(dim=1, keepdim=True).expand(-1, edits.shape[1], -1)
        endpoints = nodes[torch.arange(len(nodes))[:, None, None, None, None], edits]
        left, right = endpoints.unbind(dim=-2)
        edges = torch.cat((left + right, (left - right).abs()), dim=-1).sum(dim=-2)
        removed, added = edges.unbind(dim=-2)
        return self.head(torch.cat((removed, added, graph, features), dim=-1))


def represent(n, state):
    adjacency = np.zeros((n, n), dtype=bool)
    for u, v in state['edges']:
        adjacency[u, v] = adjacency[v, u] = True
    degrees = adjacency.sum(axis=1)
    shared = adjacency.astype(np.int32) @ adjacency.astype(np.int32)
    jaccard = shared / np.maximum(degrees[:, None] + degrees[None, :] - shared, 1)
    clustering = (shared * adjacency).sum(axis=1) / np.maximum(degrees * (degrees - 1), 1)
    nodes = np.stack((degrees / 12, clustering, (adjacency @ degrees) / np.maximum(degrees, 1) / 12,
                      (adjacency @ clustering) / np.maximum(degrees, 1)), axis=-1)
    edits, features = [], []
    for candidate in state['candidates']:
        removed, added = (candidate['swap'][key] for key in ('removed', 'added'))
        edits.append((removed, added))
        features.append([candidate['degree_similarity'], np.log1p(candidate['failure_split_hda']) / 10,
                         sum(jaccard[u, v] for u, v in added) - sum(jaccard[u, v] for u, v in removed),
                         sum(degrees[u] * degrees[v] for u, v in added) / 100 -
                         sum(degrees[u] * degrees[v] for u, v in removed) / 100,
                         sum(shared[u, v] for u, v in added) / 10,
                         sum(shared[u, v] for u, v in removed) / 10])
    mask = ~(adjacency | np.eye(n, dtype=bool))
    return tuple(torch.as_tensor(x, dtype=dtype) for x, dtype in
                 ((nodes, torch.float32), (mask, torch.bool), (edits, torch.long), (features, torch.float32)))


def predict(model, data):
    x, masks, edits, features = data
    masks = masks.repeat_interleave(4, dim=0)
    return model(x, masks, edits, features)
