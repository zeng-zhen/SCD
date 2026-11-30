import dgl
import torch
from dgl.nn import GATConv
from dgl.nn.functional import edge_softmax
from torch import nn

from ..graph import TO_EXERCISE, TO_STUDENT


class InteractionAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)
        self.attn_fc_l = nn.Linear(dim, 1, bias=False)
        self.attn_fc_r = nn.Linear(dim, 1, bias=False)

    def forward(self, graph, source, target, target_type, augmentation):
        src, dst = graph.edges(order="eid")
        messages = self.fc(source)[src]
        if augmentation is not None:
            messages = augmentation.mask_messages(messages, target_type, graph.dstdata[dgl.NID][dst])
        logits = self.attn_fc_l(messages) + self.attn_fc_r(self.fc(target))[dst]
        weights = edge_softmax(graph, logits)
        return torch.zeros_like(target).index_add_(0, dst, weights * messages)


class RCDLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.relations = nn.ModuleDict({
            relation: GATConv(dim, dim, num_heads=1, allow_zero_in_degree=True)
            for relation in ("ekrelate", "kerelate", "kDirected", "kUnDirected")
        })
        for relation in (TO_STUDENT, TO_EXERCISE):
            self.relations[relation[1]] = InteractionAttention(dim)
        self.exercise_attention = nn.ModuleList([nn.Linear(2 * dim, 1) for _ in range(2)])
        self.concept_attention = nn.ModuleList([nn.Linear(2 * dim, 1) for _ in range(3)])

    def forward(self, block, features, augmentation):
        target = {kind: x[:block.num_dst_nodes(kind)] for kind, x in features.items()}
        messages = {}
        for relation in block.canonical_etypes:
            src, name, dst = relation
            layer = self.relations[name]
            if relation in (TO_STUDENT, TO_EXERCISE):
                messages[name] = layer(block[relation], features[src], target[dst], dst, augmentation)
            else:
                messages[name] = layer(block[relation], (features[src], target[dst])).squeeze(1)

        output = {"stu": target["stu"] + messages["esrelate"]}
        for kind, names, gates in (
            ("exer", ("kerelate", "serelate"), self.exercise_attention),
            ("k", ("ekrelate", "kDirected", "kUnDirected"), self.concept_attention),
        ):
            incoming = [messages[name] for name in names]
            logits = [gate(torch.cat((target[kind], value), dim=1)) for gate, value in zip(gates, incoming)]
            weights = torch.softmax(torch.cat(logits, dim=1), dim=1)
            output[kind] = target[kind] + (torch.stack(incoming, dim=1) * weights.unsqueeze(-1)).sum(1)
        return output


class RCD(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.ModuleList([RCDLayer(dim), RCDLayer(dim)])

    def forward(self, blocks, features, augmentation):
        for block, layer in zip(blocks, self.layers):
            features = layer(block, features, augmentation)
        return features
