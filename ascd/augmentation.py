import dgl
import torch

from .graph import TO_EXERCISE, TO_STUDENT


class AdaptiveAugmentation:
    def __init__(self, graph, degree_cap, device):
        self.graph = graph
        self.edge_keep = {}
        self.feature_keep = {}
        self.fixed_edges = {
            relation: torch.arange(graph.num_edges(relation))
            for relation in graph.canonical_etypes if relation not in (TO_STUDENT, TO_EXERCISE)
        }
        for relation in (TO_STUDENT, TO_EXERCISE):
            target_type = relation[2]
            degree = graph.in_degrees(etype=relation).float()
            high_degree = degree > degree.mean()
            retention = degree.clamp(min=1, max=degree_cap).rsqrt()
            _, targets = graph.edges(etype=relation, order="eid")
            self.edge_keep[relation] = torch.where(high_degree, retention, 1.0)[targets]
            self.feature_keep[target_type] = torch.where(high_degree, 1.0, retention).to(device)

    def sample_view(self):
        edges = dict(self.fixed_edges)
        for relation, probability in self.edge_keep.items():
            edges[relation] = (torch.rand_like(probability) < probability).nonzero().flatten()
        return dgl.edge_subgraph(self.graph, edges, relabel_nodes=False, store_ids=False)

    def mask_messages(self, messages, target_type, target_ids):
        probability = self.feature_keep[target_type][target_ids].unsqueeze(1)
        return messages * (torch.rand_like(messages) < probability)
