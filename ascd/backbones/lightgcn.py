import dgl
import torch
from torch import nn

from ..graph import TO_EXERCISE, TO_STUDENT


class LightGCN(nn.Module):
    def forward(self, blocks, features, augmentation):
        layers = [features]
        for block in blocks:
            output = {}
            for relation in (TO_STUDENT, TO_EXERCISE):
                source_type, _, target_type = relation
                graph = block[relation]
                src, dst = graph.edges(order="eid")
                source_norm = graph.out_degrees().clamp_min(1).float().rsqrt()
                target_norm = graph.in_degrees().clamp_min(1).float().rsqrt()
                messages = (features[source_type] * source_norm.unsqueeze(1))[src]
                if augmentation is not None:
                    messages = augmentation.mask_messages(messages, target_type, graph.dstdata[dgl.NID][dst])
                total = messages.new_zeros((graph.num_dst_nodes(), messages.size(1)))
                output[target_type] = total.index_add_(0, dst, messages) * target_norm.unsqueeze(1)
            features = output
            layers.append(output)

        return {
            kind: torch.stack([layer[kind][:len(final)] for layer in layers]).mean(0)
            for kind, final in features.items()
        }
