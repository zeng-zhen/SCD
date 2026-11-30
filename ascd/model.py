import dgl
import torch
from torch import nn
from torch.nn import functional as F

from .backbones.lightgcn import LightGCN
from .backbones.rcd import RCD


def contrastive_loss(first, second):
    first = F.normalize(first, dim=1)
    second = F.normalize(second, dim=1)
    temperature = 0.5
    cross = torch.exp((first @ second.T) / temperature)
    within = torch.exp((first @ first.T) / temperature) + torch.exp((second @ second.T) / temperature)
    off_diagonal = ~torch.eye(len(first), dtype=torch.bool, device=first.device)
    within_negatives = (within * off_diagonal).sum(1)
    positive = cross.diagonal()
    forward = positive / (cross.sum(1) + within_negatives)
    backward = positive / (cross.sum(0) + within_negatives)
    return -0.5 * (forward.log() + backward.log()).mean()


class ASCD(nn.Module):
    def __init__(self, config, backbone):
        super().__init__()
        dim = config["embedding_dim"]
        self.embeddings = nn.ModuleDict({
            kind: nn.Embedding(count, dim) for kind, count in config["nodes"].items()
        })
        self.encoder = RCD(dim) if backbone == "rcd" else LightGCN()
        self.proficiency = nn.Linear(2 * dim, dim, bias=False)
        self.difficulty = nn.Linear(2 * dim, dim, bias=False)
        self.prediction = nn.Linear(dim, 1)
        for name, parameter in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(parameter)

    def encode(self, blocks, augmentation=None):
        features = {
            kind: self.embeddings[kind](blocks[0].srcnodes[kind].data[dgl.NID])
            for kind in blocks[0].srctypes
        }
        return self.encoder(blocks, features, augmentation)

    def forward(self, blocks, batch):
        features = self.encode(blocks)
        concepts = features["k"] if "k" in features else self.embeddings["k"].weight
        concept = concepts[batch.concept_ids]
        student = features["stu"][batch.student_index[batch.concept_rows]]
        exercise = features["exer"][batch.exercise_index[batch.concept_rows]]
        proficiency = self.proficiency(torch.cat((student, concept), dim=1)).sigmoid()
        difficulty = self.difficulty(torch.cat((exercise, concept), dim=1)).sigmoid()
        per_concept = self.prediction(proficiency - difficulty).squeeze(1).sigmoid()
        totals = per_concept.new_zeros(len(batch.labels)).index_add_(0, batch.concept_rows, per_concept)
        return totals / batch.concept_counts

    @torch.no_grad()
    def clip_diagnosis_weights(self):
        for layer in (self.proficiency, self.difficulty, self.prediction):
            layer.weight.clamp_(min=0)
