import dgl
import torch


TO_STUDENT = ("exer", "esrelate", "stu")
TO_EXERCISE = ("stu", "serelate", "exer")


def read_edges(path, source_count, target_count):
    with path.open() as stream:
        pairs = [tuple(map(int, line.split())) for line in stream if line.strip()]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"Expected two node IDs per line in {path}")
    ids = torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2)
    if ((ids < 0).any() or (ids[:, 0] >= source_count).any() or (ids[:, 1] >= target_count).any()):
        raise ValueError(f"Node IDs outside the dataset vocabulary in {path}")
    return ids[:, 0].contiguous(), ids[:, 1].contiguous()


def build_graph(train, nodes, directory, backbone):
    students = torch.tensor([row.student for row in train], dtype=torch.int64)
    exercises = torch.tensor([row.exercise for row in train], dtype=torch.int64)
    edges = {TO_STUDENT: (exercises, students), TO_EXERCISE: (students, exercises)}
    sizes = {"stu": nodes["stu"], "exer": nodes["exer"]}
    if backbone == "rcd":
        sizes["k"] = nodes["k"]
        directory = directory / "graph"
        exercises, concepts = read_edges(directory / "k_from_e.txt", nodes["exer"], nodes["k"])
        edges["exer", "ekrelate", "k"] = (exercises, concepts)
        edges["k", "kerelate", "exer"] = (concepts, exercises)
        edges["k", "kDirected", "k"] = read_edges(directory / "K_Directed.txt", nodes["k"], nodes["k"])
        left, right = read_edges(directory / "K_Undirected.txt", nodes["k"], nodes["k"])
        # The archived RCD graph stores this relation in reverse file order.
        edges["k", "kUnDirected", "k"] = (right, left)
    return dgl.heterograph(edges, num_nodes_dict=sizes)


def sample_blocks(sampler, graph, seeds, device, *, diagnosis=False):
    if "k" in graph.ntypes:
        concepts = torch.arange(graph.num_nodes("k")) if diagnosis else torch.empty(0, dtype=torch.int64)
        seeds = {**seeds, "k": concepts}
    _, _, blocks = sampler.sample_blocks(graph, seeds)
    return [block.to(device) for block in blocks]
