import argparse
import csv
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def concept_relations(csv_path):
    concepts = {}
    histories = defaultdict(list)
    with csv_path.open(encoding="latin1", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["skill_id"] in ("", "NA", "NaN"):
                continue
            skills = tuple(concepts.setdefault(int(k), len(concepts)) for k in row["skill_id"].split("_"))
            histories[row["user_id"]].append((float(row["correct"]), skills))

    transitions = np.zeros((len(concepts), len(concepts)))
    for history in histories.values():
        if len(history) < 5:
            continue
        for (first, sources), (second, targets) in zip(history, history[1:]):
            if first == second == 1:
                for source in sources:
                    for target in targets:
                        if source != target:
                            transitions[source, target] += 1
    probabilities = transitions / transitions.sum(axis=1, keepdims=True).clip(min=1)
    present = transitions > 0
    values = probabilities[present]
    probabilities[present] = (values - values.min()) / (values.max() - values.min())
    threshold = probabilities[present].mean() ** 4
    edges = probabilities >= threshold
    directed = []
    reciprocal = []
    for source, target in zip(*np.nonzero(edges)):
        line = f"{source}\t{target}\n"
        if not edges[target, source]:
            directed.append(line)
        elif source < target:
            reciprocal.append(line)

    result = {"K_Directed.txt": "".join(directed).encode(), "K_Undirected.txt": "".join(reciprocal).encode()}
    # The fixed response split uses the concept IDs assigned by the original CSV row order.
    expected = {
        "K_Directed.txt": "f68558b90347f98d9641a346955c5702127ad4920a44ee05aa1f1d78f2ca2565",
        "K_Undirected.txt": "62f40446e2c67b720807d7d0495fa471e1795ad37593ee8c7d15cb1b3c2f3742",
    }
    for name, content in result.items():
        if hashlib.sha256(content).hexdigest() != expected[name]:
            raise ValueError(f"{name} does not match the fixed ASSIST split. Check the CSV edition and row order.")
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare the repository's fixed ASSIST 6:4 split for ASCD")
    parser.add_argument("csv", type=Path, help="Corrected, collapsed ASSISTments 2009–2010 Skill Builder CSV")
    parser.add_argument("--output-dir", type=Path, default=here / "ASSIST" / "64")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Destination already exists: {args.output_dir}")
    relations = concept_relations(args.csv)
    source = here.parents[1] / "data" / "ASSIST"
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        split = Path(temp) / "split"
        graph = split / "graph"
        graph.mkdir(parents=True)
        for name in ("train_set.json", "test_set.json", "graph/k_from_e.txt"):
            shutil.copyfile(source / name, split / name)
        for name, content in relations.items():
            (graph / name).write_bytes(content)
        split.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
