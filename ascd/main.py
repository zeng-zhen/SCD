import argparse
import json
import random
from collections import Counter
from pathlib import Path

import dgl
import torch
from torch.nn import functional as F

from .augmentation import AdaptiveAugmentation
from .data_loader import Batch, read_test, read_train
from .graph import build_graph, sample_blocks
from .metrics import summarize
from .model import ASCD, contrastive_loss


ROOT = Path(__file__).resolve().parent


def train(args, responses, graph, model, sampler, config, setting):
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("Batch size and epochs must be positive")
    if len(responses) < args.batch_size:
        raise ValueError("Training needs at least one complete batch; set --batch-size to fit the split")
    output = args.output_dir / args.dataset / args.split / args.backbone
    output.mkdir(parents=True, exist_ok=True)
    augmentation = AdaptiveAugmentation(graph, config["degree_cap"][args.backbone], args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(responses)
        for start in range(0, len(responses) - args.batch_size + 1, args.batch_size):
            batch = Batch(responses[start:start + args.batch_size], args.device)
            original = sample_blocks(sampler, graph, batch.seeds, args.device, diagnosis=True)
            optimizer.zero_grad()
            prediction = model(original, batch)
            log_probs = torch.stack((1 - prediction, prediction), dim=1).add(1e-10).log()
            diagnosis_loss = F.nll_loss(log_probs, batch.labels.long())
            views = []
            for _ in range(2):
                blocks = sample_blocks(sampler, augmentation.sample_view(), batch.seeds, args.device)
                views.append(model.encode(blocks, augmentation))
            auxiliary = sum(contrastive_loss(views[0][kind], views[1][kind]) for kind in ("stu", "exer"))
            loss = diagnosis_loss + 0.1 * auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch starting at {start}")
            loss.backward()
            optimizer.step()
            model.clip_diagnosis_weights()
        path = output / f"epoch-{epoch}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"setting": setting, "epoch": epoch, "model": model.state_dict()}, temporary)
        temporary.replace(path)
        print(f"Epoch {epoch}/{args.epochs}  {path}", flush=True)


@torch.no_grad()
def evaluate(args, responses, graph, model, sampler, directory, config, setting):
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if checkpoint["setting"] != setting:
        raise ValueError(f"Checkpoint trained with {checkpoint['setting']}, requested {setting}")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    student_stats = {}
    for rows in read_test(directory, config["nodes"]):
        if not rows or rows[0].student in student_stats:
            raise ValueError("Expected one non-empty test group per student")
        batch = Batch(rows, args.device)
        blocks = sample_blocks(sampler, graph, batch.seeds, args.device, diagnosis=True)
        probabilities = model(blocks, batch).double()
        if not torch.isfinite(probabilities).all():
            raise FloatingPointError(f"Non-finite predictions for student {rows[0].student + 1}")
        correct = ((probabilities > 0.5) & (batch.labels == 1)) | ((probabilities < 0.5) & (batch.labels == 0))
        squared_error = (probabilities - batch.labels).square().sum()
        student_stats[rows[0].student] = (len(rows), correct.sum().item(), squared_error.item())
    metrics = summarize(student_stats, Counter(row.student for row in responses))
    print("  ".join(f"{name}={value:.6f}" for name, value in metrics.items()))


def main():
    with (ROOT / "configs" / "datasets.json").open() as stream:
        datasets = json.load(stream)
    parser = argparse.ArgumentParser(description="Adaptive self-supervised graph learning for cognitive diagnosis")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    test = commands.add_parser("eval")
    for command in (fit, test):
        command.add_argument("--dataset", choices=datasets, default="assist")
        command.add_argument("--split", choices=("55", "64", "73", "82"), default="64")
        command.add_argument("--backbone", choices=("rcd", "lightgcn"), default="rcd")
        command.add_argument("--data-dir", type=Path, help="Directory containing the selected processed split")
        command.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    fit.add_argument("--epochs", type=int, required=True)
    fit.add_argument("--batch-size", type=int, default=256)
    fit.add_argument("--seed", type=int)
    fit.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    test.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        dgl.seed(args.seed)
    config = datasets[args.dataset]
    if args.dataset == "assist" and args.split == "64":
        default_directory = ROOT.parent / "data" / config["directory"]
    else:
        default_directory = ROOT / "data" / config["directory"] / args.split
    directory = args.data_dir or default_directory
    responses = read_train(directory, config["nodes"])
    graph = build_graph(responses, config["nodes"], directory, args.backbone)
    model = ASCD(config, args.backbone).to(args.device)
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(2, fused=False)
    setting = {"dataset": args.dataset, "split": args.split, "backbone": args.backbone}
    if args.command == "train":
        train(args, responses, graph, model, sampler, config, setting)
    else:
        evaluate(args, responses, graph, model, sampler, directory, config, setting)


if __name__ == "__main__":
    main()
