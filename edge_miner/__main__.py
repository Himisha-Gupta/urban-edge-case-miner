"""Command-line entry point."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .dataset import load_clips
from .demo import make_demo
from .model import compare, embeddings, split_clips
from .report import audit, write_json, write_report


def run(args):
    started = perf_counter()
    clips, stats = load_clips(args.data, args.version, args.window, args.stride)
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}. Choose a new run directory.")
    args.out.mkdir(parents=True)
    write_json(args.out / "manifest.json", clips)
    write_json(args.out / "data_quality.json", stats)
    train, test = split_clips(clips, args.seed)
    split = {
        name: {
            "logs": sorted({clips[i]["group"] for i in indices}),
            "scenes": sorted({clips[i]["scene"] for i in indices}),
            "clips": len(indices),
            "positives": sum(clips[i]["label"] for i in indices),
        }
        for name, indices in (("train", train), ("test", test))
    }
    write_json(args.out / "split.json", split)
    if len({clips[i]["label"] for i in train}) < 2:
        raise ValueError("Training split contains only one class. Inspect the saved split and add more recording logs.")
    paths = [frame for clip in clips for frame in clip["frames"]]
    vectors = embeddings(args.data, paths, args.cache, args.backend, args.device, args.batch_size)
    metrics, scores = compare(clips, vectors, train, test, args.k)
    write_report(args.out, args.data, [clips[i] for i in test], scores, args.k)
    summary = {
        "dataset": args.version, "backend": args.backend, "label_source": "geometry_proxy",
        "seed": args.seed, "window": args.window, "stride": args.stride,
        "requested_k": args.k, "split": split, "models": metrics,
        "runtime_seconds": round(perf_counter() - started, 2),
        "unique_images": len(vectors),
    }
    write_json(args.out / "metrics.json", summary)
    return summary


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("make-demo", help="Generate synthetic input tables and frames")
    demo.add_argument("--data", type=Path, required=True)
    rank = commands.add_parser("run", help="Build the manifest and compare held-out rankings")
    rank.add_argument("--data", type=Path, required=True)
    rank.add_argument("--version", required=True)
    rank.add_argument("--out", type=Path, required=True)
    rank.add_argument("--cache", type=Path, default=Path("runs/cache"))
    rank.add_argument("--backend", choices=["pixels", "dinov2"], default="dinov2")
    rank.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda, or mps")
    rank.add_argument("--window", type=positive_int, default=4)
    rank.add_argument("--stride", type=positive_int, default=4)
    rank.add_argument("--batch-size", type=positive_int, default=8)
    rank.add_argument("--k", type=positive_int, default=10)
    rank.add_argument("--seed", type=int, default=42)
    review = commands.add_parser("audit", help="Score a filled manual review CSV")
    review.add_argument("--run", type=Path, required=True)
    review.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "make-demo":
            make_demo(args.data)
            print(f"Synthetic dataset created at {args.data}")
        elif args.command == "audit":
            print(json.dumps(audit(args.run, args.labels), indent=2))
        else:
            print(json.dumps(run(args), indent=2))
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
