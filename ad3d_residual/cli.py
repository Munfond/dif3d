from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines.residual import BASELINES
from .configs.settings import Settings
from .data.episodes import prepare_pairs
from .evaluation.metrics import evaluate, generate
from .evaluation.po3ad import export_bank
from .synthetic.build import benchmark_objects, build_synthetic, fixture_objects


def parser():
    root = argparse.ArgumentParser(prog="ad3d-residual")
    commands = root.add_subparsers(required=True, dest="command")
    prepare = commands.add_parser("prepare-synthetic", help="Build labeled episodes from normal training geometry")
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="AnomalyShapeNet or Real3D")
    source.add_argument("--fixture", action="store_true")
    prepare.add_argument("--data-root", type=Path)
    prepare.add_argument("--categories", nargs="+")
    prepare.add_argument("--train-folder", choices=("train", "train_cut"), default="train")
    prepare.add_argument("--morphologies", type=int, default=16, help="Shared morphology groups per split")
    prepare.add_argument("--patch-points", type=int, default=1536)
    pairs = commands.add_parser("prepare-pairs", help="Rasterize aligned before/after local point pairs")
    train = commands.add_parser("train", help="Train the reference-conditioned residual diffusion model")
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--resume", type=Path)
    predict = commands.add_parser("generate", help="Generate 3D pairs from diffusion or matched baselines")
    predict.add_argument("--method", choices=("diffusion", *BASELINES), default="diffusion")
    predict.add_argument("--checkpoint", type=Path)
    predict.add_argument("--device", default="cuda:0")
    predict.add_argument("--split", choices=("train", "val", "test"), default="val")
    predict.add_argument("--shots", type=int, default=1)
    predict.add_argument("--count", type=int, default=32)
    predict.add_argument("--draws", type=int, default=1)
    score = commands.add_parser("evaluate", help="Score morphology, coverage and nearest-reference copying")
    score.add_argument("--predictions", type=Path, required=True)
    bank = commands.add_parser("export-bank", help="Export point and offset pairs for the existing detectors")
    bank.add_argument("--predictions", type=Path, nargs="+", required=True)
    for sub in (prepare, pairs, train, predict, score):
        sub.add_argument("--config", type=Path)
    for sub in (prepare, train, predict):
        sub.add_argument("--seed", type=int, default=42)
    for sub in (pairs, train, predict, score):
        sub.add_argument("--manifest", type=Path, required=True)
    for sub in (prepare, pairs, train, predict, score, bank):
        sub.add_argument("--out", type=Path, required=True)
    return root


def run(args):
    mode = args.command
    if mode == "export-bank":
        return {"bank": str(export_bank(args.predictions, args.out))}
    settings = Settings.load(args.config)
    if getattr(args, "seed", 0) < 0:
        raise ValueError("seed must be nonnegative")
    if mode == "prepare-synthetic":
        if args.fixture:
            objects = fixture_objects(max(8, 2 * (max(settings.shots) + 1)))
        else:
            if args.data_root is None:
                raise ValueError("--dataset requires --data-root")
            objects = benchmark_objects(args.dataset, args.data_root, args.categories, args.train_folder)
        manifest = build_synthetic(objects, args.out, settings, seed=args.seed,
                                   morphologies=args.morphologies, patch_points=args.patch_points)
        return {"manifest": str(manifest), "normal_objects": len(objects)}
    if mode == "prepare-pairs":
        return {"manifest": str(prepare_pairs(args.manifest, args.out, settings))}
    if mode == "train":
        from .models.train import train

        return train(args.manifest, args.out, settings, seed=args.seed, workers=args.workers,
                     device_name=args.device, resume=args.resume)
    if mode == "evaluate":
        return evaluate(args.manifest, args.predictions, args.out, settings)["summary"]
    model = None
    if args.method == "diffusion":
        if args.checkpoint is None:
            raise ValueError("Diffusion generation requires --checkpoint")
        from .models.train import Predictor

        model = Predictor(args.checkpoint, args.device)
        if args.config and settings != model.settings:
            raise ValueError("The requested config differs from the checkpoint")
        settings = model.settings
    return {"predictions": str(generate(
        args.manifest, args.out, settings, method=args.method, model=model, split=args.split,
        shots=args.shots, count=args.count, draws=args.draws, seed=args.seed,
    ))}


def main():
    args = parser()
    try:
        output = run(args.parse_args())
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as error:
        args.exit(2, f"{error}\n")
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
