from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import benchmark, detector, fixtures, smoke, surrogate, synthesis
from .dents import GENERATORS


def add_benchmark_paths(command):
    command.add_argument("--dataset", required=True, help="AnomalyShapeNet or Real3D")
    command.add_argument("--data-root", type=Path, required=True)
    command.add_argument("--mesh-root", type=Path)
    command.add_argument("--categories", nargs="+", help="Class names or all (default)")
    command.add_argument("--real3d-train-split", choices=("train", "train_cut"), default="train")


def add_bank_options(command):
    command.add_argument("--generator", choices=GENERATORS, default="dent")
    command.add_argument("--train-patches", type=int, default=2048)
    command.add_argument("--val-patches", type=int, default=256)
    command.add_argument("--patch-points", type=int, default=1536)


def add_train_options(command, *, model="gbdt", points=512):
    command.add_argument("--model", choices=("gbdt", "point-graph"), default=model)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--iterations", type=int, default=72)
    command.add_argument("--top-fraction", type=float, default=0.01)
    command.add_argument("--device", default="cuda:0")
    command.add_argument("--points", type=int, default=points)
    command.add_argument("--epochs", type=int, default=36)
    command.add_argument("--batch", type=int, default=8)
    command.add_argument("--workers", type=int, default=2)
    command.add_argument("--lr", type=float, default=3e-4)
    command.add_argument("--offset-weight", type=float, default=2.0)
    command.add_argument("--resume", type=Path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ad3d")
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixtures", help="Create analytic reference, simulation and test fixtures")
    fixture.add_argument("--out", type=Path, required=True)
    fixture.add_argument("--seed", type=int, default=42)

    fit_surrogate = commands.add_parser("train-surrogate", help="Train the residual forward approximation")
    fit_surrogate.add_argument("--manifest", type=Path, required=True)
    fit_surrogate.add_argument("--checkpoint", type=Path, required=True)
    fit_surrogate.add_argument("--seed", type=int, default=42)
    fit_surrogate.add_argument("--iterations", type=int, default=96)

    fit = commands.add_parser("fit", help="Fit a ranked action library against source measurements")
    fit.add_argument("--references", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--backend", choices=("geometric", "surrogate", "proxy"), default="geometric")
    fit.add_argument("--surrogate-checkpoint", type=Path)
    fit.add_argument("--keep", type=int, default=6)
    fit.add_argument("--tau-mm", type=float, default=0.02)

    methods = ("geometric", "surrogate", "copy", "prior", "proxy")
    make = commands.add_parser("synthesize", help="Make a train/validation bank with paired XYZ and masks")
    make.add_argument("--backgrounds", type=Path, required=True)
    make.add_argument("--candidates", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--method", choices=methods, required=True)
    make.add_argument("--surrogate-checkpoint", type=Path)
    make.add_argument("--seed", type=int, default=42)
    make.add_argument("--levels-mm", type=float, nargs="+", default=[0.20, 0.34, 0.48])

    geometry = commands.add_parser("eval-geometry", help="Score prepared held-out profiles")
    geometry.add_argument("--truth", type=Path, required=True)
    geometry.add_argument("--candidates", type=Path, required=True)
    geometry.add_argument("--out", type=Path, required=True)
    geometry.add_argument("--method", choices=methods, required=True)
    geometry.add_argument("--protocol", choices=("same-action", "controlled"), required=True)
    geometry.add_argument("--surrogate-checkpoint", type=Path)
    for command in (make, geometry):
        command.add_argument("--mask-threshold-mm", type=float, default=0.035)
        command.add_argument("--core-mm", type=float, default=2.0)
        command.add_argument("--depth-tolerance-mm", type=float, default=0.022)

    train = commands.add_parser("train-detector", help="Train on the generated cloud bank")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    add_train_options(train)

    inspect = commands.add_parser("inspect-benchmark", help="Check dataset folders, classes and GT availability")
    add_benchmark_paths(inspect)
    prepare = commands.add_parser("prepare-benchmark", help="Prepare benchmark train patches and/or test clouds")
    add_benchmark_paths(prepare)
    add_bank_options(prepare)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--split", choices=("train", "test", "both"), default="both")
    prepare.add_argument("--seed", type=int, default=42)
    native_train = commands.add_parser("train-benchmark", help="Train from an installed Anomaly-ShapeNet or Real3D-AD dataset")
    add_benchmark_paths(native_train)
    add_bank_options(native_train)
    add_train_options(native_train, model="point-graph", points=1024)
    native_train.add_argument("--out", type=Path, required=True)
    native_train.add_argument("--eval", action="store_true", help="Score the official test split after training")

    evaluate = commands.add_parser("eval-detector", help="Score held-out test clouds")
    evaluate.add_argument("--test", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--model", choices=("gbdt", "point-graph"), default="gbdt")
    evaluate.add_argument("--device", default="cuda:0")

    predict = commands.add_parser("predict", help="Score one cloud without annotations")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--model", choices=("gbdt", "point-graph"), default="gbdt")
    predict.add_argument("--device", default="cuda:0")

    run = commands.add_parser("smoke", help="Run source fit, synthesis, detector training and evaluation on CPU")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def train_detector(args, manifest, output):
    if args.model == "gbdt":
        if args.resume:
            raise ValueError("--resume applies to the point-graph detector")
        return detector.train_cpu(
            manifest, output, seed=args.seed, iterations=args.iterations, fraction=args.top_fraction,
        )
    return point_graph().train(
        manifest, output, seed=args.seed, device_name=args.device, points=args.points, epochs=args.epochs,
        batch=args.batch, workers=args.workers, lr=args.lr, fraction=args.top_fraction,
        offset_weight=args.offset_weight, resume=args.resume,
    )


def evaluate_detector(args, manifest, checkpoint, output):
    if args.model == "gbdt":
        return detector.evaluate_cpu(manifest, checkpoint, output)
    return point_graph().evaluate(manifest, checkpoint, output, device_name=args.device)


def point_graph():
    try:
        from . import neural
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise SystemExit("Install PyTorch >=2.3 for the point-graph detector. See README.md.") from error
    return neural


def run_benchmark(args):
    layout = benchmark.discover(args.dataset, args.data_root, args.mesh_root)
    categories = benchmark.select_categories(layout, args.categories)
    if layout.dataset == "anomaly-shapenet" and args.real3d_train_split != "train":
        raise ValueError("--real3d-train-split train_cut is for Real3D")
    if args.command == "inspect-benchmark":
        return benchmark.inspect(layout, categories, args.real3d_train_split)
    fit = args.command == "train-benchmark"
    if fit:
        output = args.out / ("detector.joblib" if args.model == "gbdt" else "checkpoints")
        existing = output if args.model == "gbdt" else output / "last.pt"
        if existing.is_file() and args.resume is None:
            raise ValueError(f"{existing} already exists. Use a new --out or resume the point-graph run.")
    if fit and args.model == "point-graph":
        if not 33 <= args.points <= args.patch_points:
            raise ValueError("Use 33 <= --points <= --patch-points")
        point_graph().select_device(args.device)
    extract = args.out / "data" if fit else args.out
    result = {}
    if fit or args.split != "test":
        result["train_data"] = benchmark.prepare_training(
            layout, categories, args.real3d_train_split, extract, seed=args.seed,
            generator=args.generator, train_patches=args.train_patches, val_patches=args.val_patches,
            patch_points=args.patch_points,
        )
    if fit:
        result["training"] = train_detector(args, extract / "detector_bank.json", output)
        checkpoint = output if args.model == "gbdt" else output / "best.pt"
        result["checkpoint"] = str(checkpoint)
        if args.eval:
            result["test_data"] = benchmark.prepare_test(layout, categories, extract)
            result["metrics"] = evaluate_detector(args, extract / "detector_test.json", checkpoint, args.out / "eval")
    elif args.split != "train":
        result["test_data"] = benchmark.prepare_test(layout, categories, extract)
    return result


def main() -> None:
    args = parse_args()
    if getattr(args, "seed", 0) < 0:
        raise SystemExit("--seed must be nonnegative")
    if args.command == "fixtures":
        fixtures.make_fixtures(args.out, args.seed)
        result = {"fixtures": str(args.out)}
    elif args.command == "train-surrogate":
        result = surrogate.train(args.manifest, args.checkpoint, seed=args.seed, iterations=args.iterations)
    elif args.command == "fit":
        result = synthesis.fit(
            args.references, args.out, args.backend, args.surrogate_checkpoint, keep=args.keep, tau=args.tau_mm,
        )
    elif args.command in {"synthesize", "eval-geometry"}:
        settings = {
            "threshold_mm": args.mask_threshold_mm, "core_mm": args.core_mm,
            "tolerance_mm": args.depth_tolerance_mm,
        }
        if min(settings.values()) <= 0:
            raise SystemExit("Mask threshold, core radius and depth tolerance must be positive")
        if args.command == "synthesize":
            result = synthesis.synthesize(
                args.backgrounds, args.candidates, args.out, args.method, args.surrogate_checkpoint,
                seed=args.seed, levels=args.levels_mm, **settings,
            )
        else:
            result = synthesis.evaluate_geometry(
                args.truth, args.candidates, args.out, args.method, args.surrogate_checkpoint,
                protocol=args.protocol, **settings,
            )
    elif args.command == "train-detector":
        result = train_detector(args, args.manifest, args.out)
    elif args.command == "eval-detector":
        result = evaluate_detector(args, args.test, args.checkpoint, args.out)
    elif args.command in {"inspect-benchmark", "prepare-benchmark", "train-benchmark"}:
        result = run_benchmark(args)
    elif args.command == "predict":
        if args.model == "gbdt":
            scorer, metadata = detector.restore_cpu(args.checkpoint)
        else:
            scorer, metadata = point_graph().restore(args.checkpoint, args.device)
        result = detector.predict_one(args.input, args.out, scorer, metadata["top_fraction"])
    else:
        result = smoke.run(args.out, args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
