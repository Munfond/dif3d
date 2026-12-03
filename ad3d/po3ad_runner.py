"""Attach the local geometry generator to a checkout of PO3AD."""
from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import importlib.util
import os
import runpy
import sys
from pathlib import Path

from .benchmark import discover
from .contracts import digest, load_json, save_json
from .dents import upstream_dent


def _generate_dent(self, points, normals, center, distance_to_move=0.08):
    return upstream_dent(points, normals, center, distance_to_move)


def _link(source: Path, link: Path) -> None:
    if not source.is_dir():
        raise ValueError(f"Required dataset directory is missing: {source}")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == source.resolve():
        return
    if link.exists() or link.is_symlink():
        raise ValueError(f"Dataset link {link} already has another target. Choose a separate --out.")
    link.symlink_to(source.resolve(), target_is_directory=True)


def _workspace(layout, work: Path, *, train: bool):
    if layout.dataset == "anomaly-shapenet":
        root = work / "datasets" / "AnomalyShapeNet" / "dataset"
        _link(layout.point_root, root / "pcd")
        if train:
            _link(layout.mesh_root, root / "obj")
        return "AnomalyShapeNet"
    root = work / "datasets" / "Real3D"
    _link(layout.point_root, root / "Real3D-AD-PCD")
    if train:
        _link(layout.mesh_root, root / "Real3D-AD-PLY")
    return "Real3D"


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ad3d.po3ad_runner")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    evaluate = sub.add_parser("eval")
    for command in (train, evaluate):
        command.add_argument("--repo", required=True, type=Path)
        command.add_argument("--dataset", required=True)
        command.add_argument("--data-root", required=True, type=Path)
        command.add_argument("--mesh-root", type=Path)
        command.add_argument("--category", required=True)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--gpu-id", default="0")
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--voxel-size", type=float, default=0.03)
    train.add_argument("--generator", choices=("dent", "norm-as"), default="dent")
    train.add_argument("--bank-manifest", type=Path, help="Read paired examples from an offline AD3D detector bank")
    train.add_argument("--epochs", type=int, default=1000)
    train.add_argument("--batch", type=int, default=32)
    train.add_argument("--data-repeat", type=int, default=100)
    train.add_argument("--save-every", type=int, default=50)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=1e-3)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    return parser.parse_args()


def run(args) -> None:
    repo = args.repo.expanduser().resolve()
    training = args.command == "train"
    entry = repo / ("train.py" if training else "eval.py")
    layout = discover(args.dataset, args.data_root, args.mesh_root)
    dataset = "AnomalyShapeNet" if layout.dataset == "anomaly-shapenet" else "Real3D"
    loader = repo / "datasets" / dataset / "dataset_preprocess.py"
    if not entry.is_file() or not loader.is_file():
        raise ValueError(f"--repo must point to the yjnanan/PO3AD source tree: {repo}")
    if args.category not in layout.categories:
        raise ValueError(f"Unknown category {args.category}. Found {', '.join(layout.categories)}")
    if "," in args.gpu_id or args.workers < 0 or args.voxel_size <= 0:
        raise ValueError("Use one GPU per run, nonnegative workers and a positive voxel size")
    bank = getattr(args, "bank_manifest", None)
    paired_paths = None
    if training:
        if bank:
            from ad3d_residual.evaluation.po3ad import bank_paths

            paired_paths = bank_paths(bank, args.category)
            n_train = len(paired_paths)
        else:
            suffix = ".obj" if dataset == "AnomalyShapeNet" else ".ply"
            templates = [
                p for p in (layout.mesh_root / args.category).glob(f"*{suffix}")
                if "template" in p.stem and p.is_file()
            ]
            if not templates:
                raise ValueError(
                    f"PO3AD train uses *template*{suffix} in {layout.mesh_root / args.category}. "
                    "Provide --mesh-root or use --bank-manifest for paired AD3D points."
                )
            n_train = len(templates)
        if min(args.epochs, args.data_repeat, args.batch, args.save_every) < 1 or args.seed < 0 or args.lr <= 0:
            raise ValueError("Invalid training configuration")
        if n_train * args.data_repeat < args.batch:
            raise ValueError("PO3AD drops partial train batches. Lower --batch or raise --data-repeat.")
    else:
        cases = layout.test_cases(args.category)
        gt_name = "GT" if dataset == "AnomalyShapeNet" else "gt"
        normal_tag = "positive" if dataset == "AnomalyShapeNet" else "good"
        if any(
            case.path.suffix != ".pcd"
            or (case.annotation is None and normal_tag not in case.path.stem)
            or (case.annotation is not None and case.annotation.parent.name != gt_name)
            for case in cases
        ):
            raise ValueError(f"PO3AD eval expects .pcd test files, {normal_tag} normal stems and a {gt_name} folder.")
        if not args.checkpoint.expanduser().is_file():
            raise ValueError(f"Checkpoint does not exist: {args.checkpoint}")

    output = args.out.expanduser().resolve()
    work = output / "po3ad-work"
    _workspace(layout, work, train=training and not bank)
    arguments = ["--dataset", dataset, "--category", args.category, "--gpu_id", args.gpu_id,
                 "--num_works", str(args.workers), "--voxel_size", str(args.voxel_size)]
    if training:
        checkpoint_dir = output / "checkpoints"
        arguments.extend([
            "--logpath", str(checkpoint_dir) + os.sep, "--epochs", str(args.epochs + 1),
            "--batch_size", str(args.batch), "--data_repeat", str(args.data_repeat),
            "--manual_seed", str(args.seed), "--lr", str(args.lr), "--save_freq", str(args.save_every),
        ])
        metadata = {
            "dataset": dataset, "category": args.category, "generator": "bank" if bank else args.generator,
            "point_root": str(layout.point_root), "mesh_root": str(layout.mesh_root),
            "repository": str(repo), "entry_sha256": digest(entry), "loader_sha256": digest(loader),
            "arguments": arguments,
        }
        if bank:
            metadata["bank_sha256"] = digest(bank)
        manifest = output / "po3ad_run.json"
        if manifest.exists() and load_json(manifest) != metadata:
            raise ValueError("Training parameters differ from the previous run in --out. Choose a separate --out.")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        save_json(manifest, metadata)
    else:
        checkpoint = args.checkpoint.expanduser().resolve()
        arguments.extend(["--logpath", str(checkpoint.parent) + os.sep, "--checkpoint_name", checkpoint.name])
    print(f"PO3AD {args.command} on {dataset}/{args.category}", file=sys.stderr, flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.chdir(work)
    sys.path.insert(0, str(repo))
    # The original repository can use 'datasets' as a namespace package.
    # Resolve it in this process even when Hugging Face datasets is installed.
    spec = importlib.machinery.PathFinder.find_spec("datasets", [str(repo)])
    if spec is None:
        raise ValueError(f"No upstream datasets package in {repo}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["datasets"] = package
    if spec.loader is not None:
        spec.loader.exec_module(package)
    if training and (paired_paths or args.generator == "dent"):
        module = importlib.import_module(f"datasets.{dataset}.dataset_preprocess")
        if paired_paths:
            from ad3d_residual.evaluation.po3ad import attach_bank

            attach_bank(module, paired_paths)
        elif not callable(getattr(module.Dataset, "generate_pseudo_anomaly", None)):
            raise ValueError("This PO3AD checkout does not expose the verified generator hook")
        else:
            module.Dataset.generate_pseudo_anomaly = _generate_dent
    sys.argv = [str(entry), *arguments]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    try:
        run(_parse())
    except (ValueError, FileNotFoundError, ModuleNotFoundError) as error:
        raise SystemExit(str(error)) from error
