from __future__ import annotations

from pathlib import Path

from . import detector, fixtures, surrogate, synthesis
from .contracts import read_manifest, save_json


def run(output: Path, seed: int) -> dict:
    data = output / "data"
    fixtures.make_fixtures(data, seed)
    learned = output / "surrogate.joblib"
    surrogate_summary = surrogate.train(data / "simulations.json", learned, seed=seed, iterations=64)
    candidate_files = {}
    for method in ("geometric", "surrogate"):
        candidate_file = output / f"fit-{method}.json"
        synthesis.fit(
            data / "references.json", candidate_file, method, learned if method == "surrogate" else None,
            keep=6, tau=0.02,
        )
        candidate_files[method] = candidate_file
    candidate_files["copy"] = candidate_files["geometric"]

    methods, schedules = {}, {}
    for method, candidates in candidate_files.items():
        checkpoint = learned if method == "surrogate" else None
        run_dir = output / method
        generation = synthesis.synthesize(
            data / "backgrounds.json", candidates, run_dir, method, checkpoint,
            seed=seed, levels=[0.2, 0.34, 0.48], threshold_mm=0.035, core_mm=2., tolerance_mm=0.022,
        )
        geometry = {}
        for protocol in ("same-action", "controlled"):
            geometry[protocol] = synthesis.evaluate_geometry(
                data / "geometry_test.json", candidates, run_dir / f"geometry-{protocol}.json", method, checkpoint,
                protocol=protocol, core_mm=2., tolerance_mm=0.022, threshold_mm=0.035,
            )
        bank = run_dir / "detector_bank.json"
        schedules[method] = {row["id"] for row in read_manifest(bank, {"train", "val"})}
        model = run_dir / "detector.joblib"
        detector.train_cpu(bank, model, seed=seed, iterations=48, fraction=0.01)
        scores = detector.evaluate_cpu(data / "detector_test.json", model, run_dir / "detection")
        methods[method] = {
            "generated": generation["generated_anomalies"], "scheduled": generation["scheduled_anomalies"],
            "geometry": {
                k: {"successful": v["successful_cases"], **v["mean"]} for k, v in geometry.items()
            },
            "detection": {k: v for k, v in scores["macro"].items() if not k.endswith("-categories")},
            "point_prevalence": scores["categories"]["coupon"]["P"]["prevalence"],
        }
    summary = {
        "scope": "analytic fixture integration run", "seed": seed,
        "equal_detector_case_ids": all(case_ids == schedules["geometric"] for case_ids in schedules.values()),
        "surrogate_validation": {
            k: surrogate_summary[k] for k in ("val_geometric_mae_mm", "val_surrogate_mae_mm", "train_cases", "val_cases")
        },
        "methods": methods,
    }
    save_json(output / "smoke_summary.json", summary)
    return summary
