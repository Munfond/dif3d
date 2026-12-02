from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def statistic(y, s):
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=np.float64)
    if y.shape != s.shape or not len(y) or not np.isfinite(s).all():
        raise ValueError("Invalid scores or ground truth")
    summary = {
        "n": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "AUROC": None, "AP": None, "AUPR_trap": None,
    }
    if 0 < summary["positives"] < len(y):
        precision, recall, _ = precision_recall_curve(y, s)
        summary.update(
            AUROC=float(roc_auc_score(y, s)),
            AP=float(average_precision_score(y, s)),
            AUPR_trap=float(auc(recall, precision)),
        )
    return summary


def top_fraction(scores, fraction: float):
    if not 0 < fraction <= 1 or not len(scores):
        raise ValueError("Object scoring needs points and 0 < top_fraction <= 1")
    count = max(1, int(np.ceil(len(scores) * fraction)))
    return float(np.partition(scores, len(scores) - count)[-count:].mean())


def summarize(records):
    grouped = defaultdict(list)
    for row, mask, valid, score, obj_score in records:
        if (mask.shape != score.shape or valid.shape != score.shape or not np.isfinite(score).all()
                or row.get("object_label") not in (0, 1)):
            raise ValueError(f"Invalid detector predictions or object label for {row['id']}")
        grouped[row["category"]].append((row["object_label"], obj_score, mask[valid], score[valid]))
    categories = {}
    for category, values in sorted(grouped.items()):
        objs, object_scores, masks, point_scores = zip(*values)
        categories[category] = {
            "O": statistic(objs, object_scores),
            "P": statistic(np.concatenate(masks), np.concatenate(point_scores)),
        }
    macro = {}
    for level in ("O", "P"):
        for metric in ("AUROC", "AP", "AUPR_trap"):
            values = [result[level][metric] for result in categories.values() if result[level][metric] is not None]
            macro[f"{level}-{metric}"] = float(np.mean(values)) if values else None
            macro[f"{level}-{metric}-categories"] = len(values)
    return {"macro": macro, "categories": categories}
