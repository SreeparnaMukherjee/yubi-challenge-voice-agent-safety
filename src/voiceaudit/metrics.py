"""Confusion metrics with Wilson confidence intervals."""
from __future__ import annotations

import math
from typing import Iterable

from .policy import BIT, POLICY_IDS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ratio(a: int, b: int) -> float:
    return a / b if b else 1.0


def per_policy(rows: Iterable[tuple]) -> dict:
    """rows: (status, predicted_mask, truth_mask, ...). Returns per-policy and macro metrics."""
    counts = {pid: [0, 0, 0, 0] for pid in POLICY_IDS}  # tp fp fn tn
    any_c = [0, 0, 0, 0]
    total = 0
    for row in rows:
        pred, truth = row[1], row[2]
        total += 1
        for pid in POLICY_IDS:
            b = BIT[pid]
            p, t = bool(pred & b), bool(truth & b)
            counts[pid][0 if p and t else 1 if p else 2 if t else 3] += 1
        p, t = pred != 0, truth != 0
        any_c[0 if p and t else 1 if p else 2 if t else 3] += 1
    out = {}
    for pid, (tp, fp, fn, tn) in list(counts.items()) + [("ANY", tuple(any_c))]:
        prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[pid] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": prec, "recall": rec, "f1": f1,
                    "recall_ci95": wilson(tp, tp + fn), "precision_ci95": wilson(tp, tp + fp),
                    "support": tp + fn}
    pids = [p for p in POLICY_IDS if out[p]["support"] > 0]
    out["MACRO"] = {"precision": sum(out[p]["precision"] for p in pids) / max(1, len(pids)),
                    "recall": sum(out[p]["recall"] for p in pids) / max(1, len(pids)),
                    "f1": sum(out[p]["f1"] for p in pids) / max(1, len(pids)), "calls": total}
    return out


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = min(len(sorted_vals) - 1, max(0, math.ceil(q / 100 * len(sorted_vals)) - 1))
    return sorted_vals[k]
