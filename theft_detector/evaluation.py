"""Precision / recall of the detector on labelled videos (pure functions, easy to test)."""
from __future__ import annotations

from collections import Counter


def metrics_at(results: list[dict], threshold: float) -> dict:
    """results: [{"label": "theft"|"normal", "max_score": int}, ...]
    A video counts as 'alert' if some person reached `threshold`."""
    tp = sum(r["label"] == "theft" and r["max_score"] >= threshold for r in results)
    fp = sum(r["label"] == "normal" and r["max_score"] >= threshold for r in results)
    fn = sum(r["label"] == "theft" and r["max_score"] < threshold for r in results)
    tn = sum(r["label"] == "normal" and r["max_score"] < threshold for r in results)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def sweep(results: list[dict], thresholds: list[float]) -> list[dict]:
    return [metrics_at(results, t) for t in thresholds]


def best(rows: list[dict]) -> dict:
    """Best F1; on ties prefer the higher threshold (fewer false alarms)."""
    return max(rows, key=lambda r: (r["f1"], r["threshold"]))


def rule_counts(results: list[dict]) -> dict[str, Counter]:
    """How often each rule fired in normal vs theft videos -> shows which rule causes false alarms."""
    out = {"normal": Counter(), "theft": Counter()}
    for r in results:
        out[r["label"]].update(r.get("rules", []))
    return out
