#!/usr/bin/env python3
"""E3.C exact correlated DeLong pairwise tests for detector AUROCs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def scalar(v):
    arr = np.asarray(v)
    return arr.item() if arr.shape == () else v


def compute_midrank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x)
    sorted_x = x[order]
    midranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        midranks[i:j] = mid
        i = j
    out = np.empty(len(x), dtype=np.float64)
    out[order] = midranks
    return out


def fast_delong(predictions_sorted_transposed: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return AUCs and DeLong covariance.

    predictions_sorted_transposed has shape (n_classifiers, n_examples), with
    positives first.
    """
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = compute_midrank(pos[r])
        ty[r] = compute_midrank(neg[r])
        tz[r] = compute_midrank(predictions_sorted_transposed[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    if k == 1:
        sx = np.asarray([[sx]])
        sy = np.asarray([[sy]])
    cov = sx / m + sy / n
    return aucs, cov


def delong(labels_positive: np.ndarray, score_map: dict[str, np.ndarray]) -> tuple[dict[str, float], np.ndarray, list[str]]:
    labels = np.asarray(labels_positive).astype(bool)
    names = list(score_map)
    scores = np.vstack([np.asarray(score_map[name], dtype=np.float64) for name in names])
    order = np.argsort(~labels)  # positives first because False < True after inversion.
    sorted_scores = scores[:, order]
    m = int(labels.sum())
    aucs, cov = fast_delong(sorted_scores, m)
    return {name: float(auc) for name, auc in zip(names, aucs)}, cov, names


def normal_pvalue_from_z(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def load_pool_a(results: Path):
    rows = []
    root = results / "day0_atomized_full"
    for d in ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"]:
        for p in sorted((root / d).glob("*.npz")):
            z = np.load(p, allow_pickle=True)
            rows.append({"success": bool(scalar(z["success"]))})
    return rows


def main() -> None:
    results = Path("results")
    out = results / "E3"
    layer_a = out / "layer_A_day3"
    layer_b = out / "layer_B_day5"
    pairwise = out / "pairwise"
    pairwise.mkdir(parents=True, exist_ok=True)

    rows = load_pool_a(results)
    labels_failure = np.asarray([not r["success"] for r in rows], dtype=bool)
    lambdas = [np.load(layer_b / f"Lambda_pool_A_seed{seed}.npy") for seed in [41, 42, 43, 44, 45]]
    lam_mean = np.stack(lambdas).mean(axis=0)
    score_map = {
        "Grammar-LLR": -lam_mean,
        "FAIL-Detect": np.load(layer_a / "FAIL-Detect_scores_pool_A.npy"),
        "FIPER": np.load(layer_a / "FIPER_scores_pool_A.npy"),
        "v7-Ricci": np.load(layer_a / "v7-Ricci_scores_pool_A.npy"),
    }
    aucs, cov, names = delong(labels_failure, score_map)
    pairs = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            diff = aucs[a] - aucs[b]
            var = float(cov[i, i] + cov[j, j] - 2.0 * cov[i, j])
            se = math.sqrt(max(var, 1e-18))
            z = diff / se
            pairs.append(
                {
                    "detector_a": a,
                    "detector_b": b,
                    "auc_a": aucs[a],
                    "auc_b": aucs[b],
                    "delta_auc": diff,
                    "z": z,
                    "p_value": normal_pvalue_from_z(z),
                    "method": "exact correlated DeLong test",
                }
            )
    report = {
        "note": "Exact correlated DeLong pairwise tests with Bonferroni alpha.",
        "alpha_bonferroni": 0.05 / 6,
        "aucs": aucs,
        "pairs": pairs,
    }
    (pairwise / "delong_pairwise_exact.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    comparison = json.loads((pairwise / "comparison_summary.json").read_text(encoding="utf-8"))
    comparison["pairwise_test_file"] = "delong_pairwise_exact.json"
    comparison["pairwise_test_method"] = "exact correlated DeLong"
    (pairwise / "comparison_summary.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    final_path = out / "tier_decision.json"
    final = json.loads(final_path.read_text(encoding="utf-8"))
    final["pairwise_method_note"] = "E3.C pairwise tests now include exact correlated DeLong in pairwise/delong_pairwise_exact.json; older delong_pairwise.json is retained as an approximate audit artifact."
    final["pairwise_exact_file"] = "pairwise/delong_pairwise_exact.json"
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

