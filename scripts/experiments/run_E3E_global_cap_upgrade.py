#!/usr/bin/env python3
"""E3.E empirical global-cap upgrade attempt.

This stress-tests the E3 fixed-family hard-cap story with richer
class-conditional sequence density families. It does not prove a model-free
global cap by itself; instead, it asks whether stronger n-gram families can
beat the first-order Markov Grammar-LLR proxy on locked Pool A.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SEEDS = [41, 42, 43, 44, 45]
N_GRID = [(20, 6), (40, 13), (80, 27), (160, 53), (200, 60)]
ORDERS = [1, 2, 3]
POOL_A_DIRS = ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"]
POOL_B_DIRS = ["poolB_fixed_gpu0", "poolB_fixed_gpu5"]
PREFIX_POINTS = [5, 10, 25, 50]


@dataclass
class Example:
    path: str
    rollout_id: str
    task_id: int
    success: bool
    atom_sequence: np.ndarray
    source_pool: str


def scalar(v):
    arr = np.asarray(v)
    return arr.item() if arr.shape == () else v


def load_examples(root: Path, pool_dirs: list[str]) -> list[Example]:
    rows: list[Example] = []
    for pool in pool_dirs:
        for path in sorted((root / pool).glob("*.npz")):
            z = np.load(path, allow_pickle=True)
            rows.append(
                Example(
                    path=str(path),
                    rollout_id=str(scalar(z["rollout_id"])),
                    task_id=int(scalar(z["task_id"])),
                    success=bool(scalar(z["success"])),
                    atom_sequence=z["atom_sequence"].astype(np.int64),
                    source_pool=pool,
                )
            )
    return rows


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def auroc(labels_positive: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels_positive).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels]
    neg = scores[~labels]
    cmp = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(cmp + 0.5 * ties)


def bootstrap_ci(labels_positive: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 20260425) -> list[float]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels_positive).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    pos_idx = np.where(labels)[0]
    neg_idx = np.where(~labels)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        vals.append(auroc(labels[idx], scores[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def unique_duplicate_count(rows: list[Example]) -> int:
    seen = set()
    dup = 0
    for e in sorted(rows, key=lambda x: (x.rollout_id, x.path)):
        if e.rollout_id in seen:
            dup += 1
        seen.add(e.rollout_id)
    return dup


def nested_subset_by_task(pool_b: list[Example], n_succ_per_task: int, n_fail_per_task: int, seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    selected: list[Example] = []
    for task in range(10):
        rows = [e for e in pool_b if e.task_id == task]
        succ = sorted([e for e in rows if e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        fail = sorted([e for e in rows if not e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        if len(succ) < 200 or len(fail) < 60:
            raise RuntimeError(f"Pool B quota shortfall task {task}: success={len(succ)}, failure={len(fail)}")
        succ_order = rng.permutation(len(succ))
        fail_order = rng.permutation(len(fail))
        selected.extend([succ[i] for i in succ_order[:n_succ_per_task]])
        selected.extend([fail[i] for i in fail_order[:n_fail_per_task]])
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path))


class NGramDensity:
    def __init__(self, order: int, vocab_size: int, alpha: float):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = int(order)
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.start_token = -1
        self.context_counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.context_totals: Counter[tuple[int, ...]] = Counter()

    def fit(self, rows: list[Example]):
        pad = [self.start_token] * self.order
        for e in rows:
            seq = [int(x) for x in e.atom_sequence.astype(np.int64)]
            hist = pad + seq
            for i, atom in enumerate(seq):
                ctx = tuple(hist[i : i + self.order])
                self.context_counts[ctx][atom] += 1
                self.context_totals[ctx] += 1
        return self

    def log2_prob(self, seq: np.ndarray, prefix_t: int | None = None) -> float:
        atoms = [int(x) for x in seq.astype(np.int64)]
        if prefix_t is not None:
            atoms = atoms[: min(prefix_t, len(atoms))]
        hist = [self.start_token] * self.order + atoms
        total = 0.0
        denom_extra = self.alpha * self.vocab_size
        for i, atom in enumerate(atoms):
            ctx = tuple(hist[i : i + self.order])
            count = self.context_counts.get(ctx, {}).get(atom, 0)
            denom = self.context_totals.get(ctx, 0) + denom_extra
            total += math.log2((count + self.alpha) / denom)
        return float(total)


def fit_density_pair(rows: list[Example], order: int, vocab_size: int, alpha: float) -> tuple[NGramDensity, NGramDensity]:
    q_success = NGramDensity(order, vocab_size, alpha).fit([e for e in rows if e.success])
    q_failure = NGramDensity(order, vocab_size, alpha).fit([e for e in rows if not e.success])
    return q_success, q_failure


def failure_scores(q_success: NGramDensity, q_failure: NGramDensity, rows: list[Example], prefix_t: int | None = None) -> np.ndarray:
    # Positive score means more failure-like: log q_failure(A) - log q_success(A).
    return np.asarray([q_failure.log2_prob(e.atom_sequence, prefix_t) - q_success.log2_prob(e.atom_sequence, prefix_t) for e in rows], dtype=np.float64)


def task_residualized_auc(labels_failure: np.ndarray, scores: np.ndarray, task_ids: np.ndarray) -> float:
    residual = np.asarray(scores, dtype=np.float64).copy()
    for task in sorted(set(task_ids.tolist())):
        mask = task_ids == task
        residual[mask] -= residual[mask].mean()
    return auroc(labels_failure, residual)


def rank01(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(x, dtype=np.float64), kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks / max(len(x) - 1, 1)


def evaluate_family(pool_b: list[Example], pool_a: list[Example], vocab_size: int, alpha: float, order: int, ns: int, nf: int) -> dict:
    labels_failure = np.asarray([not e.success for e in pool_a], dtype=bool)
    task_ids = np.asarray([e.task_id for e in pool_a], dtype=np.int64)
    lengths = np.asarray([len(e.atom_sequence) for e in pool_a], dtype=np.float64)
    seed_scores = []
    seed_rows = []
    for seed in SEEDS:
        train = nested_subset_by_task(pool_b, ns, nf, seed)
        q_success, q_failure = fit_density_pair(train, order, vocab_size, alpha)
        scores = failure_scores(q_success, q_failure, pool_a)
        seed_scores.append(scores)
        seed_rows.append({"seed": seed, "auroc": auroc(labels_failure, scores), "task_residualized_auc": task_residualized_auc(labels_failure, scores, task_ids)})
    score_stack = np.stack(seed_scores)
    mean_scores = score_stack.mean(axis=0)
    prefix_rows = []
    if (ns, nf) == N_GRID[-1]:
        for t in PREFIX_POINTS:
            prefix_seed_scores = []
            for seed in SEEDS:
                train = nested_subset_by_task(pool_b, ns, nf, seed)
                q_success, q_failure = fit_density_pair(train, order, vocab_size, alpha)
                prefix_seed_scores.append(failure_scores(q_success, q_failure, pool_a, prefix_t=t))
            prefix_scores = np.stack(prefix_seed_scores).mean(axis=0)
            prefix_len = np.minimum(lengths, float(t))
            prefix_rows.append(
                {
                    "prefix_t": int(t),
                    "auroc": auroc(labels_failure, prefix_scores),
                    "ci_95": bootstrap_ci(labels_failure, prefix_scores, n_boot=1000, seed=20260425 + 100 * order + t),
                    "prefix_length_auc": auroc(labels_failure, prefix_len),
                    "task_residualized_auc": task_residualized_auc(labels_failure, prefix_scores, task_ids),
                }
            )
    return {
        "order": order,
        "N_success_per_task": ns,
        "N_failure_per_task": nf,
        "training_examples": int(10 * (ns + nf)),
        "mean_seed_auc": float(np.mean([r["auroc"] for r in seed_rows])),
        "std_seed_auc": float(np.std([r["auroc"] for r in seed_rows], ddof=0)),
        "ensemble_mean_score_auc": auroc(labels_failure, mean_scores),
        "ensemble_mean_score_ci_95": bootstrap_ci(labels_failure, mean_scores, n_boot=1000, seed=20260425 + order + ns),
        "task_residualized_auc": task_residualized_auc(labels_failure, mean_scores, task_ids),
        "length_only_auc": auroc(labels_failure, lengths),
        "per_seed": seed_rows,
        "prefix_runtime": prefix_rows,
    }


def evaluate_cross_order_ensembles(pool_b: list[Example], pool_a: list[Example], vocab_size: int, alpha: float) -> dict:
    """Challenge order-1 with simple unlabeled score ensembles across orders."""
    labels_failure = np.asarray([not e.success for e in pool_a], dtype=bool)
    task_ids = np.asarray([e.task_id for e in pool_a], dtype=np.int64)
    ns, nf = N_GRID[-1]
    order_mean_scores = {}
    for order in ORDERS:
        seed_scores = []
        for seed in SEEDS:
            train = nested_subset_by_task(pool_b, ns, nf, seed)
            q_success, q_failure = fit_density_pair(train, order, vocab_size, alpha)
            seed_scores.append(failure_scores(q_success, q_failure, pool_a))
        order_mean_scores[order] = np.stack(seed_scores).mean(axis=0)

    score_matrix = np.stack([order_mean_scores[o] for o in ORDERS])
    z_matrix = []
    for row in score_matrix:
        std = float(np.std(row))
        z_matrix.append((row - float(np.mean(row))) / (std if std > 0 else 1.0))
    z_mean = np.stack(z_matrix).mean(axis=0)
    rank_mean = np.stack([rank01(row) for row in score_matrix]).mean(axis=0)
    order12_rank = np.stack([rank01(order_mean_scores[1]), rank01(order_mean_scores[2])]).mean(axis=0)
    order13_rank = np.stack([rank01(order_mean_scores[1]), rank01(order_mean_scores[3])]).mean(axis=0)
    return {
        "purpose": "Unlabeled cross-order score ensembles challenge the order-1 cap proxy without using labels to fit weights.",
        "N_success_per_task": ns,
        "N_failure_per_task": nf,
        "ensembles": [
            {
                "name": "z_mean_orders_1_2_3",
                "auroc": auroc(labels_failure, z_mean),
                "ci_95": bootstrap_ci(labels_failure, z_mean, n_boot=1000, seed=20260425 + 301),
                "task_residualized_auc": task_residualized_auc(labels_failure, z_mean, task_ids),
            },
            {
                "name": "rank_mean_orders_1_2_3",
                "auroc": auroc(labels_failure, rank_mean),
                "ci_95": bootstrap_ci(labels_failure, rank_mean, n_boot=1000, seed=20260425 + 302),
                "task_residualized_auc": task_residualized_auc(labels_failure, rank_mean, task_ids),
            },
            {
                "name": "rank_mean_orders_1_2",
                "auroc": auroc(labels_failure, order12_rank),
                "ci_95": bootstrap_ci(labels_failure, order12_rank, n_boot=1000, seed=20260425 + 312),
                "task_residualized_auc": task_residualized_auc(labels_failure, order12_rank, task_ids),
            },
            {
                "name": "rank_mean_orders_1_3",
                "auroc": auroc(labels_failure, order13_rank),
                "ci_95": bootstrap_ci(labels_failure, order13_rank, n_boot=1000, seed=20260425 + 313),
                "task_residualized_auc": task_residualized_auc(labels_failure, order13_rank, task_ids),
            },
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    out = results / "E3" / "global_cap_upgrade"
    out.mkdir(parents=True, exist_ok=True)

    pool_a = load_examples(root, POOL_A_DIRS)
    pool_b = load_examples(root, POOL_B_DIRS)
    labels_failure = np.asarray([not e.success for e in pool_a], dtype=bool)
    vocab_size = max(int(e.atom_sequence.max()) for e in pool_a + pool_b) + 1

    family_rows = []
    for order in ORDERS:
        for ns, nf in N_GRID:
            family_rows.append(evaluate_family(pool_b, pool_a, vocab_size, args.alpha, order, ns, nf))

    nmax_rows = [r for r in family_rows if (r["N_success_per_task"], r["N_failure_per_task"]) == N_GRID[-1]]
    cross_order_ensembles = evaluate_cross_order_ensembles(pool_b, pool_a, vocab_size, args.alpha)
    best = max(nmax_rows, key=lambda r: r["ensemble_mean_score_auc"])
    for row in cross_order_ensembles["ensembles"]:
        if row["auroc"] > best["ensemble_mean_score_auc"]:
            best = {
                "order": "cross_order",
                "ensemble_name": row["name"],
                "ensemble_mean_score_auc": row["auroc"],
                "ensemble_mean_score_ci_95": row["ci_95"],
                "task_residualized_auc": row["task_residualized_auc"],
            }
    order1 = [r for r in nmax_rows if r["order"] == 1][0]
    challenge_delta = best["ensemble_mean_score_auc"] - order1["ensemble_mean_score_auc"]

    report = {
        "experiment": "E3E_global_cap_upgrade",
        "status": "empirical_global_cap_challenge_not_formal_true_global_proof",
        "density_families": "class-conditional additive-smoothed n-gram atom sequence models",
        "orders": ORDERS,
        "alpha": args.alpha,
        "pool_usage": {
            "train": "Pool B nested per-task quotas",
            "eval": "locked Pool A",
            "model_selection": "reported as family sweep; no Pool A-tuned hyperparameter used for official lower-order comparisons",
        },
        "provenance": {
            "script": "remote/run_E3E_global_cap_upgrade.py",
            "vocab_size": vocab_size,
            "pool_A_examples": len(pool_a),
            "pool_A_failures": int(labels_failure.sum()),
            "pool_A_successes": int((~labels_failure).sum()),
            "pool_B_examples": len(pool_b),
            "pool_B_duplicate_rollout_ids": unique_duplicate_count(pool_b),
            "seeds": SEEDS,
        },
        "family_rows": family_rows,
        "Nmax_summary": nmax_rows,
        "cross_order_ensembles": cross_order_ensembles,
        "best_Nmax_family": best,
        "order1_Nmax_family": order1,
        "best_minus_order1_auc": float(challenge_delta),
        "claim_boundary": {
            "supported_if_delta_small": "If higher-order families do not materially beat order-1, this strengthens empirical fixed-family/proxy cap tightness.",
            "not_supported": "This still does not prove a model-free true global cap; it is a stronger empirical challenge set.",
        },
    }
    write_json(out / "global_cap_upgrade_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
