#!/usr/bin/env python3
"""E4 fixed-T plug-in consistency audit with a fixed Markov grammar family.

The experiment uses a nested Pool-B grid, fixed Pool-A holdout paths, and
class-conditional smoothed Markov sequence models q_0/q_1. It compares
Lambda_N/T to the N_max reference on the same 50 holdout paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


SEEDS = [41, 42, 43, 44, 45]
N_GRID = [(20, 6), (40, 13), (80, 27), (160, 53), (200, 60)]
START_ID = -1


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


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode())
        h.update(b"\n")
    return h.hexdigest()


def verify_final_lock(results_root: Path) -> dict:
    lock = json.loads((results_root / "pool_lock_final.json").read_text(encoding="utf-8"))
    expected = {"A0", "A1", "A2", "B0", "B1", "C0", "C1"}
    errors = []
    if lock.get("lock_stage") != "final":
        errors.append(f"lock_stage={lock.get('lock_stage')} != final")
    if set(lock.get("pools", {}).keys()) != expected:
        errors.append("pool keys mismatch")
    for name, meta in lock.get("pools", {}).items():
        if meta.get("has_atom_sequence") is not True:
            errors.append(f"{name} has_atom_sequence is not true")
        digest = meta.get("rollout_id_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            errors.append(f"{name} rollout_id_sha256 missing/malformed")
    if errors:
        raise RuntimeError("Final lock verification failed: " + "; ".join(errors))
    return lock


def nested_subset_by_task(pool_b: list[Example], n_succ_per_task: int, n_fail_per_task: int, seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    selected: list[Example] = []
    for task in range(10):
        rows = [e for e in pool_b if e.task_id == task]
        succ = sorted([e for e in rows if e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        fail = sorted([e for e in rows if not e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        if len(succ) < 200 or len(fail) < 60:
            raise RuntimeError(f"Pool B quota shortfall task {task}: success={len(succ)}, failure={len(fail)}")
        # One seed-specific order; prefixes make the N grid nested.
        succ_order = rng.permutation(len(succ))
        fail_order = rng.permutation(len(fail))
        selected.extend([succ[i] for i in succ_order[:n_succ_per_task]])
        selected.extend([fail[i] for i in fail_order[:n_fail_per_task]])
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path))


def fixed_holdout(pool_a: list[Example]) -> list[Example]:
    rows = []
    for task in range(10):
        task_rows = sorted([e for e in pool_a if e.task_id == task], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        rows.extend(task_rows[:5])
    return rows


class MarkovGrammar:
    def __init__(self, vocab_size: int, alpha: float = 0.5):
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.start_index = self.vocab_size
        self.counts = np.full((self.vocab_size + 1, self.vocab_size), alpha, dtype=np.float64)
        self.row_sums = self.counts.sum(axis=1)

    def fit(self, rows: list[Example]):
        for e in rows:
            seq = e.atom_sequence.astype(np.int64)
            prev = self.start_index
            for atom in seq:
                self.counts[prev, atom] += 1.0
                prev = int(atom)
        self.row_sums = self.counts.sum(axis=1)
        return self

    def log2_prob(self, seq: np.ndarray) -> float:
        total = 0.0
        prev = self.start_index
        for atom in seq.astype(np.int64):
            total += math.log2(self.counts[prev, atom] / self.row_sums[prev])
            prev = int(atom)
        return float(total)

    def state_dict(self) -> dict:
        return {
            "grammar_family": "additive-smoothed first-order Markov atom grammar",
            "vocab_size": self.vocab_size,
            "alpha": self.alpha,
            "counts": torch.tensor(self.counts),
            "row_sums": torch.tensor(self.row_sums),
            "llr_log_base": "log2",
        }


def fit_pair(rows: list[Example], vocab_size: int, alpha: float) -> tuple[MarkovGrammar, MarkovGrammar]:
    q1 = MarkovGrammar(vocab_size, alpha).fit([e for e in rows if e.success])
    q0 = MarkovGrammar(vocab_size, alpha).fit([e for e in rows if not e.success])
    return q0, q1


def lambda_scores(q0: MarkovGrammar, q1: MarkovGrammar, rows: list[Example]) -> np.ndarray:
    return np.asarray([q1.log2_prob(e.atom_sequence) - q0.log2_prob(e.atom_sequence) for e in rows], dtype=np.float64)


def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    xs, ys = np.sort(x), np.sort(y)
    n = min(len(xs), len(ys))
    if n == 0:
        return float("nan")
    if len(xs) != len(ys):
        grid = (np.arange(n) + 0.5) / n
        xs = np.quantile(xs, grid)
        ys = np.quantile(ys, grid)
    return float(np.mean(np.abs(xs - ys)))


def ks_statistic(x: np.ndarray, y: np.ndarray) -> float:
    vals = np.sort(np.unique(np.concatenate([x, y])))
    fx = np.searchsorted(np.sort(x), vals, side="right") / len(x)
    fy = np.searchsorted(np.sort(y), vals, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))


def decide_tier(mae: np.ndarray, rmse: np.ndarray) -> tuple[str, dict]:
    mae_20 = float(mae[0])
    mae_160 = float(mae[3])
    ratio = float(mae_160 / mae_20) if mae_20 > 0 else float("inf")
    monotone = bool(np.all(np.diff(mae) <= 1e-12))
    rmse_same = bool(rmse[3] < rmse[0])
    if not np.all(np.isfinite(mae)) or not np.all(np.isfinite(rmse)):
        return "D", {"ratio_160_to_20": ratio, "monotone_decreasing": monotone, "rmse_same_direction": rmse_same}
    if monotone and ratio < 0.30 and rmse_same:
        tier = "A"
    elif monotone and ratio < 0.50:
        tier = "A'"
    elif monotone and ratio < 0.80:
        tier = "B"
    elif not monotone or ratio >= 0.80:
        tier = "C"
    else:
        tier = "D"
    return tier, {"ratio_160_to_20": ratio, "monotone_decreasing": monotone, "rmse_same_direction": rmse_same}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()
    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    pool_a = load_examples(root, ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"])
    pool_b = load_examples(root, ["poolB_fixed_gpu0", "poolB_fixed_gpu5"])
    verify_final_lock(results)
    out = results / "E4"
    for subdir in [
        out / "Lambda_hat",
        out / "pointwise",
        out / "distribution",
        out / "grammar_checkpoints_Nmax",
    ]:
        subdir.mkdir(parents=True, exist_ok=True)
    holdout = fixed_holdout(pool_a)
    vocab_size = max(int(e.atom_sequence.max()) for e in pool_a + pool_b) + 1
    write_json(out / "Lambda_hat" / "N_points.json", {"N_succ_per_task": [x[0] for x in N_GRID], "N_fail_per_task": [x[1] for x in N_GRID], "total_rollouts": [10 * (x[0] + x[1]) for x in N_GRID], "nested_by_seed": True})
    write_json(out / "Lambda_hat" / "holdout_paths_lock.json", {"pool": "Pool A", "rule": "first 5 sorted rollout_ids per task", "n": len(holdout), "rollout_ids": [e.rollout_id for e in holdout], "rollout_id_sha256": sha256_lines([e.rollout_id for e in holdout])})
    write_json(out / "Lambda_hat" / "llr_log_base.json", {"llr_log_base": "log2"})

    all_lambdas = np.zeros((len(SEEDS), len(N_GRID), len(holdout)), dtype=np.float64)
    checkpoint_meta = []
    for si, seed in enumerate(SEEDS):
        full_rows = nested_subset_by_task(pool_b, 200, 60, seed)
        q0_max, q1_max = fit_pair(full_rows, vocab_size, args.alpha)
        ckpt_dir = out / "grammar_checkpoints_Nmax"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"seed": seed, "class_label": 0, "model": q0_max.state_dict()}, ckpt_dir / f"q_0_Nmax_seed{seed}.pt")
        torch.save({"seed": seed, "class_label": 1, "model": q1_max.state_dict()}, ckpt_dir / f"q_1_Nmax_seed{seed}.pt")
        checkpoint_meta.append({"seed": seed, "N_succ_per_task": 200, "N_fail_per_task": 60, "grammar_family": "additive-smoothed first-order Markov atom grammar", "alpha": args.alpha})
        for ni, (ns, nf) in enumerate(N_GRID):
            rows = nested_subset_by_task(pool_b, ns, nf, seed)
            q0, q1 = fit_pair(rows, vocab_size, args.alpha)
            all_lambdas[si, ni] = lambda_scores(q0, q1, holdout)
    np.savez(out / "Lambda_hat" / "Lambda_per_N_per_seed.npz", lambdas=all_lambdas, seeds=np.asarray(SEEDS), N_grid=np.asarray(N_GRID), rollout_ids=np.asarray([e.rollout_id for e in holdout]))
    write_json(out / "grammar_checkpoints_Nmax" / "checkpoint_metadata.json", {"checkpoints": checkpoint_meta, "interface": "load q_0/q_1 state_dict and score Lambda_T=log2 q1(A)-log2 q0(A)"})
    (out / "grammar_checkpoints_Nmax" / "interface_for_E3_B.md").write_text("Use q_0_Nmax_seed*.pt and q_1_Nmax_seed*.pt. Lambda_T(A)=log2 q1(A)-log2 q0(A), bits total. Grammar family: additive-smoothed first-order Markov atom grammar.\n", encoding="utf-8")

    T = float(np.mean([len(e.atom_sequence) for e in holdout]))
    ref = all_lambdas[:, -1, :]
    mae = []
    rmse = []
    w1 = []
    ks = []
    for ni in range(len(N_GRID)):
        diff = (all_lambdas[:, ni, :] - ref) / T
        mae.append(float(np.mean(np.abs(diff))))
        rmse.append(float(np.sqrt(np.mean(diff**2))))
        w1_seed = []
        ks_seed = []
        for si in range(len(SEEDS)):
            x = all_lambdas[si, ni, :] / T
            y = ref[si, :] / T
            w1_seed.append(wasserstein_1d(x, y))
            ks_seed.append(ks_statistic(x, y))
        w1.append(float(np.mean(w1_seed)))
        ks.append(float(np.mean(ks_seed)))
    mae_arr = np.asarray(mae)
    rmse_arr = np.asarray(rmse)
    w1_arr = np.asarray(w1)
    np.save(out / "pointwise" / "MAE_curve.npy", mae_arr)
    np.save(out / "pointwise" / "RMSE_curve.npy", rmse_arr)
    np.save(out / "distribution" / "W1_curve.npy", w1_arr)
    write_json(out / "distribution" / "KS_p_values.json", {"note": "Reported values are KS statistics, not p-values, to avoid asymptotic p-value assumptions at n=50.", "KS_statistic_curve": ks})
    tier, tier_info = decide_tier(mae_arr, rmse_arr)
    write_json(out / "pointwise" / "ratio_160_to_20.json", {"MAE_20": float(mae_arr[0]), "MAE_160": float(mae_arr[3]), **tier_info})
    write_json(out / "pointwise" / "pointwise_tier.json", {"tier": tier, "MAE_curve": mae, "RMSE_curve": rmse, **tier_info, "unit": "bits_per_step"})
    write_json(out / "distribution" / "distribution_flags.json", {"W1_curve": w1, "KS_statistic_curve": ks, "W1_monotone": bool(np.all(np.diff(w1_arr) <= 1e-12)), "secondary_only": True})
    write_json(
        out / "tier_decision.json",
        {
            "experiment": "E4",
            "tier": tier,
            "primary_sub_experiment": "pointwise",
            "N_points": {"N_succ_per_task": [x[0] for x in N_GRID], "N_fail_per_task": [x[1] for x in N_GRID]},
            "pointwise_metrics": {"MAE_curve": mae, "RMSE_curve": rmse, "MAE_20": float(mae_arr[0]), "MAE_160": float(mae_arr[3]), **tier_info, "unit": "bits_per_step"},
            "distribution_metrics": {"W1_curve": w1, "W1_monotone": bool(np.all(np.diff(w1_arr) <= 1e-12)), "KS_statistic_curve": ks},
            "pool_usage": {"train": "Pool B nested per-task quotas", "eval": "Pool A 50 locked holdout paths"},
            "grammar_family": "additive-smoothed first-order Markov atom grammar",
            "llr_log_base": "log2",
            "pool_lock_verified": True,
            "alert_user": tier in {"C", "D"},
        },
    )
    print(json.dumps({"ok": True, "tier": tier, "MAE_curve": mae, "RMSE_curve": rmse, **tier_info}, indent=2))


if __name__ == "__main__":
    main()
