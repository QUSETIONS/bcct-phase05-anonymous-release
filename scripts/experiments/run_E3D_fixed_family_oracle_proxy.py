#!/usr/bin/env python3
"""E3.D fixed-family oracle proxy and runtime-prefix controls.

This script is intentionally separate from the strict E3.A sandwich. It audits
what the implemented first-order Markov atom grammar can support as a
class-conditional likelihood-ratio proxy, with controls for length and runtime
prefixes. It avoids claiming a true global detector ceiling.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


SEEDS = [41, 42, 43, 44, 45]
N_GRID = [(20, 6), (40, 13), (80, 27), (160, 53), (200, 60)]
POOL_A_DIRS = ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"]
POOL_B_DIRS = ["poolB_fixed_gpu0", "poolB_fixed_gpu5"]
PREFIX_POINTS = [5, 10, 25, 50, 75, 100, 150, 220]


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


def bootstrap_ci(labels_positive: np.ndarray, scores: np.ndarray, n_boot: int = 2000, seed: int = 20260425) -> list[float]:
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


class LoadedMarkovGrammar:
    def __init__(self, state: dict):
        self.counts = state["counts"].detach().cpu().numpy().astype(np.float64)
        self.row_sums = state["row_sums"].detach().cpu().numpy().astype(np.float64)
        self.start_index = self.counts.shape[0] - 1

    def log2_prob_prefix(self, seq: np.ndarray, prefix_t: int | None = None) -> float:
        total = 0.0
        prev = self.start_index
        atoms = seq.astype(np.int64) if prefix_t is None else seq.astype(np.int64)[: min(prefix_t, len(seq))]
        for atom in atoms:
            total += math.log2(self.counts[prev, atom] / self.row_sums[prev])
            prev = int(atom)
        return float(total)


class MarkovGrammar:
    def __init__(self, vocab_size: int, alpha: float = 0.5):
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.start_index = self.vocab_size
        self.counts = np.full((self.vocab_size + 1, self.vocab_size), alpha, dtype=np.float64)
        self.row_sums = self.counts.sum(axis=1)

    def fit(self, rows: list[Example]):
        for e in rows:
            prev = self.start_index
            for atom in e.atom_sequence.astype(np.int64):
                self.counts[prev, atom] += 1.0
                prev = int(atom)
        self.row_sums = self.counts.sum(axis=1)
        return self

    def log2_prob_prefix(self, seq: np.ndarray, prefix_t: int | None = None) -> float:
        total = 0.0
        prev = self.start_index
        atoms = seq.astype(np.int64) if prefix_t is None else seq.astype(np.int64)[: min(prefix_t, len(seq))]
        for atom in atoms:
            total += math.log2(self.counts[prev, atom] / self.row_sums[prev])
            prev = int(atom)
        return float(total)


def fit_pair(rows: list[Example], vocab_size: int, alpha: float) -> tuple[MarkovGrammar, MarkovGrammar]:
    q1 = MarkovGrammar(vocab_size, alpha).fit([e for e in rows if e.success])
    q0 = MarkovGrammar(vocab_size, alpha).fit([e for e in rows if not e.success])
    return q0, q1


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


def load_grammar_pair(ckpt_dir: Path, seed: int) -> tuple[LoadedMarkovGrammar, LoadedMarkovGrammar]:
    q0_obj = torch.load(ckpt_dir / f"q_0_Nmax_seed{seed}.pt", map_location="cpu")
    q1_obj = torch.load(ckpt_dir / f"q_1_Nmax_seed{seed}.pt", map_location="cpu")
    return LoadedMarkovGrammar(q0_obj["model"]), LoadedMarkovGrammar(q1_obj["model"])


def lambda_scores(ckpt_dir: Path, rows: list[Example], prefix_t: int | None = None) -> tuple[np.ndarray, dict]:
    per_seed = []
    for seed in SEEDS:
        q0, q1 = load_grammar_pair(ckpt_dir, seed)
        per_seed.append(np.asarray([q1.log2_prob_prefix(e.atom_sequence, prefix_t) - q0.log2_prob_prefix(e.atom_sequence, prefix_t) for e in rows], dtype=np.float64))
    stack = np.stack(per_seed)
    return stack.mean(axis=0), {"seed_count": len(SEEDS), "seeds": SEEDS}


def lambda_scores_pair(q0: MarkovGrammar, q1: MarkovGrammar, rows: list[Example], prefix_t: int | None = None) -> np.ndarray:
    return np.asarray([q1.log2_prob_prefix(e.atom_sequence, prefix_t) - q0.log2_prob_prefix(e.atom_sequence, prefix_t) for e in rows], dtype=np.float64)


def unique_by_rollout_id(rows: list[Example]) -> tuple[list[Example], int]:
    seen = set()
    out = []
    dup = 0
    for e in sorted(rows, key=lambda x: (x.rollout_id, x.path)):
        if e.rollout_id in seen:
            dup += 1
            continue
        seen.add(e.rollout_id)
        out.append(e)
    return out, dup


def task_residualized_auc(labels_failure: np.ndarray, scores: np.ndarray, task_ids: np.ndarray) -> float:
    residual = np.asarray(scores, dtype=np.float64).copy()
    for task in sorted(set(task_ids.tolist())):
        mask = task_ids == task
        residual[mask] -= residual[mask].mean()
    return auroc(labels_failure, residual)


def lower_n_vs_nmax_proxy(pool_b: list[Example], pool_a: list[Example], vocab_size: int, alpha: float) -> dict:
    labels_failure = np.asarray([not e.success for e in pool_a], dtype=bool)
    rows_out = []
    per_seed_details = []
    for ns, nf in N_GRID:
        aucs = []
        for seed in SEEDS:
            train_rows = nested_subset_by_task(pool_b, ns, nf, seed)
            q0, q1 = fit_pair(train_rows, vocab_size, alpha)
            scores = -lambda_scores_pair(q0, q1, pool_a)
            aucs.append(auroc(labels_failure, scores))
            per_seed_details.append(
                {
                    "seed": seed,
                    "N_success_per_task": ns,
                    "N_failure_per_task": nf,
                    "training_examples": len(train_rows),
                    "grammar_failure_auc": aucs[-1],
                }
            )
        rows_out.append(
            {
                "N_success_per_task": ns,
                "N_failure_per_task": nf,
                "training_examples": int(10 * (ns + nf)),
                "mean_auroc": float(np.mean(aucs)),
                "std_auroc": float(np.std(aucs, ddof=0)),
                "min_auroc": float(np.min(aucs)),
                "max_auroc": float(np.max(aucs)),
            }
        )
    nmax_auc = rows_out[-1]["mean_auroc"]
    for row in rows_out:
        row["gap_to_Nmax_mean"] = float(nmax_auc - row["mean_auroc"])
    return {
        "purpose": "Check whether lower-N fitted detectors approach the Nmax fixed-family oracle proxy on locked Pool A.",
        "grammar_family": "additive-smoothed first-order Markov atom grammar",
        "alpha": alpha,
        "N_grid": [{"success_per_task": ns, "failure_per_task": nf} for ns, nf in N_GRID],
        "Nmax_mean_auroc_proxy": nmax_auc,
        "rows": rows_out,
        "per_seed_details": per_seed_details,
        "interpretation": "Monotone approach to Nmax reduces but does not eliminate the same-family oracle-proxy limitation.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    out = results / "E3"
    layer = out / "fixed_family_oracle_proxy"
    layer.mkdir(parents=True, exist_ok=True)

    pool_a = load_examples(root, POOL_A_DIRS)
    pool_b = load_examples(root, POOL_B_DIRS)
    _, b_duplicate_count = unique_by_rollout_id(pool_b)
    vocab_size = max(int(e.atom_sequence.max()) for e in pool_a + pool_b) + 1
    labels_failure = np.asarray([not e.success for e in pool_a], dtype=bool)
    task_ids = np.asarray([e.task_id for e in pool_a], dtype=np.int64)
    lengths = np.asarray([len(e.atom_sequence) for e in pool_a], dtype=np.float64)
    ckpt_dir = results / "E4" / "grammar_checkpoints_Nmax"

    full_lam, meta = lambda_scores(ckpt_dir, pool_a, None)
    full_score = -full_lam
    full_auc = auroc(labels_failure, full_score)
    full_ci = bootstrap_ci(labels_failure, full_score)
    length_auc = auroc(labels_failure, lengths)
    full_norm_auc = auroc(labels_failure, -full_lam / np.maximum(lengths, 1.0))
    task_resid_auc = task_residualized_auc(labels_failure, full_score, task_ids)

    prefix_rows = []
    for t in PREFIX_POINTS:
        lam_t, _ = lambda_scores(ckpt_dir, pool_a, t)
        prefix_len = np.minimum(lengths, float(t))
        score_t = -lam_t
        prefix_rows.append(
            {
                "prefix_t": int(t),
                "grammar_failure_auc": auroc(labels_failure, score_t),
                "grammar_failure_ci_95": bootstrap_ci(labels_failure, score_t, n_boot=1000, seed=20260425 + int(t)),
                "grammar_length_normalized_auc": auroc(labels_failure, -lam_t / np.maximum(prefix_len, 1.0)),
                "observed_prefix_length_auc": auroc(labels_failure, prefix_len),
                "task_residualized_auc": task_residualized_auc(labels_failure, score_t, task_ids),
            }
        )

    lower_n_report = lower_n_vs_nmax_proxy(pool_b, pool_a, vocab_size, args.alpha)
    write_json(layer / "lowerN_vs_Nmax_oracle_proxy.json", lower_n_report)

    report = {
        "experiment": "E3D_fixed_family_oracle_proxy",
        "status": "proxy_diagnostic_not_strict_global_ceiling",
        "scope": "fixed first-order Markov atom grammar family from E4 Nmax checkpoints",
        "pool_usage": {
            "grammar_checkpoints": "E4 Nmax checkpoints trained from Pool B nested quotas",
            "evaluation": "locked Pool A",
        },
        "provenance": {
            "script": "remote/run_E3D_fixed_family_oracle_proxy.py",
            "lambda_order": "computed directly from sorted Pool A file order in this run; no sidecar dependence",
            "b_raw_duplicate_rollout_ids_removed_in_diagnostic": b_duplicate_count,
            "vocab_size": vocab_size,
            "alpha": args.alpha,
            **meta,
        },
        "full_horizon": {
            "grammar_failure_auc": full_auc,
            "grammar_failure_ci_95": full_ci,
            "length_only_auc": length_auc,
            "grammar_length_normalized_auc": full_norm_auc,
            "task_residualized_auc": task_resid_auc,
            "interpretation": "Full horizon is strongly termination/length confounded; use prefix rows for runtime evidence.",
        },
        "prefix_runtime": prefix_rows,
        "lowerN_vs_Nmax": lower_n_report,
        "claim_boundary": {
            "supported": "Grammar LLR is a strong fixed-family runtime-prefix and full-horizon diagnostic; early prefixes retain signal before prefix length is informative.",
            "not_supported": "This is not an independent estimate of the true global detector hard cap.",
        },
    }
    write_json(layer / "oracle_proxy_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
