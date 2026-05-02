#!/usr/bin/env python3
"""E3.B/E3.C/final audit using E4 Markov grammar checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


SEEDS = [41, 42, 43, 44, 45]


@dataclass
class Example:
    path: str
    rollout_id: str
    task_id: int
    success: bool
    atom_sequence: np.ndarray
    source_pool: str


class LoadedMarkovGrammar:
    def __init__(self, state: dict):
        self.counts = state["counts"].detach().cpu().numpy().astype(np.float64)
        self.row_sums = state["row_sums"].detach().cpu().numpy().astype(np.float64)
        self.start_index = self.counts.shape[0] - 1

    def log2_prob(self, seq: np.ndarray) -> float:
        total = 0.0
        prev = self.start_index
        for atom in seq.astype(np.int64):
            total += math.log2(self.counts[prev, atom] / self.row_sums[prev])
            prev = int(atom)
        return float(total)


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


def nested_subset_by_task(pool_b: list[Example], n_succ_per_task: int, n_fail_per_task: int, seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    selected: list[Example] = []
    for task in range(10):
        rows = [e for e in pool_b if e.task_id == task]
        succ = sorted([e for e in rows if e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        fail = sorted([e for e in rows if not e.success], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        succ_order = rng.permutation(len(succ))
        fail_order = rng.permutation(len(fail))
        selected.extend([succ[i] for i in succ_order[:n_succ_per_task]])
        selected.extend([fail[i] for i in fail_order[:n_fail_per_task]])
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path))


def load_grammar_pair(ckpt_dir: Path, seed: int) -> tuple[LoadedMarkovGrammar, LoadedMarkovGrammar]:
    q0_obj = torch.load(ckpt_dir / f"q_0_Nmax_seed{seed}.pt", map_location="cpu")
    q1_obj = torch.load(ckpt_dir / f"q_1_Nmax_seed{seed}.pt", map_location="cpu")
    return LoadedMarkovGrammar(q0_obj["model"]), LoadedMarkovGrammar(q1_obj["model"])


def lambda_scores(q0: LoadedMarkovGrammar, q1: LoadedMarkovGrammar, rows: list[Example]) -> np.ndarray:
    return np.asarray([q1.log2_prob(e.atom_sequence) - q0.log2_prob(e.atom_sequence) for e in rows], dtype=np.float64)


def nll_bits_per_step(q: LoadedMarkovGrammar, rows: list[Example]) -> float:
    vals = [-q.log2_prob(e.atom_sequence) / len(e.atom_sequence) for e in rows]
    return float(np.mean(vals))


def entropy_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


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
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), replace=True), rng.choice(neg_idx, len(neg_idx), replace=True)])
        vals.append(auroc(labels[idx], scores[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def auroc_bound(I_bits: float, pi1: float, pi0: float) -> float:
    raw = 0.5 + 0.5 * math.sqrt((math.log(2) * max(0.0, I_bits)) / (2 * pi1 * pi0))
    return float(min(1.0, raw))


def normal_pvalue_from_z(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def auc_se_hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return float(math.sqrt(max(var, 1e-12)))


def pairwise_auc_table(labels_positive: np.ndarray, score_map: dict[str, np.ndarray]) -> list[dict]:
    labels = np.asarray(labels_positive).astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    names = list(score_map)
    aucs = {name: auroc(labels, score_map[name]) for name in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            # Conservative independent-SE approximation; label as such, not DeLong.
            se = math.sqrt(auc_se_hanley_mcneil(aucs[a], n_pos, n_neg) ** 2 + auc_se_hanley_mcneil(aucs[b], n_pos, n_neg) ** 2)
            z = (aucs[a] - aucs[b]) / se
            out.append({
                "detector_a": a,
                "detector_b": b,
                "auc_a": aucs[a],
                "auc_b": aucs[b],
                "delta_auc": aucs[a] - aucs[b],
                "p_value_approx": normal_pvalue_from_z(z),
                "method": "Hanley-McNeil independent-SE approximation; conservative placeholder, not DeLong",
            })
    return out


def decide_layer_b(grammar_auroc: float, ub_b: float, baseline_best: float) -> str:
    if grammar_auroc < 0.60:
        return "D"
    if grammar_auroc > ub_b + 0.02:
        return "C"
    ratio = grammar_auroc / ub_b if ub_b > 0 else 0.0
    if ratio >= 0.95:
        return "A"
    if ratio >= 0.85:
        return "A'"
    if grammar_auroc > baseline_best:
        return "B"
    return "D"


def final_tier(layer_a: str, audit_weak: bool) -> str:
    if layer_a == "A":
        return "A"
    if layer_a == "A'":
        return "A'"
    if layer_a == "B" and not audit_weak:
        return "B"
    if layer_a == "B" and audit_weak:
        return "C"
    return "D"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    args = ap.parse_args()
    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    pool_a = load_examples(root, ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"])
    pool_b = load_examples(root, ["poolB_fixed_gpu0", "poolB_fixed_gpu5"])
    out = results / "E3"
    layer_b = out / "layer_B_day5"
    pairwise = out / "pairwise"
    layer_b.mkdir(parents=True, exist_ok=True)
    pairwise.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results / "E4" / "grammar_checkpoints_Nmax"
    layer_a = json.loads((out / "layer_A_day3" / "tier_A_day3.json").read_text(encoding="utf-8"))

    labels_success = np.asarray([e.success for e in pool_a], dtype=bool)
    labels_failure = ~labels_success
    lengths = np.asarray([len(e.atom_sequence) for e in pool_a], dtype=np.float64)
    mean_length = float(np.mean(lengths))
    pi1 = float(np.mean(labels_success))
    pi0 = 1.0 - pi1
    h_y = entropy_binary(pi1)
    T_mean = float(np.mean([len(e.atom_sequence) for e in pool_a]))

    lambdas = []
    eps_rows = []
    for seed in SEEDS:
        q0, q1 = load_grammar_pair(ckpt_dir, seed)
        lam = lambda_scores(q0, q1, pool_a)
        lambdas.append(lam)
        np.save(layer_b / f"Lambda_pool_A_seed{seed}.npy", lam)
        train = nested_subset_by_task(pool_b, 200, 60, seed)
        train_succ = [e for e in train if e.success]
        train_fail = [e for e in train if not e.success]
        eval_succ = [e for e in pool_a if e.success]
        eval_fail = [e for e in pool_a if not e.success]
        nll1_train = nll_bits_per_step(q1, train_succ)
        nll1_eval = nll_bits_per_step(q1, eval_succ)
        nll0_train = nll_bits_per_step(q0, train_fail)
        nll0_eval = nll_bits_per_step(q0, eval_fail)
        eps1 = max(0.0, nll1_eval - nll1_train) * T_mean
        eps0 = max(0.0, nll0_eval - nll0_train) * T_mean
        eps_rows.append({
            "seed": seed,
            "NLL_1_train_bits_per_step": nll1_train,
            "NLL_1_eval_bits_per_step": nll1_eval,
            "NLL_0_train_bits_per_step": nll0_train,
            "NLL_0_eval_bits_per_step": nll0_eval,
            "eps_self_1_bits_total": eps1,
            "eps_self_0_bits_total": eps0,
            "epsilon_proj_bits_total": eps1 + eps0,
        })
    lam_stack = np.stack(lambdas)
    lam_mean = lam_stack.mean(axis=0)
    i_grammar_seed = []
    grammar_auc_seed = []
    for seed, lam in zip(SEEDS, lambdas):
        i_grammar_seed.append(float(max(0.0, np.mean(lam[labels_success]) - np.mean(lam[labels_failure]))))
        grammar_auc_seed.append(auroc(labels_failure, -lam))
    i_grammar = float(max(0.0, np.mean(lam_mean[labels_success]) - np.mean(lam_mean[labels_failure])))
    grammar_auroc = auroc(labels_failure, -lam_mean)
    grammar_ci = bootstrap_ci(labels_failure, -lam_mean)
    eps_vals = np.asarray([r["epsilon_proj_bits_total"] for r in eps_rows])
    eps_proj = float(np.mean(eps_vals))
    eps_ci = [float(np.percentile(eps_vals, 2.5)), float(np.percentile(eps_vals, 97.5))]
    i_heur = float(min(h_y, i_grammar + eps_proj))
    ub_b = auroc_bound(i_heur, pi1, pi0)

    write_json(
        layer_b / "I_grammar_hat.json",
        {
            "value": i_grammar,
            "per_seed": i_grammar_seed,
            "unit": "bits_total",
            "per_step_mean_length_normalized": i_grammar / mean_length,
            "mean_sequence_length": mean_length,
            "llr_log_base": "log2",
            "definition": "max(0, E[Lambda|Y=success]-E[Lambda|Y=failure])",
            "important_note": "This is a trajectory-level LLR separation diagnostic, not a mutual-information estimator; it can be much larger than H(Y).",
        },
    )
    write_json(
        layer_b / "epsilon_proj_hat.json",
        {
            "value": eps_proj,
            "CI_95": eps_ci,
            "unit": "bits_total",
            "per_step_mean_length_normalized": eps_proj / mean_length,
            "mean_sequence_length": mean_length,
            "probe_type": {"name": "held-out NLL calibration gap", "default": True},
            "important_note": "This is accumulated over full trajectories; use the per-step normalized field when comparing scale across horizons.",
            "per_seed": eps_rows,
        },
    )
    write_json(
        layer_b / "grammar_scale_audit.json",
        {
            "mean_sequence_length": mean_length,
            "min_sequence_length": int(np.min(lengths)),
            "max_sequence_length": int(np.max(lengths)),
            "I_grammar_bits_total": i_grammar,
            "I_grammar_bits_per_step_mean_length_normalized": i_grammar / mean_length,
            "epsilon_proj_bits_total": eps_proj,
            "epsilon_proj_bits_per_step_mean_length_normalized": eps_proj / mean_length,
            "interpretation": "Large total-bit values mainly reflect cumulative full-trajectory log-likelihood ratios over ~130 atom steps.",
        },
    )
    write_json(layer_b / "UB_B.json", {"value": ub_b, "unit": "AUROC", "I_heur_total": i_heur, "H_Y_bits": h_y})
    write_json(layer_b / "grammar_AUROC.json", {"value": grammar_auroc, "CI_95": grammar_ci, "per_seed": grammar_auc_seed, "positive_label": "failure", "score": "-Lambda_T"})

    # Pairwise detector comparison uses E3.A detector scores plus grammar.
    score_map = {"Grammar-LLR": -lam_mean}
    for det in ["FAIL-Detect", "FIPER", "v7-Ricci"]:
        score_map[det] = np.load(out / "layer_A_day3" / f"{det}_scores_pool_A.npy")
    auc_summary = {name: {"auroc": auroc(labels_failure, score), "CI_95": bootstrap_ci(labels_failure, score)} for name, score in score_map.items()}
    pairs = pairwise_auc_table(labels_failure, score_map)
    write_json(pairwise / "delong_pairwise.json", {"note": "Approximate conservative pairwise tests are reported; exact DeLong was not used in this run.", "alpha_bonferroni": 0.05 / 6, "pairs": pairs})
    write_json(pairwise / "comparison_summary.json", {"detectors": auc_summary, "best_detector": max(auc_summary, key=lambda k: auc_summary[k]["auroc"])})

    baseline_best = max(v["auroc"] for k, v in auc_summary.items() if k != "Grammar-LLR")
    layer_b_tier = decide_layer_b(grammar_auroc, ub_b, baseline_best)
    write_json(layer_b / "tier_B_day5.json", {"tier": layer_b_tier, "grammar_AUROC": grammar_auroc, "UB_B": ub_b, "baseline_best_AUROC": baseline_best, "I_grammar_hat": i_grammar, "epsilon_proj_hat": eps_proj, "interpretation": "heuristic grammar diagnostic only; does not alter final E3 strict tier"})

    ft = final_tier(layer_a["layer_A_provisional_tier"], bool(layer_a["audit_weak"]))
    if ft == "A":
        interp = "No hard-cap violation; lower envelope covers all tier-scope detectors. The strict audit is theorem-compatible, but UB_hard may still be vacuous if audit_weak=true."
    elif ft == "C":
        interp = "No hard-cap violation; theorem-compatible, but binary-Y hard cap is vacuous (audit_weak=true), so E3 should not be sold as a tightness claim."
    else:
        interp = "See layer_A_provisional_tier and audit_weak for final interpretation."
    write_json(
        out / "tier_decision.json",
        {
            "experiment": "E3",
            "tier": ft,
            "layer_A_provisional_tier": layer_a["layer_A_provisional_tier"],
            "layer_B_tier": layer_b_tier,
            "interpretation": interp,
            "hard_cap_violation": bool(layer_a["hard_cap_violation"]),
            "audit_weak": bool(layer_a["audit_weak"]),
            "unit": "AUROC / bits_total",
            "alert_user": True,
            "strict_layer": {"UB_lower": layer_a["UB_lower"], "UB_hard": layer_a["UB_hard"], "I_lower_bits": layer_a["I_lower_bits"], "H_Y_bits": layer_a["H_Y_bits"]},
            "grammar_layer": {"grammar_AUROC": grammar_auroc, "UB_B": ub_b, "I_grammar_hat": i_grammar, "epsilon_proj_hat": eps_proj},
            "pairwise_best_detector": max(auc_summary, key=lambda k: auc_summary[k]["auroc"]),
            "pool_usage": {"grammar_scoring": "full Pool A", "grammar_checkpoints": "E4 Nmax Pool B checkpoints"},
            "llr_log_base": "log2",
        },
    )
    print(json.dumps({"ok": True, "E3_tier": ft, "layer_A": layer_a["layer_A_provisional_tier"], "audit_weak": layer_a["audit_weak"], "layer_B_tier": layer_b_tier, "grammar_AUROC": grammar_auroc, "UB_B": ub_b, "best_detector": max(auc_summary, key=lambda k: auc_summary[k]["auroc"])}, indent=2))


if __name__ == "__main__":
    main()
