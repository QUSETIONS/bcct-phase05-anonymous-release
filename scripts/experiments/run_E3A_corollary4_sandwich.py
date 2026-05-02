#!/usr/bin/env python3
"""E3.A strict Corollary-4 sandwich audit.

This script audits the detector-layer claim without inventing an empirical
upper estimator. It reports:
  - CE lower bound for I(A_1:T; Y) using an atom-sequence classifier.
  - Hard side I <= H(Y).
  - AUROC envelopes induced by both sides.
  - Three atom-only detector scores on locked Pool A.

The detector names match the experiment spec, but their implementations are
fully atom-sequence measurable proxies:
  - FAIL-Detect: success-transition NLL.
  - FIPER: atom rarity / novelty under the training atom distribution.
  - v7-Ricci: transition-curvature magnitude under the training transition law.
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
import torch.nn as nn
import torch.nn.functional as F


SEEDS = [41, 42, 43, 44, 45]
PAD_ID = 0
ATOM_OFFSET = 1


@dataclass
class Example:
    path: str
    rollout_id: str
    task_id: int
    success: bool
    atom_sequence: np.ndarray
    source_pool: str


class AtomOutcomeDataset(torch.utils.data.Dataset):
    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        e = self.examples[idx]
        return (
            torch.tensor(e.atom_sequence.astype(np.int64) + ATOM_OFFSET, dtype=torch.long),
            int(e.success),
            e.rollout_id,
        )


class OutcomeGRU(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 80, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + ATOM_OFFSET, emb_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(seq)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.head(torch.cat([h[-2], h[-1]], dim=-1))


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


def cap_pool_b_to_spec(examples: list[Example]) -> tuple[list[Example], dict]:
    selected: list[Example] = []
    report = {}
    for task in range(10):
        rows = sorted([e for e in examples if e.task_id == task], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        succ = [e for e in rows if e.success]
        fail = [e for e in rows if not e.success]
        if len(succ) < 200 or len(fail) < 60:
            raise RuntimeError(f"Pool B quota shortfall task {task}: success={len(succ)}, failure={len(fail)}")
        selected.extend(succ[:200])
        selected.extend(fail[:60])
        report[str(task)] = {"available_success": len(succ), "available_failure": len(fail), "used_success": 200, "used_failure": 60}
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path)), report


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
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


def summarize_loaded_pool(rows: list[Example]) -> dict:
    return {"file_count": len(rows), "rollout_id_sha256": sha256_lines(sorted([e.rollout_id for e in rows]))}


def audit_inputs(results_root: Path, pool_a: list[Example], pool_b_raw: list[Example], pool_b: list[Example], pool_c: list[Example], b_report: dict) -> dict:
    lock = verify_final_lock(results_root)
    loaded = {
        "A0": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu2"],
        "A1": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu3"],
        "A2": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu7"],
        "B0": [e for e in pool_b_raw if e.source_pool == "poolB_fixed_gpu0"],
        "B1": [e for e in pool_b_raw if e.source_pool == "poolB_fixed_gpu5"],
        "C0": [e for e in pool_c if e.source_pool == "poolC_fixed_gpu1"],
        "C1": [e for e in pool_c if e.source_pool == "poolC_fixed_gpu6"],
    }
    loaded_summary = {k: summarize_loaded_pool(v) for k, v in loaded.items()}
    for k, v in loaded_summary.items():
        meta = lock["pools"][k]
        if v["file_count"] != meta["file_count"] or v["rollout_id_sha256"] != meta["rollout_id_sha256"]:
            raise RuntimeError(f"Loaded pool {k} does not match final lock")
    sets = {"A": {e.rollout_id for e in pool_a}, "B_raw": {e.rollout_id for e in pool_b_raw}, "B_used": {e.rollout_id for e in pool_b}, "C": {e.rollout_id for e in pool_c}}
    overlaps = {f"{x}_intersect_{y}": sorted(sets[x] & sets[y])[:5] for x, y in [("A", "B_raw"), ("A", "B_used"), ("A", "C"), ("B_raw", "C"), ("B_used", "C")]}
    if any(overlaps.values()):
        raise RuntimeError(f"Cross-pool overlap detected: {overlaps}")
    max_atom = max(int(e.atom_sequence.max()) for e in pool_a + pool_b + pool_c)
    min_atom = min(int(e.atom_sequence.min()) for e in pool_a + pool_b + pool_c)
    return {
        "pool_lock_final_verified": True,
        "loaded_pool_lock_match": loaded_summary,
        "anti_leakage_rollout_id_overlap": overlaps,
        "pool_counts": {"A": len(pool_a), "B_raw_available": len(pool_b_raw), "B_used_spec_quota": len(pool_b), "C": len(pool_c)},
        "pool_B_cap_report": b_report,
        "input_scope": "atom_sequence_only",
        "forbidden_inputs_not_loaded": ["task_name", "policy_prompt", "observation_features", "action_sequence"],
        "atom_id_range": [min_atom, max_atom],
        "vocab_size_for_model": max_atom + ATOM_OFFSET + 1,
    }


def collate(batch):
    seqs, labels, ids = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = torch.full((len(seqs), int(lengths.max())), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, : len(seq)] = seq
    return padded, lengths, torch.tensor(labels, dtype=torch.long), list(ids)


def make_loader(examples: list[Example], batch_size: int, shuffle: bool, seed: int):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.utils.data.DataLoader(
        AtomOutcomeDataset(examples),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen,
        collate_fn=collate,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_outcome_model(model: nn.Module, examples: list[Example], batch_size: int, device: torch.device, seed: int) -> dict:
    loader = make_loader(examples, batch_size, False, seed)
    model.eval()
    losses, probs, labels = [], [], []
    with torch.no_grad():
        for seq, lengths, y, _ids in loader:
            logits = model(seq.to(device), lengths.to(device))
            loss = F.cross_entropy(logits, y.to(device), reduction="none")
            losses.append(loss.cpu().numpy())
            probs.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            labels.append(y.numpy())
    ce_nats = float(np.mean(np.concatenate(losses)))
    return {
        "ce_bits": ce_nats / math.log(2),
        "prob_success": np.concatenate(probs),
        "success": np.concatenate(labels).astype(bool),
    }


def train_outcome_seed(seed: int, train: list[Example], val: list[Example], test: list[Example], vocab_size: int, out_dir: Path, epochs: int, batch_size: int, device: torch.device) -> tuple[dict, list[dict]]:
    set_seed(seed)
    model = OutcomeGRU(vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    train_loader = make_loader(train, batch_size, True, seed)
    best_state = None
    best_val_ce = 1e9
    stale = 0
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for seq, lengths, y, _ids in train_loader:
            logits = model(seq.to(device), lengths.to(device))
            loss = F.cross_entropy(logits, y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        val_res = eval_outcome_model(model, val, batch_size, device, seed)
        logs.append({"seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), "val_ce_bits": val_res["ce_bits"]})
        if val_res["ce_bits"] < best_val_ce:
            best_val_ce = val_res["ce_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 10 and stale >= 7:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed, "architecture": "OutcomeGRU", "input_scope": "atom_sequence_only", "vocab_size": vocab_size}, out_dir / f"classifier_seed{seed}.pt")
    test_res = eval_outcome_model(model, test, batch_size, device, seed)
    test_res["seed"] = seed
    test_res["best_val_ce_bits"] = best_val_ce
    return test_res, logs


def entropy_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def auroc(labels_failure: np.ndarray, scores_failure: np.ndarray) -> float:
    labels = np.asarray(labels_failure).astype(bool)
    scores = np.asarray(scores_failure, dtype=np.float64)
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    cmp = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(cmp + 0.5 * ties)


def bootstrap_ci(labels_failure: np.ndarray, scores: np.ndarray, n_boot: int = 2000, seed: int = 20260424) -> list[float]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels_failure).astype(bool)
    scores = np.asarray(scores)
    pos_idx = np.where(labels)[0]
    neg_idx = np.where(~labels)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        vals.append(auroc(labels[idx], scores[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def count_models(train: list[Example], vocab_size: int, alpha: float = 1.0) -> dict:
    all_counts = np.full(vocab_size, alpha, dtype=np.float64)
    success_counts = np.full(vocab_size, alpha, dtype=np.float64)
    success_trans = np.full((vocab_size, vocab_size), alpha, dtype=np.float64)
    all_trans = np.full((vocab_size, vocab_size), alpha, dtype=np.float64)
    for e in train:
        seq = e.atom_sequence.astype(np.int64)
        np.add.at(all_counts, seq, 1)
        if e.success:
            np.add.at(success_counts, seq, 1)
            np.add.at(success_trans, (seq[:-1], seq[1:]), 1)
        np.add.at(all_trans, (seq[:-1], seq[1:]), 1)
    return {
        "all_prob": all_counts / all_counts.sum(),
        "success_trans_prob": success_trans / success_trans.sum(axis=1, keepdims=True),
        "all_trans_prob": all_trans / all_trans.sum(axis=1, keepdims=True),
    }


def detector_scores(train: list[Example], test: list[Example], vocab_size: int) -> dict:
    m = count_models(train, vocab_size)
    all_prob = m["all_prob"]
    success_trans = m["success_trans_prob"]
    all_trans = m["all_trans_prob"]
    out = {"FAIL-Detect": [], "FIPER": [], "v7-Ricci": []}
    for e in test:
        seq = e.atom_sequence.astype(np.int64)
        trans_nll_success = -np.log2(success_trans[seq[:-1], seq[1:]])
        trans_nll_all = -np.log2(all_trans[seq[:-1], seq[1:]])
        atom_rarity = -np.log2(all_prob[seq])
        curvature = np.abs(np.diff(trans_nll_all)) if len(trans_nll_all) > 1 else np.asarray([0.0])
        out["FAIL-Detect"].append(float(np.mean(trans_nll_success)))
        out["FIPER"].append(float(np.percentile(atom_rarity, 90)))
        out["v7-Ricci"].append(float(np.mean(curvature) + np.percentile(curvature, 90)))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def auroc_bound(I_bits: float, pi1: float, pi0: float) -> float:
    raw = 0.5 + 0.5 * math.sqrt((math.log(2) * max(0.0, I_bits)) / (2 * pi1 * pi0))
    return float(min(1.0, raw))


def decide_tier(detectors: list[dict], ub_lower: float, ub_hard: float, I_lower: float, H_y: float) -> str:
    if I_lower > H_y + 0.05:
        return "D"
    if any(d["auroc"] > ub_hard + 0.02 or d["ci_95"][0] > ub_hard for d in detectors):
        return "D"
    if all(d["ci_95"][1] <= ub_lower for d in detectors):
        return "A"
    if all(d["auroc"] <= ub_lower and d["ci_95"][1] <= ub_hard for d in detectors):
        return "A'"
    if all(d["ci_95"][1] <= ub_hard for d in detectors):
        return "B"
    return "D"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch_size", type=int, default=96)
    args = ap.parse_args()

    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    pool_a = load_examples(root, ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"])
    pool_b_raw = load_examples(root, ["poolB_fixed_gpu0", "poolB_fixed_gpu5"])
    pool_b, b_report = cap_pool_b_to_spec(pool_b_raw)
    pool_c = load_examples(root, ["poolC_fixed_gpu1", "poolC_fixed_gpu6"])
    out = results / "E3" / "layer_A_day3"
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_inputs(results, pool_a, pool_b_raw, pool_b, pool_c, b_report)
    write_json(out / "observable_scope_check.json", {
        "tier_scope_detectors": {
            "FAIL-Detect": "atom_sequence",
            "FIPER": "atom_sequence",
            "v7-Ricci": "atom_sequence",
        },
        "lower_bound_model_scope": "atom_sequence",
        "passed": True,
        "input_audit": audit,
    })

    labels_success = np.asarray([e.success for e in pool_a], dtype=bool)
    labels_failure = ~labels_success
    pi1 = float(np.mean(labels_success))
    pi0 = 1.0 - pi1
    H_y = entropy_binary(pi1)
    write_json(out / "pi_estimates.json", {"pi_1_success": pi1, "pi_0_failure": pi0, "pool": "Pool A locked"})
    write_json(out / "H_Y_hard_cap.json", {"value": H_y, "unit": "bits_total", "definition": "binary entropy of Pool A success rate"})

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_rows, logs = [], []
    for seed in SEEDS:
        row, log = train_outcome_seed(seed, pool_b, pool_c, pool_a, int(audit["vocab_size_for_model"]), out / "lower_model", args.epochs, args.batch_size, device)
        seed_rows.append({k: v for k, v in row.items() if k not in {"prob_success", "success"}})
        logs.extend(log)
    with (out / "lower_model" / "training_logs.jsonl").open("w", encoding="utf-8") as f:
        for row in logs:
            f.write(json.dumps(row) + "\n")
    write_json(out / "lower_model" / "ce_eval_per_seed.json", seed_rows)

    ce_mean = float(np.mean([r["ce_bits"] for r in seed_rows]))
    I_lower_ce = float(max(0.0, H_y - ce_mean))
    I_lower = I_lower_ce
    write_json(out / "I_lower_CE.json", {"value": I_lower_ce, "unit": "bits_total", "H_Y_bits": H_y, "CE_eval_bits_mean": ce_mean, "CE_eval_per_seed": seed_rows})
    write_json(out / "I_lower_final.json", {"value": I_lower, "unit": "bits_total", "source": "CE_lower_bound", "optional_infonce_included": False})

    ub_lower = auroc_bound(I_lower, pi1, pi0)
    ub_hard = auroc_bound(H_y, pi1, pi0)
    write_json(out / "UB_lower.json", {"value": ub_lower, "unit": "AUROC", "source_I_bits": I_lower, "interpretation": "lower-envelope, not a theorem upper bound"})
    write_json(out / "UB_hard.json", {"value": ub_hard, "unit": "AUROC", "source_I_bits": H_y, "interpretation": "theorem-facing hard cap clipped to 1"})

    scores = detector_scores(pool_b + pool_c, pool_a, int(audit["vocab_size_for_model"]) - ATOM_OFFSET)
    detector_rows = []
    direction_audits = []
    for name, score in scores.items():
        auc_raw = auroc(labels_failure, score)
        auc_flipped = auroc(labels_failure, -score)
        row = {
            "detector_name": name,
            "observable_scope": "atom_sequence",
            "auroc": auc_raw,
            "ci_95": bootstrap_ci(labels_failure, score),
            "auroc_if_score_negated": auc_flipped,
            "positive_label": "failure",
            "score_file": f"{name}_scores_pool_A.npy",
        }
        if auc_raw < 0.5 and auc_flipped > 0.5:
            row["direction_warning"] = "raw score is anti-correlated with failure on Pool A; report the raw pre-registered direction, and treat the negated score only as a direction diagnostic"
        direction_audits.append(
            {
                "detector_name": name,
                "raw_auc_failure_positive": auc_raw,
                "negated_auc_failure_positive": auc_flipped,
                "score_mean_success": float(np.mean(score[labels_success])),
                "score_mean_failure": float(np.mean(score[labels_failure])),
                "interpretation": (
                    "score direction appears reversed for failure risk"
                    if auc_raw < 0.5 and auc_flipped > 0.5
                    else "raw score direction is aligned or uninformative"
                ),
            }
        )
        np.save(out / row["score_file"], score)
        detector_rows.append(row)
    write_json(out / "detectors_AUROC_day3.json", detector_rows)
    write_json(out / "detector_direction_audit.json", direction_audits)

    audit_weak = bool(ub_hard >= 0.98)
    tier = decide_tier(detector_rows, ub_lower, ub_hard, I_lower, H_y)
    write_json(
        out / "tier_A_day3.json",
        {
            "experiment": "E3.A",
            "layer_A_provisional_tier": tier,
            "audit_weak": audit_weak,
            "hard_cap_violation": tier == "D",
            "I_lower_bits": I_lower,
            "H_Y_bits": H_y,
            "UB_lower": ub_lower,
            "UB_hard": ub_hard,
            "detectors": detector_rows,
            "pool_usage": {"train_lower_model": "Pool B spec quota", "tune_lower_model": "Pool C", "eval": "Pool A locked", "detector_fit": "Pool B spec quota + Pool C"},
            "unit": "AUROC / bits_total",
            "llr_log_base": "log2",
            "alert_user": tier == "D",
        },
    )
    print(json.dumps({"ok": True, "tier": tier, "audit_weak": audit_weak, "I_lower": I_lower, "H_Y": H_y, "UB_lower": ub_lower, "UB_hard": ub_hard, "detectors": detector_rows}, indent=2))


if __name__ == "__main__":
    main()
