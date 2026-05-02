#!/usr/bin/env python3
"""Strict E1.1 atom-sequence CE/InfoNCE-equivalent estimator.

This mirrors the official E1.1 estimator, but uses atom_sequence rather than
action_sequence so the measured object matches the paper notation
I_q(tau; A_1:T), where A_t is the atomized internal state.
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
N_TASKS = 10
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


class AtomDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[Example]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        e = self.rows[idx]
        return torch.tensor(e.atom_sequence.astype(np.int64) + ATOM_OFFSET, dtype=torch.long), int(e.task_id), e.rollout_id


class AtomTaskDecoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 96, hidden_dim: int = 160):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + ATOM_OFFSET, emb_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, N_TASKS),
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
    rows = []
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


def cap_pool_b_to_spec(rows: list[Example]) -> tuple[list[Example], dict]:
    selected = []
    report = {}
    for task in range(N_TASKS):
        task_rows = sorted([e for e in rows if e.task_id == task], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        succ = [e for e in task_rows if e.success]
        fail = [e for e in task_rows if not e.success]
        if len(succ) < 200 or len(fail) < 60:
            raise RuntimeError(f"Pool B quota shortfall task {task}: success={len(succ)}, failure={len(fail)}")
        selected.extend(succ[:200])
        selected.extend(fail[:60])
        report[str(task)] = {"available_success": len(succ), "available_failure": len(fail), "used_success": 200, "used_failure": 60}
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path)), report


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


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def audit_inputs(results_root: Path, pool_a: list[Example], pool_b_raw: list[Example], pool_b: list[Example], pool_c: list[Example], b_report: dict) -> dict:
    lock = verify_final_lock(results_root)
    sets = {"A": {e.rollout_id for e in pool_a}, "B_raw": {e.rollout_id for e in pool_b_raw}, "B_used": {e.rollout_id for e in pool_b}, "C": {e.rollout_id for e in pool_c}}
    overlaps = {f"{x}_intersect_{y}": sorted(sets[x] & sets[y])[:5] for x, y in [("A", "B_raw"), ("A", "B_used"), ("A", "C"), ("B_raw", "C"), ("B_used", "C")]}
    if any(overlaps.values()):
        raise RuntimeError(f"Cross-pool overlap detected: {overlaps}")
    max_atom = max(int(e.atom_sequence.max()) for e in pool_a + pool_b + pool_c)
    min_atom = min(int(e.atom_sequence.min()) for e in pool_a + pool_b + pool_c)
    return {
        "pool_lock_final_verified": True,
        "pool_count": lock.get("pool_count"),
        "anti_leakage_rollout_id_overlap": overlaps,
        "manifest_hashes": {
            "A": sha256_lines([f"{e.source_pool}\t{e.rollout_id}\t{e.task_id}\t{int(e.success)}" for e in pool_a]),
            "B_used_spec_quota": sha256_lines([f"{e.source_pool}\t{e.rollout_id}\t{e.task_id}\t{int(e.success)}" for e in pool_b]),
            "C": sha256_lines([f"{e.source_pool}\t{e.rollout_id}\t{e.task_id}\t{int(e.success)}" for e in pool_c]),
        },
        "pool_counts": {"A": len(pool_a), "B_raw_available": len(pool_b_raw), "B_used_spec_quota": len(pool_b), "C": len(pool_c)},
        "pool_B_cap_report": b_report,
        "input_scope": "atom_sequence_only",
        "target_quantity": "I_q(tau; A_1:T) where A_t is the atomized internal state",
        "forbidden_inputs_not_loaded": ["task_name", "policy_prompt", "observation_features", "action_sequence"],
        "atom_id_range": [min_atom, max_atom],
        "vocab_size_for_model": max_atom + ATOM_OFFSET + 1,
    }


def collate(batch):
    seqs, tasks, ids = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = torch.full((len(seqs), int(lengths.max())), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, : len(seq)] = seq
    return padded, lengths, torch.tensor(tasks, dtype=torch.long), list(ids)


def make_loader(rows: list[Example], batch_size: int, shuffle: bool, seed: int):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.utils.data.DataLoader(
        AtomDataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen,
        collate_fn=collate,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, rows: list[Example], batch_size: int, device: torch.device, seed: int) -> dict:
    loader = make_loader(rows, batch_size, False, seed)
    model.eval()
    losses, preds, labels = [], [], []
    with torch.no_grad():
        for seq, lengths, y, _ids in loader:
            logits = model(seq.to(device), lengths.to(device))
            loss = F.cross_entropy(logits, y.to(device), reduction="none")
            losses.append(loss.cpu().numpy())
            preds.append(logits.argmax(-1).cpu().numpy())
            labels.append(y.numpy())
    loss_arr = np.concatenate(losses) / math.log(2)
    pred = np.concatenate(preds)
    label = np.concatenate(labels)
    ce_task = []
    acc_task = []
    for task in range(N_TASKS):
        m = label == task
        ce_task.append(float(np.mean(loss_arr[m])))
        acc_task.append(float(np.mean(pred[m] == task)))
    ce_bits = float(np.mean(ce_task))
    return {
        "ce_bits_task_uniform": ce_bits,
        "ce_bits_sample_mean": float(np.mean(loss_arr)),
        "ce_bits_per_task": ce_task,
        "accuracy_task_uniform": float(np.mean(acc_task)),
        "accuracy_sample_mean": float(np.mean(pred == label)),
        "accuracy_per_task": acc_task,
        "mi_raw_bits": float(math.log2(N_TASKS) - ce_bits),
        "mi_lower_bits": float(max(0.0, math.log2(N_TASKS) - ce_bits)),
    }


def train_seed(seed: int, train: list[Example], val_rows: list[Example], test: list[Example], vocab_size: int, out_dir: Path, epochs: int, batch_size: int, device: torch.device) -> tuple[dict, list[dict]]:
    set_seed(seed)
    model = AtomTaskDecoder(vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    train_loader = make_loader(train, batch_size, True, seed)
    best_state = None
    best_val_acc = -1.0
    stale = 0
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for seq, lengths, y, _ids in train_loader:
            loss = F.cross_entropy(model(seq.to(device), lengths.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        val_eval = evaluate(model, val_rows, batch_size, device, seed)
        logs.append({"seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), "val_accuracy_task_uniform": val_eval["accuracy_task_uniform"]})
        if val_eval["accuracy_task_uniform"] > best_val_acc:
            best_val_acc = val_eval["accuracy_task_uniform"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 12 and stale >= 8:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed, "architecture": "AtomTaskDecoder", "input_scope": "atom_sequence_only", "vocab_size": vocab_size}, out_dir / f"critic_seed{seed}.pt")
    test_res = evaluate(model, test, batch_size, device, seed)
    test_res["seed"] = seed
    test_res["best_val_acc"] = best_val_acc
    return test_res, logs


def permute_task_labels(rows: list[Example], seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.asarray([e.task_id for e in rows], dtype=np.int64))
    return [Example(e.path, e.rollout_id, int(y), e.success, e.atom_sequence, e.source_pool) for e, y in zip(rows, labels)]


def tier(values: list[float], rows: list[dict]) -> tuple[str, float]:
    max_raw = max(max([r["mi_raw_bits"], r["mi_lower_bits"]]) for r in rows)
    if max_raw > math.log2(N_TASKS) + 0.05:
        return "D", float(max(values) - min(values))
    spread = float(max(values) - min(values))
    if spread < 0.15:
        return "A", spread
    if spread < 0.30:
        return "A'", spread
    if spread < 0.50:
        return "B", spread
    return "C", spread


def bootstrap_ci(values: list[float], seed: int = 20260425) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    arr = np.asarray(values)
    for _ in range(5000):
        vals.append(float(np.mean(rng.choice(arr, len(arr), replace=True))))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--null_epochs", type=int, default=18)
    ap.add_argument("--batch_size", type=int, default=96)
    args = ap.parse_args()
    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    out = results / "E1_atom"
    pool_a = load_examples(root, ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"])
    pool_b_raw = load_examples(root, ["poolB_fixed_gpu0", "poolB_fixed_gpu5"])
    pool_b, b_report = cap_pool_b_to_spec(pool_b_raw)
    pool_c = load_examples(root, ["poolC_fixed_gpu1", "poolC_fixed_gpu6"])
    audit = audit_inputs(results, pool_a, pool_b_raw, pool_b, pool_c, b_report)
    write_json(out / "input_audit.json", audit)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows, logs = [], []
    for seed in SEEDS:
        row, log = train_seed(seed, pool_b, pool_c, pool_a, int(audit["vocab_size_for_model"]), out / "infonce", args.epochs, args.batch_size, device)
        rows.append(row)
        logs.extend(log)
    with (out / "infonce" / "training_curves.jsonl").open("w", encoding="utf-8") as f:
        for row in logs:
            f.write(json.dumps(row) + "\n")
    vals = [r["mi_lower_bits"] for r in rows]
    ci = bootstrap_ci(vals)
    t, spread = tier(vals, rows)
    null_rows = []
    for seed in SEEDS:
        null_b = permute_task_labels(pool_b, seed + 10_000)
        null_c = permute_task_labels(pool_c, seed + 20_000)
        row, _ = train_seed(seed + 30_000, null_b, null_c, pool_a, int(audit["vocab_size_for_model"]), out / "null_infonce", args.null_epochs, args.batch_size, device)
        null_rows.append(row)
    null_raw_mean = float(np.mean([r["mi_raw_bits"] for r in null_rows]))
    null_acc_mean = float(np.mean([r["accuracy_task_uniform"] for r in null_rows]))
    null_passed = bool(null_raw_mean < 0.10 and null_acc_mean < 0.20)
    if not null_passed:
        t = "D"
    write_json(out / "infonce" / "tilde_C_ep_per_seed.json", rows)
    write_json(out / "null_baseline.json", {"rows": null_rows, "mean_mi_raw_bits_unclipped": null_raw_mean, "mean_accuracy_task_uniform": null_acc_mean, "passed": null_passed})
    summary = {
        "experiment": "E1_atom",
        "sub_experiment": "E1.1_atom_aligned",
        "quantity": "uniform_prior_MI_proxy",
        "symbol": "tilde_C_ep_atom",
        "formal_definition": "I_q(tau; A_1:T) at q=p_uniform, where A_t is atom_sequence",
        "estimator": "cross_entropy_InfoNCE_equivalent_atom_sequence_decoder",
        "value": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "CI_95": ci,
        "unit": "bits_per_episode",
        "theoretical_upper_bound": {"value": math.log2(N_TASKS), "unit": "bits_per_episode"},
        "pool_usage": {"train": "Pool B spec quota only", "tune": "Pool C", "eval": "Pool A locked"},
        "input_scope": "atom_sequence_only",
        "seeds": SEEDS,
    }
    write_json(out / "tilde_C_ep_summary.json", summary)
    write_json(out / "tier_decision.json", {"experiment": "E1_atom", "tier": t, "spread_bits": spread, "unit": "bits_per_episode", "pool_lock_verified": True, "null_baseline": {"mean_mi_raw_bits_unclipped": null_raw_mean, "mean_accuracy_task_uniform": null_acc_mean, "passed": null_passed}, "interpretation": "Atom-aligned replacement/check for E1 action-sequence proxy."})
    print(json.dumps({"ok": True, "tier": t, "value": summary["value"], "CI_95": ci, "spread": spread, "null_passed": null_passed, "null_raw_mean": null_raw_mean, "null_acc_mean": null_acc_mean}, indent=2))


if __name__ == "__main__":
    main()
