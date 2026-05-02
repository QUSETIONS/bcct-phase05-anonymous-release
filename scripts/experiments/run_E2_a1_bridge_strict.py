#!/usr/bin/env python3
"""Strict E2 (A1') bridging-gap test.

Goal:
    Test aggregate (A1') on locked Pool A:
        bar_g = P_ident(task-uniform) - P_succ(task-uniform)

Discipline:
    - Train decoder on Pool B spec quota only.
    - Tune / early-stop on Pool C only.
    - Final evaluation on locked Pool A only.
    - Decoder input is atom_sequence only.
    - Includes input audit and label-permutation null baseline.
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
    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        e = self.examples[idx]
        return torch.tensor(e.atom_sequence.astype(np.int64) + ATOM_OFFSET, dtype=torch.long), int(e.task_id), int(e.success), e.rollout_id


class AtomGRUDecoder(nn.Module):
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    for task in range(N_TASKS):
        rows = sorted([e for e in examples if e.task_id == task], key=lambda e: (e.source_pool, e.rollout_id, e.path))
        succ = [e for e in rows if e.success]
        fail = [e for e in rows if not e.success]
        if len(succ) < 200 or len(fail) < 60:
            raise RuntimeError(f"Pool B quota shortfall task {task}: success={len(succ)}, failure={len(fail)}")
        selected.extend(succ[:200])
        selected.extend(fail[:60])
        report[str(task)] = {"available_success": len(succ), "available_failure": len(fail), "used_success": 200, "used_failure": 60}
    return sorted(selected, key=lambda e: (e.source_pool, e.rollout_id, e.path)), report


def permute_task_labels(examples: list[Example], seed: int) -> list[Example]:
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.asarray([e.task_id for e in examples], dtype=np.int64))
    return [Example(e.path, e.rollout_id, int(y), e.success, e.atom_sequence, e.source_pool) for e, y in zip(examples, labels)]


def collate(batch):
    seqs, tasks, successes, ids = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max())
    padded = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, : len(seq)] = seq
    return padded, lengths, torch.tensor(tasks, dtype=torch.long), torch.tensor(successes, dtype=torch.bool), list(ids)


def make_loader(examples: list[Example], batch_size: int, shuffle: bool, seed: int):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.utils.data.DataLoader(
        AtomDataset(examples),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen,
        collate_fn=collate,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def manifest_hash(examples: list[Example]) -> str:
    h = hashlib.sha256()
    for e in sorted(examples, key=lambda x: (x.source_pool, x.rollout_id, x.path)):
        h.update(f"{e.source_pool}\t{e.rollout_id}\t{e.task_id}\t{int(e.success)}\t{Path(e.path).name}\n".encode())
    return h.hexdigest()


def verify_final_lock(results_root: Path) -> dict:
    lock_path = results_root / "pool_lock_final.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = {"A0", "A1", "A2", "B0", "B1", "C0", "C1"}
    actual = set(lock.get("pools", {}).keys())
    errors = []
    if lock.get("lock_stage") != "final":
        errors.append(f"lock_stage={lock.get('lock_stage')} != final")
    if lock.get("pool_count") != 7:
        errors.append(f"pool_count={lock.get('pool_count')} != 7")
    if actual != expected:
        errors.append(f"pool keys mismatch: {sorted(actual)}")
    for name, meta in lock.get("pools", {}).items():
        if meta.get("action_dims") != [7]:
            errors.append(f"{name} action_dims={meta.get('action_dims')} != [7]")
        if meta.get("has_atom_sequence") is not True:
            errors.append(f"{name} has_atom_sequence is not true")
        digest = meta.get("rollout_id_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            errors.append(f"{name} rollout_id_sha256 missing/malformed")
    if errors:
        raise RuntimeError("Final lock verification failed: " + "; ".join(errors))
    return {
        "lock_stage": lock.get("lock_stage"),
        "pool_count": lock.get("pool_count"),
        "pool_keys": sorted(actual),
        "pool_file_counts": {k: v.get("file_count") for k, v in lock.get("pools", {}).items()},
        "pool_rollout_hashes": {k: v.get("rollout_id_sha256") for k, v in lock.get("pools", {}).items()},
    }


def sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def summarize_loaded_pool(rows: list[Example]) -> dict:
    action_dims = sorted({int(e.atom_sequence.ndim) for e in rows})
    return {
        "file_count": len(rows),
        "rollout_id_sha256": sha256_lines(sorted([e.rollout_id for e in rows])),
        "atom_sequence_ndims": action_dims,
    }


def audit_inputs(results_root: Path, pool_a: list[Example], pool_b_raw: list[Example], pool_b: list[Example], pool_c: list[Example], b_report: dict) -> dict:
    lock = verify_final_lock(results_root)
    loaded_by_pool = {}
    for name, rows in {
        "A0": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu2"],
        "A1": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu3"],
        "A2": [e for e in pool_a if e.source_pool == "poolA_fixed_gpu7"],
        "B0": [e for e in pool_b_raw if e.source_pool == "poolB_fixed_gpu0"],
        "B1": [e for e in pool_b_raw if e.source_pool == "poolB_fixed_gpu5"],
        "C0": [e for e in pool_c if e.source_pool == "poolC_fixed_gpu1"],
        "C1": [e for e in pool_c if e.source_pool == "poolC_fixed_gpu6"],
    }.items():
        loaded_by_pool[name] = summarize_loaded_pool(rows)
        lock_meta = lock["pool_file_counts"].get(name), lock["pool_rollout_hashes"].get(name)
        if loaded_by_pool[name]["file_count"] != lock_meta[0] or loaded_by_pool[name]["rollout_id_sha256"] != lock_meta[1]:
            raise RuntimeError(f"Loaded pool {name} does not match final lock: loaded={loaded_by_pool[name]}, lock={lock_meta}")
    sets = {
        "A": {e.rollout_id for e in pool_a},
        "B_raw": {e.rollout_id for e in pool_b_raw},
        "B_used": {e.rollout_id for e in pool_b},
        "C": {e.rollout_id for e in pool_c},
    }
    overlaps = {
        "A_intersect_B_raw": sorted(sets["A"] & sets["B_raw"])[:5],
        "A_intersect_B_used": sorted(sets["A"] & sets["B_used"])[:5],
        "A_intersect_C": sorted(sets["A"] & sets["C"])[:5],
        "B_raw_intersect_C": sorted(sets["B_raw"] & sets["C"])[:5],
        "B_used_intersect_C": sorted(sets["B_used"] & sets["C"])[:5],
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Cross-pool rollout_id overlap detected: {overlaps}")

    def composite(rows: list[Example]):
        return {f"{e.source_pool}/{e.rollout_id}" for e in rows}

    duplicates = {
        "A_composite": len(pool_a) - len(composite(pool_a)),
        "B_raw_composite": len(pool_b_raw) - len(composite(pool_b_raw)),
        "B_used_composite": len(pool_b) - len(composite(pool_b)),
        "C_composite": len(pool_c) - len(composite(pool_c)),
    }
    if any(duplicates.values()):
        raise RuntimeError(f"Within-pool composite duplicate detected: {duplicates}")

    def task_counts(rows: list[Example]):
        out = {}
        for task in range(N_TASKS):
            xs = [e for e in rows if e.task_id == task]
            out[str(task)] = {"total": len(xs), "success": int(sum(e.success for e in xs)), "failure": int(sum(not e.success for e in xs))}
        return out

    max_atom = max(int(e.atom_sequence.max()) for e in pool_a + pool_b + pool_c)
    min_atom = min(int(e.atom_sequence.min()) for e in pool_a + pool_b + pool_c)
    return {
        "pool_lock_final_verified": lock,
        "loaded_pool_lock_match": loaded_by_pool,
        "anti_leakage_rollout_id_overlap": overlaps,
        "within_pool_duplicate_rollout_id_counts": duplicates,
        "manifest_hashes": {"A": manifest_hash(pool_a), "B_raw": manifest_hash(pool_b_raw), "B_used_spec_quota": manifest_hash(pool_b), "C": manifest_hash(pool_c)},
        "pool_counts": {"A": len(pool_a), "B_raw_available": len(pool_b_raw), "B_used_spec_quota": len(pool_b), "C": len(pool_c)},
        "task_counts": {"A": task_counts(pool_a), "B_used_spec_quota": task_counts(pool_b), "C": task_counts(pool_c)},
        "pool_B_quota_policy": "deterministic sorted source_pool/rollout_id/path cap to 200 success + 60 failure per task",
        "pool_B_cap_report": b_report,
        "input_scope": "atom_sequence_only",
        "forbidden_inputs_not_loaded": ["task_name", "policy_prompt", "observation_features", "action_sequence"],
        "atomizer_caveat": "E2 operates on atom_sequence produced by the Day0 SAE/atomizer fit before this E2 evaluation. The atomizer was unsupervised with respect to task labels and success labels, but its representation-building stage used the locked Day0 rollout feature corpus before downstream evaluation. Therefore E2 should be reported as a transductive atomized-trajectory bridge test, not as a purely held-out representation-learning test.",
        "atom_id_range": [min_atom, max_atom],
        "vocab_size_for_model": max_atom + ATOM_OFFSET + 1,
    }


def evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    preds, labels, successes, ids = [], [], [], []
    with torch.no_grad():
        for seq, lengths, task, success, rollout_ids in loader:
            logits = model(seq.to(device), lengths.to(device))
            preds.append(logits.argmax(-1).cpu().numpy())
            labels.append(task.numpy())
            successes.append(success.numpy())
            ids.extend(rollout_ids)
    pred = np.concatenate(preds)
    label = np.concatenate(labels)
    success = np.concatenate(successes).astype(bool)
    confusion = np.zeros((N_TASKS, N_TASKS), dtype=np.int64)
    for y, p in zip(label, pred):
        confusion[int(y), int(p)] += 1
    acc_task = []
    for task in range(N_TASKS):
        m = label == task
        acc_task.append(float(np.mean(pred[m] == task)))
    return {"pred": pred, "label": label, "success": success, "rollout_ids": ids, "confusion": confusion, "accuracy_task_uniform": float(np.mean(acc_task)), "accuracy_per_task": acc_task}


def train_seed(seed: int, train: list[Example], val: list[Example], test: list[Example], vocab_size: int, out_dir: Path, epochs: int, batch_size: int, device: torch.device) -> tuple[dict, list[dict]]:
    set_seed(seed)
    model = AtomGRUDecoder(vocab_size=vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    train_loader = make_loader(train, batch_size, True, seed)
    val_loader = make_loader(val, batch_size, False, seed)
    test_loader = make_loader(test, batch_size, False, seed)
    best_state = None
    best_val = -1.0
    stale = 0
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for seq, lengths, task, _success, _ids in train_loader:
            loss = F.cross_entropy(model(seq.to(device), lengths.to(device)), task.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        val_res = evaluate(model, val_loader, device)
        logs.append({"seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), "val_accuracy_task_uniform": val_res["accuracy_task_uniform"]})
        if val_res["accuracy_task_uniform"] > best_val:
            best_val = val_res["accuracy_task_uniform"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 12 and stale >= 8:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed, "architecture": "AtomGRUDecoder", "input_scope": "atom_sequence_only", "vocab_size": vocab_size}, out_dir / f"decoder_seed{seed}.pt")
    test_res = evaluate(model, test_loader, device)
    test_res["seed"] = seed
    test_res["best_val_accuracy_task_uniform"] = best_val
    return test_res, logs


def bootstrap_bar_g(label: np.ndarray, pred: np.ndarray, success: np.ndarray, n_boot: int = 3000, seed: int = 20260424) -> list[float]:
    rng = np.random.default_rng(seed)
    idx_by_task = [np.where(label == task)[0] for task in range(N_TASKS)]
    vals = []
    for _ in range(n_boot):
        ident = []
        succ = []
        for task, idx in enumerate(idx_by_task):
            b = rng.choice(idx, size=len(idx), replace=True)
            ident.append(float(np.mean(pred[b] == task)))
            succ.append(success[b])
        vals.append(float(np.mean(ident) - np.mean([float(np.mean(x)) for x in succ])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    def ranks(a):
        # Spearman must use average ranks for ties; P_ident is often near-ceiling,
        # so ordinal ranks can create a spurious negative correlation.
        a = np.asarray(a)
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=np.float64)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and a[order[j]] == a[order[i]]:
                j += 1
            r[order[i:j]] = (i + j - 1) / 2.0
            i = j
        return r
    rx, ry = ranks(np.asarray(x)), ranks(np.asarray(y))
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def decide_tier(bar_g: float, sp: float) -> str:
    if bar_g >= 0.05:
        return "A"
    if bar_g >= 0.0:
        return "A'"
    if bar_g >= -0.05:
        return "B"
    if bar_g >= -0.15 and sp >= 0:
        return "C"
    return "D"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--null_epochs", type=int, default=18)
    ap.add_argument("--batch_size", type=int, default=96)
    args = ap.parse_args()

    results = Path(args.results_root)
    root = results / "day0_atomized_full"
    pool_a = load_examples(root, ["poolA_fixed_gpu2", "poolA_fixed_gpu3", "poolA_fixed_gpu7"])
    pool_b_raw = load_examples(root, ["poolB_fixed_gpu0", "poolB_fixed_gpu5"])
    pool_b, b_report = cap_pool_b_to_spec(pool_b_raw)
    pool_c = load_examples(root, ["poolC_fixed_gpu1", "poolC_fixed_gpu6"])
    audit = audit_inputs(results, pool_a, pool_b_raw, pool_b, pool_c, b_report)
    out = results / "E2"
    write_json(out / "input_audit.json", audit)

    vocab_size = int(audit["vocab_size_for_model"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_results, logs = [], []
    for seed in SEEDS:
        res, seed_logs = train_seed(seed, pool_b, pool_c, pool_a, vocab_size, out / "decoder", args.epochs, args.batch_size, device)
        seed_results.append(res)
        logs.extend(seed_logs)
    with (out / "decoder" / "training_logs.jsonl").open("w", encoding="utf-8") as f:
        for row in logs:
            f.write(json.dumps(row) + "\n")

    labels = seed_results[0]["label"]
    success = seed_results[0]["success"]
    pred_stack = np.stack([r["pred"] for r in seed_results])
    final_pred = np.asarray([np.bincount(pred_stack[:, i], minlength=N_TASKS).argmax() for i in range(pred_stack.shape[1])])
    confusion = np.zeros((N_TASKS, N_TASKS), dtype=np.int64)
    for y, p in zip(labels, final_pred):
        confusion[int(y), int(p)] += 1
    np.save(out / "decoder" / "confusion_matrix_on_pool_A.npy", confusion)

    p_succ_task = np.zeros(N_TASKS, dtype=np.float64)
    p_ident_all = np.zeros(N_TASKS, dtype=np.float64)
    p_ident_succ = np.zeros(N_TASKS, dtype=np.float64)
    for task in range(N_TASKS):
        m = labels == task
        sm = m & success
        p_succ_task[task] = float(np.mean(success[m]))
        p_ident_all[task] = float(np.mean(final_pred[m] == task))
        p_ident_succ[task] = float(np.mean(final_pred[sm] == task)) if np.any(sm) else float("nan")
    p_succ_sample = float(np.mean(success))
    p_succ = float(np.mean(p_succ_task))
    p_ident = float(np.mean(p_ident_all))
    g_vec = p_ident_all - p_succ_task
    bar_g = p_ident - p_succ
    ci = bootstrap_bar_g(labels, final_pred, success)
    sp = spearman(p_succ_task, p_ident_all)
    g_min = float(np.nanmin(g_vec))
    g_5pct = float(np.nanpercentile(g_vec, 5))
    failure_asym = float(np.nanmax(np.abs(p_ident_succ - p_ident_all)))
    flags = {"taskwise_violation": bool(g_min < -0.10), "weak_rank_alignment": bool(sp < 0.3), "failure_asymmetry": bool(failure_asym > 0.15)}
    tier = decide_tier(bar_g, sp)

    null_rows = []
    for seed in SEEDS:
        null_b = permute_task_labels(pool_b, seed + 10_000)
        null_c = permute_task_labels(pool_c, seed + 20_000)
        null_res, _ = train_seed(seed + 30_000, null_b, null_c, pool_a, vocab_size, out / "null_decoder", args.null_epochs, args.batch_size, device)
        null_rows.append({"seed": seed, "P_ident_task_uniform": null_res["accuracy_task_uniform"], "best_val_accuracy_task_uniform": null_res["best_val_accuracy_task_uniform"]})
    null_mean = float(np.mean([r["P_ident_task_uniform"] for r in null_rows]))
    null_passed = bool(null_mean < 0.20)
    if not null_passed:
        tier = "D"

    np.save(out / "P_succ_per_task.npy", p_succ_task)
    np.save(out / "P_ident_all_per_task.npy", p_ident_all)
    np.save(out / "P_ident_succ_only_per_task.npy", p_ident_succ)
    np.save(out / "g_vector_taskwise.npy", g_vec)
    write_json(out / "P_succ_overall.json", {"P_succ": p_succ, "aggregation": "task_uniform", "P_succ_sample_weighted_secondary": p_succ_sample})
    write_json(out / "P_ident_overall.json", {"P_ident": p_ident, "aggregation": "task_uniform"})
    write_json(out / "bar_g_primary.json", {"bar_g": bar_g, "CI_95": ci})
    write_json(out / "g_statistics.json", {"g_min": g_min, "g_5pct": g_5pct, "g_vector": g_vec.tolist()})
    write_json(out / "spearman.json", {"spearman": sp})
    write_json(out / "robustness_flags.json", flags)
    write_json(out / "null_baseline.json", {"description": "Train/tune labels independently permuted in Pool B/C; Pool A evaluated with true labels.", "rows": null_rows, "mean_P_ident_task_uniform": null_mean, "chance_level": 0.10, "passed": null_passed})
    write_json(
        out / "tier_decision.json",
        {
            "experiment": "E2",
            "primary_metric": "bar_g",
            "primary_metric_definition": "task_uniform_P_ident - task_uniform_P_succ",
            "primary_metric_value": bar_g,
            "primary_metric_CI": ci,
            "tier": tier,
            "secondary": {"g_min": g_min, "g_5pct": g_5pct, "spearman": sp},
            "robustness_flags": flags,
            "unit": "probability",
            "alert_user": True,
            "pool_usage": {"train": "Pool B spec quota", "tune": "Pool C", "eval": "Pool A locked"},
            "pool_lock_verified": True,
            "input_scope": "atom_sequence_only",
            "atomizer_caveat": audit["atomizer_caveat"],
            "seeds": SEEDS,
            "decoder": "AtomGRUDecoder",
            "per_seed_pool_A_accuracy_task_uniform": [
                {"seed": r["seed"], "accuracy_task_uniform": r["accuracy_task_uniform"], "best_val_accuracy_task_uniform": r["best_val_accuracy_task_uniform"]}
                for r in seed_results
            ],
            "null_baseline": {"mean_P_ident_task_uniform": null_mean, "chance_level": 0.10, "passed": null_passed},
        },
    )
    print(json.dumps({"ok": True, "tier": tier, "bar_g": bar_g, "CI_95": ci, "P_succ_task_uniform": p_succ, "P_succ_sample_weighted_secondary": p_succ_sample, "P_ident": p_ident, "g_min": g_min, "spearman": sp, "null_mean_P_ident": null_mean, "null_passed": null_passed}, indent=2))


if __name__ == "__main__":
    main()
