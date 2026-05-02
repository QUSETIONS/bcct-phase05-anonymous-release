from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def _sha256_lines(lines: list[str]) -> str:
    hasher = hashlib.sha256()
    for line in lines:
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _summarize_dir(pool_name: str, pool_dir: Path) -> tuple[dict, set[str]]:
    files = sorted(pool_dir.glob("*.npz"))
    rollout_ids: list[str] = []
    task_stats: dict[int, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0, "failure": 0})
    feat_dims: set[int] = set()
    action_dims: set[int] = set()
    has_atom_sequence = True

    for path in files:
        with np.load(path, allow_pickle=True) as data:
            rollout_id = str(data["rollout_id"]) if "rollout_id" in data.files else path.stem
            rollout_ids.append(rollout_id)
            task_id = int(data["task_id"])
            success = bool(data["success"])
            task_stats[task_id]["total"] += 1
            task_stats[task_id]["success" if success else "failure"] += 1
            if "observation_features" in data.files and data["observation_features"].ndim == 2:
                feat_dims.add(int(data["observation_features"].shape[-1]))
            if "action_sequence" in data.files and data["action_sequence"].ndim == 2:
                action_dims.add(int(data["action_sequence"].shape[-1]))
            if "atom_sequence" not in data.files:
                has_atom_sequence = False

    rollout_ids_sorted = sorted(rollout_ids)
    summary = {
        "pool_name": pool_name,
        "pool_dir": str(pool_dir),
        "file_count": len(files),
        "task_counts": {str(k): v for k, v in sorted(task_stats.items())},
        "rollout_id_sha256": _sha256_lines(rollout_ids_sorted),
        "feature_dims": sorted(feat_dims),
        "action_dims": sorted(action_dims),
        "has_atom_sequence": has_atom_sequence,
    }
    return summary, set(rollout_ids_sorted)


def _pool_family(pool_name: str) -> str:
    match = re.match(r"^[A-Za-z]+", pool_name)
    return match.group(0) if match else pool_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify a BCCT pool lock manifest.")
    parser.add_argument("--pool", action="append", required=True, help="POOL_NAME=POOL_DIR")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--lock_stage", default="raw", choices=["raw", "final"])
    args = parser.parse_args()

    pool_summaries: dict[str, dict] = {}
    pool_rollout_ids: dict[str, set[str]] = {}

    for item in args.pool:
        if "=" not in item:
            raise ValueError(f"Invalid --pool entry: {item}")
        pool_name, pool_dir_raw = item.split("=", 1)
        pool_dir = Path(pool_dir_raw).expanduser().resolve()
        if not pool_dir.is_dir():
            raise FileNotFoundError(f"Pool dir not found: {pool_dir}")
        summary, rollout_ids = _summarize_dir(pool_name, pool_dir)
        pool_summaries[pool_name] = summary
        pool_rollout_ids[pool_name] = rollout_ids

    pairwise_overlap_counts: dict[str, int] = {}
    same_family_overlap_counts: dict[str, int] = {}
    names = sorted(pool_rollout_ids)
    for idx, left in enumerate(names):
        for right in names[idx + 1 :]:
            overlap = pool_rollout_ids[left] & pool_rollout_ids[right]
            pair_key = f"{left}__{right}"
            pairwise_overlap_counts[pair_key] = len(overlap)
            if not overlap:
                continue
            if _pool_family(left) == _pool_family(right):
                # Sharded directories within the same logical pool can reuse rollout_id
                # because attempt indices are local to each shard.
                same_family_overlap_counts[pair_key] = len(overlap)
                continue
            if overlap:
                raise RuntimeError(f"Found {len(overlap)} overlapping rollout_ids between {left} and {right}")

    payload = {
        "lock_stage": args.lock_stage,
        "pool_count": len(pool_summaries),
        "pools": pool_summaries,
        "cross_family_rollout_ids_verified": True,
        "pairwise_overlap_counts": pairwise_overlap_counts,
        "same_family_overlap_counts_allowed": same_family_overlap_counts,
    }

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(output_path), "lock_stage": args.lock_stage}, ensure_ascii=False))


if __name__ == "__main__":
    main()
