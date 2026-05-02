from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path


def build_capture_command(args: argparse.Namespace) -> list[str]:
    return [
        args.python_bin,
        args.capture_script,
        "--model_family", "openvla",
        "--pretrained_checkpoint", args.checkpoint,
        "--task_suite_name", args.task_suite_name,
        "--task_selection", args.task_selection,
        "--prompt_mode", args.prompt_mode,
        "--output_dir", str(args.output_dir),
        "--pool_tag", "BENCH",
        "--target_per_task", str(args.num_trials_per_task),
        "--task_limit", str(args.task_limit),
        "--max_attempts_per_task", str(args.num_trials_per_task),
        "--max_steps_override", str(args.max_steps_override),
        "--seed", str(args.seed),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run BCCT Day-0 rollout speed benchmark.")
    parser.add_argument("--python-bin", default="python3")
    parser.add_argument("--capture-script", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task-suite-name", default="libero_spatial")
    parser.add_argument("--task-selection", default="canonical_spatial_proxy")
    parser.add_argument("--prompt-mode", default="suite_language")
    parser.add_argument("--task-limit", type=int, default=10)
    parser.add_argument("--num-trials-per-task", type=int, default=1)
    parser.add_argument("--max-steps-override", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--projected-total-rollouts", type=int, default=6100)
    parser.add_argument("--day0-budget-hours", type=float, default=24.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    command = build_capture_command(args)
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    start = time.time()
    completed = subprocess.run(command, env=env, check=False)
    elapsed = time.time() - start
    total_rollouts = args.task_limit * args.num_trials_per_task
    sec_per_rollout = elapsed / max(total_rollouts, 1)
    projected_hours = sec_per_rollout * args.projected_total_rollouts / 3600.0

    benchmark = {
        "policy": args.checkpoint,
        "suite": args.task_suite_name,
        "measured_rollouts": total_rollouts,
        "measured_elapsed_sec": round(elapsed, 3),
        "measured_sec_per_rollout_mean": round(sec_per_rollout, 3),
        "measured_sec_per_rollout_std": None,
        "projected_day0_hours_6100_rollouts": round(projected_hours, 3),
        "exceeds_24h_single_day_budget": projected_hours > args.day0_budget_hours,
        "action": "extend_to_day_0a_0b" if projected_hours > args.day0_budget_hours else "stay_on_day_0",
        "task_limit": args.task_limit,
        "num_trials_per_task": args.num_trials_per_task,
        "max_steps_override": args.max_steps_override,
        "capture_exit_code": int(completed.returncode),
    }

    out_path = results_dir / "rollout_speed_benchmark.json"
    out_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    print(json.dumps(benchmark, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
