from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor


ROOT = Path(os.environ.get("BCCT_WORKDIR", ".")).resolve()
BCCT_ROOT = Path(os.environ.get("BCCT_ROOT", str(ROOT)))
OPENVLA_ROOT = Path(os.environ.get("OPENVLA_ROOT", str(ROOT / "external" / "openvla-official")))
LIBERO_ROOT = Path(os.environ.get("BCCT_LIBERO_ROOT", str(ROOT / "external" / "LIBERO-official")))

sys.path.insert(0, str(OPENVLA_ROOT))
sys.path.insert(0, str(LIBERO_ROOT))

from libero.libero import benchmark
from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image, quat2axisangle
from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action, set_seed_everywhere
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


TASK_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
SELECTIVE_SCOUT_RATE_THRESHOLD = 0.35


@dataclass
class RawCaptureConfig:
    pretrained_checkpoint: str
    task_suite_name: str = "libero_spatial"
    output_dir: str = str(BCCT_ROOT / "results" / "day0_raw_official")
    pool_tag: str = "A"
    target_per_task: int = 50
    success_quota: int = 0
    failure_quota: int = 0
    max_attempts_per_task: int = 60
    task_limit: int = 0
    task_ids: tuple[int, ...] = ()
    hook_layer_index: int = 23
    env_img_res: int = 256
    resize_size: int = 224
    center_crop: bool = True
    num_steps_wait: int = 10
    max_steps_override: int = 0
    seed: int = 7
    local_log_dir: str = str(BCCT_ROOT / "logs")
    policy_version: str = "openvla/openvla-7b-finetuned-libero-spatial-officialmodel"
    quota_ref_dirs: tuple[str, ...] = ()


@dataclass
class ExistingTaskState:
    saved: int = 0
    successes: int = 0
    failures: int = 0
    max_attempt_idx: int = -1
    success_attempts: list[int] = field(default_factory=list)
    failure_attempts: list[int] = field(default_factory=list)


def _parse_task_ids(raw: str) -> tuple[int, ...]:
    raw = raw.strip()
    if not raw:
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _build_task_ids(cfg: RawCaptureConfig, task_suite) -> list[int]:
    if cfg.task_ids:
        task_ids = [task_id for task_id in cfg.task_ids if 0 <= task_id < task_suite.n_tasks]
    else:
        task_ids = list(range(task_suite.n_tasks))
    if cfg.task_limit > 0:
        task_ids = task_ids[: cfg.task_limit]
    return task_ids


def _scan_existing_rollouts(output_dir: str, pool_tag: str) -> dict[int, ExistingTaskState]:
    pattern = re.compile(rf"^{re.escape(pool_tag)}_task(?P<task>\d+)_attempt(?P<attempt>\d+)\.npz$")
    states: dict[int, ExistingTaskState] = {}
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return states

    for npz_path in sorted(out_dir.glob("*.npz")):
        match = pattern.match(npz_path.name)
        if not match:
            continue
        task_id = int(match.group("task"))
        attempt_idx = int(match.group("attempt"))
        state = states.setdefault(task_id, ExistingTaskState())
        state.saved += 1
        state.max_attempt_idx = max(state.max_attempt_idx, attempt_idx)
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                success = bool(data["success"])
        except Exception:
            success = False
        if success:
            state.successes += 1
            state.success_attempts.append(attempt_idx)
        else:
            state.failures += 1
            state.failure_attempts.append(attempt_idx)
    return states


def _merge_existing_states(state_maps: list[dict[int, ExistingTaskState]]) -> dict[int, ExistingTaskState]:
    merged: dict[int, ExistingTaskState] = {}
    for state_map in state_maps:
        for task_id, source in state_map.items():
            target = merged.setdefault(task_id, ExistingTaskState())
            target.saved += source.saved
            target.successes += source.successes
            target.failures += source.failures
            target.max_attempt_idx = max(target.max_attempt_idx, source.max_attempt_idx)
            target.success_attempts.extend(source.success_attempts)
            target.failure_attempts.extend(source.failure_attempts)
    return merged


def _rank_outcome_mods(state: ExistingTaskState, init_count: int, desired_success: bool) -> list[int]:
    if init_count <= 0:
        return []
    success_counts = {mod: 0 for mod in range(init_count)}
    failure_counts = {mod: 0 for mod in range(init_count)}
    for attempt in state.success_attempts:
        success_counts[attempt % init_count] += 1
    for attempt in state.failure_attempts:
        failure_counts[attempt % init_count] += 1

    rows: list[tuple[float, int, int, int]] = []
    for mod in range(init_count):
        successes = success_counts[mod]
        failures = failure_counts[mod]
        total = successes + failures
        if total == 0:
            continue
        desired_count = successes if desired_success else failures
        if desired_count == 0:
            continue
        rate = desired_count / total
        rows.append((rate, desired_count, total, mod))
    rows.sort(reverse=True)
    return [mod for _rate, _desired_count, _total, mod in rows]


def _advance_to_preferred_mod(attempt_idx: int, init_count: int, preferred_mods: list[int] | set[int]) -> int:
    if init_count <= 0 or not preferred_mods:
        return attempt_idx
    if not isinstance(preferred_mods, set):
        # Use the highest empirical hit-rate slot first. This is for quota-tail
        # collection where all non-desired outcomes are discarded.
        preferred_mods = {preferred_mods[0]}
    current_mod = attempt_idx % init_count
    best_delta = min((mod - current_mod) % init_count for mod in preferred_mods)
    return attempt_idx + best_delta


def _load_model_and_processor(cfg: RawCaptureConfig):
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    orig_from_pretrained = AutoModelForVision2Seq.from_pretrained

    def patched_from_pretrained(*args, **kwargs):
        kwargs["attn_implementation"] = "sdpa"
        return orig_from_pretrained(*args, **kwargs)

    AutoModelForVision2Seq.from_pretrained = patched_from_pretrained
    model = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    AutoModelForVision2Seq.from_pretrained = orig_from_pretrained

    model = model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    model.eval()

    stats_path = Path(cfg.pretrained_checkpoint) / "dataset_statistics.json"
    model.norm_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)
    return model, processor


def _resolve_hook_layer(model: torch.nn.Module, layer_index: int) -> tuple[int, str, int]:
    layers = model.language_model.model.layers
    resolved_index = layer_index if layer_index >= 0 else len(layers) + layer_index
    if not 0 <= resolved_index < len(layers):
        raise IndexError(f"Requested hook layer {layer_index} outside [0, {len(layers) - 1}]")
    layer_path = f"language_model.model.layers[{resolved_index}]"
    return resolved_index, layer_path, len(layers)


def _register_feature_hook(
    model: torch.nn.Module,
    resolved_index: int,
    state: dict[str, np.ndarray | torch.Tensor | None],
    *,
    buffer_on_device: bool = False,
):
    layers = model.language_model.model.layers

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        pooled = hidden.mean(dim=1).detach()[0]
        if buffer_on_device:
            pooled = pooled.to(dtype=torch.bfloat16).clone()
        else:
            pooled = pooled.float().cpu().numpy()
        state["latest"] = pooled

    handle = layers[resolved_index].register_forward_hook(hook)
    return handle


def _prepare_observation(obs, resize_size: int):
    img = get_libero_image(obs, resize_size)
    observation = {
        "full_image": img,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }
    return observation


def _build_prompt(task_description: str) -> str:
    return f"In: What action should the robot take to {task_description.lower()}?\nOut:"


def _pil_center_crop(image: Image.Image, crop_scale: float = 0.9) -> Image.Image:
    width, height = image.size
    scale = math.sqrt(crop_scale)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    left = max(0, (width - new_width) // 2)
    top = max(0, (height - new_height) // 2)
    return image.crop((left, top, left + new_width, top + new_height)).resize((width, height), Image.BICUBIC)


def _prepare_fast_pixel_values(
    image_array: np.ndarray,
    mean_tensors: list[torch.Tensor],
    std_tensors: list[torch.Tensor],
    device: torch.device,
    center_crop: bool,
) -> torch.Tensor:
    image = Image.fromarray(image_array).convert("RGB")
    if center_crop:
        image = _pil_center_crop(image)

    arr = np.asarray(image, dtype=np.uint8).copy()
    x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(2, 0, 1).div_(255.0)
    stacks = [(x - mean) / std for mean, std in zip(mean_tensors, std_tensors)]
    return torch.cat(stacks, dim=0).unsqueeze(0).to(dtype=torch.bfloat16)


def _get_action(
    model,
    observation,
    text_inputs_on_device: dict[str, torch.Tensor],
    mean_tensors: list[torch.Tensor],
    std_tensors: list[torch.Tensor],
    device: torch.device,
    center_crop: bool,
) -> np.ndarray:
    pixel_values = _prepare_fast_pixel_values(
        observation["full_image"],
        mean_tensors=mean_tensors,
        std_tensors=std_tensors,
        device=device,
        center_crop=center_crop,
    )
    inputs = {**text_inputs_on_device, "pixel_values": pixel_values}
    with torch.inference_mode():
        action = model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
    return np.asarray(action, dtype=np.float32)


def _process_action(action: np.ndarray) -> np.ndarray:
    action = normalize_gripper_action(action.copy(), binarize=True)
    action = invert_gripper_action(action)
    return action


def _rollout_id(pool_tag: str, task_id: int, attempt_idx: int) -> str:
    return f"{pool_tag}_task{task_id:02d}_attempt{attempt_idx:04d}"


def _log_attempt(task_id: int, attempt_idx: int, success: bool, should_save: bool, reason: str) -> None:
    print(
        "[attempt] "
        f"task={task_id} attempt={attempt_idx} "
        f"success={int(success)} save={int(should_save)} reason={reason}",
        flush=True,
    )


def _estimate_desired_rate(successes: int, failures: int, desired_success: bool) -> float:
    total = successes + failures
    if total <= 0:
        return 0.5
    desired = successes if desired_success else failures
    return desired / total


def _empty_arrays(max_steps: int, action_dim: int, feature_dim: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((0, action_dim), dtype=np.float32),
        np.zeros((0, feature_dim), dtype=np.float32),
    )


def _run_single_rollout(
    *,
    env,
    initial_state,
    model,
    text_inputs_on_device: dict[str, torch.Tensor],
    mean_tensors: list[torch.Tensor],
    std_tensors: list[torch.Tensor],
    device: torch.device,
    center_crop: bool,
    resize_size: int,
    num_steps_wait: int,
    max_steps: int,
    resolved_hook_index: int,
    feature_dim: int,
    capture: bool,
    buffer_features_on_device: bool = False,
) -> tuple[bool, str, int, np.ndarray, np.ndarray]:
    env.reset()
    obs = env.set_init_state(initial_state)
    hook_state = {"latest": None}
    hook_handle = (
        _register_feature_hook(
            model,
            resolved_hook_index,
            hook_state,
            buffer_on_device=buffer_features_on_device,
        )
        if capture
        else None
    )

    success = False
    error_message = ""
    horizon_T = 0
    action_sequence: list[np.ndarray] | None = [] if capture else None
    observation_features: list[np.ndarray | torch.Tensor] | None = [] if capture else None

    try:
        for step in range(max_steps + num_steps_wait):
            if step < num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action("openvla"))
                continue

            observation = _prepare_observation(obs, resize_size)
            action = _get_action(
                model,
                observation,
                text_inputs_on_device=text_inputs_on_device,
                mean_tensors=mean_tensors,
                std_tensors=std_tensors,
                device=device,
                center_crop=center_crop,
            )
            action = _process_action(action)
            obs, reward, done, info = env.step(action.tolist())

            if capture:
                action_sequence.append(action.astype(np.float32))
                latest = hook_state.get("latest")
                if latest is not None:
                    if isinstance(latest, torch.Tensor):
                        observation_features.append(latest)
                    else:
                        observation_features.append(np.asarray(latest, dtype=np.float32))

            horizon_T += 1
            if done:
                success = True
                break
    except Exception as exc:
        error_message = str(exc)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    if not capture:
        empty_actions, empty_features = _empty_arrays(max_steps=max_steps, action_dim=7, feature_dim=feature_dim)
        return success, error_message, horizon_T, empty_actions, empty_features

    if action_sequence:
        action_array = np.stack(action_sequence, axis=0).astype(np.float32)
    else:
        action_array = np.zeros((0, 7), dtype=np.float32)
    if observation_features:
        if isinstance(observation_features[0], torch.Tensor):
            feature_array = torch.stack(observation_features, dim=0).float().cpu().numpy()
        else:
            feature_array = np.stack(observation_features, axis=0).astype(np.float32)
    else:
        feature_array = np.zeros((0, feature_dim), dtype=np.float32)
    return success, error_message, horizon_T, action_array, feature_array


def run_collection(cfg: RawCaptureConfig) -> dict:
    set_seed_everywhere(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.local_log_dir, exist_ok=True)

    model, processor = _load_model_and_processor(cfg)
    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task_ids = _build_task_ids(cfg, task_suite)
    existing_states = _scan_existing_rollouts(cfg.output_dir, cfg.pool_tag)
    quota_state_maps = [_scan_existing_rollouts(cfg.output_dir, cfg.pool_tag)]
    for ref_dir in cfg.quota_ref_dirs:
        if str(Path(ref_dir)) != str(Path(cfg.output_dir)):
            quota_state_maps.append(_scan_existing_rollouts(ref_dir, cfg.pool_tag))
    quota_states = _merge_existing_states(quota_state_maps)
    max_steps = cfg.max_steps_override if cfg.max_steps_override > 0 else TASK_MAX_STEPS[cfg.task_suite_name]
    device = next(model.parameters()).device
    resolved_hook_index, layer_path, layer_count = _resolve_hook_layer(model, cfg.hook_layer_index)
    feature_dim = int(model.language_model.config.hidden_size)
    image_processor = processor.image_processor
    mean_tensors = [torch.tensor(mean, device=device, dtype=torch.float32).view(3, 1, 1) for mean in image_processor.means]
    std_tensors = [torch.tensor(std, device=device, dtype=torch.float32).view(3, 1, 1) for std in image_processor.stds]

    summary = {
        "pool_tag": cfg.pool_tag,
        "task_suite_name": cfg.task_suite_name,
        "task_limit": len(task_ids),
        "task_ids": task_ids,
        "target_per_task": cfg.target_per_task,
        "success_quota": cfg.success_quota,
        "failure_quota": cfg.failure_quota,
        "max_attempts_per_task": cfg.max_attempts_per_task,
        "resume_enabled": True,
        "rollouts_saved": 0,
        "successes": 0,
        "failures": 0,
        "tasks": [],
    }

    for task_id in tqdm.tqdm(task_ids):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, "openvla", resolution=cfg.env_img_res)
        prompt = _build_prompt(task_description)
        text_inputs = processor.tokenizer(prompt, return_tensors="pt")
        text_inputs_on_device = {key: value.to(device) for key, value in text_inputs.items()}

        existing = existing_states.get(task_id, ExistingTaskState())
        quota_existing = quota_states.get(task_id, ExistingTaskState())
        task_saved = existing.saved
        task_successes = quota_existing.successes
        task_failures = quota_existing.failures
        attempt_idx = max(existing.max_attempt_idx, quota_existing.max_attempt_idx) + 1
        init_count = len(initial_states)
        ranked_success_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=True)
        ranked_failure_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=False)

        while attempt_idx < cfg.max_attempts_per_task:
            if cfg.success_quota > 0 or cfg.failure_quota > 0:
                if task_successes >= cfg.success_quota and task_failures >= cfg.failure_quota:
                    break
            elif task_saved >= cfg.target_per_task:
                break

            selective_success_only = (
                cfg.success_quota > 0
                and task_successes < cfg.success_quota
                and cfg.failure_quota > 0
                and task_failures >= cfg.failure_quota
            )
            selective_failure_only = (
                cfg.failure_quota > 0
                and task_failures < cfg.failure_quota
                and cfg.success_quota > 0
                and task_successes >= cfg.success_quota
            )
            if selective_success_only:
                attempt_idx = _advance_to_preferred_mod(attempt_idx, init_count, ranked_success_mods)
            elif selective_failure_only:
                attempt_idx = _advance_to_preferred_mod(attempt_idx, init_count, ranked_failure_mods)
            if attempt_idx >= cfg.max_attempts_per_task:
                break

            # attempt_idx may have been advanced to a preferred init-state bucket.
            # Resolve the state after that jump so selective tail sampling is real.
            initial_state = initial_states[attempt_idx % len(initial_states)]
            scout_desired_success: bool | None = None
            if selective_success_only:
                desired_rate = _estimate_desired_rate(task_successes, task_failures, desired_success=True)
                if desired_rate <= SELECTIVE_SCOUT_RATE_THRESHOLD and not ranked_success_mods:
                    scout_desired_success = True
            elif selective_failure_only:
                desired_rate = _estimate_desired_rate(task_successes, task_failures, desired_success=False)
                if desired_rate <= SELECTIVE_SCOUT_RATE_THRESHOLD and not ranked_failure_mods:
                    scout_desired_success = False

            if scout_desired_success is not None:
                scout_success, _scout_error, _scout_horizon_T, _scout_actions, _scout_features = _run_single_rollout(
                    env=env,
                    initial_state=initial_state,
                    model=model,
                    text_inputs_on_device=text_inputs_on_device,
                    mean_tensors=mean_tensors,
                    std_tensors=std_tensors,
                    device=device,
                    center_crop=cfg.center_crop,
                    resize_size=cfg.resize_size,
                    num_steps_wait=cfg.num_steps_wait,
                    max_steps=max_steps,
                    resolved_hook_index=resolved_hook_index,
                    feature_dim=feature_dim,
                    capture=False,
                )
                if scout_success != scout_desired_success:
                    _log_attempt(task_id, attempt_idx, scout_success, False, "scout_reject")
                    attempt_idx += 1
                    continue

            success, error_message, horizon_T, action_sequence, observation_features = _run_single_rollout(
                env=env,
                initial_state=initial_state,
                model=model,
                text_inputs_on_device=text_inputs_on_device,
                mean_tensors=mean_tensors,
                std_tensors=std_tensors,
                device=device,
                center_crop=cfg.center_crop,
                resize_size=cfg.resize_size,
                num_steps_wait=cfg.num_steps_wait,
                max_steps=max_steps,
                resolved_hook_index=resolved_hook_index,
                feature_dim=feature_dim,
                capture=True,
                buffer_features_on_device=(
                    selective_success_only or selective_failure_only or scout_desired_success is not None
                ),
            )

            should_save = True
            if cfg.success_quota > 0 or cfg.failure_quota > 0:
                if success and task_successes >= cfg.success_quota:
                    should_save = False
                if (not success) and task_failures >= cfg.failure_quota:
                    should_save = False
            reason = "save"
            if not should_save:
                reason = "success_quota_full" if success else "failure_quota_full"
            _log_attempt(task_id, attempt_idx, success, should_save, reason)

            if should_save:
                rollout_id = _rollout_id(cfg.pool_tag, task_id, attempt_idx)
                out_path = Path(cfg.output_dir) / f"{rollout_id}.npz"
                payload = {
                    "rollout_id": rollout_id,
                    "task_id": int(task_id),
                    "suite_task_id": int(task_id),
                    "canonical_task_key": task.name,
                    "canonical_task_name": task.language,
                    "task_name": task_description,
                    "policy_prompt": task_description,
                    "success": bool(success),
                    "horizon_T": int(horizon_T),
                    "action_sequence": np.stack(action_sequence, axis=0).astype(np.float32),
                    "observation_features": np.stack(observation_features, axis=0).astype(np.float32),
                    "policy_version": cfg.policy_version,
                    "seed": int(cfg.seed + attempt_idx),
                    "pool_tag": cfg.pool_tag,
                    "is_test_locked": bool(cfg.pool_tag == "A"),
                    "hook_layer_path": layer_path,
                    "hook_layer_count": int(layer_count),
                    "error_message": error_message,
                }
                np.savez_compressed(out_path, **payload)
                task_saved += 1
                summary["rollouts_saved"] += 1
                if success:
                    task_successes += 1
                    quota_existing.successes += 1
                    quota_existing.success_attempts.append(attempt_idx)
                    ranked_success_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=True)
                    summary["successes"] += 1
                else:
                    task_failures += 1
                    quota_existing.failures += 1
                    quota_existing.failure_attempts.append(attempt_idx)
                    ranked_failure_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=False)
                    summary["failures"] += 1
            else:
                if success:
                    quota_existing.success_attempts.append(attempt_idx)
                    ranked_success_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=True)
                    ranked_failure_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=False)
                else:
                    quota_existing.failure_attempts.append(attempt_idx)
                    ranked_success_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=True)
                    ranked_failure_mods = _rank_outcome_mods(quota_existing, init_count, desired_success=False)

            attempt_idx += 1

        summary["tasks"].append(
            {
                "task_id": task_id,
                "suite_task_id": task_id,
                "canonical_task_key": task.name,
                "canonical_task_name": task.language,
                "task_name": task_description,
                "existing_saved": existing.saved,
                "existing_successes": existing.successes,
                "existing_failures": existing.failures,
                "quota_existing_successes": quota_existing.successes,
                "quota_existing_failures": quota_existing.failures,
                "next_attempt_started_from": max(existing.max_attempt_idx, quota_existing.max_attempt_idx) + 1,
                "saved": task_saved,
                "successes": task_successes,
                "failures": task_failures,
                "attempts": attempt_idx,
            }
        )

    summary_path = Path(cfg.output_dir) / "capture_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> RawCaptureConfig:
    parser = argparse.ArgumentParser(description="Collect BCCT raw rollouts with the official OpenVLA model logic.")
    parser.add_argument("--pretrained_checkpoint", required=True)
    parser.add_argument("--task_suite_name", default="libero_spatial")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pool_tag", required=True)
    parser.add_argument("--target_per_task", type=int, default=50)
    parser.add_argument("--success_quota", type=int, default=0)
    parser.add_argument("--failure_quota", type=int, default=0)
    parser.add_argument("--max_attempts_per_task", type=int, default=60)
    parser.add_argument("--task_limit", type=int, default=0)
    parser.add_argument("--task_ids", default="")
    parser.add_argument("--hook_layer_index", type=int, default=23)
    parser.add_argument("--env_img_res", type=int, default=256)
    parser.add_argument("--resize_size", type=int, default=224)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--max_steps_override", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy_version", default="openvla/openvla-7b-finetuned-libero-spatial-officialmodel")
    parser.add_argument("--quota_ref_dir", action="append", default=[])
    args = parser.parse_args()

    return RawCaptureConfig(
        pretrained_checkpoint=args.pretrained_checkpoint,
        task_suite_name=args.task_suite_name,
        output_dir=args.output_dir,
        pool_tag=args.pool_tag,
        target_per_task=args.target_per_task,
        success_quota=args.success_quota,
        failure_quota=args.failure_quota,
        max_attempts_per_task=args.max_attempts_per_task,
        task_limit=args.task_limit,
        task_ids=_parse_task_ids(args.task_ids),
        hook_layer_index=args.hook_layer_index,
        env_img_res=args.env_img_res,
        resize_size=args.resize_size,
        num_steps_wait=args.num_steps_wait,
        max_steps_override=args.max_steps_override,
        seed=args.seed,
        policy_version=args.policy_version,
        quota_ref_dirs=tuple(args.quota_ref_dir),
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_collection(cfg)
