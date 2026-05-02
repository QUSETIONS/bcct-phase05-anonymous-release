from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_atom_sae import AtomSAE


def _load_model(state_path: Path) -> tuple[AtomSAE, np.ndarray, np.ndarray, torch.device]:
    checkpoint = torch.load(state_path, map_location="cpu")
    model = AtomSAE(input_dim=int(checkpoint["input_dim"]), latent_dim=int(checkpoint["latent_dim"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    return model, mean, std, device


def _write_npz(out_path: Path, payload: dict) -> None:
    normalized = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray):
            normalized[key] = value
        else:
            normalized[key] = np.asarray(value)
    np.savez_compressed(out_path, **normalized)


def _convert_one(model: AtomSAE, mean: np.ndarray, std: np.ndarray, device: torch.device, src: Path, dst: Path) -> dict:
    with np.load(src, allow_pickle=True) as data:
        payload = {key: data[key] for key in data.files}

    feats = np.asarray(payload["observation_features"], dtype=np.float32)
    feats_norm = (feats - mean) / std
    with torch.no_grad():
        tensor = torch.from_numpy(feats_norm.astype(np.float32)).to(device)
        z = torch.relu(model.encoder(tensor))
        atom_sequence = z.argmax(dim=1).cpu().numpy().astype(np.int32)

    payload["atom_sequence"] = atom_sequence
    payload["atom_vocab_size"] = np.int32(model.encoder.out_features)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _write_npz(dst, payload)
    return {
        "src": str(src),
        "dst": str(dst),
        "length": int(atom_sequence.shape[0]),
        "unique_atoms": int(np.unique(atom_sequence).shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize atom_sequence into rollout npz files.")
    parser.add_argument("--sae_state", required=True)
    parser.add_argument("--input_dir", action="append", required=True, help="Input raw rollout dir; repeatable.")
    parser.add_argument("--output_root", required=True, help="Output root dir; each input dir basename becomes subdir.")
    args = parser.parse_args()

    state_path = Path(args.sae_state).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    model, mean, std, device = _load_model(state_path)

    summary: dict[str, dict] = {}
    for raw_dir_str in args.input_dir:
        raw_dir = Path(raw_dir_str).expanduser().resolve()
        out_dir = output_root / raw_dir.name
        converted = 0
        sampled: list[dict] = []
        for idx, src in enumerate(sorted(raw_dir.glob("*.npz"))):
            report = _convert_one(model, mean, std, device, src, out_dir / src.name)
            converted += 1
            if idx < 3:
                sampled.append(report)
        summary[raw_dir.name] = {
            "input_dir": str(raw_dir),
            "output_dir": str(out_dir),
            "converted_files": converted,
            "sample_reports": sampled,
        }

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "materialize_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output_root": str(output_root), "dirs": list(summary)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
