from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    input_dirs: list[str]
    output_dir: str
    latent_dim: int = 1024
    batch_size: int = 1024
    epochs: int = 8
    lr: float = 3e-4
    l1_weight: float = 1e-4
    max_points: int = 250000
    sample_per_rollout: int = 128
    seed: int = 7


class AtomSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.relu(self.encoder(x))
        recon = self.decoder(z)
        return recon, z


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _collect_points(cfg: TrainConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    chunks: list[np.ndarray] = []
    total = 0
    for raw_dir in cfg.input_dirs:
        for npz_path in sorted(Path(raw_dir).glob("*.npz")):
            with np.load(npz_path, allow_pickle=True) as data:
                feats = np.asarray(data["observation_features"], dtype=np.float32)
            if feats.ndim != 2 or feats.shape[0] == 0:
                continue
            take = min(cfg.sample_per_rollout, feats.shape[0], max(1, cfg.max_points - total))
            if take <= 0:
                break
            idx = rng.choice(feats.shape[0], size=take, replace=False)
            chunks.append(feats[idx])
            total += take
            if total >= cfg.max_points:
                break
        if total >= cfg.max_points:
            break
    if not chunks:
        raise RuntimeError("No observation_features found for SAE training.")
    return np.concatenate(chunks, axis=0)


def _active_stats(latents: torch.Tensor) -> dict[str, float]:
    active = (latents > 0).float()
    return {
        "mean_active_fraction": float(active.mean().item()),
        "mean_l1": float(latents.abs().mean().item()),
        "mean_max_activation": float(latents.max(dim=1).values.mean().item()),
    }


def train(cfg: TrainConfig) -> dict:
    _set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    points = _collect_points(cfg)
    input_dim = int(points.shape[1])
    mean = points.mean(axis=0, keepdims=True)
    std = points.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    points_norm = (points - mean) / std

    dataset = TensorDataset(torch.from_numpy(points_norm.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AtomSAE(input_dim=input_dim, latent_dim=cfg.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    metrics: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_l1 = 0.0
        batches = 0
        for (batch,) in loader:
            batch = batch.to(device)
            recon, z = model(batch)
            recon_loss = torch.mean((recon - batch) ** 2)
            sparse_loss = z.abs().mean()
            loss = recon_loss + cfg.l1_weight * sparse_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            epoch_recon += float(recon_loss.item())
            epoch_l1 += float(sparse_loss.item())
            batches += 1
        metrics.append(
            {
                "epoch": epoch + 1,
                "loss": epoch_loss / max(1, batches),
                "recon_loss": epoch_recon / max(1, batches),
                "sparse_l1": epoch_l1 / max(1, batches),
            }
        )

    model.eval()
    with torch.no_grad():
        sample = torch.from_numpy(points_norm[: min(len(points_norm), 4096)]).to(device)
        _, latents = model(sample)
        stats = _active_stats(latents)
        top_atoms = latents.argmax(dim=1).cpu().numpy().astype(np.int32)
        atom_hist = np.bincount(top_atoms, minlength=cfg.latent_dim)
        used_atoms = int((atom_hist > 0).sum())
        probs = atom_hist[atom_hist > 0] / max(1, atom_hist.sum())
        entropy = float(-(probs * np.log2(probs)).sum()) if len(probs) else 0.0

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "latent_dim": cfg.latent_dim,
            "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32),
            "train_config": asdict(cfg),
        },
        output_dir / "sae_state.pt",
    )

    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    summary = {
        "input_dim": input_dim,
        "latent_dim": cfg.latent_dim,
        "points_used": int(points.shape[0]),
        "device": str(device),
        "used_atoms_sampled": used_atoms,
        "atom_usage_entropy_bits": entropy,
        "sample_stats": stats,
        "final_epoch": metrics[-1] if metrics else {},
    }
    (output_dir / "sae_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple atom SAE on rollout observation features.")
    parser.add_argument("--input_dir", action="append", required=True, help="Input raw rollout directory; repeatable.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--latent_dim", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--l1_weight", type=float, default=1e-4)
    parser.add_argument("--max_points", type=int, default=250000)
    parser.add_argument("--sample_per_rollout", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = TrainConfig(
        input_dirs=args.input_dir,
        output_dir=args.output_dir,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        l1_weight=args.l1_weight,
        max_points=args.max_points,
        sample_per_rollout=args.sample_per_rollout,
        seed=args.seed,
    )
    summary = train(cfg)
    print(json.dumps({"ok": True, "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
