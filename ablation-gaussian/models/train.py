#!/usr/bin/env python
"""Train the attention residual U-Net on SAD or Gaussian density grids (option B)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.dataset import SADDataset, sad_collate
from models.model import AttentionResUNetSADModel
from models.splits import (
    Membership,
    common_h5_keys,
    load_molecule_keys,
    membership_from_datasplits,
    membership_from_key_lists,
    membership_from_manifest,
    stratified_split_from_dataset,
    write_split_manifest,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_keys(path: str | None) -> list[str] | None:
    """Backward-compatible alias for :func:`models.splits.load_molecule_keys`."""
    return load_molecule_keys(path)


def stratified_split(dataset: SADDataset, train_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Formula-stratified split with a nonempty validation fallback."""
    return stratified_split_from_dataset(dataset, train_fraction, seed)


def compute_gradient_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 finite-difference mismatch of the three spatial gradients."""
    losses = []
    for dim in (-3, -2, -1):
        length = pred.size(dim)
        if length < 3:
            continue
        forward = pred.narrow(dim, 2, length - 2)
        backward = pred.narrow(dim, 0, length - 2)
        target_forward = target.narrow(dim, 2, length - 2)
        target_backward = target.narrow(dim, 0, length - 2)
        center_mask = mask.narrow(dim, 1, length - 2)
        # A derivative is valid only if its centre and both neighbours are physical voxels.
        valid_mask = center_mask * mask.narrow(dim, 0, length - 2) * mask.narrow(dim, 2, length - 2)
        mismatch = ((forward - backward) - (target_forward - target_backward)).abs() * 0.5
        losses.append((mismatch * valid_mask).sum() / valid_mask.sum().clamp(min=1))
    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def compute_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss_type: str = "mse",
    huber_loss_beta: float | None = None, grad_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pm, tm = pred * mask, target * mask
    n_voxels = mask.sum().clamp(min=1)
    if huber_loss_beta is not None:
        density_loss = F.smooth_l1_loss(pm, tm, beta=huber_loss_beta, reduction="sum") / n_voxels
    elif loss_type == "l1":
        density_loss = F.l1_loss(pm, tm, reduction="sum") / n_voxels
    else:
        density_loss = F.mse_loss(pm, tm, reduction="sum") / n_voxels
    gradient_loss = compute_gradient_loss(pred, target, mask) if grad_loss_weight > 0 else pred.new_zeros(())
    return density_loss + grad_loss_weight * gradient_loss, density_loss, gradient_loss


def normalize_valence(
    prediction: torch.Tensor, target: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor,
    residual: bool, valence_act: str = "softplus",
) -> torch.Tensor:
    """Enforce the target electron-count integral for each sample in a batch.

    ``reference`` is the per-sample reference density (rho_SAD or rho_G) used
    for the residual reconstruction, passed explicitly so the ablation never
    depends on a hardcoded input channel.
    """
    act_fn = F.relu if valence_act == "relu" else F.softplus
    normalized = prediction.clone()
    for index in range(prediction.size(0)):
        total_prediction = reference[index:index + 1] + prediction[index:index + 1] if residual else prediction[index:index + 1]
        total_target = reference[index:index + 1] + target[index:index + 1] if residual else target[index:index + 1]
        positive_prediction = act_fn(total_prediction)
        scale = (total_target * mask[index:index + 1]).sum() / (positive_prediction * mask[index:index + 1]).sum().clamp(min=1e-6)
        density = positive_prediction * scale
        normalized[index:index + 1] = density - reference[index:index + 1] if residual else density
    return normalized


def run_epoch(
    model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
    device: torch.device, scaler: torch.amp.GradScaler | None, args: argparse.Namespace,
) -> tuple[float, float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = total_density = total_gradient = total_mae = 0.0
    samples = 0
    amp_enabled = scaler is not None and scaler.is_enabled()
    for sad, target, mask, _, _, _, _, composition, reference in loader:
        sad = sad.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        composition = composition.to(device, non_blocking=True)
        reference = reference.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            prediction = model(sad, composition)
            if args.norm_valence:
                prediction = normalize_valence(prediction, target, reference, mask, args.residual, args.valence_act)
            loss, density_loss, gradient_loss = compute_loss(
                prediction, target, mask, args.loss, args.huber_loss, args.grad_loss_weight
            )
            mae = F.l1_loss(prediction * mask, target * mask, reduction="sum") / mask.sum().clamp(min=1)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        if training:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        batch_size = sad.size(0)
        samples += batch_size
        total_loss += loss.detach().float().item() * batch_size
        total_density += density_loss.detach().float().item() * batch_size
        total_gradient += gradient_loss.detach().float().item() * batch_size
        total_mae += mae.detach().float().item() * batch_size
    return tuple(value / max(samples, 1) for value in (total_loss, total_density, total_gradient, total_mae))


def epoch_learning_rate(args: argparse.Namespace, epoch: int) -> float:
    if getattr(args, "lr_schedule", "cosine") == "constant":
        return args.lr
    if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
        return args.lr * (epoch + 1) / args.warmup_epochs
    remaining = max(args.epochs - args.warmup_epochs, 1)
    progress = min(max(epoch - args.warmup_epochs, 0) / remaining, 1.0)
    return args.eta_min + 0.5 * (args.lr - args.eta_min) * (1 + math.cos(math.pi * progress))


def _external_mode(args: argparse.Namespace) -> bool:
    return bool(args.datasplits_json or args.train_keys_json or args.val_keys_json or args.test_keys_json)


def _available_h5_keys(args: argparse.Namespace) -> set:
    if args.input_mode == "gaussian":
        return common_h5_keys(args.training_h5, args.raw_h5)
    return common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)


def resolve_membership(args: argparse.Namespace, log_dir: Path, resume: bool) -> Membership:
    """Resolve train/val/test keys (manifest on resume, else external or legacy)."""
    if resume:
        existing = membership_from_manifest(log_dir)
        if existing is not None:
            print(
                f"membership from manifest: protocol={existing.protocol} "
                f"train={existing.n_train} val={existing.n_val} test={existing.n_test}",
                flush=True,
            )
            return existing
        print("resume requested but split manifest missing; recomputing membership", flush=True)

    external = _external_mode(args)
    if external:
        if args.max_samples > 0 and not args.allow_max_samples_override:
            raise ValueError(
                "External/paper splits refuse --max-samples > 0 (would corrupt fixed membership). "
                "Pass --max-samples 0, or set --allow-max-samples-override for intentional subsampling."
            )
        if args.datasplits_json and (args.train_keys_json or args.val_keys_json or args.test_keys_json):
            raise ValueError("Use either --datasplits-json or --train/val/test-keys-json, not both.")
        if args.train_keys_json or args.val_keys_json or args.test_keys_json:
            if not args.train_keys_json or not args.val_keys_json:
                raise ValueError("External key lists require both --train-keys-json and --val-keys-json.")
            if args.test_keys_json is None:
                print("warning: --test-keys-json omitted; test set will be empty", flush=True)
        available = _available_h5_keys(args)
        if args.datasplits_json:
            membership = membership_from_datasplits(args.datasplits_json, available)
        else:
            membership = membership_from_key_lists(
                args.train_keys_json, args.val_keys_json, args.test_keys_json, available,
            )
        if args.max_samples > 0 and args.allow_max_samples_override:
            membership.train_keys = membership.train_keys[: args.max_samples]
            membership.meta["max_samples_override"] = args.max_samples
            membership.meta["train_after_override"] = len(membership.train_keys)
            print(
                f"warning: --allow-max-samples-override truncated train to {len(membership.train_keys)}",
                flush=True,
            )
        for role, block in (
            ("train", membership.meta.get("train", {})),
            ("val", membership.meta.get("val", {})),
            ("test", membership.meta.get("test", {})),
        ):
            missing = block.get("n_missing", 0)
            if missing:
                print(
                    f"  {role}: dropped {missing} keys missing from local H5 "
                    f"(kept {block.get('n_kept')}/{block.get('n_requested')})",
                    flush=True,
                )
        return membership

    # Legacy: pool JSON + optional max_samples prefix + formula-stratified train/val.
    if not 0 < args.train_split < 1:
        raise ValueError("--train-split must be between zero and one")
    if args.max_samples > 0 and args.max_samples < 2:
        raise ValueError("At least two samples are required for a train/validation split.")
    pool = SADDataset(
        args.training_h5, args.raw_h5, args.sad_h5, args.max_samples, load_molecule_keys(args.sad_keys_json),
        residual=args.residual, input_mode=args.input_mode,
        sad_h5_required=args.input_mode == "sad",
        gaussian_h5=args.gaussian_h5,
        gaussian_sigma_scale=args.gaussian_sigma_scale,
        gaussian_z_weight=args.gaussian_z_weight,
    )
    train_indices, validation_indices = stratified_split_from_dataset(pool, args.train_split, args.seed)
    train_keys = [pool.keys[index] for index in train_indices]
    val_keys = [pool.keys[index] for index in validation_indices]
    meta = {
        "protocol": "legacy_stratified",
        "source": {
            "sad_keys_json": args.sad_keys_json,
            "max_samples": args.max_samples,
            "train_split": args.train_split,
            "seed": args.seed,
        },
        "pool_size": len(pool.keys),
        "train": {"n_requested": len(train_keys), "n_kept": len(train_keys), "n_missing": 0, "missing_keys": []},
        "val": {"n_requested": len(val_keys), "n_kept": len(val_keys), "n_missing": 0, "missing_keys": []},
        "test": {"n_requested": 0, "n_kept": 0, "n_missing": 0, "missing_keys": []},
    }
    return Membership(
        protocol="legacy_stratified",
        train_keys=train_keys,
        val_keys=val_keys,
        test_keys=[],
        meta=meta,
    )


def make_loader(
    keys: list[str],
    args: argparse.Namespace,
    device: torch.device,
    *,
    shuffle: bool,
    require_gaussian_store: bool = True,
) -> DataLoader:
    dataset = SADDataset(
        args.training_h5, args.raw_h5, args.sad_h5,
        max_samples=None,
        keys=keys,
        residual=args.residual,
        input_mode=args.input_mode,
        sad_h5_required=args.input_mode == "sad",
        gaussian_h5=args.gaussian_h5,
        gaussian_sigma_scale=args.gaussian_sigma_scale,
        gaussian_z_weight=args.gaussian_z_weight,
        require_gaussian_store=require_gaussian_store and args.input_mode == "gaussian",
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        collate_fn=sad_collate,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--training-h5", required=True)
    parser.add_argument("--raw-h5", required=True)
    parser.add_argument("--sad-h5", default=None)
    parser.add_argument("--sad-keys-json", help="Legacy pool JSON (ignored when external/paper splits are set)")
    parser.add_argument("--max-samples", type=int, default=100000,
                        help="Legacy pool prefix cap. Use 0 with paper/external splits.")
    parser.add_argument(
        "--datasplits-json",
        help="DeepDFT/ChargE3Net datasplits.json (train/validation/test integer lists)",
    )
    parser.add_argument("--train-keys-json", help="Explicit train key list (with --val-keys-json)")
    parser.add_argument("--val-keys-json", help="Explicit validation key list")
    parser.add_argument("--test-keys-json", help="Explicit test key list (persisted; not used each epoch)")
    parser.add_argument(
        "--allow-max-samples-override",
        action="store_true",
        help="Allow --max-samples to truncate external/paper train keys (learning curves)",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--n-bottleneck-blocks", type=int, default=8)
    parser.add_argument(
        "--res-block-type", choices=("dense", "bottleneck"), default="dense",
        help="Residual body: dense CxC convs (default, 160M path) or 1x1-k-1x1 bottleneck",
    )
    parser.add_argument(
        "--kernel-size", type=int, default=3,
        help="Odd spatial kernel inside residual blocks (dense default 3; bot-k5 uses 5)",
    )
    parser.add_argument(
        "--bottleneck-ratio", type=int, default=4,
        help="mid = C // ratio for --res-block-type bottleneck (ignored for dense)",
    )
    parser.add_argument("--film-dim", type=int, default=16)
    parser.add_argument("--multi-channel-sad", action="store_true")
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--output-act", choices=("identity", "relu", "softplus1", "softplus5"), default="identity")
    parser.add_argument("--norm-mode", choices=("scale_only", "zscore", "none"), default="scale_only")
    parser.add_argument("--loss", choices=("mse", "l1"), default="mse")
    parser.add_argument("--huber-loss", type=float)
    parser.add_argument("--grad-loss-weight", type=float, default=0.0)
    parser.add_argument("--norm-valence", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine",
                        help="LR schedule: cosine annealing (default) or constant at --lr")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--valence-act", choices=("softplus", "relu"), default="softplus")
    parser.add_argument("--train-split", type=float, default=0.8,
                        help="Legacy only: train fraction of the pool (ignored for paper/external)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-attention", action="store_true",
                        help="Disable attention gates (plain skip connections)")
    parser.add_argument("--init-from", default=None,
                        help="Path to a bare state_dict (e.g. best.pt) to initialize model weights from; "
                             "starts a fresh run with a new optimizer (no last.pt resume)")
    # Option-B Gaussian ablation knobs.
    parser.add_argument("--input-mode", choices=("sad", "gaussian"), default="sad")
    parser.add_argument("--gaussian-h5", default=None,
                        help="Precomputed Gaussian representation store (<key>/channels, 6ch).")
    parser.add_argument("--gaussian-sigma-scale", type=float, default=1.0)
    parser.add_argument("--gaussian-z-weight", action="store_true", default=True)
    parser.add_argument("--no-gaussian-z-weight", dest="gaussian_z_weight", action="store_false")
    parser.add_argument("--gaussian-background", action="store_true", default=True,
                        help="Include the constant background channel (6ch input).")
    parser.add_argument("--no-gaussian-background", dest="gaussian_background", action="store_false")
    args = parser.parse_args()

    if args.input_mode == "gaussian" and not args.gaussian_background:
        print("warning: --no-gaussian-background is not supported in this ablation; "
              "the 6-channel [H,C,N,O,F,bg] convention is fixed.", flush=True)
    if args.residual and args.output_act != "identity":
        raise ValueError("Residual density training requires --output-act identity.")
    if args.train_keys_json and not args.val_keys_json:
        raise ValueError("--train-keys-json requires --val-keys-json")
    if args.val_keys_json and not args.train_keys_json:
        raise ValueError("--val-keys-json requires --train-keys-json")
    if args.test_keys_json and not (args.train_keys_json and args.val_keys_json) and not args.datasplits_json:
        raise ValueError("--test-keys-json requires --train-keys-json/--val-keys-json or --datasplits-json")
    if args.input_mode == "gaussian" and not args.gaussian_h5:
        raise ValueError("--input-mode gaussian requires --gaussian-h5 (precomputed representation store)")
    if args.input_mode == "gaussian" and args.multi_channel_sad:
        print("warning: --multi-channel-sad is ignored in gaussian input mode.", flush=True)

    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Slurm exposes one assigned GPU as CUDA device 0.  ``set_device`` does
        # not accept the index-less ``torch.device('cuda')`` form on this build.
        device = torch.device("cuda:0" if device.index is None else device)
        torch.cuda.set_device(device)
    experiment = PROJECT_ROOT / "models" / "experiments" / args.experiment_name
    checkpoints, log_dir = experiment / "checkpoints", experiment / "logs"
    checkpoints.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    last_checkpoint = checkpoints / "last.pt"
    resume = last_checkpoint.exists() and not args.no_resume and not args.init_from
    membership = resolve_membership(args, log_dir, resume=resume)
    if membership.n_train < 1 or membership.n_val < 1:
        raise ValueError(
            f"Need nonempty train and val sets; got train={membership.n_train} val={membership.n_val}"
        )

    # Always (re)write manifest so eval can load exact membership.
    write_split_manifest(
        log_dir,
        membership.train_keys,
        membership.val_keys,
        membership.test_keys,
        membership.meta,
    )
    print(
        f"protocol={membership.protocol} train={membership.n_train} "
        f"val={membership.n_val} test={membership.n_test}",
        flush=True,
    )

    train_loader = make_loader(membership.train_keys, args, device, shuffle=True)
    validation_loader = make_loader(membership.val_keys, args, device, shuffle=False)

    stats_path = experiment / "global_stats.pt"
    if args.norm_mode == "scale_only" and not stats_path.exists():
        raise FileNotFoundError(f"Missing per-channel statistics: {stats_path}. Run scripts/compute_global_stats.py first.")
    input_channels = 6 if args.input_mode == "gaussian" else 1
    model = AttentionResUNetSADModel(
        in_channels=input_channels, base_channels=args.base_channels,
        global_stats_path=str(stats_path) if stats_path.exists() else None,
        norm_mode=args.norm_mode, output_act=args.output_act,
        use_checkpoint=args.gradient_checkpointing, n_bottleneck_blocks=args.n_bottleneck_blocks,
        film_dim=args.film_dim,
        res_block_type=args.res_block_type, kernel_size=args.kernel_size,
        bottleneck_ratio=args.bottleneck_ratio,
        use_attention=not args.no_attention,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp)
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    with open(log_dir / "run_config.json", "w") as handle:
        config = vars(args) | {
            "parameters": parameters,
            "protocol": membership.protocol,
            "train_samples": membership.n_train,
            "val_samples": membership.n_val,
            "test_samples": membership.n_test,
            "split_train_keys": str(log_dir / "split_train_keys.json"),
            "split_val_keys": str(log_dir / "split_val_keys.json"),
            "split_test_keys": str(log_dir / "split_test_keys.json"),
            "split_meta": str(log_dir / "split_meta.json"),
            "input_channels": input_channels,
            "reference_mode": "gaussian_species_sum" if args.input_mode == "gaussian" else "total_sad",
        }
        json.dump(config, handle, indent=2)
    best_validation = float("inf")
    start_epoch = 0
    if args.init_from:
        init_state = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(init_state)
        print(f"initializing from {args.init_from} ({len(init_state)} tensors), fresh optimizer, "
              f"start_epoch=0, best_validation=inf", flush=True)
    elif resume:
        state = torch.load(last_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_validation = state["best_validation"]
        start_epoch = state["epoch"] + 1
        print(f"resuming after epoch {state['epoch']}", flush=True)
    history = log_dir / "history.jsonl"
    if start_epoch == 0:
        history.write_text("")
    print(
        f"device={device} parameters={parameters:,} "
        f"train={membership.n_train} val={membership.n_val} test={membership.n_test}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs):
        learning_rate = epoch_learning_rate(args, epoch)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        started = time.monotonic()
        train_metrics = run_epoch(model, train_loader, optimizer, device, scaler, args)
        with torch.no_grad():
            validation_metrics = run_epoch(model, validation_loader, None, device, None, args)
        seconds = time.monotonic() - started
        if not all(math.isfinite(value) for value in (*train_metrics, *validation_metrics)):
            raise FloatingPointError("non-finite aggregate metric")
        improved = validation_metrics[0] < best_validation
        if improved:
            best_validation = validation_metrics[0]
            torch.save(model.state_dict(), checkpoints / "best.pt")
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best_validation": best_validation,
        }, last_checkpoint)
        record = {
            "epoch": epoch, "lr": learning_rate, "seconds": seconds, "best_val_loss": best_validation,
            "train_loss": train_metrics[0], "train_density_loss": train_metrics[1], "train_gradient_loss": train_metrics[2], "train_mae": train_metrics[3],
            "val_loss": validation_metrics[0], "val_density_loss": validation_metrics[1], "val_gradient_loss": validation_metrics[2], "val_mae": validation_metrics[3],
        }
        with open(history, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch={epoch + 1}/{args.epochs} loss_t={record['train_loss']:.6e} loss_v={record['val_loss']:.6e} "
            f"mae_t={record['train_mae']:.6e} mae_v={record['val_mae']:.6e} "
            f"grad_t={record['train_gradient_loss']:.6e} grad_v={record['val_gradient_loss']:.6e} "
            f"lr={learning_rate:.2e} sec={seconds:.1f}{' best' if improved else ''}", flush=True,
        )


if __name__ == "__main__":
    main()