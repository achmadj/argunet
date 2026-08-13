#!/usr/bin/env python
"""Profile a single realistic training step and print peak CUDA memory as JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model import AttentionResUNetSADModel
from models.train import compute_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-channels", type=int, required=True)
    parser.add_argument("--n-bottleneck-blocks", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--shape", type=int, nargs=3, required=True)
    parser.add_argument("--film-dim", type=int, default=16)
    parser.add_argument("--in-channels", type=int, default=6,
                        help="SAD input channels (paper single-SAD uses 1; multi-channel uses 6)")
    parser.add_argument("--res-block-type", choices=("dense", "bottleneck"), default="dense")
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--bottleneck-ratio", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this profiler.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    try:
        model = AttentionResUNetSADModel(
            in_channels=args.in_channels, base_channels=args.base_channels,
            n_bottleneck_blocks=args.n_bottleneck_blocks, film_dim=args.film_dim,
            norm_mode="none", output_act="identity",
            use_checkpoint=args.gradient_checkpointing,
            res_block_type=args.res_block_type, kernel_size=args.kernel_size,
            bottleneck_ratio=args.bottleneck_ratio,
        ).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        shape = tuple(args.shape)
        sad = torch.randn(args.batch_size, args.in_channels, *shape, device=device)
        target = torch.randn(args.batch_size, 1, *shape, device=device)
        mask = torch.ones_like(target)
        composition = torch.ones(args.batch_size, 5, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                prediction = model(sad, composition)
                loss, _, _ = compute_loss(prediction, target, mask, huber_loss_beta=0.01, grad_loss_weight=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(json.dumps({
            "status": "ok", "base_channels": args.base_channels,
            "n_bottleneck_blocks": args.n_bottleneck_blocks, "batch_size": args.batch_size,
            "in_channels": args.in_channels,
            "res_block_type": args.res_block_type, "kernel_size": args.kernel_size,
            "bottleneck_ratio": args.bottleneck_ratio,
            "shape": shape, "parameters": parameters,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
            "gpu_total_gib": round(total_bytes / 1024**3, 3),
            "gpu_free_gib_after_step": round(free_bytes / 1024**3, 3),
        }), flush=True)
    except torch.OutOfMemoryError as error:
        print(json.dumps({
            "status": "oom", "base_channels": args.base_channels,
            "n_bottleneck_blocks": args.n_bottleneck_blocks, "batch_size": args.batch_size,
            "in_channels": args.in_channels,
            "res_block_type": args.res_block_type, "kernel_size": args.kernel_size,
            "bottleneck_ratio": args.bottleneck_ratio,
            "shape": tuple(args.shape), "error": str(error).split("\n", 1)[0],
        }), flush=True)


if __name__ == "__main__":
    main()

