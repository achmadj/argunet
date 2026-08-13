# Implementation Report — 3D Attention Res-U-Net QM9

Date: 2026-07-24

## Outcome

The requested A100 smoke test completed successfully. Slurm job `27447`
finished with state `COMPLETED` and exit code `0:0` after three epochs. Its
allocation was exactly one A100 GPU (`gres/gpu:a100=1`), 8 CPU cores, and 32 GB
of memory on node `a100`.

The previously running user job `27344` (`dense-sad-100k-res-hgh-a100`) was
cancelled first as requested. `sacct` records it as `CANCELLED+`, exit `0:0`.

## Implemented pipeline

The following plan components were implemented for the training path:

- `models/attention_modules.py`: 3D attention gates and an SE block.
- `models/film_conditioning.py`: composition encoder and identity-initialized
  FiLM layer.
- `models/attention_resunet.py`: residual 3D encoder/decoder, attention-gated
  skips, configurable deep bottleneck, FiLM injection, and gradient
  checkpointing.
- `models/model.py`: six-channel SAD wrapper with per-channel scale-only
  normalization and automatic padding to a multiple of 8.
- `models/dataset.py`: SAD HDF5 loading, residual targets, molecular-composition
  vectors, padded batching, and optional multi-channel input.
- `models/train.py`: Huber/MSE/L1 training, masked finite-difference gradient
  loss, valence normalization, AMP, gradient clipping, warm-up, checkpoints,
  and JSONL history.
- `scripts/compute_global_stats.py`: per-channel statistics.
- `jobs/train_attention_resunet_a100.sh`: reproducible one-A100 smoke-test job.

The local forward/backward verification passed with an output shape of
`[2, 1, 24, 24, 24]`, finite combined loss, finite gradient loss, and an exact
identity FiLM initialization.

## Six-channel input decision

The planned HDF5 file
`gpaw_qm9_sad_grids_hgh_133k_6ch.h5` is not present. The smoke test therefore
used the plan's Option B:

1. channel 0: the available GPAW total-SAD grid;
2. channels 1–5: element-resolved Gaussian proxies for H, C, N, O, and F,
   generated from the GPAW-aligned QM9 coordinates.

If an HDF5 molecule group later supplies `sad_H`, `sad_C`, `sad_N`, `sad_O`,
and `sad_F`, the data loader automatically uses those exact channels instead.
The one-channel path remains available by omitting `--multi-channel-sad`.

## A100 smoke-test configuration

| Setting | Value |
|---|---:|
| Slurm job | `27447` |
| GPU allocation | 1 × A100 |
| Samples | 96 from `sad_100k_balanced_indices.json` |
| Split | 73 train / 23 validation |
| Epochs | 3 |
| Batch size | 2 |
| Base channels | 16 |
| Bottleneck residual blocks | 2 |
| FiLM dimension | 16 |
| Parameters | 4,746,108 |
| Loss | Huber (`beta=0.01`) + `0.05 ×` gradient loss |
| Training mode | residual SAD with valence normalization and AMP |

Per-channel scale-only statistics were computed successfully from the same 96
samples before training. Their standard deviations were all finite and
nonzero: `[0.28077, 0.09279, 1.56371, 0.53396, 0.60102, 0.05386]`.

## Results

| Epoch | Train loss | Validation loss | Train MAE | Validation MAE | Validation gradient loss | Epoch time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.380745e-02 | 1.331473e-02 | 3.791161e-02 | 1.697963e-02 | 6.809022e-03 | 6.2 s |
| 2 | 9.667141e-03 | 7.254859e-03 | 1.164750e-02 | 8.805030e-03 | 4.602418e-03 | 3.1 s |
| 3 | 7.139269e-03 | 6.582512e-03 | 8.610320e-03 | 7.964696e-03 | 3.998247e-03 | 2.9 s |

All metrics are finite and validation loss, MAE, and gradient loss decrease
over the three epochs. `best.pt` and `last.pt` were saved, and the Slurm error
log is empty.

## Evidence and artifacts

- Slurm stdout: `logs/attn-resunet-smoke-27447.out`
- Slurm stderr: `logs/attn-resunet-smoke-27447.err`
- Configuration: `models/experiments/attn-resunet-a100-smoke-27447/logs/run_config.json`
- History: `models/experiments/attn-resunet-a100-smoke-27447/logs/history.jsonl`
- Best checkpoint: `models/experiments/attn-resunet-a100-smoke-27447/checkpoints/best.pt`
- Last checkpoint: `models/experiments/attn-resunet-a100-smoke-27447/checkpoints/last.pt`

## A100 memory profile

An independent profile job (`27449`) completed with exit `0:0`, again using
exactly one A100 GPU. It executed two AMP + AdamW training steps with gradient
checkpointing, the gradient loss enabled, and a conservative `48 x 64 x 48`
six-channel grid. This grid covers the 99th-percentile maximum axis in the
first 1,000 selected molecules. The assigned A100 provides 39.39 GiB usable
memory.

| Base channels | Bottleneck blocks | Batch | Parameters | Peak allocated | Peak reserved |
|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 2 | 4,746,108 | 0.356 GiB | 0.447 GiB |
| 32 | 4 | 4 | 26,042,660 | 1.428 GiB | 1.664 GiB |
| 64 | 8 | 4 | 160,756,596 | 4.052 GiB | 4.516 GiB |
| 64 | 8 | 8 | 160,756,596 | 6.263 GiB | 6.783 GiB |

The planned full configuration (`base_channels=64`, eight bottleneck blocks,
FiLM 16) therefore fits comfortably at batch 8 on this 40-GB A100 for the
profiled grid. Reserve headroom for a batch containing unusually large grids;
batch 8 is the validated starting point. The actual parameter count of this
implementation is 160.76 M, rather than the approximate 18.3 M stated in the
original plan.

The profile output is `logs/attn-resunet-vram-27449.out`; the profiling command
is reproducible with `sbatch jobs/profile_attention_resunet_memory_a100.sh`.

## Corrected issue during validation

The first submitted smoke job (`27446`) computed statistics but stopped before
training because this PyTorch build rejects the index-less `torch.device('cuda')`
in `torch.cuda.set_device`. `models/train.py` now resolves it explicitly to
`cuda:0`, which is the single GPU exposed by Slurm. The rerun (`27447`) then
completed all requested epochs.

## Remaining work for a production experiment

This is a functional smoke test, not the 100k/200-epoch production run. Before
the final ablation campaign, generate the exact 6-channel GPAW SAD HDF5 (or
choose the supported one-channel mode), compute statistics over the intended
training subset, and run the planned E0–E6 experiments.
