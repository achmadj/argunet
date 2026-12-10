# Gaussian Ablation (Matched Residual Control, Opsi B)

Ablasi ini menjawab komentar fundamental yang sebenarnya:

> Apakah perbaikan di ARGnet memang berasal dari physical SAD representation, atau hanya karena input representation lebih informatif?

Desainnya sengaja pasang-pasang dengan paper run:

```text
SAD baseline:
  attn-resunet-paper-botk5-v2-a100
  input 1ch physical SAD
  reference rho_SAD
  target  n_target - rho_SAD
  residual + valence normalization

Gaussian control:
  attn-resunet-paper-botk5-gaussian-v1-a100
  input 6ch Gaussian VoxelProjection (H,C,N,O,F,bg)
  reference rho_G = sum of 5 Gaussian species channels (tanpa background)
  target  n_target - rho_G
  residual + valence normalization
  same 50 epoch / same split / same optimizer / same eval
```

## Prinsip

Opsi B dipilih karena:

- hanya `reference density` yang diganti;
- residual formulation tetap;
- valence normalization tetap;
- arsitektur dan training protocol tetap;
- evaluasi tetap pada `10,000` test molecules yang sama.

Legacy Gaussian run tidak dipakai sebagai comparison final karena:

- memakai PAW-PBE, bukan HGH-PBE;
- memakai 10k sample, bukan paper split;
- memakai direct prediction, bukan residual;
- backbone/loss/activation/epoch berbeda.

## Ringkasan file

```text
ablation-gaussian/
├── models/
│   ├── dataset.py           # SAD vs Gaussian input + reference density
│   ├── train.py             # reference-aware residual + valence logic
│   └── model.py             # 6ch Gaussian input + 6ch global_stats
├── scripts/
│   ├── compute_global_stats.py
│   └── eval_val_attn_resunet.py
├── jobs/
│   ├── train_gaussian_resunet_paper_botk5_v2_a100.sh
│   ├── eval_gaussian_resunet_paper_botk5_v2_a100.sh
│   └── smoke_gaussian_resunet.sh
├── config/
│   └── gaussian_paper_v1.json
├── README.md
└── PLAN.md
```

Canonical source tetap:

```text
models/dataset.py
models/train.py
models/model.py
scripts/compute_global_stats.py
scripts/eval_val_attn_resunet.py
jobs/train_attention_resunet_paper_botk5_v2_a100.sh
```

Folder ini hanya berisi salinan terisolasi untuk ablation. Canonical `models/` belum diubah pada tahap ini.

## Dataset

Gaussian HDF5 tidak diperlukan.

- Gaussian dibuat on-the-fly dari `raw/qm9_full.h5`.
- `rho_G` dibuat dari 5 Gaussian species channel.
- Target residual dibentuk sebagai `n_target - rho_G`.

Cluster-ui dataset saat audit:

```text
/home/achmadjae/gpaw-qm9/dataset/
  gpaw_pseudo_hgh_pbe_full.h5  (~39G)
  gpaw_qm9_sad_grids_hgh_133k.h5 (~44G)
  raw/qm9_full.h5 (~875M)
```

Tidak ada Gaussian HDF5. Legacy `VoxelProjection` memang on-the-fly.

## Perbandingan utama

| Aspek | SAD | Gaussian control |
|---|---:|---|
| Input channels | 1 | 6 |
| Reference | rho_SAD | rho_G (sum 5 Gaussian species, no bg) |
| Residual target | n - rho_SAD | n - rho_G |
| Architecture | ARGnet bottleneck k=5 | ARGnet bottleneck k=5 |
| Split | 123835/50/10000 | 123835/50/10000 |
| Metric | eps-MAE / MAE / R2 / ECE | eps-MAE / MAE / R2 / ECE |
| Valence activation | relu | relu |

Primary claim change harus didukung oleh angka matched ini, bukan oleh legacy comparison.

## Status saat ini

Folder baru dibuat. README dan PLAN ditulis. Belum ada eksekusi training/generation dan belum ada perubahan file canonical.
