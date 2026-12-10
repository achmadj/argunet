# PLAN: Gaussian Ablation (Matched SAD vs Gaussian Residual, Opsi B)

## 0. Tujuan

Menjawab komentar:

> Apakah gain ARGnet disebabkan physical SAD representation atau hanya karena input lebih informatif?

Benchmark final harus berupa perbandingan matched:

```text
current paper baseline:
  attn-resunet-paper-botk5-v2-a100
  single-channel physical SAD
  residual Delta_SAD = n - SAD

new control:
  attn-resunet-paper-botk5-gaussian-v1-a100
  6-channel Gaussian VoxelProjection
  residual Delta_G = n - rho_G
```

Hanya reference density yang diganti.

## 1. Definisi matematis

```text
input Gaussian:
  G_H(r), G_C(r), G_N(r), G_O(r), G_F(r), bg(r)=1

reference Gaussian:
  rho_G(r) = G_H + G_C + G_N + G_O + G_F

background channel tidak dimasukkan ke rho_G

target residual Gaussian:
  Delta_G(r) = n_target(r) - rho_G(r)

predicted density Gaussian:
  n_hat_G(r) = rho_G(r) + Delta_hat_G(r)

training target SAD baseline:
  Delta_SAD(r) = n_target(r) - rho_SAD(r)
```

Motif Gaussian:

```text
G_s(r) = sum_{I in species s} Z_I exp(-|r - R_I|^2 / 2 sigma_s^2)
```

Konvensi:

```text
sigma_A = [0.50, 0.90, 0.85, 0.80, 0.75] Angstrom
          [H,   C,   N,   O,   F  ]

Z weight: true
truncation: 3 sigma
background channel: selalu 1.0
normalization training: scale-only, per-channel
```

## 2. Scope teknis

Folder isolasi:

```text
ablation-gaussian/
```

Canonical code belum diubah pada tahap ini. Implementasi ablation berada di salinan:

```text
ablation-gaussian/models/
ablation-gaussian/scripts/
ablation-gaussian/jobs/
ablation-gaussian/config/
```

Setelah implementasi stabil, logic dipindah kembali ke `models/` canonical atau di-merge setelah review.

## 3. File yang harus disiapkan

### 3.1 Models

#### A. `ablation-gaussian/models/dataset.py`

Salinan dari:

```text
models/dataset.py
```

Perubahan:

- tambah mode eksplisit:

```python
input_mode: "sad" | "gaussian"
```

- `sad` mode:
  - baca `sad` dari `sad_h5`
  - `input_grid = sad[None]`
  - `reference = sad`

- `gaussian` mode:
  - baca `numbers`, `positions` dari `raw_h5`
  - baca `cell` dan `shape` target sebagai grid geometry reference
  - center positions via:

```python
Atoms(numbers, positions).center(vacuum=4.0 * Bohr)
```

  - generate Gaussian channels dengan helper yang sudah ada:

```python
_gaussian_channels(positions, numbers, cell, shape)
```

  - bentuk:
    - `input_grid = [G_H, G_C, G_N, G_O, G_F, bg]` bentuk `[6, D, H, W]`
    - `reference = G_H + G_C + G_N + G_O + G_F` bentuk `[D, H, W]`

Determinisme penting:

- Gaussian fallback di canonical dataset memakai `cell` dan `shape` dari `sad_total.shape`.
- Karena workbook Gaussian tidak lagi memakai `sad` dataset, shape dan spacing harus berasal dari target `n_pseudo` geometry secara eksplisit agar selaras dengan evaluator dan legacy `VoxelProjection`.

Kontrak `__getitem__`:

```python
sad  -> input_grid                # torch, [C, D, H, W]
target -> target_density - reference # torch, [1, D, H, W]
cell -> cell                     # torch
spacing -> float
shape -> target.shape
key -> str
composition -> torch               # tidak berubah
extras:
  reference -> torch.float32      # dipakai trainer
```

Patch paling aman:

```python
def __getitem__(self, index):
    key = self.keys[index]
    training_group = self._file_train()[key]
    raw_group = self._file_raw()[key]
    target_density = np.asarray(training_group["n_pseudo"], dtype=np.float32)
    cell = np.asarray(training_group.attrs["cell_angstrom"], dtype=np.float32)
    numbers = np.asarray(raw_group["numbers"], dtype=np.int32)

    if self.input_mode == "gaussian":
        positions = self._centered_positions(
            numbers, np.asarray(raw_group["positions"], dtype=np.float32)
        )
        gaussian5 = self._gaussian_channels(positions, numbers, cell, target_density.shape)
        bg = np.ones_like(target_density, dtype=np.float32)[None]
        input_grid = np.concatenate([gaussian5, bg], axis=0)     # [6, D, H, W]
        reference = gaussian5.sum(axis=0)                         # [D, H, W]
    else:
        sad_group = self._file_sad()[key]
        total_sad = np.asarray(sad_group["sad"], dtype=np.float32)
        input_grid = total_sad[None]                              # [1, D, H, W]
        reference = total_sad                                     # [D, H, W]

    target = target_density - reference if self.residual else target_density
    return (
        torch.from_numpy(input_grid),
        torch.from_numpy(target[None]),
        torch.from_numpy(cell),
        grid_spacing,
        target_density.shape,
        key,
        torch.from_numpy(composition),
        torch.from_numpy(reference),   # baru, dipakai train/eval
    )
```

Dampak kontrak:

- `sad_collate` naik dari 7 ke 8 elemen.
- `make_loader` / `run_epoch` / script evaluator harus unpack 8 tuple.

Alternatif kompatibilitas: kalau ingin mempertahankan kompatibilitas tuple lama, `reference` bisa disisipkan melalui atribut terpisah, tetapi menambah complexity. Lebih baik ubah kontrak secara eksplisit dan ubah semua pemanggilnya.

Validasi dataset:

- `reference` finite, non-negative.
- `input_grid` finite.
- `target` finite.
- `rho_G` dan `target` shape identik.
- background channel konstan 1.0.
- centered positions tidak NaN.
- species mapping hanya `1,6,7,8,9`.

#### B. `ablation-gaussian/models/train.py`

Salinan dari:

```text
models/train.py
```

Perubahan penting:

1. Tambah argumen baru:

```python
parser.add_argument("--input-mode", choices=("sad", "gaussian"), default="sad")
parser.add_argument("--gaussian-sigma-scale", type=float, default=1.0)
parser.add_argument("--gaussian-z-weight", action="store_true", default=True)
parser.add_argument("--no-gaussian-z-weight", dest="gaussian_z_weight", action="store_false")
parser.add_argument("--gaussian-background", action="store_true", default=True)
parser.add_argument("--no-gaussian-background", dest="gaussian_background", action="store_false")
```

Untuk ablation utama:

```text
--input-mode gaussian
--gaussian-sigma-scale 1.0
--gaussian-z-weight
--gaussian-background
--residual
--output-act identity
```

2. Ubah `make_loader` agar meneruskan `input_mode` dan Gaussian knobs ke `SADDataset`.

3. Ubah `normalize_valence`:

Jangan lagi hardcode:

```python
sad[:, :1]
```

Ubah menjadi:

```python
def normalize_valence(prediction, target, reference, mask, residual, valence_act="softplus"):
    ...
    total_prediction = reference + prediction if residual else prediction
    total_target = reference + target if residual else target
    ...
```

Kemudian `run_epoch` meneruskan `reference_batch` sebagai argumennya.

4. Ubah input channel inference:

```python
input_channels = 6 if args.input_mode == "gaussian" else 1
```

5. Ubah stats path logic:

```python
stats_path = experiment / "global_stats.pt"
if args.norm_mode == "scale_only" and not stats_path.exists():
    raise FileNotFoundError(...)
```

Untuk Gaussian, file ini berisi 6 channel stats.

6. Validasi CLI tambahan:

- `gaussian` mode mengharuskan `raw_h5` valid.
- `sad` mode mengharuskan `sad_h5` valid.
- peringatan kalau `gaussian` mode diberi `--multi-channel-sad`.

7. Pastikan `run_config.json` mencatat:

```json
{
  "input_mode": "gaussian",
  "gaussian_sigma_scale": 1.0,
  "gaussian_z_weight": true,
  "gaussian_background": true,
  "reference_mode": "gaussian_species_sum",
  "input_channels": 6
}
```

#### C. `ablation-gaussian/models/model.py`

Salinan dari:

```text
models/model.py
```

Perubahan:

- `in_channels=6` untuk Gaussian run.
- `global_mean` / `global_std` panjang 6.
- background channel perlu handled supaya tidak discale dengan std Gaussian normal, atau dibiarkan sebagai konstanta.

Legacy handling:

```python
if self.projection.include_background:
    safe_std[-1] = 1.0
```

Dalam ARGnet model sekarang, efeknya adalah:

- 5 Gaussian species channels discale dengan global sigma masing-masing;
- background tetap `1.0`.

Kalau model ARGnet menerapkan `scale_only` ke 6 channel sekaligus, behavior ini harus eksplisit di `model.py`.

### 3.2 Scripts

#### A. `ablation-gaussian/scripts/compute_global_stats.py`

Salinan dari:

```text
scripts/compute_global_stats.py
```

Perubahan:

- tambah:

```python
--input-mode {sad,gaussian}
```

- untuk `gaussian`, buat dataset:

```python
dataset = SADDataset(
    training_h5=args.training_h5,
    raw_h5=args.raw_h5,
    sad_h5=args.sad_h5,
    keys=keys,
    residual=False,
    input_mode="gaussian",
)
```

- hanya hit stats dari `train_keys`:
  - `123835` molecule training
  - tidak termasuk validation/test

- background channel:
  - nilainya konstan 1.0;
  - std mendekati 0;
  - setelah clamp `0.01`, scale-only akan membagi dengan minimal `0.01`.

Artinya global stat untuk background adalah konvensi yang harus dicatat. Alternatifnya background disimpan sebagai mean=1, std=1 dan ditangani khusus di model.

#### B. `ablation-gaussian/scripts/eval_val_attn_resunet.py` (atau `eval_gaussian_resunet.py`)

Salinan dan generalisasi dari:

```text
scripts/eval_val_attn_resunet.py
```

Atau cukup copy file lalu ubah fungsi utama:

- tambah `input_mode` handling.
- untuk Gaussian, evaluator harus:
  - load raw positions/numbers
  - center geometry
  - generate Gaussian channels on-the-fly
  - bentuk `rho_G`
  - bentuk input 6ch
  - forward model
  - reconstruction:

```python
n_pred = rho_G + residual_pred
```

atau tanpa residual:

```python
n_pred = residual_pred
```

- jalankan valence normalization terhadap `rho_G`:

```python
positive = F.relu(rho_G + residual_pred)
scale = (n_true.sum() / positive.sum().clamp(min=1e-6))
n_pred = positive * scale
```

Output:

```text
results/test-full/test_density_metrics.json
results/test-full/test_pred_grids.h5 (opsional)
```

JSON harus mencatat:

```json
{
  "input_mode": "gaussian",
  "reference_mode": "gaussian_species_sum",
  "residual": true,
  "norm_valence": true,
  "valence_act": "relu",
  "gaussian_config": {
    "sigma_A": [0.5, 0.9, 0.85, 0.8, 0.75],
    "z_weight": true,
    "background": true
  }
}
```

### 3.3 Jobs

Semua job harus disalin dan diedit secara eksplisit. Jangan submit job canonical sampai ablation smoke lolos.

#### A. `ablation-gaussian/jobs/train_gaussian_resunet_paper_botk5_v2_a100.sh`

Disalin dari:

```text
jobs/train_attention_resunet_paper_botk5_v2_a100.sh
```

Edit wajib:

```bash
EXPERIMENT="attn-resunet-paper-botk5-gaussian-v1-a100"
```

Stats handling:

```bash
if [[ -f "$EXPERIMENT_DIR/global_stats.pt" ]]; then
  echo "Reusing existing Gaussian global_stats.pt"
else
  python -u ablation-gaussian/scripts/compute_global_stats.py \
    --experiment-name "$EXPERIMENT" \
    --training-h5 "$TRAINING_H5" \
    --raw-h5 "$RAW_H5" \
    --sad-h5 "$SAD_H5" \
    --input-mode gaussian \
    --train-keys-json "$TRAIN_KEYS"
fi
```

Training command:

```bash
python -u ablation-gaussian/models/train.py \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" \
  --train-keys-json "$TRAIN_KEYS" \
  --val-keys-json "$VAL_KEYS" \
  --test-keys-json "$TEST_KEYS" \
  --max-samples 0 \
  --input-mode gaussian \
  --gaussian-sigma-scale 1.0 \
  --gaussian-z-weight \
  --gaussian-background \
  --residual \
  --output-act identity \
  --norm-mode scale_only \
  --loss l1 \
  --grad-loss-weight 0.0 \
  --norm-valence \
  --valence-act relu \
  --weight-decay 0.0 \
  --base-channels 64 \
  --n-bottleneck-blocks 4 \
  --res-block-type bottleneck \
  --kernel-size 5 \
  --bottleneck-ratio 4 \
  --film-dim 0 \
  --epochs 50 \
  --batch-size 8 \
  --num-workers 4 \
  --lr 1e-3 \
  --eta-min 1e-5 \
  --warmup-epochs 5 \
  --grad-clip 1.0 \
  --seed 42
```

Jangan gunakan `--multi-channel-sad` untuk run Gaussian kecuali wrapper legacy itu tetap dibutuhkan. Gunakan `--input-mode gaussian` sebagai primary switch.

#### B. `ablation-gaussian/jobs/eval_gaussian_resunet_paper_botk5_v2_a100.sh`

Disalin dari job eval test canonical, tetapi memakai evaluator Gaussian:

```bash
python -u ablation-gaussian/scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" \
  --device cuda \
  --input-mode gaussian
```

Job ini harus memakai paper test keys yang sama dengan baseline SAD.

#### C. `ablation-gaussian/jobs/smoke_gaussian_resunet.sh`

Smoke cepat:

- 100-500 molecules
- `--max-mols 128` kalau tersedia, atau subset train/test kecil
- memvalidasi:
  - shape
  - target residual finiteness
  - output finiteness
  - loss finiteness
  - `run_config.json` correctness

## 4. Data generation plan

### 4.1 Gaussian HDF5 tidak diperlukan

Legacy Gaussian bekerja on-the-fly. Pipeline ini tetap on-the-fly.

Alasannya:

- tidak menambah 40-50GB file;
- tidak menambah key-mismatch risk;
- tidak menambah transfer antar cluster;
- legacy `VoxelProjection` memang on-the-fly dan sudah terbukti.

Tradeoff:

- training lebih lambat karena Gaussian generation per sample;
- harus dibenchmark apakah 50 epoch masih feasible.

Jika lambat, opsi berikutnya adalah precompute per-molecule Gaussian grid ke HDF5 dengan struktur:

```text
/<key>/gaussian_H
/<key>/gaussian_C
/<key>/gaussian_N
/<key>/gaussian_O
/<key>/gaussian_F
/<key>/gaussian_bg
```

Namun jangan lakukan dulu sampai benchmark smoke membuktikan overhead.

### 4.2 Global statistics

Stats Gaussian harus dihitung hanya dari training membership:

```text
123,835 train keys
```

Perbaikan penting: Gaussian stats belum pernah dihitung pada protocol paper saat ini, sehingga langkah ini wajib fresh untuk Gaussian ablation.

## 5. Evaluasi dan hasil yang diharapkan

### 5.1 Evaluasi satu paket

Dua run dipakai sebagai comparison utama:

```text
SAD  -> attn-resunet-paper-botk5-v2-a100
Gaussian -> attn-resunet-paper-botk5-gaussian-v1-a100
```

Evaluator harus memakai:

- pipeline metrik yang sama
- paper split yang sama
- raw HDF5 yang sama
- target HDF5 yang sama

Metrik yang dicatat:

```text
eps-MAE mean
eps-MAE median
eps-MAE P5/P25/P75/P95/P99
global mean MAE
R2
ECE mean/median
per-molecule table
```

### 5.2 Interpretasi

- Jika Gaussian residual masih jauh lebih buruk daripada SAD residual: klaim physical SAD prior menjadi kuat.
- Jika keduanya dekat: physical prior tetap real, tetapi kontribusi informative encoding juga besar.
- Jika Gaussian menang: model lebih sensitive terhadap explicit species channel information daripada physical atomic density prior.

Report ablation harus secara eksplisit menyatakan bahwa input channel count berbeda (1 vs 6), jadi sebagian perbedaan param count berasal dari first convolution layer.

## 6. Execution checklist

1. Copy canonical files ke `ablation-gaussian/`.
2. Tambah dan validasi `.gitignore`.
3. Tambah `input_mode` branching di dataset contract.
4. Ubah trainer normalization dan reference handling.
5. Ubah model input stats handling.
6. Ubah global stats generation.
7. Ubah atau salin evaluator.
8. Tambah `smoke_gaussian` job dan `train_gaussian` job.
9. Jalankan static import + lint check.
10. Jalankan smoke pada 1 GPU, beberapa molecule.
11. Verifikasi:
    - no `sad_total` leak di Gaussian mode
    - background tidak masuk `rho_G`
    - residual target = `n_target - reference`
    - valence normalization memakai reference yang benar
    - `run_config.json` benar
12. Benchmark throughput:
    - iter/sec SAD
    - iter/sec Gaussian
13. Jalankan short pilot 1 epoch bila perlu.
14. Submit full 50 epoch A100 training.
15. Evaluate full 10,000 test molecules.
16. Update manuscript response text berdasarkan angka actual.

## 7. Aturan `.gitignore`

Jangan ignore semua `ablation-gaussian/`.

Hanya ignore artifact besar:

```gitignore
ablation-gaussian/models/experiments/
ablation-gaussian/logs/
ablation-gaussian/.tmp/
ablation-gaussian/*.pt
ablation-gaussian/*.h5
```

Small config JSON tetap tracked:

```text
ablation-gaussian/config/gaussian_paper_v1.json
```

## 8. Validasi yang harus dilakukan sebelum submit full job

- `rg` scan: tidak ada `sad_total` hardcode yang tersisa di Gaussian path.
- shape check: `[C, D, H, W]` dan `reference` shape match.
- finite check: input, reference, target, prediction semua finite.
- target identity check: `target + reference == n_target`.
- valence path check: `reference + residual` terpakai, bukan `sad + residual`.
- eval path check: Gaussian evaluator juga memakai `rho_G`.
- stats check: 6 channel stats, finite dan min std respected.
- manifest check: external/paper split 123835/50/10000.
- CLI check: help text relevan.
- dedup check: tidak ada duplicate experiment name collision.
- path correctness: canonical vs ablation path tidak tertukar.

## 9. Risiko

- Mengubah canonical `models/` sebelum isolated package stabil.
- Menambahkan background channel ke `rho_G`.
- Menghitung reference dari normalized input.
- Menggunakan SAD global stats untuk Gaussian input.
- Membandingkan Gaussian legacy PAW metrics dengan current SAD HGH metrics sebagai final evidence.
- Memakai evaluator lama yang hardcode SAD channel 0.
- Menganggap Gaussian integral otomatis charge-conserving.
- Mengabaikan bahwa background channel bisa membocorkan informasi yang tidak berhubungan dengan density physics.
- Submit job sebelum smoke selesai.

## 10. Next step setelah folder disiapkan

- Implementasi isolated copy.
- Audit ulang diff sebelum pindah ke canonical code.
- Smoke di A100.
- Full training + full test eval.
- Manuscript revision bullet update untuk Prof. Zhang.
