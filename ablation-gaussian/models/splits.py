"""Train/val/test membership helpers for Attention Res-U-Net.

Supports two protocols:

* **legacy** — optional molecule pool JSON + formula-stratified train/val
  (``train_fraction``); no held-out test.
* **paper / external** — fixed membership from DeepDFT/ChargE3Net
  ``datasplits.json`` (integer indices) or explicit key-list JSON files.

Paper index mapping (0-based over the 133885-molecule QM9 pool)::

    key = f"dsgdb9nsd_{index + 1:06d}"

Missing keys relative to local HGH∩raw∩SAD are dropped and reported; sizes
may be slightly below 123835 / 50 / 10000.
"""
from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np

# DeepDFT / ChargE3Net datasplits.json uses 0-based indices over the QM9 pool.
# Local HDF5 keys are 1-based GDB IDs: dsgdb9nsd_000001 … dsgdb9nsd_133885.
PAPER_INDEX_MAPPING = "dsgdb9nsd_{i+1:06d}"


def paper_index_to_key(index: int) -> str:
    """Map a paper datasplits integer index to a local QM9 molecule key."""
    if index < 0:
        raise ValueError(f"Paper index must be non-negative, got {index}")
    return f"dsgdb9nsd_{index + 1:06d}"


def molecules_payload(keys: Sequence[str]) -> dict[str, list[dict[str, str]]]:
    """Build the on-disk JSON schema used by historical ``load_keys`` callers."""
    return {"molecules": [{"key": key} for key in keys]}


def load_molecule_keys(path: str | Path | None) -> list[str] | None:
    """Load molecule keys from several accepted JSON shapes.

    Accepted forms:
      * ``{"molecules": [{"key": "dsgdb9nsd_..."}, ...]}``
      * ``["dsgdb9nsd_...", ...]`` or ``[{"key": "..."}, ...]``
      * plain string list only

    Returns ``None`` when ``path`` is ``None`` (legacy “use all common keys”).
    """
    if path is None:
        return None
    path = Path(path)
    with path.open() as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        keys: list[str] = []
        for item in payload:
            if isinstance(item, str):
                keys.append(item)
            elif isinstance(item, dict) and "key" in item:
                keys.append(str(item["key"]))
            else:
                raise ValueError(f"Unsupported list entry in {path}: {item!r}")
        return keys
    if isinstance(payload, dict) and "molecules" in payload:
        return [str(entry["key"]) for entry in payload["molecules"]]
    raise ValueError(
        f"Key JSON must be a list or {{'molecules': [...]}}; got keys={list(payload)[:8]!r} in {path}"
    )


def _coerce_split_entries(entries: Sequence[Any], *, source: str) -> list[str]:
    keys: list[str] = []
    for entry in entries:
        if isinstance(entry, bool):
            raise ValueError(f"Invalid boolean entry in {source}")
        if isinstance(entry, int):
            keys.append(paper_index_to_key(entry))
        elif isinstance(entry, str):
            text = entry.strip()
            if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
                keys.append(paper_index_to_key(int(text)))
            else:
                keys.append(text)
        else:
            raise ValueError(f"Unsupported datasplits entry type {type(entry)} in {source}: {entry!r}")
    return keys


def load_datasplits(path: str | Path) -> dict[str, list[str]]:
    """Load DeepDFT/ChargE3Net ``datasplits.json`` and map indices to keys.

    Expected top-level keys: ``train``, ``validation`` (or ``val``), ``test``.
    Integer entries are mapped with :func:`paper_index_to_key`.
    """
    path = Path(path)
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"datasplits JSON must be an object: {path}")

    def _pick(*names: str) -> list[Any]:
        for name in names:
            if name in payload:
                value = payload[name]
                if not isinstance(value, list):
                    raise ValueError(f"datasplits['{name}'] must be a list in {path}")
                return value
        raise KeyError(f"datasplits missing any of {names} in {path}")

    train = _coerce_split_entries(_pick("train"), source=f"{path}:train")
    validation = _coerce_split_entries(_pick("validation", "val"), source=f"{path}:validation")
    test = _coerce_split_entries(_pick("test"), source=f"{path}:test")
    return {"train": train, "validation": validation, "test": test}


def filter_keys_to_available(
    keys: Sequence[str],
    available: set[str],
) -> tuple[list[str], list[str]]:
    """Keep keys present in ``available``, preserving order. Return (kept, missing)."""
    kept: list[str] = []
    missing: list[str] = []
    for key in keys:
        if key in available:
            kept.append(key)
        else:
            missing.append(key)
    return kept, missing


def common_h5_keys(*h5_paths: str) -> set[str]:
    """Intersection of top-level molecule groups across the given HDF5 files.

    Canonical call: three files (training, raw, sad).  The Gaussian ablation
    passes two (training, raw) because its input never touches the SAD file.
    """
    if len(h5_paths) < 2:
        raise ValueError("common_h5_keys needs at least two HDF5 paths")
    keys: set[str] | None = None
    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(path, "r")) for path in h5_paths]
        for handle in handles:
            current = set(handle.keys())
            keys = current if keys is None else keys & current
    return keys if keys is not None else set()


def stratified_split_indices(
    formulas_in_order: Sequence[str],
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Formula-stratified train/val indices (legacy training algorithm).

    Mirrors the historical ``train.stratified_split`` behaviour exactly:
    per-formula shuffle, ``round(n * train_fraction)`` cut with ≥1 train and
    ≥1 val when ``n ≥ 2``, singleton formulas all go to train, global nonempty
    validation fallback.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    groups: dict[str, list[int]] = {}
    for index, formula in enumerate(formulas_in_order):
        groups.setdefault(str(formula), []).append(index)
    rng = np.random.default_rng(seed)
    train: list[int] = []
    validation: list[int] = []
    for indices in groups.values():
        rng.shuffle(indices)
        if len(indices) == 1:
            train.extend(indices)
            continue
        cut = min(max(1, round(len(indices) * train_fraction)), len(indices) - 1)
        train.extend(indices[:cut])
        validation.extend(indices[cut:])
    if not validation:
        if not train:
            raise ValueError("Cannot build a validation split from an empty dataset")
        rng.shuffle(train)
        validation.append(train.pop())
    return train, validation


def stratified_split_from_dataset(dataset: Any, train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Run :func:`stratified_split_indices` using ``dataset.load_formulas()`` order."""
    formulas = list(dataset.load_formulas().values())
    if len(formulas) != len(dataset):
        raise RuntimeError(
            f"load_formulas() returned {len(formulas)} entries for dataset of length {len(dataset)}"
        )
    return stratified_split_indices(formulas, train_fraction, seed)


def write_keys_json(path: str | Path, keys: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(molecules_payload(keys), handle, indent=2)
        handle.write("\n")


def write_split_manifest(
    log_dir: str | Path,
    train_keys: Sequence[str],
    val_keys: Sequence[str],
    test_keys: Sequence[str],
    meta: dict[str, Any],
) -> dict[str, Path]:
    """Persist split key lists + metadata under an experiment ``logs/`` directory."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": log_dir / "split_train_keys.json",
        "val": log_dir / "split_val_keys.json",
        "test": log_dir / "split_test_keys.json",
        "meta": log_dir / "split_meta.json",
    }
    write_keys_json(paths["train"], train_keys)
    write_keys_json(paths["val"], val_keys)
    write_keys_json(paths["test"], test_keys)
    payload = {
        **meta,
        "train_samples": len(train_keys),
        "val_samples": len(val_keys),
        "test_samples": len(test_keys),
        "mapping": meta.get("mapping", PAPER_INDEX_MAPPING),
    }
    with paths["meta"].open("w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return paths


def read_split_keys(exp_or_log_dir: str | Path, role: str) -> list[str] | None:
    """Load persisted split keys for ``role`` in {train, val, test}.

    Accepts either the experiment root (``.../experiments/NAME``) or its
    ``logs/`` directory. Returns ``None`` if the file is absent.
    """
    if role not in {"train", "val", "test"}:
        raise ValueError(f"role must be train|val|test, got {role!r}")
    root = Path(exp_or_log_dir)
    candidates = [
        root / f"split_{role}_keys.json",
        root / "logs" / f"split_{role}_keys.json",
    ]
    for path in candidates:
        if path.is_file():
            keys = load_molecule_keys(path)
            return keys if keys is not None else []
    return None


def read_split_meta(exp_or_log_dir: str | Path) -> dict[str, Any] | None:
    root = Path(exp_or_log_dir)
    for path in (root / "split_meta.json", root / "logs" / "split_meta.json"):
        if path.is_file():
            with path.open() as handle:
                return json.load(handle)
    return None


def assert_disjoint(train: Sequence[str], val: Sequence[str], test: Sequence[str]) -> None:
    train_set, val_set, test_set = set(train), set(val), set(test)
    overlap_tv = train_set & val_set
    overlap_tt = train_set & test_set
    overlap_vt = val_set & test_set
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Split key lists are not disjoint: "
            f"train∩val={len(overlap_tv)} train∩test={len(overlap_tt)} val∩test={len(overlap_vt)}"
        )


@dataclass
class Membership:
    """Resolved train/val/test molecule keys for one experiment run."""

    protocol: str
    train_keys: list[str]
    val_keys: list[str]
    test_keys: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.train_keys)

    @property
    def n_val(self) -> int:
        return len(self.val_keys)

    @property
    def n_test(self) -> int:
        return len(self.test_keys)


def _coverage_block(requested: int, kept: Sequence[str], missing: Sequence[str]) -> dict[str, Any]:
    return {
        "n_requested": requested,
        "n_kept": len(kept),
        "n_missing": len(missing),
        "missing_keys": list(missing),
    }


def membership_from_datasplits(
    datasplits_path: str | Path,
    available: set[str],
) -> Membership:
    splits = load_datasplits(datasplits_path)
    train_kept, train_missing = filter_keys_to_available(splits["train"], available)
    val_kept, val_missing = filter_keys_to_available(splits["validation"], available)
    test_kept, test_missing = filter_keys_to_available(splits["test"], available)
    assert_disjoint(train_kept, val_kept, test_kept)
    if not train_kept:
        raise ValueError("No train keys remain after filtering datasplits to local HDF5s")
    if not val_kept:
        raise ValueError("No validation keys remain after filtering datasplits to local HDF5s")
    meta = {
        "protocol": "paper_datasplits",
        "source": str(Path(datasplits_path).resolve()),
        "mapping": PAPER_INDEX_MAPPING,
        "train": _coverage_block(len(splits["train"]), train_kept, train_missing),
        "val": _coverage_block(len(splits["validation"]), val_kept, val_missing),
        "test": _coverage_block(len(splits["test"]), test_kept, test_missing),
    }
    return Membership(
        protocol="paper_datasplits",
        train_keys=train_kept,
        val_keys=val_kept,
        test_keys=test_kept,
        meta=meta,
    )


def membership_from_key_lists(
    train_path: str | Path,
    val_path: str | Path,
    test_path: str | Path | None,
    available: set[str],
) -> Membership:
    train_raw = load_molecule_keys(train_path)
    val_raw = load_molecule_keys(val_path)
    if train_raw is None or val_raw is None:
        raise ValueError("train and val key JSON paths are required")
    test_raw = load_molecule_keys(test_path) if test_path is not None else []
    if test_raw is None:
        test_raw = []
    train_kept, train_missing = filter_keys_to_available(train_raw, available)
    val_kept, val_missing = filter_keys_to_available(val_raw, available)
    test_kept, test_missing = filter_keys_to_available(test_raw, available)
    assert_disjoint(train_kept, val_kept, test_kept)
    if not train_kept:
        raise ValueError(f"No train keys remain after filtering {train_path}")
    if not val_kept:
        raise ValueError(f"No val keys remain after filtering {val_path}")
    meta = {
        "protocol": "external_key_lists",
        "source": {
            "train_keys_json": str(Path(train_path).resolve()),
            "val_keys_json": str(Path(val_path).resolve()),
            "test_keys_json": str(Path(test_path).resolve()) if test_path else None,
        },
        "mapping": PAPER_INDEX_MAPPING,
        "train": _coverage_block(len(train_raw), train_kept, train_missing),
        "val": _coverage_block(len(val_raw), val_kept, val_missing),
        "test": _coverage_block(len(test_raw), test_kept, test_missing),
    }
    return Membership(
        protocol="external_key_lists",
        train_keys=train_kept,
        val_keys=val_kept,
        test_keys=test_kept,
        meta=meta,
    )


def membership_from_manifest(log_dir: str | Path) -> Membership | None:
    """Reload a previously written split manifest, or ``None`` if incomplete."""
    log_dir = Path(log_dir)
    train = read_split_keys(log_dir, "train")
    val = read_split_keys(log_dir, "val")
    if train is None or val is None:
        return None
    test = read_split_keys(log_dir, "test") or []
    meta = read_split_meta(log_dir) or {"protocol": "from_manifest"}
    protocol = str(meta.get("protocol", "from_manifest"))
    assert_disjoint(train, val, test)
    if not train or not val:
        raise ValueError(f"Corrupt split manifest under {log_dir}: empty train or val")
    return Membership(protocol=protocol, train_keys=train, val_keys=val, test_keys=list(test), meta=meta)


def legacy_eval_val_keys(
    all_keys: Iterable[str],
    formulas_by_key: dict[str, str],
    train_frac: float = 0.80,
    val_frac: float = 0.20,
    seed: int = 42,
) -> list[str]:
    """Pre-manifest eval fallback (formula-stratified, int-based fracs).

    Matches the historical ``eval_val_attn_resunet.get_val_keys`` algorithm
    used for experiments that predate split manifests. Prefer reading
    ``logs/split_val_keys.json`` when available.
    """
    ordered = sorted(all_keys)
    rng = np.random.default_rng(seed)
    by_formula: dict[str, list[str]] = {}
    for key in ordered:
        formula = formulas_by_key.get(key)
        if formula is None:
            continue
        by_formula.setdefault(str(formula), []).append(key)
    train_keys: list[str] = []
    val_keys: list[str] = []
    for mols in by_formula.values():
        rng.shuffle(mols)
        n = len(mols)
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac)) if val_frac > 0 else 0
        train_keys.extend(mols[:n_train])
        if n_val > 0:
            val_keys.extend(mols[n_train : n_train + n_val])
    return val_keys
