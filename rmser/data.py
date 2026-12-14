from __future__ import annotations

import io
import math
import random
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import BatchSampler, DataLoader, Dataset

from .constants import (
    CLASS_NAMES,
    FEATURE_SETS,
    MAJOR_EMOTION_TO_TARGET,
    SOFT16_FIELDS,
    VAD_FIELDS,
    mapped_major_index,
    normalize_vad,
    soft16_matrix_to_soft8,
    soft16_to_soft8,
)
from .features import PhysicalPreprocessor, fit_array


def load_manifest(
    path: str | Path,
    limit: int | None = None,
    seed: int = 7,
) -> pd.DataFrame:
    manifest = pd.read_parquet(path)
    required = {
        "file",
        "shard_name",
        "row_in_shard",
        "recording_group",
        "major_emotion",
    }
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise KeyError(f"Manifest {path} is missing: {missing}")
    manifest = manifest.reset_index(drop=True)
    if limit is None or limit >= len(manifest):
        return manifest
    if limit <= 0:
        raise ValueError("Manifest limit must be positive.")

    # Limited-budget runs use a deterministic class-aware subset so every
    # mapped class is represented when possible. The selected rows are later
    # materialized and hashed by train.py for controlled comparisons.
    mapped = manifest["major_emotion"].map(
        lambda label: MAJOR_EMOTION_TO_TARGET[str(label).strip().lower()]
    )
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    per_class = max(1, limit // len(CLASS_NAMES))
    for class_name in CLASS_NAMES:
        candidates = manifest.index[mapped == class_name].to_numpy()
        take = min(per_class, len(candidates))
        if take:
            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
    if len(selected) < limit:
        remaining = np.setdiff1d(manifest.index.to_numpy(), np.asarray(selected))
        take = min(limit - len(selected), len(remaining))
        selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
    rng.shuffle(selected)
    return manifest.loc[selected[:limit]].reset_index(drop=True)


def physical_name_for_shard(shard_name: str) -> str:
    return Path(shard_name).stem + ".physical.parquet"


def fit_physical_from_manifest(
    manifest_path: str | Path,
    physical_dir: str | Path,
    feature_names: Sequence[str],
) -> PhysicalPreprocessor:
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = load_manifest(manifest_path)
    physical_root = Path(physical_dir)
    chunks = []
    columns = ["file", *feature_names]
    for shard_name, group in manifest.groupby("shard_name", sort=True):
        path = physical_root / physical_name_for_shard(shard_name)
        table = pq.read_table(path, columns=columns)
        row_indices = group["row_in_shard"].to_numpy(dtype=np.int64)
        selected = table.take(pa.array(row_indices))
        expected = group["file"].astype(str).tolist()
        actual = selected["file"].to_pylist()
        if actual != expected:
            raise RuntimeError(f"Physical feature row alignment failed for {path}.")
        frame = selected.select(feature_names).to_pandas()
        chunks.append(frame.to_numpy(dtype=np.float64, na_value=np.nan))
    values = np.concatenate(chunks, axis=0)
    return fit_array(values, feature_names)


def collect_targets(
    manifest_path: str | Path,
    raw_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = load_manifest(manifest_path)
    raw_root = Path(raw_dir)
    soft_chunks = []
    mapped_major_chunks = []
    for shard_name, group in manifest.groupby("shard_name", sort=True):
        table = pq.read_table(
            raw_root / shard_name,
            columns=["file", "major_emotion", *SOFT16_FIELDS],
        )
        selected = table.take(pa.array(group["row_in_shard"].to_numpy(dtype=np.int64)))
        expected = group["file"].astype(str).tolist()
        actual = selected["file"].to_pylist()
        if actual != expected:
            raise RuntimeError(f"Raw target row alignment failed for {shard_name}.")
        matrix16 = np.column_stack(
            [np.asarray(selected[field].to_numpy(), dtype=np.float32) for field in SOFT16_FIELDS]
        )
        soft_chunks.append(soft16_matrix_to_soft8(matrix16))
        mapped_major_chunks.append(
            np.asarray(
                [mapped_major_index(value) for value in selected["major_emotion"].to_pylist()],
                dtype=np.int64,
            )
        )
    soft8 = np.concatenate(soft_chunks, axis=0)
    soft_argmax = soft8.argmax(axis=1).astype(np.int64)
    mapped_major = np.concatenate(mapped_major_chunks, axis=0)
    return soft8, soft_argmax, mapped_major


class _ParquetTableCache:
    def __init__(self, max_items: int):
        self.max_items = max(1, int(max_items))
        self._items: OrderedDict[str, object] = OrderedDict()

    def get(self, path: Path, columns: Sequence[str]):
        import pyarrow.parquet as pq

        key = str(path)
        if key in self._items:
            value = self._items.pop(key)
            self._items[key] = value
            return value
        value = pq.read_table(path, columns=list(columns))
        self._items[key] = value
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return value


def _scalar(table, column: str, row: int):
    return table[column][row].as_py()


def _resolve_audio_path(path_value: str, raw_root: Path, shard_dir: Path) -> Path:
    path = Path(path_value)
    candidates = [
        path,
        shard_dir / path,
        raw_root / path,
        raw_root / "audio" / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(path_value)


def decode_audio(
    audio_value,
    raw_root: Path,
    shard_dir: Path,
    target_sample_rate: int,
) -> np.ndarray:
    import soundfile as sf

    payload = None
    path_value = None
    if isinstance(audio_value, Mapping):
        if audio_value.get("bytes") is not None:
            payload = bytes(audio_value["bytes"])
        if audio_value.get("path"):
            path_value = str(audio_value["path"])
    elif isinstance(audio_value, (bytes, bytearray, memoryview)):
        payload = bytes(audio_value)
    elif isinstance(audio_value, str):
        path_value = audio_value
    if payload is not None:
        source = io.BytesIO(payload)
    elif path_value:
        source = str(_resolve_audio_path(path_value, raw_root, shard_dir))
    else:
        raise ValueError("Audio value has neither bytes nor a resolvable path.")

    waveform, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError("Decoded waveform is empty.")
    if sample_rate != target_sample_rate:
        divisor = math.gcd(int(sample_rate), int(target_sample_rate))
        waveform = resample_poly(
            waveform,
            target_sample_rate // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
    return waveform


class ParquetEmotionDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        raw_dir: str | Path,
        physical_dir: str | Path,
        sample_rate: int,
        max_audio_seconds: float,
        waveform_mean: float,
        waveform_std: float,
        text_enabled: bool,
        physical_enabled: bool,
        physical_preprocessor: PhysicalPreprocessor | None,
        cache_shards: int = 1,
        limit: int | None = None,
        seed: int = 7,
    ):
        self.manifest_path = Path(manifest_path)
        self.manifest = load_manifest(self.manifest_path, limit=limit, seed=seed)
        self.raw_dir = Path(raw_dir)
        self.physical_dir = Path(physical_dir)
        self.sample_rate = int(sample_rate)
        self.max_samples = int(round(max_audio_seconds * sample_rate))
        self.waveform_mean = float(waveform_mean)
        self.waveform_std = float(waveform_std)
        self.text_enabled = bool(text_enabled)
        self.physical_enabled = bool(physical_enabled)
        self.physical_preprocessor = physical_preprocessor
        if self.physical_enabled and self.physical_preprocessor is None:
            raise ValueError("physical_enabled requires a fitted preprocessor.")
        self.raw_cache = _ParquetTableCache(cache_shards)
        self.physical_cache = _ParquetTableCache(cache_shards)
        self.raw_columns = [
            "file",
            "audio",
            "major_emotion",
            *SOFT16_FIELDS,
            *VAD_FIELDS,
        ]
        if self.text_enabled:
            self.raw_columns.append("transcription")
        self.physical_columns = (
            ["file", *self.physical_preprocessor.feature_names] if self.physical_enabled else []
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def shard_groups(self) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, shard_name in enumerate(self.manifest["shard_name"].astype(str)):
            groups[shard_name].append(index)
        return dict(groups)

    def __getitem__(self, index: int) -> dict:
        entry = self.manifest.iloc[index]
        shard_name = str(entry["shard_name"])
        row = int(entry["row_in_shard"])
        expected_file = str(entry["file"])
        raw_path = self.raw_dir / shard_name
        raw = self.raw_cache.get(raw_path, self.raw_columns)
        actual_file = str(_scalar(raw, "file", row))
        if actual_file != expected_file:
            raise RuntimeError(
                f"Raw row mismatch: expected {expected_file}, received {actual_file}."
            )
        waveform = decode_audio(
            _scalar(raw, "audio", row),
            self.raw_dir,
            raw_path.parent,
            self.sample_rate,
        )[: self.max_samples]
        waveform = ((waveform - self.waveform_mean) / (self.waveform_std + 1e-6)).astype(np.float32)
        raw_row = {field: _scalar(raw, field, row) for field in SOFT16_FIELDS}
        soft8 = soft16_to_soft8(raw_row)
        major = str(_scalar(raw, "major_emotion", row))
        vad = normalize_vad([_scalar(raw, field, row) for field in VAD_FIELDS])

        if self.physical_enabled:
            physical_path = self.physical_dir / physical_name_for_shard(shard_name)
            physical_table = self.physical_cache.get(
                physical_path,
                self.physical_columns,
            )
            physical_file = str(_scalar(physical_table, "file", row))
            if physical_file != expected_file:
                raise RuntimeError(
                    f"Physical row mismatch: expected {expected_file}, received {physical_file}."
                )
            physical_values = [
                _scalar(physical_table, name, row)
                for name in self.physical_preprocessor.feature_names
            ]
            physical = self.physical_preprocessor.transform(physical_values)
        else:
            physical = np.empty(0, dtype=np.float32)

        return {
            "file": expected_file,
            "waveform": waveform,
            "transcription": (
                str(_scalar(raw, "transcription", row) or "") if self.text_enabled else ""
            ),
            "soft8": soft8,
            "hard_soft": int(soft8.argmax()),
            "hard_major": mapped_major_index(major),
            "vad": vad,
            "physical": physical,
        }


class ShardGroupedBatchSampler(BatchSampler):
    def __init__(
        self,
        groups: dict[str, list[int]],
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool = False,
    ):
        self.groups = {name: list(indices) for name, indices in groups.items()}
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _planned_batches(self) -> list[list[int]]:
        """Create deterministic batches while avoiding per-shard singletons.

        Full batches remain shard-local for cache reuse. Remainders are pooled
        across shards and batched together at the end. This is important for
        CCC training because a one-sample batch has undefined covariance.
        """

        rng = random.Random(self.seed + self.epoch)
        shard_names = list(self.groups)
        if self.shuffle:
            rng.shuffle(shard_names)

        batches: list[list[int]] = []
        remainder_pool: list[int] = []
        for shard_name in shard_names:
            indices = list(self.groups[shard_name])
            if self.shuffle:
                rng.shuffle(indices)
            full_count = len(indices) // self.batch_size
            for batch_index in range(full_count):
                start = batch_index * self.batch_size
                batches.append(indices[start : start + self.batch_size])
            remainder_pool.extend(indices[full_count * self.batch_size :])

        if self.shuffle:
            rng.shuffle(remainder_pool)
        if not self.drop_last:
            for start in range(0, len(remainder_pool), self.batch_size):
                batches.append(remainder_pool[start : start + self.batch_size])

            # If the entire dataset leaves one final item, move one item from
            # the preceding batch so the last two batches both contain >= 2.
            if len(batches) >= 2 and len(batches[-1]) == 1:
                if len(batches[-2]) >= 3:
                    batches[-1].insert(0, batches[-2].pop())
                else:
                    batches[-2].extend(batches[-1])
                    batches.pop()
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._planned_batches()

    def __len__(self) -> int:
        return len(self._planned_batches())


def collate(items: list[dict], tokenizer, text_max_length: int, text_enabled: bool) -> dict:
    lengths = torch.tensor(
        [len(item["waveform"]) for item in items],
        dtype=torch.long,
    )
    max_length = int(lengths.max())
    waveforms = torch.zeros(len(items), max_length, dtype=torch.float32)
    attention_mask = torch.zeros(len(items), max_length, dtype=torch.long)
    for index, item in enumerate(items):
        length = len(item["waveform"])
        waveforms[index, :length] = torch.from_numpy(item["waveform"])
        attention_mask[index, :length] = 1
    if text_enabled:
        text_tokens = tokenizer(
            [item["transcription"] for item in items],
            padding=True,
            truncation=True,
            max_length=text_max_length,
            return_tensors="pt",
        )
    else:
        text_tokens = None
    return {
        "file": [item["file"] for item in items],
        "waveform": waveforms,
        "audio_attention_mask": attention_mask,
        "text_tokens": text_tokens,
        "soft8": torch.tensor(
            np.stack([item["soft8"] for item in items]),
            dtype=torch.float32,
        ),
        "hard_soft": torch.tensor(
            [item["hard_soft"] for item in items],
            dtype=torch.long,
        ),
        "hard_major": torch.tensor(
            [item["hard_major"] for item in items],
            dtype=torch.long,
        ),
        "vad": torch.tensor(
            np.stack([item["vad"] for item in items]),
            dtype=torch.float32,
        ),
        "physical": torch.tensor(
            np.stack([item["physical"] for item in items]),
            dtype=torch.float32,
        ),
    }


def build_loader(
    dataset: ParquetEmotionDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    tokenizer,
    text_max_length: int,
) -> tuple[DataLoader, ShardGroupedBatchSampler]:
    sampler = ShardGroupedBatchSampler(
        dataset.shard_groups(),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=partial(
            collate,
            tokenizer=tokenizer,
            text_max_length=text_max_length,
            text_enabled=dataset.text_enabled,
        ),
    )
    return loader, sampler


def selected_feature_names(feature_set: str) -> list[str]:
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Unknown physical feature set: {feature_set}")
    return list(FEATURE_SETS[feature_set])
