from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass
class PhysicalPreprocessor:
    feature_names: list[str]
    median: np.ndarray
    iqr: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def output_dim(self) -> int:
        # Standardized values plus one missing flag for every feature.
        return len(self.feature_names) * 2

    def transform(self, values: Sequence[float | None]) -> np.ndarray:
        array = np.asarray(
            [np.nan if value is None else float(value) for value in values],
            dtype=np.float32,
        )
        if array.shape != self.median.shape:
            raise ValueError(f"Expected {self.median.shape}, received {array.shape}.")
        missing = ~np.isfinite(array)
        filled = np.where(missing, self.median, array)
        clipped = np.clip(filled, self.lower, self.upper)
        scaled = (clipped - self.median) / self.iqr
        return np.concatenate([scaled, missing.astype(np.float32)]).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "median": self.median.tolist(),
            "iqr": self.iqr.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "output_dim": self.output_dim,
            "rule": "train-only 1/99 winsorization, median imputation, robust IQR scaling, missing masks",
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, value: dict) -> "PhysicalPreprocessor":
        return cls(
            feature_names=list(value["feature_names"]),
            median=np.asarray(value["median"], dtype=np.float32),
            iqr=np.asarray(value["iqr"], dtype=np.float32),
            lower=np.asarray(value["lower"], dtype=np.float32),
            upper=np.asarray(value["upper"], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PhysicalPreprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_array(values: np.ndarray, feature_names: Iterable[str]) -> PhysicalPreprocessor:
    values = np.asarray(values, dtype=np.float64)
    feature_names = list(feature_names)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError("Feature matrix shape does not match feature_names.")
    values = np.where(np.isfinite(values), values, np.nan)
    # No observations: use zero for all quantiles and the unit-IQR fallback below.
    values[:, np.isnan(values).all(axis=0)] = 0.0
    with np.errstate(all="ignore"):
        median = np.nanmedian(values, axis=0)
        q25 = np.nanpercentile(values, 25, axis=0)
        q75 = np.nanpercentile(values, 75, axis=0)
        lower = np.nanpercentile(values, 1, axis=0)
        upper = np.nanpercentile(values, 99, axis=0)
    invalid = ~np.isfinite(median)
    median[invalid] = 0.0
    lower[~np.isfinite(lower)] = median[~np.isfinite(lower)]
    upper[~np.isfinite(upper)] = median[~np.isfinite(upper)]
    iqr = q75 - q25
    iqr[~np.isfinite(iqr) | (np.abs(iqr) < 1e-8)] = 1.0
    return PhysicalPreprocessor(
        feature_names=feature_names,
        median=median.astype(np.float32),
        iqr=iqr.astype(np.float32),
        lower=lower.astype(np.float32),
        upper=upper.astype(np.float32),
    )
