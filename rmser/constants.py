from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

# Keep the official MSP-Podcast categorical baseline order.
CLASS_NAMES = [
    "Angry",
    "Sad",
    "Happy",
    "Surprise",
    "Fear",
    "Disgust",
    "Contempt",
    "Neutral",
]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

SOFT16_FIELDS = [
    "angry",
    "frustrated",
    "annoyed",
    "disappointed",
    "sad",
    "disgust",
    "depressed",
    "contempt",
    "confused",
    "concerned",
    "fear",
    "neutral",
    "surprise",
    "amused",
    "excited",
    "happy",
]

TARGET_GROUPS = {
    "Angry": ["angry", "frustrated", "annoyed"],
    "Sad": ["disappointed", "sad", "depressed"],
    "Happy": ["amused", "excited", "happy"],
    "Surprise": ["surprise"],
    "Fear": ["concerned", "fear"],
    "Disgust": ["disgust"],
    "Contempt": ["contempt"],
    "Neutral": ["confused", "neutral"],
}

MAJOR_EMOTION_TO_TARGET = {
    source: target for target, source_names in TARGET_GROUPS.items() for source in source_names
}

VAD_FIELDS = ["EmoAct", "EmoVal", "EmoDom"]

# Stable v1 excludes the highly-missing burst duration/area/interval features.
# Selection was done on train only; every feature remains configurable.
PHYSICAL_FEATURES_STABLE_V1 = [
    "speaking_rate",
    "pitch_mean",
    "pitch_std",
    "rms",
    "relative_db",
    "hf_lf_ratio_db",
    "cpp_iqr",
    "cpp_median",
    "beta_0_500_db_per_khz",
    "f1_median_hz",
    "f2_iqr_hz",
    "f0_range_log",
    "f1_iqr_hz",
    "envelope_cv",
    "beta_500_1500_db_per_khz",
    "articulation_rate_proxy_wps",
    "pause_ratio",
    "max_pause_s",
    "h1_h2_db",
    "mean_pause_s",
    "f2_median_hz",
    "energy_slope_db_per_s",
    "end_energy_delta_db",
    "hnr_median_db",
    "hnr_iqr_db",
    "hnr_p10_db",
    "tv_f0",
    "burst_rate_hz",
]

QUALITY_FEATURES = [
    "duration_s",
    "peak_abs",
    "clip_ratio",
    "voiced_coverage",
    "pitch_coverage",
    "formant_coverage",
    "snr_est_db",
]

FEATURE_SETS = {
    "stable_v1": PHYSICAL_FEATURES_STABLE_V1 + QUALITY_FEATURES,
}


def soft16_to_soft8(row: Mapping[str, float]) -> np.ndarray:
    values = np.asarray(
        [
            sum(float(row.get(field, 0.0) or 0.0) for field in TARGET_GROUPS[name])
            for name in CLASS_NAMES
        ],
        dtype=np.float32,
    )
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid 16-class soft label: mapped probability mass is not positive.")
    return values / total


def soft16_matrix_to_soft8(
    values: np.ndarray,
    source_fields: Sequence[str] = SOFT16_FIELDS,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(source_fields):
        raise ValueError(f"Expected shape (N, {len(source_fields)}), received {values.shape}.")
    field_index = {name: index for index, name in enumerate(source_fields)}
    mapped = np.stack(
        [
            values[:, [field_index[field] for field in TARGET_GROUPS[name]]].sum(axis=1)
            for name in CLASS_NAMES
        ],
        axis=1,
    )
    totals = mapped.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise ValueError("At least one mapped soft label has invalid probability mass.")
    return mapped / totals


def mapped_major_index(label: str) -> int:
    normalized = str(label).strip().lower()
    if normalized not in MAJOR_EMOTION_TO_TARGET:
        raise KeyError(f"Unknown major_emotion: {label!r}")
    return CLASS_TO_INDEX[MAJOR_EMOTION_TO_TARGET[normalized]]


def normalize_vad(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (3,):
        raise ValueError(f"Expected A/V/D shape (3,), received {values.shape}.")
    return np.clip((values - 1.0) / 6.0, 0.0, 1.0)
