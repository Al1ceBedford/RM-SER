#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Extract interpretable utterance-level acoustic/physical features from the
locally downloaded AbstractTTS/PODCAST parquet shards.

Design goals
------------
1. Stream parquet shards instead of loading the full ~27 GB dataset.
2. Preserve physical amplitude: only remove DC and resample; no loudness
   normalization, dynamic compression, or strong denoising.
3. Write one resumable output parquet per input shard.
4. Emit measurement-quality fields and failure reasons.
5. Keep features pair-specific for Sad-Neutral, Happy-Neutral, Anger-Fear.

Notes
-----
- The dataset uses the label "angry"; the research plan calls the pair
  "Anger-Fear".
- True articulation rate requires phoneme alignment. This extractor emits
  articulation_rate_proxy_wps = word count / voiced duration.
- True phone-conditioned F1/F2 residuals require speaker IDs and forced
  alignment. This extractor emits raw utterance-level formant statistics.
- CPP is a reproducible cepstral approximation, not an exact Praat CPPS clone.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

try:
    import parselmouth  # praat-parselmouth
except Exception:
    parselmouth = None


EPS = 1e-10

# Metadata columns retained when present.
META_COLUMNS = [
    "file",
    "major_emotion",
    "gender",
    "transcription",
    "EmoAct",
    "EmoVal",
    "EmoDom",
    "speaking_rate",
    "pitch_mean",
    "pitch_std",
    "rms",
    "relative_db",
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

FLOAT_FEATURES = [
    # Audit / quality
    "duration_s",
    "source_sample_rate",
    "analysis_sample_rate",
    "peak_abs",
    "clip_ratio",
    "voiced_coverage",
    "pitch_coverage",
    "formant_coverage",
    "snr_est_db",
    # Sad-Neutral
    "energy_slope_db_per_s",
    "end_energy_delta_db",
    "pause_ratio",
    "mean_pause_s",
    "max_pause_s",
    "articulation_rate_proxy_wps",
    "beta_500_1500_db_per_khz",
    "cpp_median",
    "cpp_iqr",
    "tv_f0",
    # Happy-Neutral
    "f1_median_hz",
    "f1_iqr_hz",
    "f2_median_hz",
    "f2_iqr_hz",
    "f0_range_log",
    "envelope_cv",
    "hf_lf_ratio_db",
    # Anger-Fear
    "hnr_median_db",
    "hnr_iqr_db",
    "hnr_p10_db",
    "h1_h2_db",
    "beta_0_500_db_per_khz",
    "burst_rate_hz",
    "burst_duration_mean_s",
    "burst_area_mean",
    "burst_interval_cv",
    "burst_attack_mean_s",
    "burst_recovery_mean_s",
    "rho_f0_energy",
    "tau_f0_energy_ms",
    "f0_energy_peak_width_ms",
]

META_STRING_COLUMNS = ["file", "major_emotion", "gender", "transcription"]
META_FLOAT_COLUMNS = [c for c in META_COLUMNS if c not in META_STRING_COLUMNS]

OUTPUT_SCHEMA = pa.schema(
    [pa.field(c, pa.string()) for c in META_STRING_COLUMNS]
    + [pa.field(c, pa.float64()) for c in META_FLOAT_COLUMNS]
    + [
        pa.field("utterance_id", pa.string()),
        pa.field("recording_group_id", pa.string()),
        pa.field("praat_available", pa.bool_()),
    ]
    + [pa.field(c, pa.float64()) for c in FLOAT_FEATURES]
    + [
        pa.field("extraction_ok", pa.bool_()),
        pa.field("failure_reason", pa.string()),
    ]
)


@dataclass(frozen=True)
class ExtractConfig:
    sample_rate: int = 16000
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    vad_top_db: float = 35.0
    pitch_floor: float = 60.0
    pitch_ceiling_male: float = 350.0
    pitch_ceiling_female: float = 500.0
    pitch_ceiling_unknown: float = 450.0
    formant_ceiling_male: float = 5000.0
    formant_ceiling_female: float = 5500.0
    formant_ceiling_unknown: float = 5500.0
    max_coupling_lag_ms: int = 200
    min_duration_s: float = 0.25


_WORKER_CONFIG: Optional[ExtractConfig] = None
_WORKER_DATA_ROOT: Optional[str] = None
_WORKER_SHARD_DIR: Optional[str] = None


def _init_worker(config_dict: Dict[str, Any], data_root: str, shard_dir: str) -> None:
    global _WORKER_CONFIG, _WORKER_DATA_ROOT, _WORKER_SHARD_DIR
    _WORKER_CONFIG = ExtractConfig(**config_dict)
    _WORKER_DATA_ROOT = data_root
    _WORKER_SHARD_DIR = shard_dir


def _safe_float(x: Any) -> float:
    try:
        if x is None:
            return float("nan")
        y = float(x)
        return y if math.isfinite(y) else float("nan")
    except Exception:
        return float("nan")


def _nanpercentile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, q))


def _median_iqr(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    return float(np.median(x)), float(np.percentile(x, 75) - np.percentile(x, 25))


def _frame_signal(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    y = np.ascontiguousarray(y, dtype=np.float32)
    if y.size == 0:
        return np.empty((0, frame_length), dtype=np.float32)
    if y.size < frame_length:
        y = np.pad(y, (0, frame_length - y.size))
    n_frames = 1 + int(math.ceil((y.size - frame_length) / hop_length))
    target = (n_frames - 1) * hop_length + frame_length
    if target > y.size:
        y = np.pad(y, (0, target - y.size))
    shape = (n_frames, frame_length)
    strides = (y.strides[0] * hop_length, y.strides[0])
    return np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides).copy()


def _resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y.astype(np.float32, copy=False)
    ratio = Fraction(target_sr, orig_sr).limit_denominator(1000)
    out = resample_poly(y, ratio.numerator, ratio.denominator)
    return np.asarray(out, dtype=np.float32)


def _resolve_audio_path(path_value: str, data_root: str, shard_dir: str) -> Path:
    p = Path(path_value)
    candidates = [
        p,
        Path(shard_dir) / p,
        Path(data_root) / p,
        Path(data_root) / "data" / p,
        Path(data_root) / "audio" / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Audio path not found: {path_value!r}; tried: " + ", ".join(str(c) for c in candidates)
    )


def _decode_audio(audio_value: Any, data_root: str, shard_dir: str) -> Tuple[np.ndarray, int]:
    """
    Hugging Face Audio in parquet is normally a struct:
      {"bytes": b"...", "path": "name.wav"}
    but this also supports raw bytes and standalone paths.
    """
    payload: Optional[bytes] = None
    path_value: Optional[str] = None

    if isinstance(audio_value, Mapping):
        raw = audio_value.get("bytes")
        if raw is not None:
            payload = bytes(raw)
        p = audio_value.get("path")
        if p:
            path_value = str(p)
    elif isinstance(audio_value, (bytes, bytearray, memoryview)):
        payload = bytes(audio_value)
    elif isinstance(audio_value, str):
        path_value = audio_value
    else:
        # pyarrow StructScalar or similar
        if hasattr(audio_value, "as_py"):
            return _decode_audio(audio_value.as_py(), data_root, shard_dir)

    source: Any
    if payload is not None:
        source = io.BytesIO(payload)
    elif path_value:
        source = str(_resolve_audio_path(path_value, data_root, shard_dir))
    else:
        raise ValueError(f"Unsupported or empty audio value: {type(audio_value)!r}")

    y, sr = sf.read(source, dtype="float32", always_2d=True)
    if y.size == 0:
        raise ValueError("Decoded audio is empty")
    y = y.mean(axis=1, dtype=np.float32)
    return np.asarray(y, dtype=np.float32), int(sr)


def _derive_recording_group_id(file_name: str) -> str:
    """
    For names such as session_A_001.wav, returns session_A.
    This is a recording/session grouping hint, NOT a reliable speaker ID.
    """
    stem = Path(file_name).stem
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else stem


def _gender_pitch_ceiling(gender: str, cfg: ExtractConfig) -> float:
    g = (gender or "").strip().lower()
    if g.startswith("m"):
        return cfg.pitch_ceiling_male
    if g.startswith("f"):
        return cfg.pitch_ceiling_female
    return cfg.pitch_ceiling_unknown


def _gender_formant_ceiling(gender: str, cfg: ExtractConfig) -> float:
    g = (gender or "").strip().lower()
    if g.startswith("m"):
        return cfg.formant_ceiling_male
    if g.startswith("f"):
        return cfg.formant_ceiling_female
    return cfg.formant_ceiling_unknown


def _robust_energy_vad(rms: np.ndarray, top_db: float, min_active_frames: int = 2) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    db = 20.0 * np.log10(np.maximum(rms, EPS))
    finite = np.isfinite(db)
    if not finite.any():
        return np.zeros_like(rms, dtype=bool)
    threshold = float(np.nanmax(db[finite]) - top_db)
    active = db >= threshold

    # Remove isolated one-frame activity and bridge one-frame holes.
    if active.size >= 3:
        bridged = active.copy()
        bridged[1:-1] |= active[:-2] & active[2:]
        active = bridged
        cleaned = active.copy()
        isolated = active[1:-1] & ~active[:-2] & ~active[2:]
        isolated_indices = np.flatnonzero(isolated) + 1
        cleaned[isolated_indices] = False
        active = cleaned

    if int(active.sum()) < min_active_frames:
        # Fallback: retain the top-energy quarter rather than failing completely.
        q = np.percentile(rms, 75)
        active = rms >= q
    return active


def _trim_to_activity(
    frames: np.ndarray,
    rms: np.ndarray,
    active: np.ndarray,
    hop_length: int,
    frame_length: int,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return frames, rms, active, 0
    first, last = int(idx[0]), int(idx[-1])
    sample_start = first * hop_length
    sample_end = min(y.size, last * hop_length + frame_length)
    y_trim = y[sample_start:sample_end]
    frames_trim = _frame_signal(y_trim, frame_length, hop_length)
    rms_trim = np.sqrt(np.mean(frames_trim.astype(np.float64) ** 2, axis=1) + EPS)
    active_trim = _robust_energy_vad(rms_trim, top_db=35.0)
    return frames_trim, rms_trim, active_trim, sample_start


def _run_lengths(mask: np.ndarray) -> List[Tuple[bool, int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    changes = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, mask.size]
    return [(bool(mask[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def _spectral_slope(
    freqs: np.ndarray,
    power: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if band.sum() < 5:
        return float("nan")
    x = freqs[band] / 1000.0
    y = 10.0 * np.log10(np.maximum(power[band], EPS))
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 5:
        return float("nan")
    return float(np.polyfit(x[finite], y[finite], 1)[0])


def _cpp_per_frame(
    voiced_frames: np.ndarray,
    sr: int,
    pitch_floor: float,
    pitch_ceiling: float,
) -> np.ndarray:
    if voiced_frames.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    window = np.hanning(voiced_frames.shape[1]).astype(np.float64)
    n_fft = int(2 ** math.ceil(math.log2(max(512, voiced_frames.shape[1]))))
    min_q = max(1, int(sr / pitch_ceiling))
    max_q = min(n_fft // 2 - 1, int(sr / pitch_floor))
    if max_q <= min_q + 3:
        return np.empty(0, dtype=np.float64)

    values: List[float] = []
    q_idx = np.arange(min_q, max_q + 1)
    for frame in voiced_frames:
        spectrum = np.fft.rfft(frame.astype(np.float64) * window, n=n_fft)
        log_power_db = 10.0 * np.log10(np.maximum(np.abs(spectrum) ** 2, EPS))
        cep = np.fft.irfft(log_power_db, n=n_fft)
        segment = cep[min_q : max_q + 1]
        if not np.isfinite(segment).all():
            continue
        peak_local = int(np.argmax(segment))
        peak_idx = min_q + peak_local
        # Cepstral baseline over the pitch-search quefrency region.
        coeff = np.polyfit(q_idx, segment, 1)
        baseline = np.polyval(coeff, peak_idx)
        values.append(float(cep[peak_idx] - baseline))
    return np.asarray(values, dtype=np.float64)


def _pitch_hnr_formants(
    y: np.ndarray,
    sr: int,
    gender: str,
    cfg: ExtractConfig,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "pitch_times": np.empty(0, dtype=np.float64),
        "f0": np.empty(0, dtype=np.float64),
        "hnr": np.empty(0, dtype=np.float64),
        "f1": np.empty(0, dtype=np.float64),
        "f2": np.empty(0, dtype=np.float64),
    }
    if parselmouth is None:
        return result

    pitch_ceiling = _gender_pitch_ceiling(gender, cfg)
    formant_ceiling = _gender_formant_ceiling(gender, cfg)
    time_step = cfg.hop_ms / 1000.0
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)

    pitch = snd.to_pitch_ac(
        time_step=time_step,
        pitch_floor=cfg.pitch_floor,
        pitch_ceiling=pitch_ceiling,
        very_accurate=False,
    )
    times = np.asarray(pitch.xs(), dtype=np.float64)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    f0[(f0 < cfg.pitch_floor) | (f0 > pitch_ceiling)] = np.nan
    result["pitch_times"] = times
    result["f0"] = f0

    try:
        harmonicity = snd.to_harmonicity_cc(
            time_step=time_step,
            minimum_pitch=cfg.pitch_floor,
            silence_threshold=0.1,
            periods_per_window=4.5,
        )
        hnr_times = np.asarray(harmonicity.xs(), dtype=np.float64)
        hnr_vals = np.asarray(harmonicity.values[0], dtype=np.float64)
        hnr_vals[hnr_vals < -100.0] = np.nan
        if hnr_times.size and times.size:
            valid = np.isfinite(hnr_vals)
            if valid.sum() >= 2:
                result["hnr"] = np.interp(
                    times,
                    hnr_times[valid],
                    hnr_vals[valid],
                    left=np.nan,
                    right=np.nan,
                )
    except Exception:
        pass

    try:
        formant = snd.to_formant_burg(
            time_step=time_step,
            max_number_of_formants=5.0,
            maximum_formant=formant_ceiling,
            window_length=0.025,
            pre_emphasis_from=50.0,
        )
        f1 = np.full(times.shape, np.nan, dtype=np.float64)
        f2 = np.full(times.shape, np.nan, dtype=np.float64)
        valid_pitch = np.isfinite(f0)
        for i in np.flatnonzero(valid_pitch):
            t = float(times[i])
            v1 = formant.get_value_at_time(1, t)
            v2 = formant.get_value_at_time(2, t)
            if v1 is not None and 150.0 <= v1 <= 1500.0:
                f1[i] = float(v1)
            if v2 is not None and 500.0 <= v2 <= 4000.0:
                f2[i] = float(v2)
        result["f1"] = f1
        result["f2"] = f2
    except Exception:
        pass

    return result


def _h1_h2(
    frames: np.ndarray,
    frame_times: np.ndarray,
    f0_times: np.ndarray,
    f0: np.ndarray,
    sr: int,
) -> float:
    valid_pitch = np.isfinite(f0)
    if valid_pitch.sum() < 2 or frames.shape[0] == 0:
        return float("nan")
    interp_f0 = np.interp(
        frame_times,
        f0_times[valid_pitch],
        f0[valid_pitch],
        left=np.nan,
        right=np.nan,
    )
    window = np.hanning(frames.shape[1])
    n_fft = int(2 ** math.ceil(math.log2(max(1024, frames.shape[1]))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    vals: List[float] = []
    for frame, f in zip(frames, interp_f0):
        if not np.isfinite(f) or 2.0 * f >= sr / 2:
            continue
        mag = np.abs(np.fft.rfft(frame.astype(np.float64) * window, n=n_fft))
        # Maximum in a narrow neighborhood is more stable than one nearest bin.
        bw = max(15.0, f * 0.08)
        b1 = (freqs >= f - bw) & (freqs <= f + bw)
        b2 = (freqs >= 2 * f - bw) & (freqs <= 2 * f + bw)
        if not b1.any() or not b2.any():
            continue
        a1 = float(np.max(mag[b1]))
        a2 = float(np.max(mag[b2]))
        vals.append(20.0 * math.log10((a1 + EPS) / (a2 + EPS)))
    return float(np.median(vals)) if vals else float("nan")


def _burst_features(
    rms: np.ndarray,
    hop_s: float,
) -> Dict[str, float]:
    out = {
        "burst_rate_hz": float("nan"),
        "burst_duration_mean_s": float("nan"),
        "burst_area_mean": float("nan"),
        "burst_interval_cv": float("nan"),
        "burst_attack_mean_s": float("nan"),
        "burst_recovery_mean_s": float("nan"),
    }
    if rms.size < 5:
        return out

    # Short median smoothing without changing the broad envelope.
    smooth = rms.copy()
    if rms.size >= 3:
        smooth[1:-1] = np.median(np.stack([rms[:-2], rms[1:-1], rms[2:]], axis=1), axis=1)
    q25, q75 = np.percentile(smooth, [25, 75])
    threshold = q75 + 1.5 * (q75 - q25)
    burst_mask = smooth > threshold
    segments = [(s, e) for state, s, e in _run_lengths(burst_mask) if state]
    duration_total = rms.size * hop_s
    if not segments:
        out["burst_rate_hz"] = 0.0
        return out

    durations = []
    areas = []
    attacks = []
    recoveries = []
    centers = []
    for s, e in segments:
        seg = smooth[s:e]
        if seg.size == 0:
            continue
        peak = int(np.argmax(seg))
        durations.append((e - s) * hop_s)
        areas.append(float(np.sum(np.maximum(seg - threshold, 0.0)) * hop_s))
        attacks.append(peak * hop_s)
        recoveries.append((seg.size - 1 - peak) * hop_s)
        centers.append((s + peak) * hop_s)

    out["burst_rate_hz"] = len(durations) / max(duration_total, EPS)
    out["burst_duration_mean_s"] = float(np.mean(durations))
    out["burst_area_mean"] = float(np.mean(areas))
    out["burst_attack_mean_s"] = float(np.mean(attacks))
    out["burst_recovery_mean_s"] = float(np.mean(recoveries))
    if len(centers) >= 3:
        intervals = np.diff(centers)
        out["burst_interval_cv"] = float(np.std(intervals) / (np.mean(intervals) + EPS))
    return out


def _f0_energy_coupling(
    pitch_times: np.ndarray,
    f0: np.ndarray,
    frame_times: np.ndarray,
    rms: np.ndarray,
    active: np.ndarray,
    hop_s: float,
    max_lag_ms: int,
) -> Dict[str, float]:
    out = {
        "rho_f0_energy": float("nan"),
        "tau_f0_energy_ms": float("nan"),
        "f0_energy_peak_width_ms": float("nan"),
    }
    valid_pitch = np.isfinite(f0) & (f0 > 0)
    if valid_pitch.sum() < 5 or rms.size < 5:
        return out

    interp_f0 = np.interp(
        frame_times,
        pitch_times[valid_pitch],
        f0[valid_pitch],
        left=np.nan,
        right=np.nan,
    )
    log_f0 = np.log(np.maximum(interp_f0, EPS))
    log_e = np.log(np.maximum(rms, EPS))
    d_f0 = np.diff(log_f0)
    d_e = np.diff(log_e)
    active_pairs = active[:-1] & active[1:]
    base_valid = active_pairs & np.isfinite(d_f0) & np.isfinite(d_e)
    if base_valid.sum() < 8:
        return out

    max_lag = int(round((max_lag_ms / 1000.0) / hop_s))
    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.full(lags.shape, np.nan, dtype=np.float64)

    for i, lag in enumerate(lags):
        if lag < 0:
            x = d_f0[-lag:]
            y = d_e[: lag or None]
            m = base_valid[-lag:] & base_valid[: lag or None]
        elif lag > 0:
            x = d_f0[:-lag]
            y = d_e[lag:]
            m = base_valid[:-lag] & base_valid[lag:]
        else:
            x = d_f0
            y = d_e
            m = base_valid

        if m.sum() < 8:
            continue
        xv = x[m]
        yv = y[m]
        xs = np.std(xv)
        ys = np.std(yv)
        if xs < EPS or ys < EPS:
            continue
        corrs[i] = float(np.corrcoef(xv, yv)[0, 1])

    if not np.isfinite(corrs).any():
        return out
    peak_i = int(np.nanargmax(np.abs(corrs)))
    peak = float(corrs[peak_i])
    out["rho_f0_energy"] = abs(peak)
    out["tau_f0_energy_ms"] = float(lags[peak_i] * hop_s * 1000.0)

    # Width of the absolute-correlation peak above half maximum.
    half = abs(peak) * 0.5
    above = np.isfinite(corrs) & (np.abs(corrs) >= half)
    left = peak_i
    right = peak_i
    while left - 1 >= 0 and above[left - 1]:
        left -= 1
    while right + 1 < above.size and above[right + 1]:
        right += 1
    out["f0_energy_peak_width_ms"] = float((right - left + 1) * hop_s * 1000.0)
    return out


def _count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or ""))


def _extract_one(
    row: Dict[str, Any], cfg: ExtractConfig, data_root: str, shard_dir: str
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    failures: List[str] = []

    # Retain metadata without nested audio.
    for key in META_COLUMNS:
        if key in row:
            value = row.get(key)
            if isinstance(value, np.generic):
                value = value.item()
            out[key] = value

    file_name = str(row.get("file") or "")
    out["utterance_id"] = Path(file_name).stem if file_name else ""
    out["recording_group_id"] = _derive_recording_group_id(file_name) if file_name else ""
    out["praat_available"] = bool(parselmouth is not None)

    for name in FLOAT_FEATURES:
        out[name] = float("nan")

    try:
        y_orig, orig_sr = _decode_audio(row.get("audio"), data_root, shard_dir)
        out["source_sample_rate"] = float(orig_sr)
        out["duration_s"] = float(y_orig.size / max(orig_sr, 1))
        out["peak_abs"] = float(np.max(np.abs(y_orig)))
        out["clip_ratio"] = float(np.mean(np.abs(y_orig) >= 0.999))

        if out["duration_s"] < cfg.min_duration_s:
            raise ValueError(f"Audio shorter than {cfg.min_duration_s:.2f}s")

        # Physical-measurement copy: remove DC, resample, preserve scale.
        y = y_orig.astype(np.float32) - np.float32(np.mean(y_orig))
        y = _resample(y, orig_sr, cfg.sample_rate)
        out["analysis_sample_rate"] = float(cfg.sample_rate)

        frame_length = max(64, int(round(cfg.frame_ms / 1000.0 * cfg.sample_rate)))
        hop_length = max(16, int(round(cfg.hop_ms / 1000.0 * cfg.sample_rate)))
        hop_s = hop_length / cfg.sample_rate

        frames0 = _frame_signal(y, frame_length, hop_length)
        rms0 = np.sqrt(np.mean(frames0.astype(np.float64) ** 2, axis=1) + EPS)
        active0 = _robust_energy_vad(rms0, cfg.vad_top_db)
        idx = np.flatnonzero(active0)
        if idx.size:
            sample_start = int(idx[0] * hop_length)
            sample_end = min(y.size, int(idx[-1] * hop_length + frame_length))
            y = y[sample_start:sample_end]

        frames = _frame_signal(y, frame_length, hop_length)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)
        active = _robust_energy_vad(rms, cfg.vad_top_db)
        n_frames = frames.shape[0]
        frame_times = (np.arange(n_frames) * hop_length + frame_length / 2) / cfg.sample_rate
        out["voiced_coverage"] = float(np.mean(active)) if active.size else float("nan")

        # Pause statistics inside the trimmed utterance.
        silent_runs = [(s, e) for state, s, e in _run_lengths(active) if not state and (e - s) >= 2]
        pause_durations = np.asarray([(e - s) * hop_s for s, e in silent_runs])
        out["pause_ratio"] = float(1.0 - np.mean(active)) if active.size else float("nan")
        out["mean_pause_s"] = float(np.mean(pause_durations)) if pause_durations.size else 0.0
        out["max_pause_s"] = float(np.max(pause_durations)) if pause_durations.size else 0.0

        # Energy trend using active frames only.
        rms_db = 20.0 * np.log10(np.maximum(rms, EPS))
        if active.sum() >= 3:
            out["energy_slope_db_per_s"] = float(
                np.polyfit(frame_times[active], rms_db[active], 1)[0]
            )
            active_vals = rms_db[active]
            q = max(1, int(math.ceil(active_vals.size * 0.25)))
            out["end_energy_delta_db"] = float(
                np.median(active_vals[-q:]) - np.median(active_vals[:q])
            )

        voiced_duration = float(active.sum() * hop_s)
        text = str(row.get("transcription") or "")
        if voiced_duration > 0:
            out["articulation_rate_proxy_wps"] = _count_words(text) / voiced_duration

        out["envelope_cv"] = float(np.std(rms) / (np.mean(rms) + EPS))

        # Spectrum and slopes.
        window = np.hanning(frame_length).astype(np.float64)
        n_fft = int(2 ** math.ceil(math.log2(max(512, frame_length))))
        spec = np.fft.rfft(frames.astype(np.float64) * window[None, :], n=n_fft, axis=1)
        power_frames = np.abs(spec) ** 2
        if active.any():
            power = np.median(power_frames[active], axis=0)
        else:
            power = np.median(power_frames, axis=0)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / cfg.sample_rate)
        out["beta_0_500_db_per_khz"] = _spectral_slope(freqs, power, 50.0, 500.0)
        out["beta_500_1500_db_per_khz"] = _spectral_slope(freqs, power, 500.0, 1500.0)
        lf = float(np.sum(power[(freqs >= 50.0) & (freqs < 1500.0)]))
        hf = float(np.sum(power[(freqs >= 1500.0) & (freqs <= 4000.0)]))
        out["hf_lf_ratio_db"] = 10.0 * math.log10((hf + EPS) / (lf + EPS))

        # Energy-based SNR estimate.
        if active.any() and (~active).sum() >= 2:
            speech_power = float(np.median(rms[active] ** 2))
            noise_power = float(np.median(rms[~active] ** 2))
            out["snr_est_db"] = 10.0 * math.log10((speech_power + EPS) / (noise_power + EPS))

        gender = str(row.get("gender") or "")
        praat = _pitch_hnr_formants(y, cfg.sample_rate, gender, cfg)
        pitch_times = praat["pitch_times"]
        f0 = praat["f0"]
        valid_f0 = np.isfinite(f0) & (f0 > 0)
        out["pitch_coverage"] = float(np.mean(valid_f0)) if f0.size else 0.0

        if valid_f0.sum() >= 3:
            log_f0 = np.log(f0[valid_f0])
            out["f0_range_log"] = float(np.percentile(log_f0, 95) - np.percentile(log_f0, 5))
            out["tv_f0"] = float(np.mean(np.abs(np.diff(log_f0))))

        hnr = np.asarray(praat["hnr"], dtype=np.float64)
        valid_hnr = np.isfinite(hnr)
        if valid_hnr.any():
            out["hnr_median_db"], out["hnr_iqr_db"] = _median_iqr(hnr[valid_hnr])
            out["hnr_p10_db"] = _nanpercentile(hnr[valid_hnr], 10)

        f1 = np.asarray(praat["f1"], dtype=np.float64)
        f2 = np.asarray(praat["f2"], dtype=np.float64)
        valid_formant = np.isfinite(f1) & np.isfinite(f2)
        out["formant_coverage"] = float(np.mean(valid_formant)) if f1.size else 0.0
        if np.isfinite(f1).any():
            out["f1_median_hz"], out["f1_iqr_hz"] = _median_iqr(f1)
        if np.isfinite(f2).any():
            out["f2_median_hz"], out["f2_iqr_hz"] = _median_iqr(f2)

        pitch_ceiling = _gender_pitch_ceiling(gender, cfg)
        cpp_vals = _cpp_per_frame(frames[active], cfg.sample_rate, cfg.pitch_floor, pitch_ceiling)
        if cpp_vals.size:
            out["cpp_median"], out["cpp_iqr"] = _median_iqr(cpp_vals)

        out["h1_h2_db"] = _h1_h2(
            frames[active],
            frame_times[active],
            pitch_times,
            f0,
            cfg.sample_rate,
        )

        out.update(_burst_features(rms, hop_s))
        out.update(
            _f0_energy_coupling(
                pitch_times,
                f0,
                frame_times,
                rms,
                active,
                hop_s,
                cfg.max_coupling_lag_ms,
            )
        )

        if parselmouth is None:
            failures.append("praat_parselmouth_not_installed")
        if out["pitch_coverage"] < 0.2:
            failures.append("low_pitch_coverage")
        if out["formant_coverage"] < 0.2:
            failures.append("low_formant_coverage")
        if out["clip_ratio"] > 0.001:
            failures.append("possible_clipping")

        out["extraction_ok"] = True

    except Exception as exc:
        out["extraction_ok"] = False
        failures.append(f"{type(exc).__name__}:{str(exc)[:240]}")

    out["failure_reason"] = "|".join(failures)
    return out


def _worker_extract(row: Dict[str, Any]) -> Dict[str, Any]:
    if _WORKER_CONFIG is None or _WORKER_DATA_ROOT is None or _WORKER_SHARD_DIR is None:
        raise RuntimeError("Worker was not initialized")
    return _extract_one(row, _WORKER_CONFIG, _WORKER_DATA_ROOT, _WORKER_SHARD_DIR)


def _normalize_output_record(record: Dict[str, Any]) -> Dict[str, Any]:
    # Arrow handles None better than numpy scalars and does not need inf.
    clean: Dict[str, Any] = {}
    for k, v in record.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        clean[k] = v
    return clean


def _write_records(
    writer: Optional[pq.ParquetWriter],
    records: List[Dict[str, Any]],
    output_path: Path,
) -> pq.ParquetWriter:
    records = [_normalize_output_record(r) for r in records]
    table = pa.Table.from_pylist(records, schema=OUTPUT_SCHEMA)
    if writer is None:
        writer = pq.ParquetWriter(
            output_path,
            OUTPUT_SCHEMA,
            compression="zstd",
            use_dictionary=True,
        )
    writer.write_table(table)
    return writer


def _select_input_columns(schema_names: Sequence[str]) -> List[str]:
    requested = ["audio"] + META_COLUMNS
    return [c for c in requested if c in schema_names]


def process_shard(
    shard_path: Path,
    output_path: Path,
    data_root: Path,
    cfg: ExtractConfig,
    workers: int,
    batch_size: int,
    emotions: Optional[set[str]],
    limit: Optional[int],
) -> Tuple[int, int]:
    pf = pq.ParquetFile(shard_path)
    columns = _select_input_columns(pf.schema_arrow.names)
    if "audio" not in columns:
        raise KeyError(f"{shard_path} does not contain an 'audio' column")

    writer: Optional[pq.ParquetWriter] = None
    seen = 0
    written = 0
    executor: Optional[ProcessPoolExecutor] = None
    try:
        if workers > 1:
            executor = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(asdict(cfg), str(data_root), str(shard_path.parent)),
            )

        for record_batch in pf.iter_batches(columns=columns, batch_size=batch_size):
            rows = record_batch.to_pylist()
            if emotions is not None:
                rows = [r for r in rows if str(r.get("major_emotion") or "").lower() in emotions]
            if limit is not None:
                remaining = limit - seen
                if remaining <= 0:
                    break
                rows = rows[:remaining]

            seen += len(rows)
            if not rows:
                continue

            if executor is not None:
                results = list(executor.map(_worker_extract, rows, chunksize=4))
            else:
                results = [
                    _extract_one(r, cfg, str(data_root), str(shard_path.parent)) for r in rows
                ]

            writer = _write_records(writer, results, output_path)
            written += len(results)
            ok = sum(bool(r.get("extraction_ok")) for r in results)
            print(
                f"  batch: {len(results):5d} rows | ok={ok:5d} | written={written:7d}",
                flush=True,
            )
            if limit is not None and seen >= limit:
                break
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        if writer is not None:
            writer.close()

    # A filtered shard may have no rows.
    if writer is None:
        empty = pa.Table.from_pylist([], schema=OUTPUT_SCHEMA)
        pq.write_table(empty, output_path, compression="zstd")
    return seen, written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract pair-specific physical speech features from local PODCAST parquet files."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing local AbstractTTS/PODCAST shards.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for one physical-feature parquet per input shard.",
    )
    parser.add_argument(
        "--glob",
        default="train-*.parquet",
        help="Recursive shard filename glob (default: train-*.parquet).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
        help="Worker processes. Use 1 for easiest debugging.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--emotions",
        nargs="*",
        default=None,
        help="Optional major_emotion filter, e.g. sad neutral happy angry fear.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum extracted rows per shard; useful for a smoke test.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--vad-top-db", type=float, default=35.0)
    parser.add_argument("--pitch-floor", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(data_root.rglob(args.glob))
    shards = [p for p in shards if output_dir not in p.parents]
    if not shards:
        print(
            f"No parquet shards matched {args.glob!r} below {data_root}",
            file=sys.stderr,
        )
        return 2

    cfg = ExtractConfig(
        sample_rate=args.sample_rate,
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        vad_top_db=args.vad_top_db,
        pitch_floor=args.pitch_floor,
    )
    emotions = {e.strip().lower() for e in args.emotions} if args.emotions else None

    manifest = {
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "num_shards": len(shards),
        "glob": args.glob,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "emotions": sorted(emotions) if emotions else "all",
        "config": asdict(cfg),
        "praat_parselmouth_importable_in_parent": bool(parselmouth is not None),
    }
    (output_dir / "extraction_config.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Found {len(shards)} shards.")
    print(f"Output: {output_dir}")
    if emotions:
        print(f"Emotion filter: {sorted(emotions)}")
    if parselmouth is None:
        raise RuntimeError("Install praat-parselmouth before extracting the paper features.")

    total_written = 0
    failed_shards: List[Dict[str, str]] = []
    for i, shard in enumerate(shards, start=1):
        out_path = output_dir / f"{shard.stem}.physical.parquet"
        if out_path.exists() and not args.overwrite:
            print(f"[{i}/{len(shards)}] skip existing: {out_path.name}")
            continue

        tmp_path = out_path.with_suffix(out_path.suffix + ".partial")
        if tmp_path.exists():
            tmp_path.unlink()

        print(f"[{i}/{len(shards)}] {shard}")
        try:
            _, written = process_shard(
                shard_path=shard,
                output_path=tmp_path,
                data_root=data_root,
                cfg=cfg,
                workers=max(1, args.workers),
                batch_size=max(1, args.batch_size),
                emotions=emotions,
                limit=args.limit,
            )
            tmp_path.replace(out_path)
            total_written += written
            print(f"  done -> {out_path.name} ({written} rows)")
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            traceback.print_exc()
            failed_shards.append({"shard": str(shard), "error": repr(exc)})
            if tmp_path.exists():
                tmp_path.unlink()

    summary = {
        "total_new_rows_written": total_written,
        "failed_shards": failed_shards,
    }
    (output_dir / "extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failed_shards else 0


if __name__ == "__main__":
    raise SystemExit(main())
