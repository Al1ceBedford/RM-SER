from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_class_weights(
    soft_targets: np.ndarray,
    hard_targets: np.ndarray,
    mode: str,
    beta: float = 0.9999,
    max_weight: float = 5.0,
) -> np.ndarray:
    """Compute train-only class weights.

    Weights are normalized to mean one before optional clipping.  The training
    loss then averages weighted per-sample losses directly, so class weighting
    remains effective even when the micro-batch contains one sample.

    ``inverse`` and ``effective_num`` both use soft-label probability mass so
    ambiguous samples contribute fractionally instead of being forced into one
    hard class. ``hard_targets`` is retained for API compatibility and input
    validation.
    """

    soft_targets = np.asarray(soft_targets, dtype=np.float64)
    hard_targets = np.asarray(hard_targets, dtype=np.int64)
    if soft_targets.ndim != 2:
        raise ValueError("soft_targets must have shape (N, C).")
    if hard_targets.shape != (soft_targets.shape[0],):
        raise ValueError("hard_targets must have shape (N,).")
    class_count = soft_targets.shape[1]
    if mode == "none":
        return np.ones(class_count, dtype=np.float32)
    if mode == "inverse":
        counts = soft_targets.sum(axis=0)
        weights = 1.0 / np.maximum(counts, 1.0)
    elif mode == "effective_num":
        counts = np.maximum(soft_targets.sum(axis=0), 1.0)
        weights = (1.0 - beta) / np.maximum(1.0 - np.power(beta, counts), 1e-12)
    else:
        raise ValueError(f"Unsupported class balance mode: {mode}")
    weights /= np.mean(weights)
    weights = np.minimum(weights, float(max_weight))
    return weights.astype(np.float32)


def soft_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Weighted soft-label cross entropy with micro-batch invariant scaling.

    Class weights are applied to target probability mass, then the weighted
    per-sample losses are averaged.  We intentionally do not divide by the
    sum of the class weights inside each micro-batch; that normalization makes
    the effective objective depend on micro-batch composition and can cancel
    class weighting entirely for one-sample hard labels.
    """

    log_probabilities = F.log_softmax(logits, dim=-1)
    probabilities = log_probabilities.exp()
    weighted_targets = targets
    if class_weights is not None:
        weighted_targets = targets * class_weights.unsqueeze(0)
    per_sample = -(weighted_targets * log_probabilities).sum(dim=-1)
    if focal_gamma > 0:
        target_probability = (targets * probabilities).sum(dim=-1)
        per_sample = per_sample * (1.0 - target_probability).pow(focal_gamma)
    return per_sample.mean()


def hard_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Weighted hard-label cross entropy with direct per-sample averaging."""

    per_sample = F.cross_entropy(
        logits,
        targets,
        weight=class_weights,
        reduction="none",
    )
    if focal_gamma > 0:
        target_probability = F.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        per_sample = per_sample * (1.0 - target_probability).pow(focal_gamma)
    return per_sample.mean()


def ccc_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Batch CCC loss averaged across Arousal/Valence/Dominance.

    CCC is undefined for a one-sample batch because there is no within-batch
    variance or covariance.  Failing loudly prevents the auxiliary objective
    from silently disappearing, which happened in the legacy audio-only run.
    """

    if predictions.shape != targets.shape:
        raise ValueError(
            f"CCC prediction/target shapes differ: {predictions.shape} vs {targets.shape}."
        )
    if predictions.ndim != 2:
        raise ValueError("CCC expects tensors with shape (batch, dimensions).")
    if predictions.shape[0] < 2:
        raise ValueError(
            "CCC loss requires at least two samples in every training batch. "
            "Increase micro_batch_size or use a sampler that prevents singleton batches."
        )
    prediction_mean = predictions.mean(dim=0)
    target_mean = targets.mean(dim=0)
    prediction_centered = predictions - prediction_mean
    target_centered = targets - target_mean
    covariance = (prediction_centered * target_centered).mean(dim=0)
    denominator = (
        prediction_centered.square().mean(dim=0)
        + target_centered.square().mean(dim=0)
        + (prediction_mean - target_mean).square()
    )
    ccc = 2.0 * covariance / denominator.clamp_min(1e-8)
    return 1.0 - ccc.mean()


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    class_weights: torch.Tensor | None,
    soft_labels: bool,
    hard_target_source: str,
    focal_gamma: float,
    vad_weight: float,
    vad_ccc_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if soft_labels:
        emotion = soft_cross_entropy(
            outputs["emotion_logits"],
            batch["soft8"],
            class_weights=class_weights,
            focal_gamma=focal_gamma,
        )
    else:
        hard_key = "hard_soft" if hard_target_source == "soft_argmax" else "hard_major"
        emotion = hard_cross_entropy(
            outputs["emotion_logits"],
            batch[hard_key],
            class_weights=class_weights,
            focal_gamma=focal_gamma,
        )

    if vad_weight > 0:
        vad_smooth_l1 = F.smooth_l1_loss(outputs["vad"], batch["vad"])
        if vad_ccc_weight > 0:
            vad_ccc = ccc_loss(outputs["vad"], batch["vad"])
        else:
            vad_ccc = outputs["vad"].new_zeros(())
        vad = vad_smooth_l1 + vad_ccc_weight * vad_ccc
    else:
        vad_smooth_l1 = outputs["emotion_logits"].new_zeros(())
        vad_ccc = outputs["emotion_logits"].new_zeros(())
        vad = outputs["emotion_logits"].new_zeros(())
    total = emotion + vad_weight * vad
    components = {
        "loss": float(total.detach()),
        "emotion_loss": float(emotion.detach()),
        "vad_smooth_l1": float(vad_smooth_l1.detach()),
        "vad_ccc_loss": float(vad_ccc.detach()),
    }
    return total, components
