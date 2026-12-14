from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import CLASS_NAMES
from .losses import multitask_loss
from .metrics import emotion_metrics, vad_metrics
from .utils import move_batch


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
    precision: str,
    class_weights: torch.Tensor | None,
    task_config: dict,
    accumulation_steps: int,
    max_grad_norm: float,
    global_step: int,
) -> tuple[dict[str, float], int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, float] = defaultdict(float)
    sample_count = 0
    total_batches = len(loader)
    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        batch_size = int(batch["soft8"].shape[0])
        # The final accumulation window may contain fewer micro-batches. Scale
        # by its actual size so the last optimizer update is not underweighted.
        window_start = (batch_index // accumulation_steps) * accumulation_steps
        window_size = min(accumulation_steps, total_batches - window_start)
        with autocast_context(device, precision):
            outputs = model(
                waveform=batch["waveform"],
                audio_attention_mask=batch["audio_attention_mask"],
                text_tokens=batch["text_tokens"],
                physical=batch["physical"],
            )
            loss, components = multitask_loss(
                outputs,
                batch,
                class_weights=class_weights,
                soft_labels=task_config["soft_labels"],
                hard_target_source=task_config["hard_target_source"],
                focal_gamma=task_config["focal_gamma"],
                vad_weight=task_config["vad_weight"],
                vad_ccc_weight=task_config["vad_ccc_weight"],
            )
            scaled_loss = loss / window_size

        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss before optimizer update")
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = (batch_index + 1) % accumulation_steps == 0 or (
            batch_index + 1
        ) == total_batches
        if should_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

        for key, value in components.items():
            totals[key] += value * batch_size
        sample_count += batch_size
    return {key: value / max(sample_count, 1) for key, value in totals.items()}, global_step


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    device: torch.device,
    precision: str,
    hard_target_source: str,
    predictions_path: str | Path | None = None,
) -> dict:
    model.eval()
    files: list[str] = []
    probability_chunks = []
    soft_chunks = []
    hard_chunks = []
    vad_prediction_chunks = []
    vad_target_chunks = []
    gate_chunks = []
    hard_key = "hard_soft" if hard_target_source == "soft_argmax" else "hard_major"
    for batch in loader:
        files.extend(batch["file"])
        batch = move_batch(batch, device)
        with autocast_context(device, precision):
            outputs = model(
                waveform=batch["waveform"],
                audio_attention_mask=batch["audio_attention_mask"],
                text_tokens=batch["text_tokens"],
                physical=batch["physical"],
            )
        probability_chunks.append(
            torch.softmax(outputs["emotion_logits"], dim=-1).float().cpu().numpy()
        )
        soft_chunks.append(batch["soft8"].float().cpu().numpy())
        hard_chunks.append(batch[hard_key].cpu().numpy())
        vad_prediction_chunks.append(outputs["vad"].float().cpu().numpy())
        vad_target_chunks.append(batch["vad"].float().cpu().numpy())
        gate_chunks.append(outputs["gate_weights"].float().cpu().numpy())

    probabilities = np.concatenate(probability_chunks)
    soft_targets = np.concatenate(soft_chunks)
    hard_targets = np.concatenate(hard_chunks)
    vad_predictions = np.concatenate(vad_prediction_chunks)
    vad_targets = np.concatenate(vad_target_chunks)
    gates = np.concatenate(gate_chunks)
    result = {
        "emotion": emotion_metrics(
            probabilities,
            soft_targets,
            hard_targets,
            CLASS_NAMES,
        ),
        "vad": vad_metrics(vad_predictions, vad_targets),
        "mean_fusion_gates": gates.mean(axis=0).tolist(),
        "sample_count": len(files),
    }
    if predictions_path is not None:
        destination = Path(predictions_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        predicted = probabilities.argmax(axis=1)
        frame = pd.DataFrame(
            {
                "file": files,
                "target_index": hard_targets,
                "target_name": [CLASS_NAMES[index] for index in hard_targets],
                "prediction_index": predicted,
                "prediction_name": [CLASS_NAMES[index] for index in predicted],
            }
        )
        for index, class_name in enumerate(CLASS_NAMES):
            frame[f"prob_{class_name}"] = probabilities[:, index]
            frame[f"soft_target_{class_name}"] = soft_targets[:, index]
        for index, name in enumerate(["A", "V", "D"]):
            frame[f"pred_{name}"] = vad_predictions[:, index]
            frame[f"target_{name}"] = vad_targets[:, index]
        frame.to_csv(destination, index=False)
    return result


def build_optimizer(model, config: dict) -> torch.optim.Optimizer:
    audio_lr = float(config["train"]["audio_learning_rate"])
    new_lr = float(config["train"]["new_module_learning_rate"])
    weight_decay = float(config["train"]["weight_decay"])
    grouped: dict[tuple[str, str], list[torch.nn.Parameter]] = {
        ("audio", "decay"): [],
        ("audio", "no_decay"): [],
        ("new", "decay"): [],
        ("new", "no_decay"): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        family = "audio" if name.startswith("audio.") else "new"
        decay = "no_decay" if parameter.ndim == 1 or name.endswith(".bias") else "decay"
        grouped[(family, decay)].append(parameter)
    groups = []
    for (family, decay), parameters in grouped.items():
        if not parameters:
            continue
        groups.append(
            {
                "params": parameters,
                "lr": audio_lr if family == "audio" else new_lr,
                "weight_decay": weight_decay if decay == "decay" else 0.0,
                "group_name": f"{family}_{decay}",
            }
        )
    return torch.optim.AdamW(groups)
