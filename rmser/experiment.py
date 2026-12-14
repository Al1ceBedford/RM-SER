"""Common configuration and model inputs for training and held-out inference."""

import json
from pathlib import Path

from transformers import AutoTokenizer

from .data import ParquetEmotionDataset, build_loader
from .models import MultimodalEmotionModel, ResidualEmotionModel
from .splits import FILENAMES

PAPER = Path(__file__).resolve().parents[1] / "configs/paper.json"
VARIANTS = {
    "e0": "e0_baseline",
    "ca": "e1_cross_attention",
    "full_on": "e123_fused",
    "full_off": "e123_fused",
}


def configuration(mode, seed, path=PAPER):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["mode"] = mode
    cfg["train"]["seed"] = seed
    cfg["experiment"]["variant"] = VARIANTS[mode]
    cfg["task"]["vad_weight"] = 0.0 if mode == "full_off" else 0.3
    cfg["data"]["num_workers"] = 8 if mode == "e0" else 12
    t = cfg["train"]
    if (
        t["precision"] not in ("bf16", "fp32")
        or t["micro_batch_size"] < 2
        or min(t["eval_batch_size"], t["epochs"], t["gradient_accumulation_steps"]) < 1
    ):
        raise ValueError("Use bf16/fp32, micro-batches >= 2 and positive training settings")
    if not cfg["model"]["text_enabled"] or not cfg["model"]["physical_enabled"]:
        raise ValueError("All four replication conditions require text and physical inputs")
    return cfg


def build_model(cfg, physical_dim):
    if cfg["mode"] == "e0":
        model = cfg["model"].copy()
        del model["physical_enabled"], model["physical_feature_set"]
        return MultimodalEmotionModel(physical_dim=physical_dim, **model)
    return ResidualEmotionModel(cfg, physical_dim)


def tokenizer(cfg):
    return AutoTokenizer.from_pretrained(cfg["model"]["text_model_name"])


def loader(root, split, cfg, prep, tokens):
    data = cfg["data"]
    train = cfg["train"]
    dataset = ParquetEmotionDataset(
        manifest_path=root / "splits" / FILENAMES[split],
        raw_dir=root / "raw",
        physical_dir=root / "physical",
        sample_rate=data["sample_rate"],
        max_audio_seconds=data["max_audio_seconds"],
        waveform_mean=data["waveform_mean"],
        waveform_std=data["waveform_std"],
        text_enabled=True,
        physical_enabled=True,
        physical_preprocessor=prep,
        cache_shards=data["cache_shards_per_worker"],
    )
    return build_loader(
        dataset,
        batch_size=train["micro_batch_size" if split == "train" else "eval_batch_size"],
        shuffle=split == "train",
        seed=train["seed"],
        num_workers=data["num_workers"],
        tokenizer=tokens,
        text_max_length=data["text_max_length"],
    )
