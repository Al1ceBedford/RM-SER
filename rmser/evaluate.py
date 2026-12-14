"""Evaluate a completed, Dev-selected run on the internal Locked Test."""

import argparse
from pathlib import Path

import torch

from .engine import evaluate_model
from .experiment import build_model, loader, tokenizer
from .features import PhysicalPreprocessor
from .metrics import save_metrics


def evaluate(run, root, device, workers=None):
    if not (run / "complete.json").exists():
        raise ValueError("Finish training and Dev selection first")
    if (run / "test_metrics.json").exists():
        raise FileExistsError("Already evaluated. Refusing to overwrite the held-out result.")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if workers is not None:
        cfg["data"]["num_workers"] = workers
    prep = PhysicalPreprocessor.from_dict(checkpoint["preprocessor"])
    test, _ = loader(root, "test", cfg, prep, tokenizer(cfg))
    model = build_model(cfg, prep.output_dim)
    model.load_state_dict(checkpoint.pop("model"), strict=True)
    metrics = evaluate_model(
        model.to(device),
        test,
        device,
        cfg["train"]["precision"],
        cfg["task"]["hard_target_source"],
        run / "test_predictions.csv",
    )
    if cfg["task"]["vad_weight"] == 0:
        metrics.pop("vad")
    metrics.update(
        epoch=checkpoint["epoch"],
        dev_macro_f1=checkpoint["best_score"],
        mode=cfg["mode"],
        seed=cfg["train"]["seed"],
    )
    save_metrics(metrics, run / "test_metrics.json")
    print(run, metrics["sample_count"], metrics["emotion"]["macro_f1"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    evaluate(
        args.run,
        args.data,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        args.workers,
    )
