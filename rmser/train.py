"""Train one condition and select its best checkpoint on Dev only."""

import argparse
import math
from pathlib import Path

import torch
from transformers import get_linear_schedule_with_warmup

from .data import collect_targets, fit_physical_from_manifest, selected_feature_names
from .engine import build_optimizer, evaluate_model, train_one_epoch
from .experiment import PAPER, VARIANTS, build_model, configuration, loader, tokenizer
from .losses import compute_class_weights
from .metrics import save_metrics
from .utils import append_jsonl, atomic_torch_save, seed_everything


def train(cfg, root, run, device):
    t = cfg["train"]
    task = cfg["task"]
    seed_everything(t["seed"])
    manifest = root / "splits/train.parquet"
    prep = fit_physical_from_manifest(
        manifest, root / "physical", selected_feature_names(cfg["model"]["physical_feature_set"])
    )
    tokens = tokenizer(cfg)
    batches, sampler = loader(root, "train", cfg, prep, tokens)
    dev, _ = loader(root, "dev", cfg, prep, tokens)
    left, right = batches.dataset.manifest, dev.dataset.manifest
    if set(left.recording_group) & set(right.recording_group) or set(left.file) & set(right.file):
        raise ValueError("Train and Dev overlap")
    soft, _, major = collect_targets(manifest, root / "raw")
    weights = compute_class_weights(
        soft, major, task["class_balance"], task["effective_num_beta"], task["max_class_weight"]
    )
    weights = torch.tensor(weights, device=device)
    run.mkdir(parents=True, exist_ok=False)
    save_metrics(cfg, run / "config.json")
    prep.save(run / "preprocessor.json")
    model = build_model(cfg, prep.output_dim).to(device)
    print(model.trainable_parameter_summary(), flush=True)
    optimizer = build_optimizer(model, cfg)
    accum = t["gradient_accumulation_steps"]
    steps = math.ceil(len(batches) / accum) * t["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, round(steps * t["warmup_ratio"]), steps)
    best = -math.inf
    stale = step = 0
    for epoch in range(1, t["epochs"] + 1):
        sampler.set_epoch(epoch - 1)
        losses, step = train_one_epoch(
            model,
            batches,
            optimizer,
            scheduler,
            None,
            device,
            t["precision"],
            weights,
            task,
            accum,
            t["max_grad_norm"],
            step,
        )
        metrics = evaluate_model(model, dev, device, t["precision"], task["hard_target_source"])
        score = metrics["emotion"]["macro_f1"]
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite Dev Macro-F1")
        record = {"epoch": epoch, **losses, "dev_macro_f1": score}
        append_jsonl(run / "history.jsonl", record)
        print(record, flush=True)
        if score > best + t["early_stopping_min_delta"]:
            best, stale = score, 0
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "best_score": score,
                    "preprocessor": prep.to_dict(),
                },
                run / "best.pt",
            )
            save_metrics(metrics, run / "dev_metrics.json")
        else:
            stale += 1
            if stale >= t["early_stopping_patience"]:
                break
    save_metrics({"best_dev_macro_f1": best, "epochs": epoch}, run / "complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--config", type=Path, default=PAPER)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    cfg = configuration(args.mode, args.seed, args.config)
    if args.workers is not None:
        cfg["data"]["num_workers"] = args.workers
    train(
        cfg,
        args.data,
        args.output / f"{args.mode}_s{args.seed}",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )


if __name__ == "__main__":
    main()
