"""Summarize the 12 runs and optionally resample paired recording groups."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ("e0", "ca", "full_on", "full_off")
SEEDS = (7, 17, 27)
PAIRS = ((1, 0), (2, 0), (2, 1), (2, 3))
METRICS = ("accuracy", "uar_balanced_accuracy", "macro_f1", "weighted_f1", "vad_mean_ccc")
PAPER = Path(__file__).resolve().parents[1] / "results/paper.csv"


def collect(root):
    rows = []
    for mode, seed in itertools.product(MODES, SEEDS):
        m = json.loads((root / f"{mode}_s{seed}/test_metrics.json").read_text())
        if (m["mode"], m["seed"]) != (mode, seed):
            raise ValueError("Run and checkpoint metadata disagree")
        rows.append(
            dict(
                mode=mode,
                seed=seed,
                epoch=m["epoch"],
                dev_macro_f1=m["dev_macro_f1"],
                **{key: m["emotion"][key] for key in METRICS[:-1]},
                vad_mean_ccc=m.get("vad", {}).get("mean_ccc"),
            )
        )
    return pd.DataFrame(rows)


def seed_tests(scores):
    signs = np.array(list(itertools.product((-1, 1), repeat=3)))
    diffs = np.stack([scores[i] - scores[j] for i, j in PAIRS])
    observed = diffs.mean(axis=1)
    p = (np.abs(diffs @ signs.T / 3) >= np.abs(observed[:, None]) - 1e-14).mean(axis=1)
    order = p.argsort()
    holm = np.empty_like(p)
    holm[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return observed, p, holm


def macro_f1(cm):
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(
        2 * np.diagonal(cm, axis1=-2, axis2=-1),
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    ).mean(axis=-1)


def grouped_predictions(root):
    reference = None
    matrices = []
    for mode, seed in itertools.product(MODES, SEEDS):
        pred = pd.read_csv(
            root / f"{mode}_s{seed}/test_predictions.csv",
            usecols=["file", "target_index", "prediction_index"],
        )
        pred = pred.set_index("file", verify_integrity=True).sort_index()
        if reference is None:
            reference = pred.target_index
            groups = np.unique(
                [Path(f).stem.rsplit("_", 1)[0] for f in pred.index], return_inverse=True
            )[1]
        if not reference.equals(pred.target_index):
            raise ValueError("Samples or labels differ between paired runs")
        cm = np.zeros((groups.max() + 1, 8, 8), dtype=np.int64)
        np.add.at(cm, (groups, pred.target_index.to_numpy(), pred.prediction_index.to_numpy()), 1)
        matrices.append(cm)
    return np.stack(matrices, axis=1)


def bootstrap(matrices, replicates=5000):
    # Use the same group multiplicities for every model and seed in each draw.
    n = len(matrices)
    rng = np.random.default_rng(20260917)
    flat = matrices.reshape(n, -1).astype(float)
    draws = np.empty((replicates, 4))
    for start in range(0, replicates, 100):
        size = min(100, replicates - start)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=size)
        cm = (counts @ flat).reshape(size, 4, 3, 8, 8)
        draws[start : start + size] = macro_f1(cm).mean(axis=-1)
    return [np.quantile(draws[:, i] - draws[:, j], [0.025, 0.975]) for i, j in PAIRS]


def report(rows, root=None):
    runs = rows.set_index(["mode", "seed"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([MODES, SEEDS], names=["mode", "seed"])
    if not runs.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one run per condition and paper seed")
    runs = runs.reindex(expected)
    print("Mean +/- sample SD (three seeds); columns:", *METRICS)
    for mode in MODES:
        values = runs.loc[mode]
        print(
            f"{mode:10}",
            *[
                "--"
                if values[k].isna().all()
                else f"{values[k].mean():.4f} +/- {values[k].std():.4f}"
                for k in METRICS
            ],
        )
    scores = runs.macro_f1.to_numpy().reshape(4, 3)
    delta, p, holm = seed_tests(scores)
    if root is not None:
        matrices = grouped_predictions(root)
        np.testing.assert_allclose(macro_f1(matrices.sum(axis=0)).reshape(4, 3), scores, atol=1e-12)
        intervals = bootstrap(matrices)
    for k, (i, j) in enumerate(PAIRS):
        ci = (
            ""
            if root is None
            else f" conditional 95% CI [{intervals[k][0]:+.4f}, {intervals[k][1]:+.4f}]"
        )
        print(f"{MODES[i]} - {MODES[j]}: {delta[k]:+.4f}, p={p[k]:.2f}, Holm={holm[k]:.2f}{ci}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Read completed local runs instead of the archived scores"
    )
    parser.add_argument(
        "--bootstrap", action="store_true", help="Use all 12 local prediction files"
    )
    args = parser.parse_args()
    if args.bootstrap and not args.runs:
        parser.error("--bootstrap requires --runs")
    report(
        collect(args.runs) if args.runs else pd.read_csv(PAPER),
        args.runs if args.bootstrap else None,
    )
