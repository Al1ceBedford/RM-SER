from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rmser.constants import FEATURE_SETS, mapped_major_index, normalize_vad, soft16_to_soft8
from rmser.data import ShardGroupedBatchSampler
from rmser.features import fit_array
from rmser.layers import PhysicalOnlyEncoder, compress_sequence
from rmser.report import MODES, PAPER, report, seed_tests
from rmser.splits import digest, partition


def test_label_domains():
    assert mapped_major_index("frustrated") == 0
    assert mapped_major_index("confused") == 7
    soft = soft16_to_soft8({"amused": 2, "excited": 1, "neutral": 1})
    np.testing.assert_allclose(soft, [0, 0, 0.75, 0, 0, 0, 0, 0.25])
    np.testing.assert_allclose(normalize_vad([1, 4, 7]), [0, 0.5, 1])


def test_features_and_missingness():
    fields = pd.read_csv(
        Path(__file__).resolve().parents[1] / "docs/physical_features.csv"
    ).field.tolist()
    assert fields == FEATURE_SETS["stable_v1"] and len(fields) == 35
    prep = fit_array([[0, None, 1], [4, np.inf, 1], [8, np.nan, 1]], ["a", "b", "c"])
    np.testing.assert_allclose(prep.transform([100, np.inf, None]), [0.98, 0, 0, 0, 1, 1])
    encoder = PhysicalOnlyEncoder(6, 8, 2, 1, 0, 8).eval()
    out = encoder(torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]))
    assert out.representation.count_nonzero() == out.global_gate.count_nonzero() == 0


def test_sampler_and_full_sequence():
    batches = list(ShardGroupedBatchSampler({"a": list(range(9))}, 8, True, 7))
    assert [len(b) for b in batches] == [7, 2]
    assert sorted(sum(batches, [])) == list(range(9))
    x = torch.randn(1, 127, 8)
    assert compress_sequence(x, None, 0)[0] is x


def test_partition_rejects_group_leakage_and_wrong_files():
    frame = pd.DataFrame({"file": ["a_1.wav", "a_2.wav", "b_1.wav", "c_1.wav"]})
    spec = {
        "dev": [digest("a")],
        "test": [digest("b")],
        "dev_files_sha256": digest("a_1.wav\na_2.wav"),
        "test_files_sha256": digest("b_1.wav"),
    }
    sizes = {"train": 1, "dev": 2, "test": 1}
    assert partition(frame, spec, sizes)["train"].file.tolist() == ["c_1.wav"]
    with pytest.raises(ValueError, match="Overlapping"):
        partition(frame, dict(spec, test=spec["dev"]), sizes)
    with pytest.raises(ValueError, match="membership"):
        partition(frame, dict(spec, dev_files_sha256="wrong"), sizes)


def test_published_statistics():
    runs = pd.read_csv(PAPER)
    scores = runs.pivot(index="mode", columns="seed", values="macro_f1").loc[list(MODES)].to_numpy()
    np.testing.assert_allclose(scores.mean(axis=1), [0.2957, 0.3101, 0.3089, 0.3034], atol=5e-5)
    delta, p, holm = seed_tests(scores)
    np.testing.assert_allclose(delta, [0.0144, 0.0132, -0.0012, 0.0055], atol=5e-5)
    np.testing.assert_allclose(p, [0.25, 0.25, 0.50, 0.50])
    np.testing.assert_allclose(holm, 1)
    with pytest.raises(ValueError):
        report(runs.iloc[:-1])


def test_paired_bootstrap_report(tmp_path, capsys):
    runs = pd.read_csv(PAPER)
    runs["macro_f1"] = 1.0
    for row in runs.itertuples():
        folder = tmp_path / f"{row.mode}_s{row.seed}"
        folder.mkdir()
        pd.DataFrame(
            {
                "file": [f"g_{i}.wav" for i in range(8)],
                "target_index": range(8),
                "prediction_index": range(8),
            }
        ).to_csv(folder / "test_predictions.csv", index=False)
    report(runs, tmp_path)
    assert capsys.readouterr().out.count("95% CI [+0.0000, +0.0000]") == 4
