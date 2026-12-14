"""Exercise real Transformers encoders with random, tiny, entirely local weights."""

import io
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast, WavLMConfig, WavLMModel

from rmser.constants import FEATURE_SETS, SOFT16_FIELDS, VAD_FIELDS
from rmser.evaluate import evaluate
from rmser.experiment import VARIANTS, configuration
from rmser.extract import ExtractConfig, process_shard
from rmser.splits import FILENAMES
from rmser.train import train


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    torch.set_num_threads(1)
    audio = WavLMConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8, 8),
        conv_stride=(5, 4, 4),
        conv_kernel=(10, 6, 4),
        num_conv_pos_embedding_groups=2,
        num_conv_pos_embeddings=8,
        mask_time_prob=0,
        layerdrop=0,
    )
    WavLMModel(audio).save_pretrained(root / "audio")
    text = RobertaConfig(
        vocab_size=280,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    RobertaModel(text).save_pretrained(root / "text")
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        ["tiny example"], vocab_size=270, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    )
    bpe.save_model(str(root / "text"))
    RobertaTokenizerFast(
        vocab_file=str(root / "text/vocab.json"), merges_file=str(root / "text/merges.txt")
    ).save_pretrained(root / "text")
    for folder in ("raw", "physical", "splits"):
        (root / folder).mkdir()
    rows = []
    for i in range(8):
        clip = io.BytesIO()
        sf.write(
            clip,
            0.1 * np.sin(2 * np.pi * (180 + i) * np.arange(8000 + i * 32) / 16000),
            16000,
            format="WAV",
        )
        label = "happy" if i % 2 else "sad"
        rows.append(
            dict(
                file=f"g{i}_0.wav",
                audio=clip.getvalue(),
                transcription="tiny example",
                major_emotion=label,
                gender="female",
                **{f: float(f == label) for f in SOFT16_FIELDS},
                **{k: 3.0 + i % 2 for k in VAD_FIELDS},
                **dict.fromkeys(FEATURE_SETS["stable_v1"][:5], 1.0),
            )
        )
    raw = root / "raw/train-00.parquet"
    frame = pd.DataFrame(rows)
    frame.to_parquet(raw, index=False)
    physical = root / "physical/train-00.physical.parquet"
    process_shard(raw, physical, raw.parent, ExtractConfig(), 1, 4, None, None)
    features = pd.read_parquet(physical)
    assert features.file.tolist() == frame.file.tolist()
    assert features.pitch_coverage.max() > 0
    manifest = frame[["file", "major_emotion"]].assign(
        shard_name=raw.name, row_in_shard=range(8), recording_group=[f"g{i}" for i in range(8)]
    )
    for key, piece in zip(("train", "dev", "test"), (manifest[:4], manifest[4:6], manifest[6:])):
        piece.to_parquet(root / "splits" / FILENAMES[key], index=False)
    return root


@pytest.mark.parametrize("mode", VARIANTS)
def test_train_and_evaluate(corpus, mode):
    cfg = configuration(mode, 7)
    cfg["model"].update(
        audio_model_name=str(corpus / "audio"),
        text_model_name=str(corpus / "text"),
        fusion_dim=16,
        head_hidden_dim=16,
        unfreeze_audio_last_n=1,
    )
    cfg["experiment"]["cross_attention"].update(dim=16, output_dim=16, heads=2)
    cfg["experiment"]["physical_gate"].update(token_dim=8, heads=2)
    cfg["experiment"]["swiglu_head"].update(
        expansion_dim=32, emotion_hidden_dim=8, vad_hidden_dim=8
    )
    cfg["data"]["num_workers"] = 0
    cfg["train"].update(epochs=1, micro_batch_size=2, precision="fp32")
    run = corpus / mode
    device = torch.device("cpu")
    train(cfg, corpus, run, device)
    evaluate(run, corpus, device)
    result = json.loads((run / "test_metrics.json").read_text())
    assert result["sample_count"] == 2 and result["epoch"] == 1
    assert np.isfinite(result["emotion"]["macro_f1"])
    assert ("vad" in result) == (mode != "full_off")
    with pytest.raises(FileExistsError):
        evaluate(run, corpus, device)
