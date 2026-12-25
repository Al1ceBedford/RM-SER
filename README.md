# RM-SER

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE)

**Residual Multimodal Speech Emotion Recognition via Physical Acoustic Features**

Guojie Xu¹, Han Zhang¹, Tiange Liu, Yudi He · ¹Equal contribution

[中文说明](README.zh-CN.md) · [Experiment protocol](docs/protocol.md) · [Feature dictionary](docs/physical_features.csv) · [Per-run scores](results/paper.csv)

RM-SER predicts eight emotion classes from speech, transcripts and 35 acoustic descriptors. This repository consolidates the training and evaluation code for the paper's **four conditions × three seeds**. It includes a CPU test pipeline with synthetic audio. The corpus, pretrained encoders, trained checkpoints and utterance-level predictions are not bundled.

## Results

Internal Locked Test, 29,861 utterances. Values are means ± sample SD over seeds 7, 17 and 27, not ensemble scores. The partition is **not** an official MSP-Podcast challenge split.

| Condition | Accuracy | UAR | Macro-F1 | Weighted-F1 | VAD CCC |
|:--|--:|--:|--:|--:|--:|
| Gated fusion (`e0`) | 0.4432 ± 0.0250 | 0.3047 ± 0.0090 | 0.2957 ± 0.0134 | 0.4222 ± 0.0266 | 0.6439 ± 0.0159 |
| RM-SER-CA (`ca`) | 0.4534 ± 0.0089 | 0.3212 ± 0.0039 | **0.3101 ± 0.0103** | 0.4364 ± 0.0121 | 0.6511 ± 0.0080 |
| RM-SER-Full (`full_on`) | 0.4528 ± 0.0068 | 0.3210 ± 0.0053 | 0.3089 ± 0.0070 | 0.4347 ± 0.0089 | 0.6490 ± 0.0059 |
| Full without VAD supervision (`full_off`) | 0.4510 ± 0.0137 | 0.3128 ± 0.0117 | 0.3034 ± 0.0083 | 0.4296 ± 0.0112 | N/A |

CA and Full both improve Macro-F1 over E0 in each of the three paired seeds. Three seeds do not establish statistical significance. Contempt F1 was zero in all 12 runs.

## Start without the corpus

Use Python 3.12 from the repository root in a fresh environment. For GPU training, install a PyTorch 2.8.0 build appropriate for your CUDA environment first. The paper used PyTorch 2.8.0+cu128 and Transformers 4.51.3.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m rmser.report
```

The tests create their own audio, tokenizer and tiny random WavLM and RoBERTa models. They exercise feature extraction, optimization, checkpoint loading and evaluation without downloading weights. The report reads the archived aggregate scores and computes the paired seed tests. It does not train a model.

## Reproduce the experiments

1. Obtain authorized access to the **AbstractTTS/PODCAST** derivative of MSP-Podcast. Put the 68 original `train-*.parquet` shards directly in `data/raw/`. Do not rename or reorder rows. See the [schema and split checks](docs/protocol.md).
2. Rebuild the group-disjoint manifests and extract the features from full utterances. Existing feature shards are skipped. Use a fresh output directory if inputs or extraction settings change.

```bash
python -m rmser.splits --data data
python -m rmser.extract --data-root data/raw --output-dir data/physical --workers 4
```

3. Train a single run. By default the encoders load from `microsoft/wavlm-large` and `FacebookAI/roberta-base`. For local copies, set the two model paths in [paper.json](configs/paper.json) before starting. Use `--workers 0` to reduce host memory or to troubleshoot multiprocessing.

```bash
python -m rmser.train --mode ca --seed 7
```

4. For the paper protocol, finish **all 12** Dev selections before running Locked Test. This Bash example starts with an empty `runs/` directory; skip any runs already completed. Training refuses to overwrite an existing run.

```bash
set -e
for mode in e0 ca full_on full_off; do
  for seed in 7 17 27; do
    python -m rmser.train --mode "$mode" --seed "$seed"
  done
done
for mode in e0 ca full_on full_off; do
  for seed in 7 17 27; do
    python -m rmser.evaluate "runs/${mode}_s${seed}"
  done
done
python -m rmser.report --runs runs --bootstrap
```

Each run saves the best weights, configuration, preprocessing statistics, training history and Dev metrics. Evaluation writes `test_metrics.json` and **private** `test_predictions.csv`. Do not upload the run directory. For details on the recovered split, uncertainty estimates and differences from the server scripts, see [protocol.md](docs/protocol.md).

## Architecture

| Mode | Audio/text interaction | Physical input | Prediction head |
|:--|:--|:--|:--|
| `e0` | Independent pooling | Joint three-way gate | Shared MLP |
| `ca` | Bidirectional attention before pooling | Joint three-way gate | Shared MLP |
| `full_on`, `full_off` | Same sequence attention | Missing-aware residual after audio/text gating | Residual SwiGLU |

Full OFF only sets the VAD loss coefficient to zero. It retains the same modules, including the VAD head. The earlier 30k single-seed modality study is not part of this replication.

## Citation and permissions

See [CITATION.cff](CITATION.cff) for the author list. The manuscript can be cited as:

```bibtex
@misc{xu2026rmser,
  title  = {{RM-SER}: Residual Multimodal Speech Emotion Recognition via Physical Acoustic Features},
  author = {Xu, Guojie and Zhang, Han and Liu, Tiange and He, Yudi},
  year   = {2026},
  note   = {Manuscript}
}
```

The code is released under the [MIT + No Claude License (MITNC-1.0)](LICENSE) ([frozen upstream text](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE), SPDX `LicenseRef-MITNC-1.0`). MIT-style permissions are granted to everyone **except Anthropic, PBC** (its affiliates, personnel acting on its behalf, and its crawlers, pipelines, products and internal research models, as defined in Section 2); text and data mining rights are reserved as stated in the license. The dataset, pretrained models and third-party dependencies remain subject to their respective terms.
