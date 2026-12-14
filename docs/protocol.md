# Experiment protocol and archive provenance

## Data contract

The source release used 68 Parquet shards from AbstractTTS/PODCAST, a processed derivative of MSP-Podcast. The `train-` prefix is a source filename convention, not the experiment partition. Use trusted, authorized local data. No network data loader is required.

| Raw column | Meaning |
|:--|:--|
| `file` | Unique original utterance filename; used for row and group checks |
| `audio` | Encoded audio bytes, local path, or mapping with `bytes` / `path` |
| `transcription`, `gender` | Text and metadata for the timing proxy and pitch/formant ceilings |
| `major_emotion` | Source categorical label, mapped for Dev and test scoring |
| `angry`, `frustrated`, `annoyed`, `disappointed`, `sad`, `disgust`, `depressed`, `contempt`, `confused`, `concerned`, `fear`, `neutral`, `surprise`, `amused`, `excited`, `happy` | Nonnegative soft-label masses, aggregated and normalized to eight classes |
| `EmoAct`, `EmoVal`, `EmoDom` | Values on the 1–7 scale, stored in **arousal, valence, dominance** order |
| `speaking_rate`, `pitch_mean`, `pitch_std`, `rms`, `relative_db` | Retained source measurements, not re-estimated from the waveform |

The extractor decodes the full utterance to mono, removes DC, resamples to 16 kHz, trims boundary inactivity and analyzes 25 ms frames at 10 ms hops. Praat autocorrelation pitch uses a 60 Hz floor and 350/500/450 Hz ceilings for male/female/other metadata. The articulation-rate proxy also uses transcript word count. Only the [listed 35 descriptors](physical_features.csv) are consumed. Do not filter rows with extraction options: `data/physical/<stem>.physical.parquet` must align with the original shard.

## Partition recovery

Original split Parquets are not distributed. The archived Dev and Locked Test filename sets were checked across all 12 runs. For each filename, remove its extension and the final underscore-delimited segment. The remaining stem is the recording group. `configs/holdout_groups.json` stores SHA-256 digests of these groups (1,426 Dev and 3,563 Test) and a single membership checksum per held-out split. Hashes support matching, **not anonymization**. No utterance-level labels are encoded in the split file.

`rmser.splits` assigns all other groups to Train. It checks uniqueness, disjointness, the digest of sorted filenames joined with LF, sizes of all three splits and the eight mapped Train counts. It writes `data/splits/{train.parquet,dev.parquet,test.locked.parquet}` in sorted shard and source row order. Group separation does not imply speaker separation. A different corpus version should fail validation; do not relabel its scores as the paper split.

## Code map

| File | Role |
|:--|:--|
| [constants.py](../rmser/constants.py), [data.py](../rmser/data.py) | Class mapping, normalized targets, waveform processing, masks and shard-grouped batching |
| [extract.py](../rmser/extract.py), [features.py](../rmser/features.py) | Descriptor extraction, Train-only median imputation, 1st/99th percentile clipping and IQR scaling; 35 values followed by 35 missing flags |
| [layers.py](../rmser/layers.py), [models.py](../rmser/models.py) | Pooling, independent attention directions, gates, physical residual and prediction heads |
| [experiment.py](../rmser/experiment.py), [paper.json](../configs/paper.json) | Shared settings and four condition-specific overrides |
| [train.py](../rmser/train.py), [engine.py](../rmser/engine.py), [losses.py](../rmser/losses.py) | Train-only statistics, optimization, Dev selection and atomic best-checkpoint saving |
| [evaluate.py](../rmser/evaluate.py), [metrics.py](../rmser/metrics.py), [report.py](../rmser/report.py) | Held-out argmax, confusion matrix, per-class scores, CCC, paired inference |

## Training and evaluation

Audio is truncated to 12 s for WavLM only. The original waveform normalization constants are retained. The last six Transformer layers and encoder layer norm are trainable; the convolutional frontend stays frozen. RoBERTa remains frozen and in evaluation mode, with a 64-token limit. CA and Full use the full acoustic sequence (`max_audio_tokens=0`) and one bidirectional attention block with eight heads at width 768. Full adds a two-layer, four-head physical encoder of width 128. The residual scale is learned from an initial 0.1. Full's first two reported gates sum to one; the third is a separate sigmoid gate.

The primary loss is soft-label cross-entropy with effective-number weights (beta 0.9999, normalized to mean one before clipping to 5). VAD targets are clipped after `(x-1)/6`. The auxiliary term is `0.3 * (SmoothL1 + 0.5 * (1 - mean CCC))`, disabled only for `full_off`. The unsupervised head's CCC is not a test result for that condition.

Use seeds 7, 17, 27 with batch 8, accumulation 4, separate loader generators, 8 workers for E0 and 12 otherwise. AdamW uses 5e-6 for trainable WavLM parameters and 1e-4 elsewhere, decay 0.01 excluding biases and one-dimensional parameters, 10% linear warm-up, linear decay and norm clipping at 1. Train for up to 20 epochs, replacing the checkpoint only on a Dev Macro-F1 increase strictly above 0.0005. Stop after four misses. The paper used a single RTX PRO 6000 Blackwell, Python 3.12.3 and bf16; the CPU test path uses fp32.

Each fixed model is scored once on the same internal Locked Test, without threshold selection. `rmser.report` uses sample SD and enumerates all eight paired sign flips for each of four contrasts, with Holm correction. With `--bootstrap`, it samples recording groups 5,000 times (seed 20260917), uses identical multiplicities across all runs and averages seed-wise score differences. Percentile intervals condition on fitted models, not new training seeds or external domains.

## Scope of validation

This release combines the three archived engines, retaining model parameter names and replacing the server queue, hard-coded paths and export utilities. It does not implement server job resumption. Defaults point to public encoder identifiers rather than the original machine's local snapshots. The extraction package version is pinned to the CPU-tested environment. Source row order, encoder revisions, hardware and numerical kernels can affect results; bitwise end-to-end replication is not asserted.

The [score file](../results/paper.csv) contains historical scalar metrics, not a new training run. Its means, sample SDs and sign-flip results were checked against the manuscript. Recomputing per-seed Macro-F1 and bootstrap intervals with private archived predictions reproduced all four reported intervals. On tiny random encoders the consolidated models matched the archived implementations' state dictionaries and forward outputs for all conditions. The public tests separately run the pipeline on synthetic audio. No corpus-scale retraining is implied.
