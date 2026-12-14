"""Rebuild the internal recording-group partition from local PODCAST shards."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .constants import mapped_major_index

GROUP_FILE = Path(__file__).resolve().parents[1] / "configs/holdout_groups.json"
SIZES = {"train": 107507, "dev": 11939, "test": 29861}
FILENAMES = {"train": "train.parquet", "dev": "dev.parquet", "test": "test.locked.parquet"}


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def partition(frame, membership, sizes):
    if frame["file"].isna().any() or not frame["file"].is_unique:
        raise ValueError("Expected unique non-null utterance names across all shards")
    frame = frame.copy()
    frame["recording_group"] = frame.file.map(lambda f: Path(f).stem.rsplit("_", 1)[0])
    hashes = frame.recording_group.map(digest)
    if set(membership["dev"]) & set(membership["test"]):
        raise ValueError("Overlapping recording groups")
    frame["split"] = "train"
    for key in ("dev", "test"):
        held = hashes.isin(membership[key])
        frame.loc[held, "split"] = key
        if digest("\n".join(sorted(frame.loc[held, "file"]))) != membership[key + "_files_sha256"]:
            raise ValueError(f"{key} membership differs from the archive; check dataset version")
    if frame.split.value_counts().to_dict() != sizes:
        raise ValueError(f"Unexpected split sizes: {frame.split.value_counts().to_dict()}")
    return {
        key: frame.loc[frame.split == key].drop(columns="split").reset_index(drop=True)
        for key in sizes
    }


def prepare(root):
    shards = []
    for path in sorted((root / "raw").glob("train-*.parquet")):
        rows = pq.read_table(path, columns=["file", "major_emotion"]).to_pandas()
        rows["shard_name"] = path.name
        rows["row_in_shard"] = range(len(rows))
        shards.append(rows)
    if not shards:
        raise FileNotFoundError(f"No train-*.parquet in {root / 'raw'}")
    pieces = partition(
        pd.concat(shards, ignore_index=True), json.loads(GROUP_FILE.read_text()), SIZES
    )
    counts = (
        pieces["train"].major_emotion.map(mapped_major_index).value_counts().sort_index().tolist()
    )
    if counts != [17268, 13603, 23464, 2920, 15896, 1512, 2706, 30138]:
        raise ValueError(f"Train label counts do not match the paper: {counts}")
    dest = root / "splits"
    dest.mkdir(parents=True, exist_ok=True)
    for key, piece in pieces.items():
        file = dest / FILENAMES[key]
        if file.exists():
            raise FileExistsError(f"Refusing to replace existing {file}")
    for key, piece in pieces.items():
        piece.to_parquet(dest / FILENAMES[key], index=False)
        print(f"{key}: {len(piece)} utterances, {piece.recording_group.nunique()} groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    prepare(parser.parse_args().data)
