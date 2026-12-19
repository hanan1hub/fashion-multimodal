"""Load the source data and prepare the shared Part 1 artifacts."""

import json
from io import BytesIO
from pathlib import Path

import pandas as pd
from datasets import Image as ImageFeature
from datasets import load_dataset
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from .config import (
    DATASET_NAME,
    DATASET_REVISION,
    EXCLUDED_COLUMNS,
    IMAGES_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    SPLIT_RATIOS,
    SUBSET_SIZE,
    TABULAR_COLUMNS,
    TARGET,
    TEXT_COLUMN,
    USAGE_CLASSES,
)


def load_source_dataset():
    """Load the pinned train split with image decoding deferred."""
    snapshot = Path(
        snapshot_download(
            DATASET_NAME,
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir=RAW_DIR / "hub",
            allow_patterns="data/train-*.parquet",
        )
    )
    return load_dataset(
        "parquet",
        data_files={"train": [str(path) for path in sorted(snapshot.glob("data/train-*.parquet"))]},
        split="train",
        cache_dir=str(RAW_DIR / "datasets"),
    ).cast_column("image", ImageFeature(decode=False))


def build_working_frame(dataset):
    """Keep source metadata and use source row positions as image indices."""
    frame = dataset.remove_columns("image").to_pandas()
    frame.insert(0, "image_index", range(len(frame)))
    return frame


def open_source_image(record):
    """Open an encoded image from an embedded buffer or dataset-managed path."""
    source = BytesIO(record["bytes"]) if record["bytes"] is not None else record["path"]
    return Image.open(source)


def inspect_images(dataset):
    """Check every image payload and fully decode it to detect corrupt data."""
    records = []
    for row in dataset.select_columns("image"):
        image = row["image"]
        if image is None or (not image["bytes"] and not image["path"]):
            records.append(("missing", None, None))
            continue
        try:
            with open_source_image(image) as decoded:
                decoded.load()
                records.append(("ok", decoded.width, decoded.height))
        except (OSError, ValueError, Image.DecompressionBombError):
            records.append(("corrupt", None, None))
    return pd.DataFrame(records, columns=["image_status", "width", "height"]).astype(
        {"width": "Int64", "height": "Int64"}
    )


def missing_values(frame):
    """Treat nulls and whitespace-only strings as missing."""
    missing = frame.isna()
    for name in frame.select_dtypes(include=["object", "string"]).columns:
        missing[name] |= frame[name].astype("string").str.fullmatch(r"\s*", na=False)
    return missing


def modality_alignment(frame, images):
    missing = missing_values(frame)
    alignment = pd.DataFrame(
        {
            "image": images["image_status"].eq("ok"),
            "name": ~missing[TEXT_COLUMN],
            "metadata": ~missing[list(TABULAR_COLUMNS)].any(axis=1),
        },
        index=frame.index,
    )
    alignment["all_modalities"] = alignment.all(axis=1)
    return alignment


def clean_usage(frame):
    """Keep the four project classes and report excluded nonblank labels."""
    labels = frame[TARGET].astype("string").str.strip()
    keep = labels.isin(USAGE_CLASSES)
    cleaned = frame.loc[keep].copy()
    cleaned[TARGET] = labels.loc[keep]
    excluded = labels.loc[~keep].dropna().replace("", pd.NA).value_counts().index
    return cleaned, list(excluded)


def make_subset_and_splits(cleaned, alignment):
    """Select complete examples and split using positions in the saved subset."""
    eligible = cleaned.loc[alignment["all_modalities"].reindex(cleaned.index)]
    if len(eligible) < SUBSET_SIZE:
        raise ValueError(f"Need {SUBSET_SIZE:,} aligned rows, found {len(eligible):,}.")
    if len(eligible) == SUBSET_SIZE:
        subset = eligible.sample(frac=1, random_state=SEED)
    else:
        subset, _ = train_test_split(
            eligible, train_size=SUBSET_SIZE, stratify=eligible[TARGET], random_state=SEED
        )
    subset = subset.drop(columns=list(EXCLUDED_COLUMNS)).reset_index(drop=True)
    if subset["id"].isna().any() or not subset["id"].is_unique:
        raise ValueError("Subset IDs must be nonmissing and unique for JPEG export.")
    subset["image_path"] = subset["id"].map(lambda value: f"images/{value}.jpg")

    train_size, val_size, _ = (round(SUBSET_SIZE * ratio) for ratio in SPLIT_RATIOS)
    train, holdout = train_test_split(
        subset.index, train_size=train_size, stratify=subset[TARGET], random_state=SEED
    )
    val, test = train_test_split(
        holdout, train_size=val_size, stratify=subset.loc[holdout, TARGET], random_state=SEED
    )
    splits = {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}
    return subset, splits


def save_subset(dataset, subset, splits):
    """Export RGB JPEGs and save the subset and positional split manifests."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    source_images = dataset.select_columns("image")
    for image_index, image_path in subset[["image_index", "image_path"]].itertuples(index=False):
        target = PROCESSED_DIR / image_path
        temporary = target.with_suffix(".tmp")
        with open_source_image(source_images[int(image_index)]["image"]) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(temporary, "JPEG", quality=95)
        temporary.replace(target)

    parquet = PROCESSED_DIR / "subset.parquet"
    temporary_parquet = parquet.with_suffix(".parquet.tmp")
    subset.to_parquet(temporary_parquet, index=False)
    temporary_parquet.replace(parquet)

    split_file = PROCESSED_DIR / "splits.json"
    temporary_json = split_file.with_suffix(".json.tmp")
    temporary_json.write_text(json.dumps(splits) + "\n", encoding="utf-8")
    temporary_json.replace(split_file)

    retained = {Path(path).name for path in subset["image_path"]}
    for image in IMAGES_DIR.glob("*.jpg"):
        if image.stem.isdecimal() and image.name not in retained:
            image.unlink()
