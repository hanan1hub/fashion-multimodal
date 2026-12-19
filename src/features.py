"""CPU feature extraction in processed subset order."""

import hashlib
import json
import os
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from tqdm import tqdm

from .config import (
    DATASET_REVISION,
    FEATURES_DIR,
    MODEL_CACHE_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    TABULAR_COLUMNS,
    TARGET,
    TEXT_COLUMN,
    USAGE_CLASSES,
)

CLIP = ("sentence-transformers/clip-ViT-B-32", "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f")
MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
BATCH_SIZE = 64
CACHE_VERSION = 1


def load_processed():
    """Return the saved table and its positional indices."""
    subset = pd.read_parquet(PROCESSED_DIR / "subset.parquet")
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    if sorted(index for positions in splits.values() for index in positions) != list(range(len(subset))):
        raise ValueError("The split indices must cover the subset exactly once.")
    return subset, splits


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_array(path, array):
    temporary = path.with_suffix(".npy.tmp")
    with temporary.open("wb") as output:
        np.save(output, array, allow_pickle=False)
    temporary.replace(path)


def _cache_key(subset, columns, train_indices, model_revision):
    rows = pd.util.hash_pandas_object(subset[["id", *columns]], index=False)
    digest = hashlib.sha256(rows.to_numpy().tobytes())
    digest.update(np.asarray(train_indices, dtype=np.int64).tobytes())
    digest.update(f"{CACHE_VERSION}:{model_revision}".encode())
    return digest.hexdigest()


def _extract_cached(name, cache_key, compute, force, preprocessor=None):
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    array_path = FEATURES_DIR / f"{name}.npy"
    timing_path = FEATURES_DIR / "extraction_times.json"
    with FileLock(RAW_DIR / ".feature-cache.lock"):
        timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
        entry = timing.get(name, {})
        if (
            not force
            and entry.get("cache_key") == cache_key
            and array_path.is_file()
            and (preprocessor is None or preprocessor.is_file())
        ):
            print(f"{name}: using cached features", flush=True)
            return np.load(array_path, allow_pickle=False), entry["seconds"]

        # Invalidate old metadata before replacing either cached output.
        if name in timing:
            del timing[name]
            _write_json(timing_path, timing)
        start = perf_counter()
        array = np.asarray(compute(), dtype=np.float32)
        elapsed = perf_counter() - start
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError(f"{name} returned invalid features.")
        _write_array(array_path, array)
        timing[name] = {
            "seconds": elapsed,
            "dimension": array.shape[1],
            "cache_key": cache_key,
        }
        _write_json(timing_path, timing)
        return array, elapsed


def _load_frozen_model(model_spec, **kwargs):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(SEED)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    name, revision = model_spec
    model = SentenceTransformer(
        name,
        revision=revision,
        device="cpu",
        cache_folder=str(MODEL_CACHE_DIR),
        model_kwargs={"use_safetensors": True},
        **kwargs,
    )
    model.requires_grad_(False)
    return model.eval()


def extract_image_clip(subset, force=False):
    """Return 512-D unit vectors and the original extraction time."""
    key = _cache_key(subset, ["image_index", "image_path"], [], CLIP[1] + DATASET_REVISION)

    def compute():
        import torch

        model = _load_frozen_model(CLIP, processor_kwargs={"backend": "pil"})
        paths = list(subset["image_path"])
        features = np.empty((len(paths), 512), dtype=np.float32)
        with torch.no_grad():
            for start in tqdm(range(0, len(paths), BATCH_SIZE), desc="CLIP image batches", unit="batch"):
                end = start + BATCH_SIZE
                images = []
                for path in paths[start:end]:
                    with Image.open(PROCESSED_DIR / path) as image:
                        images.append(image.convert("RGB"))
                features[start:end] = model.encode(
                    images, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False
                )
        return features

    return _extract_cached("image_clip", key, compute, force)


def _clean_names(names):
    return names.astype("string").fillna("").str.strip().str.lower().tolist()


def extract_text_minilm(subset, force=False):
    """Return 384-D unit vectors and the original extraction time."""
    key = _cache_key(subset, [TEXT_COLUMN], [], MINILM[1])

    def compute():
        import torch

        model = _load_frozen_model(MINILM)
        with torch.no_grad():
            return model.encode(
                _clean_names(subset[TEXT_COLUMN]),
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

    return _extract_cached("text_minilm", key, compute, force)


def _save_preprocessor(path, pipeline):
    temporary = path.with_suffix(".joblib.tmp")
    joblib.dump(pipeline, temporary)
    temporary.replace(path)


def extract_text_tfidf_svd(subset, train_indices, force=False):
    """Fit unigram/bigram TF-IDF and 128-D SVD on training names."""
    path = FEATURES_DIR / "text_tfidf_svd.joblib"
    key = _cache_key(subset, [TEXT_COLUMN], train_indices, "tfidf-svd")

    def compute():
        names = subset[TEXT_COLUMN]
        pipeline = make_pipeline(
            FunctionTransformer(_clean_names),
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=False, dtype=np.float32),
            TruncatedSVD(n_components=128, random_state=SEED),
        )
        pipeline.fit(names.iloc[train_indices])
        features = pipeline.transform(names)
        _save_preprocessor(path, pipeline)
        return features

    return _extract_cached("text_tfidf_svd", key, compute, force, preprocessor=path)


def _tabular_input(subset):
    frame = subset[list(TABULAR_COLUMNS)].copy()
    for name in TABULAR_COLUMNS[:-1]:
        frame[name] = frame[name].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype(float)
    return frame


def extract_tabular(subset, train_indices, force=False):
    """Fit categorical encoding, year imputation, and year scaling on train."""
    path = FEATURES_DIR / "tabular.joblib"
    key = _cache_key(subset, list(TABULAR_COLUMNS), train_indices, "tabular")

    def compute():
        train = subset.iloc[train_indices]
        normalized = _tabular_input(train)
        categorical = list(TABULAR_COLUMNS[:-1])
        categories = [sorted(set(normalized[name]) | {"Unknown"}) for name in categorical]
        encoder = ColumnTransformer(
            [
                (
                    "category",
                    OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False),
                    categorical,
                ),
                ("year", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["year"]),
            ]
        )
        pipeline = make_pipeline(FunctionTransformer(_tabular_input), encoder)
        pipeline.fit(train)
        features = pipeline.transform(subset)
        _save_preprocessor(path, pipeline)
        return features

    return _extract_cached("tabular", key, compute, force, preprocessor=path)


def save_labels(subset):
    """Cache int64 usage labels and their index-to-name mapping."""
    labels = pd.Categorical(subset[TARGET], categories=USAGE_CLASSES).codes.astype(np.int64)
    if (labels < 0).any():
        raise ValueError("The subset contains a usage outside the four target classes.")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    names_path = FEATURES_DIR / "label_names.json"
    labels_path = FEATURES_DIR / "labels.npy"
    with FileLock(RAW_DIR / ".feature-cache.lock"):
        if not labels_path.exists() or not np.array_equal(np.load(labels_path, allow_pickle=False), labels):
            _write_array(labels_path, labels)
        if not names_path.exists() or json.loads(names_path.read_text(encoding="utf-8")) != list(USAGE_CLASSES):
            _write_json(names_path, list(USAGE_CLASSES))
    return labels, USAGE_CLASSES
