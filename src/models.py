"""Train and cache comparable classifiers on the saved Part 2 features."""

import json
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from filelock import FileLock
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .config import FEATURES_DIR, MODELS_DIR, PREDICTIONS_DIR, PROCESSED_DIR, RAW_DIR, SEED, TARGET, USAGE_CLASSES
from .evaluation import test_metrics, validation_macro_f1

C_GRID = (0.01, 0.1, 1.0, 10.0)
CLASSIFIER_SETTINGS = dict(solver="lbfgs", max_iter=2000, random_state=SEED, class_weight="balanced")
UNIMODAL_NAMES = {
    "image_clip": "Image (CLIP)",
    "text_tfidf_svd": "Text (TF-IDF + SVD)",
    "tabular": "Tabular",
    "text_minilm": "Text (MiniLM)",
}


@dataclass
class ExperimentData:
    features: dict
    labels: np.ndarray
    class_names: tuple
    indices: dict
    extraction_times: dict
    signature: str

    def split_labels(self, split):
        return self.labels[self.indices[split]]

    def extraction_seconds(self, blocks):
        return sum(self.extraction_times[name]["seconds"] for name in blocks)


def load_experiment_data():
    """Read the cached features and verify the split and label ordering."""
    labels = np.load(FEATURES_DIR / "labels.npy", allow_pickle=False)
    class_names = tuple(json.loads((FEATURES_DIR / "label_names.json").read_text(encoding="utf-8")))
    saved_splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    indices = {split: np.asarray(saved_splits[split], dtype=np.int64) for split in ("train", "val", "test")}
    extraction_times = json.loads((FEATURES_DIR / "extraction_times.json").read_text(encoding="utf-8"))
    subset = pd.read_parquet(PROCESSED_DIR / "subset.parquet", columns=["id", TARGET])
    if class_names != USAGE_CLASSES or labels.shape != (len(subset),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Invalid label cache. Run notebook 02 on the saved subset.")
    if not np.array_equal(labels, pd.Categorical(subset[TARGET], categories=class_names).codes):
        raise ValueError("Cached labels are out of order relative to the saved subset.")
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(labels))):
        raise ValueError("Saved split positions must cover the subset exactly once.")
    if not np.array_equal(np.unique(labels[indices["train"]]), np.arange(len(class_names))):
        raise ValueError("Training rows must represent every class in the probability mapping.")

    digest = sha256(subset["id"].to_numpy().tobytes())
    for array in (labels, *indices.values()):
        digest.update(array.tobytes())
    digest.update(json.dumps([class_names, C_GRID, CLASSIFIER_SETTINGS, sklearn.__version__]).encode())
    features = {}
    for name in UNIMODAL_NAMES:
        array = np.load(FEATURES_DIR / f"{name}.npy", allow_pickle=False)
        expected = (len(labels), extraction_times[name]["dimension"])
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"Invalid feature cache for {name}. Run notebook 02.")
        digest.update(str((name, array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
        features[name] = array
    return ExperimentData(features, labels, class_names, indices, extraction_times, digest.hexdigest())


def save_result(data, result, model=None):
    """Save split-order probabilities, metadata, and the fitted pipeline if present."""
    config = result["config"]
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = PREDICTIONS_DIR / f"{config}.json"
    metadata_path.unlink(missing_ok=True)
    if model is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / f"{config}.joblib"
        temporary = model_path.with_suffix(".joblib.tmp")
        joblib.dump(model, temporary)
        temporary.replace(model_path)

    for split in ("val", "test"):
        path = PREDICTIONS_DIR / f"{config}_{split}_proba.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as output:
            np.save(output, result[f"{split}_proba"], allow_pickle=False)
        temporary.replace(path)

    metadata = {key: value for key, value in result.items() if key not in ("val_proba", "test_proba")}
    metadata.update(data_signature=data.signature, class_names=data.class_names)
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)


def _load_result(data, config, blocks):
    metadata = PREDICTIONS_DIR / f"{config}.json"
    arrays = {split: PREDICTIONS_DIR / f"{config}_{split}_proba.npy" for split in ("val", "test")}
    if not all(path.is_file() for path in (metadata, *arrays.values(), MODELS_DIR / f"{config}.joblib")):
        return None
    try:
        result = json.loads(metadata.read_text(encoding="utf-8"))
        if result["data_signature"] != data.signature or tuple(result["blocks"]) != blocks:
            return None
        for split, path in arrays.items():
            array = np.load(path, allow_pickle=False)
            if array.shape != (len(data.indices[split]), len(data.class_names)) or not np.isfinite(array).all():
                return None
            if (array < 0).any() or not np.allclose(array.sum(axis=1), 1):
                return None
            result[f"{split}_proba"] = array
    except (OSError, ValueError, KeyError):
        return None
    result["extraction_seconds"] = data.extraction_seconds(blocks)
    return result


def _fit_classifier(data, config, blocks, title):
    arrays = [data.features[name] for name in blocks]
    matrix = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)
    edges = np.cumsum([0, *(array.shape[1] for array in arrays)])
    scaler = (
        StandardScaler()
        if len(blocks) == 1
        else ColumnTransformer(
            [(name, StandardScaler(), slice(edges[i], edges[i + 1])) for i, name in enumerate(blocks)]
        )
    )
    train, val, test = (data.indices[split] for split in ("train", "val", "test"))
    y_train, y_val = data.labels[train], data.labels[val]
    val_scores = {}
    best_score = -1.0
    with threadpool_limits(limits=4):
        start = perf_counter()
        x_train = scaler.fit_transform(matrix[train])
        x_val = scaler.transform(matrix[val])
        for c in C_GRID:
            classifier = LogisticRegression(C=c, **CLASSIFIER_SETTINGS).fit(x_train, y_train)
            proba = classifier.predict_proba(x_val)
            score = validation_macro_f1(y_val, proba, len(data.class_names))
            val_scores[c] = score
            if score > best_score:
                winner, val_proba, best_score = classifier, proba, score
        train_seconds = perf_counter() - start
        model = Pipeline([("scale", scaler), ("classifier", winner)])
        start = perf_counter()
        test_proba = model.predict_proba(matrix[test])
        inference_seconds = perf_counter() - start

    return model, {
        "config": config,
        "name": title,
        "blocks": blocks,
        "dimension": matrix.shape[1],
        "best_c": winner.C,
        "validation_macro_f1": best_score,
        "validation_c_scores": val_scores,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "extraction_seconds": data.extraction_seconds(blocks),
        "val_proba": val_proba,
        "test_proba": test_proba,
        **test_metrics(data.split_labels("test"), test_proba, data.class_names),
    }


def run_classifier(data, config, blocks, title, *, reuse=False):
    """Fit on train, select C on validation, and score the selected model on test."""
    blocks = tuple(blocks)
    if not blocks or len(set(blocks)) != len(blocks):
        raise ValueError("Supply at least one feature block, with no duplicates.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(RAW_DIR / f".part3-{config}.lock"):
        if reuse and (result := _load_result(data, config, blocks)) is not None:
            print(f"Loaded {config} from saved results.")
            return result
        print(f"Fitting {config} on cached features.", flush=True)
        model, result = _fit_classifier(data, config, blocks, title)
        save_result(data, result, model)
        return result


def run_unimodal(data, *, reuse=False):
    return {
        config: run_classifier(data, config, [config], title, reuse=reuse)
        for config, title in UNIMODAL_NAMES.items()
    }


def select_on_validation(results):
    return max(results.values(), key=lambda result: result["validation_macro_f1"])


def read_result(data, config):
    """Load an existing result without fitting or rewriting its artifacts."""
    result = json.loads((PREDICTIONS_DIR / f"{config}.json").read_text(encoding="utf-8"))
    if result["data_signature"] != data.signature or tuple(result["class_names"]) != data.class_names:
        raise ValueError(f"{config} does not match the current feature and split cache.")
    for split in ("val", "test"):
        path = PREDICTIONS_DIR / f"{config}_{split}_proba.npy"
        proba = np.load(path, allow_pickle=False)
        if (proba.shape != (len(data.indices[split]), len(data.class_names))
                or not np.isfinite(proba).all() or (proba < 0).any()
                or not np.allclose(proba.sum(axis=1), 1)):
            raise ValueError(f"Invalid probabilities in {path}.")
        result[f"{split}_proba"] = proba
    return result
