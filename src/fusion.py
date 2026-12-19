"""Early and late fusion of the cached Part 2 representations."""

from itertools import product
from time import perf_counter

import numpy as np
from filelock import FileLock

from .config import RAW_DIR
from .evaluation import test_metrics, validation_macro_f1
from .models import run_classifier, run_unimodal, save_result

PRIMARY_BLOCKS = ("image_clip", "text_tfidf_svd", "tabular")
WEIGHT_DIVISIONS = 10


def run_early(data, config, blocks, name, *, reuse=False):
    """Concatenate any combination of blocks and scale each on training rows."""
    return run_classifier(data, config, blocks, name, reuse=reuse)


def _combine(probabilities, weights):
    return np.einsum("m,mrc->rc", weights, probabilities)


def _select_weights(validation, labels, class_count):
    num_models = len(validation)
    uniform = np.full(num_models, 1 / num_models)
    candidates = [
        np.array((*prefix, WEIGHT_DIVISIONS - used)) / WEIGHT_DIVISIONS
        for prefix in product(range(WEIGHT_DIVISIONS + 1), repeat=num_models - 1)
        if (used := sum(prefix)) <= WEIGHT_DIVISIONS
    ]
    # On score ties, prefer weights closest to equal sharing.
    return max(
        candidates,
        key=lambda weights: (
            validation_macro_f1(labels, _combine(validation, weights), class_count),
            -np.square(weights - uniform).sum(),
        ),
    )


def run_late(data, unimodal, *, weighted=False):
    """Combine separately tuned unimodal probabilities in the saved class order."""
    members = [unimodal[config] for config in PRIMARY_BLOCKS]
    start = perf_counter()
    validation = np.stack([member["val_proba"] for member in members])
    labels = data.split_labels("val")
    class_count = len(data.class_names)
    weights = (
        _select_weights(validation, labels, class_count)
        if weighted else np.full(len(members), 1 / len(members))
    )
    val_proba = _combine(validation, weights)
    score = validation_macro_f1(labels, val_proba, class_count)
    fusion_train_seconds = perf_counter() - start

    start = perf_counter()
    test_proba = _combine(np.stack([member["test_proba"] for member in members]), weights)
    fusion_inference_seconds = perf_counter() - start
    config = "late_weighted" if weighted else "late_average"
    result = {
        "config": config,
        "name": "Late fusion (weighted)" if weighted else "Late fusion (average)",
        "blocks": PRIMARY_BLOCKS,
        "dimension": sum(member["dimension"] for member in members),
        "best_c": ", ".join(f"{block}={member['best_c']:g}" for block, member in zip(PRIMARY_BLOCKS, members)),
        "validation_macro_f1": score,
        "train_seconds": sum(member["train_seconds"] for member in members) + fusion_train_seconds,
        "inference_seconds": sum(member["inference_seconds"] for member in members) + fusion_inference_seconds,
        "extraction_seconds": data.extraction_seconds(PRIMARY_BLOCKS),
        "fusion_train_seconds": fusion_train_seconds,
        "fusion_inference_seconds": fusion_inference_seconds,
        "weights": dict(zip(PRIMARY_BLOCKS, weights.tolist())),
        "val_proba": val_proba,
        "test_proba": test_proba,
        **test_metrics(data.split_labels("test"), test_proba, data.class_names),
    }
    with FileLock(RAW_DIR / f".part3-{config}.lock"):
        save_result(data, result)
    return result


def run_fusion(data):
    unimodal = run_unimodal(data, reuse=True)
    results = {
        "early_all": run_early(data, "early_all", PRIMARY_BLOCKS, "Early fusion (all three)", reuse=True),
        "early_image_text": run_early(
            data, "early_image_text", PRIMARY_BLOCKS[:2], "Early fusion (image + text)", reuse=True
        ),
        "late_average": run_late(data, unimodal),
        "late_weighted": run_late(data, unimodal, weighted=True),
    }
    return unimodal, results
