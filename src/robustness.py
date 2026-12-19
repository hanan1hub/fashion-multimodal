"""Evaluate fixed availability masks and a train-only modality-dropout model."""

from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .config import FIGURES_DIR, MODELS_DIR, SEED, TABLES_DIR
from .evaluation import bootstrap_intervals, test_metrics, validation_macro_f1
from .fusion import PRIMARY_BLOCKS
from .models import CLASSIFIER_SETTINGS, C_GRID, read_result, run_classifier, save_result

IMAGE, TEXT, TABULAR = PRIMARY_BLOCKS
SCENARIOS = {
    "No image": (TEXT, TABULAR),
    "No text": (IMAGE, TABULAR),
    "No tabular": (IMAGE, TEXT),
    "Image + text only": (IMAGE, TEXT),
    "Text only": (TEXT,),
    "Image only": (IMAGE,),
}
STRATEGIES = ("Early zero-fill", "Early retrained", "Late weighted", "Early dropout")
DROPOUT_FRACTION = 0.30


def _block_slices(data):
    edges = np.cumsum([0, *(data.features[block].shape[1] for block in PRIMARY_BLOCKS)])
    return {block: slice(edges[i], edges[i + 1]) for i, block in enumerate(PRIMARY_BLOCKS)}


def _standardized(data, scaler, split, available):
    """Transform available blocks and construct absent blocks as standardized zeros."""
    rows = data.indices[split]
    columns = []
    for name in PRIMARY_BLOCKS:
        if name in available:
            block = scaler.named_transformers_[name].transform(data.features[name][rows])
        else:
            block = np.zeros((len(rows), data.features[name].shape[1]), dtype=np.float32)
        columns.append(block)
    return np.concatenate(columns, axis=1)


def _fit_dropout(data, scaler, slices):
    start = perf_counter()
    train = _standardized(data, scaler, "train", PRIMARY_BLOCKS)
    rng = np.random.default_rng(SEED)
    affected = rng.choice(len(train), size=round(DROPOUT_FRACTION * len(train)), replace=False)
    which = rng.integers(len(slices), size=len(affected))
    for i, block_slice in enumerate(slices.values()):
        train[affected[which == i], block_slice] = 0

    validation = {
        mask: _standardized(data, scaler, "val", mask) for mask in dict.fromkeys(SCENARIOS.values())
    }
    labels = data.split_labels("val")
    best_score = -1
    scores = {}
    for c in C_GRID:
        classifier = LogisticRegression(C=c, **CLASSIFIER_SETTINGS).fit(train, data.split_labels("train"))
        score = np.mean([
            validation_macro_f1(labels, classifier.predict_proba(matrix), len(data.class_names))
            for matrix in validation.values()
        ])
        scores[c] = float(score)
        if score > best_score:
            best_score, winner = score, classifier
    return winner, float(best_score), scores, perf_counter() - start


def _late_prediction(available, members, fitted_late, split):
    weights = np.asarray([fitted_late["weights"][name] for name in available])
    if weights.sum() == 0:
        weights = np.ones_like(weights)
    weights /= weights.sum()
    active = tuple(name for name, weight in zip(available, weights) if weight > 0)
    start = perf_counter()
    proba = sum(weight * members[name][f"{split}_proba"] for name, weight in zip(available, weights) if weight > 0)
    seconds = perf_counter() - start
    return proba, active, seconds


def _run_mask(data, available, baseline, members, fitted_late, full, dropout, dropout_seconds):
    scaler = full.named_steps["scale"]
    subset_configs = {(IMAGE, TEXT): "early_image_text", (IMAGE,): IMAGE, (TEXT,): TEXT}
    if available in subset_configs:
        retrained = read_result(data, subset_configs[available])
    else:
        config = "robust_" + "_".join(available)
        retrained = run_classifier(data, config, available, "Availability-specific early fusion", reuse=True)
    rows = {}
    for strategy, classifier, train in (
        (STRATEGIES[0], full.named_steps["classifier"], baseline["train_seconds"]),
        (STRATEGIES[3], dropout, dropout_seconds),
    ):
        val = classifier.predict_proba(_standardized(data, scaler, "val", available))
        start = perf_counter()
        test = classifier.predict_proba(_standardized(data, scaler, "test", available))
        rows[strategy] = (val, test, available, baseline["dimension"], train, perf_counter() - start)
    val, active, _ = _late_prediction(available, members, fitted_late, "val")
    test, _, mixing = _late_prediction(available, members, fitted_late, "test")
    dimension = sum(data.features[name].shape[1] for name in active)
    rows[STRATEGIES[2]] = (
        val, test, active, dimension, fitted_late["train_seconds"],
        sum(members[name]["inference_seconds"] for name in active) + mixing,
    )
    rows[STRATEGIES[1]] = (
        retrained["val_proba"], retrained["test_proba"], available, retrained["dimension"],
        retrained["train_seconds"], retrained["inference_seconds"],
    )
    return rows


def run_missing_modality(data):
    """Run each unique mask once and report the requested synonymous scenarios."""
    baseline = read_result(data, "early_all")
    fitted_late = read_result(data, "late_weighted")
    members = {name: read_result(data, name) for name in PRIMARY_BLOCKS}
    full = joblib.load(MODELS_DIR / "early_all.joblib")
    with threadpool_limits(limits=4):
        dropout, validation_score, scores, train_seconds = _fit_dropout(
            data, full.named_steps["scale"], _block_slices(data)
        )
        dropout_result = {
            "config": "early_modality_dropout", "name": "Early modality dropout",
            "blocks": PRIMARY_BLOCKS, "best_c": dropout.C, "validation_c_scores": scores,
            "validation_macro_f1": validation_score, "train_seconds": train_seconds,
            "dropout_fraction": DROPOUT_FRACTION,
        }
        dropout_model = Pipeline([("scale", full.named_steps["scale"]), ("classifier", dropout)])
        for split in ("val", "test"):
            matrix = np.concatenate([data.features[name][data.indices[split]] for name in PRIMARY_BLOCKS], axis=1)
            dropout_result[f"{split}_proba"] = dropout_model.predict_proba(matrix)
        save_result(data, dropout_result, dropout_model)
        experiments = {
            mask: _run_mask(data, mask, baseline, members, fitted_late, full, dropout, train_seconds)
            for mask in dict.fromkeys(SCENARIOS.values())
        }

    y_test, y_val = (data.split_labels(split) for split in ("test", "val"))
    entries = {}
    for scenario, available in SCENARIOS.items():
        for strategy in STRATEGIES:
            val, test, active, input_dim, train, inference = experiments[available][strategy]
            metrics = test_metrics(y_test, test, data.class_names)
            extraction = data.extraction_seconds(active)
            entries[f"{scenario}/{strategy}"] = {
                "scenario": scenario, "strategy": strategy,
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "drop_macro_f1": baseline["macro_f1"] - metrics["macro_f1"],
                "validation_macro_f1": validation_macro_f1(y_val, val, len(data.class_names)),
                "active_blocks": ", ".join(active),
                "dimension": sum(data.features[name].shape[1] for name in active),
                "model_input_dimension": input_dim,
                "train_seconds": train, "inference_seconds": inference,
                "execution_seconds": train + inference, "extraction_seconds": extraction,
                "total_seconds": train + inference + extraction, "test_proba": test,
            }
    intervals = bootstrap_intervals(y_test, entries, len(data.class_names))
    table = pd.DataFrame([
        {**{name: value for name, value in entry.items() if name != "test_proba"}, **intervals[key]}
        for key, entry in entries.items()
    ])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "missing_modality_results.csv", index=False)
    return table


def preferred_by_scenario(table):
    indices = table.groupby("scenario", sort=False)["validation_macro_f1"].idxmax()
    return table.loc[indices].reset_index(drop=True)


def plot_robustness(table):
    scores = table.pivot(index="scenario", columns="strategy", values="macro_f1").loc[list(SCENARIOS), list(STRATEGIES)]
    ax = scores.plot.bar(figsize=(10.5, 5), ylim=(0, 1), rot=19, ylabel="Test macro-F1", xlabel="")
    ax.legend(ncol=2, loc="lower left")
    ax.figure.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(FIGURES_DIR / "missing_modality_f1.png", dpi=150)

    drops = table.pivot(index="scenario", columns="strategy", values="drop_macro_f1").loc[scores.index, scores.columns]
    fig, heat = plt.subplots(figsize=(9, 4.5), layout="constrained")
    image = heat.imshow(drops, cmap="YlOrRd", aspect="auto")
    heat.set_xticks(range(len(drops.columns)), drops.columns, rotation=14, ha="right")
    heat.set_yticks(range(len(drops)), drops.index)
    for i, row in enumerate(drops.to_numpy()):
        for j, value in enumerate(row):
            heat.text(j, i, f"{value:+.3f}", ha="center", va="center",
                      color="white" if value > 0.65 * drops.to_numpy().max() else "#202020")
    fig.colorbar(image, ax=heat, label="Macro-F1 drop vs. full early fusion")
    fig.savefig(FIGURES_DIR / "missing_modality_drop.png", dpi=150)
    return ax.figure, fig


def describe_robustness(table):
    single = table[(table.strategy == STRATEGIES[0]) & table.scenario.isin(list(SCENARIOS)[:3])]
    largest = single.loc[single.drop_macro_f1.idxmax()]
    distinct = table[table.scenario != "Image + text only"]
    average = distinct.groupby("strategy").macro_f1.mean().sort_values(ascending=False)
    fallback = preferred_by_scenario(table).set_index("scenario").loc["No image"]
    return (
        f"With naive zero-fill, **{largest.scenario.lower()}** caused the largest single-block loss "
        f"({largest.drop_macro_f1:.3f} macro-F1). **{average.index[0]}** had the highest mean "
        f"test macro-F1 across distinct masks ({average.iloc[0]:.3f}). For intermittent image loss, route "
        f"to the validation-selected **{fallback.strategy}** strategy for the no-image mask "
        f"(test macro-F1 {fallback.macro_f1:.3f})."
    )
