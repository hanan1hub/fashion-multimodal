"""Test metrics, paired uncertainty estimates, and figures for Part 3."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import precision_recall_fscore_support

from .config import FIGURES_DIR, SEED, TABLES_DIR


def validation_macro_f1(labels, proba, class_count):
    return f1_score(labels, proba.argmax(axis=1), labels=range(class_count), average="macro", zero_division=0)


def test_metrics(labels, proba, class_names):
    predictions = proba.argmax(axis=1)
    order = range(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=order, zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=order).tolist(),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(class_names, precision, recall, f1, support)
        },
    }


def _bootstrap_score(confusion_codes, rows, class_count):
    matrix = np.bincount(confusion_codes[rows], minlength=class_count**2).reshape(class_count, class_count)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(class_count), where=denominator != 0)
    return f1.mean()


def bootstrap_intervals(test_labels, results, class_count, reference=None, n_resamples=1000):
    """Use the same resampled test positions for all scores and paired differences."""
    configurations = {**results}
    if reference is not None:
        configurations[reference["config"]] = reference
    codes = {
        name: class_count * test_labels + result["test_proba"].argmax(axis=1)
        for name, result in configurations.items()
    }
    scores = {name: np.empty(n_resamples) for name in configurations}
    rng = np.random.default_rng(SEED)
    for i in range(n_resamples):
        rows = rng.integers(len(test_labels), size=len(test_labels))
        for name, values in codes.items():
            scores[name][i] = _bootstrap_score(values, rows, class_count)

    intervals = {}
    for name in results:
        low, high = np.quantile(scores[name], [0.025, 0.975])
        row = {"macro_f1_ci_low": low, "macro_f1_ci_high": high}
        if reference is not None:
            difference = scores[name] - scores[reference["config"]]
            low, high = np.quantile(difference, [0.025, 0.975])
            row.update(
                reference=reference["name"],
                macro_f1_difference=results[name]["macro_f1"] - reference["macro_f1"],
                difference_ci_low=low,
                difference_ci_high=high,
            )
        intervals[name] = row
    return intervals


def save_results_table(results, filename, intervals):
    columns = (
        "config", "name", "accuracy", "macro_f1", "weighted_f1", "dimension", "train_seconds",
        "inference_seconds", "extraction_seconds", "best_c",
    )
    rows = []
    for config, result in results.items():
        row = {key: result[key] for key in columns}
        row["execution_seconds"] = result["train_seconds"] + result["inference_seconds"]
        if "weights" in result:
            row["weights"] = ", ".join(f"{name}={weight:.3f}" for name, weight in result["weights"].items())
        rows.append({**row, **intervals[config]})
    table = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / filename, index=False)
    return table


def _save_figure(figure, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / filename, dpi=150)
    return figure


def plot_confusion_matrices(results, class_names, filename):
    configs = list(results.values())
    ncols = min(len(configs), 2)
    nrows = (len(configs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, 4.2 * nrows), squeeze=False,
                             layout="constrained")
    high = max(np.max(result["confusion_matrix"]) for result in configs)
    for ax, result in zip(axes.flat, configs):
        display = ConfusionMatrixDisplay(np.asarray(result["confusion_matrix"]), display_labels=class_names)
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": high})
        ax.set_title(result["name"])
    for ax in list(axes.flat)[len(configs):]:
        ax.set_axis_off()
    return _save_figure(fig, filename)


def plot_per_class_f1(results, filename):
    values = {
        result["name"]: {name: metrics["f1"] for name, metrics in result["per_class"].items()}
        for result in results.values()
    }
    ax = pd.DataFrame(values).plot.bar(figsize=(9, 4.5), rot=0, ylim=(0, 1), ylabel="Test F1", xlabel="Usage")
    ax.legend(loc="best")
    ax.figure.tight_layout()
    return _save_figure(ax.figure, filename)


def describe_unimodal(results, preferred, class_names):
    hardest = sorted(preferred["per_class"], key=lambda name: preferred["per_class"][name]["f1"])[:2]
    matrix = np.asarray(preferred["confusion_matrix"])
    formal, casual = class_names.index("Formal"), class_names.index("Casual")
    lightest = min(results.values(), key=lambda result: result["extraction_seconds"])
    priciest = max(results.values(), key=lambda result: result["extraction_seconds"])
    return (
        f"**{preferred['name']}** led on validation and scored {preferred['macro_f1']:.3f} macro-F1 on test. "
        f"Its weakest classes were {hardest[0]} ({preferred['per_class'][hardest[0]]['f1']:.3f}) and "
        f"{hardest[1]} ({preferred['per_class'][hardest[1]]['f1']:.3f}). It predicted Casual for "
        f"{matrix[formal, casual]} Formal items and Formal for {matrix[casual, formal]} Casual items.\n\n"
        f"**{lightest['name']}** had the lowest extraction cost ({lightest['extraction_seconds']:.2f} s) "
        f"and scored {lightest['macro_f1']:.3f} test macro-F1. **{priciest['name']}** took "
        f"{priciest['extraction_seconds']:.2f} s to extract and scored {priciest['macro_f1']:.3f}. "
        "The train and inference columns show the cost after features are available."
    )


def describe_fusion(preferred, reference, intervals):
    interval = intervals[preferred["config"]]
    lower, upper = interval["difference_ci_low"], interval["difference_ci_high"]
    if lower > 0:
        interpretation = "The paired interval supports a test macro-F1 gain."
    elif upper < 0:
        interpretation = "The paired interval supports a test macro-F1 loss."
    else:
        interpretation = "The interval includes zero, so the test set does not resolve a difference."
    return (
        f"Use **{preferred['name']}** as the main fusion strategy based on validation macro-F1. "
        f"It scored {preferred['macro_f1']:.3f} test macro-F1 versus {reference['macro_f1']:.3f} "
        f"for the validation-selected unimodal reference, **{reference['name']}**. The paired "
        f"95% interval for the difference is [{lower:+.3f}, {upper:+.3f}]. {interpretation}"
    )


def interpret_saved_models(data):
    """Summarize standardized fusion weights and back-project the fitted text weights."""
    import joblib

    from .config import FEATURES_DIR, MODELS_DIR
    from .fusion import PRIMARY_BLOCKS

    early = joblib.load(MODELS_DIR / "early_all.joblib").named_steps["classifier"]
    edges = np.cumsum([0, *(data.features[name].shape[1] for name in PRIMARY_BLOCKS)])
    mass = pd.DataFrame([
        {"modality": name, "dimension": int(edges[i + 1] - edges[i]),
         "mean_absolute_coefficient": float(np.abs(early.coef_[:, edges[i]:edges[i + 1]]).mean())}
        for i, name in enumerate(("Image", "Text", "Tabular"))
    ])
    model = joblib.load(MODELS_DIR / "text_tfidf_svd.joblib")
    steps = joblib.load(FEATURES_DIR / "text_tfidf_svd.joblib").named_steps
    coefficient = model.named_steps["classifier"].coef_ / model.named_steps["scale"].scale_
    projected = coefficient @ steps["truncatedsvd"].components_
    terms = steps["tfidfvectorizer"].get_feature_names_out()
    top = pd.DataFrame([
        {"usage": label, "rank": rank, "term": terms[index], "weight": weights[index]}
        for label, weights in zip(data.class_names, projected)
        for rank, index in enumerate(np.argsort(-weights, kind="stable")[:8], start=1)
    ])
    mass.to_csv(TABLES_DIR / "modality_coefficients.csv", index=False)
    top.to_csv(TABLES_DIR / "top_tfidf_terms.csv", index=False)
    ax = mass.set_index("modality")["mean_absolute_coefficient"].plot.bar(
        color=["#2b6f9b", "#994925", "#527651"], rot=0, figsize=(7.5, 3.7))
    ax.set(xlabel="", ylabel="Mean absolute coefficient", title="Early fusion weights by standardized feature block")
    ax.figure.tight_layout()
    _save_figure(ax.figure, "modality_coefficients.png")
    return mass, top, ax.figure


def plot_prediction_examples(data):
    """Find test examples without using their outcomes for model selection."""
    import textwrap

    from PIL import Image

    from .config import PROCESSED_DIR
    from .final_comparison import CONFIGS
    from .models import read_result, select_on_validation

    runs = {key: read_result(data, key) for key in CONFIGS}
    reference = select_on_validation({key: runs[key] for key in list(CONFIGS)[:4]})
    test = data.split_labels("test")
    pred = {key: result["test_proba"].argmax(axis=1) for key, result in runs.items()}
    selected = {
        "Fusion corrected MiniLM": np.flatnonzero((pred["early_all"] == test) & (pred[reference["config"]] != test)),
        "All eight models missed": np.flatnonzero(np.logical_and.reduce([p != test for p in pred.values()])),
    }
    subset = pd.read_parquet(PROCESSED_DIR / "subset.parquet")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    examples = []
    for row, (case, matches) in zip(axes, selected.items()):
        for ax in row:
            ax.set_axis_off()
        # Spread the examples across the available classes before repeating a label.
        _, first = np.unique(test[matches], return_index=True)
        positions = list(matches[np.sort(first)]) + list(np.delete(matches, first))
        for ax, pos in zip(row, positions[:3]):
            product = subset.iloc[data.indices["test"][pos]]
            with Image.open(PROCESSED_DIR / product.image_path) as image:
                ax.imshow(image.convert("RGB"))
            truth, fused, base = (data.class_names[index] for index in
                                  (test[pos], pred["early_all"][pos], pred[reference["config"]][pos]))
            title = textwrap.fill(product.productDisplayName, width=33, max_lines=2, placeholder="…")
            ax.set_title(f"{case}\n{title}\nTrue {truth} | Fusion {fused} | Text {base}", fontsize=9)
            examples.append({"case": case, "id": product.id, "product": product.productDisplayName,
                             "truth": truth, "early_fusion": fused, "reference": base})
    table = pd.DataFrame(examples)
    table.to_csv(TABLES_DIR / "prediction_examples.csv", index=False)
    return table, _save_figure(fig, "prediction_examples.png")
