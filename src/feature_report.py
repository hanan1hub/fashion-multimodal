"""Part 2 feature diagnostics and the validation-only text comparison."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .config import FIGURES_DIR, SEED, TABLES_DIR, TARGET

REPRESENTATIONS = {
    "image_clip": ("Image", "CLIP ViT-B/32"),
    "text_minilm": ("Text", "MiniLM"),
    "text_tfidf_svd": ("Text", "TF-IDF + SVD"),
    "tabular": ("Tabular", "One-hot + scaled year"),
}


def save_feature_summary(extractions):
    rows = []
    for name, (modality, representation) in REPRESENTATIONS.items():
        array, seconds = extractions[name]
        rows.append(
            {
                "modality": modality,
                "representation": representation,
                "dimension": array.shape[1],
                "extraction_seconds": seconds,
            }
        )
    summary = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "feature_summary.csv", index=False)
    return summary


def validate_features(subset, extractions, labels, names):
    decoded_labels = np.asarray(names)[labels]
    if labels.shape != (len(subset),) or not np.array_equal(decoded_labels, subset[TARGET].to_numpy()):
        raise ValueError("Encoded labels do not match the saved subset row order.")

    rows = []
    dimensions = {"image_clip": 512, "text_minilm": 384, "text_tfidf_svd": 128}
    for name, (array, _) in extractions.items():
        if array.ndim != 2 or array.shape[0] != len(labels) or not np.isfinite(array).all():
            raise ValueError(f"{name} has misaligned rows or nonfinite values.")
        if name in dimensions and array.shape[1] != dimensions[name]:
            raise ValueError(f"{name} has an unexpected feature dimension.")
        unit_norm = None
        if name in ("image_clip", "text_minilm"):
            unit_norm = bool(np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-5))
            if not unit_norm:
                raise ValueError(f"{name} contains embeddings that are not L2-normalised.")
        rows.append({"array": name, "rows": len(array), "all_finite": True, "unit_norm": unit_norm})
    return pd.DataFrame(rows)


def compare_text_on_validation(extractions, labels, splits):
    """Use identical probes to compare representations on the validation split."""
    train, val = splits["train"], splits["val"]
    rows = []
    for name in ("text_minilm", "text_tfidf_svd"):
        array, extraction_seconds = extractions[name]
        model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
        start = perf_counter()
        model.fit(array[train], labels[train])
        predicted = model.predict(array[val])
        validation_seconds = perf_counter() - start
        rows.append(
            {
                "representation": REPRESENTATIONS[name][1],
                "dimension": array.shape[1],
                "extraction_seconds": extraction_seconds,
                "validation_seconds": validation_seconds,
                "accuracy": accuracy_score(labels[val], predicted),
                "macro_f1": f1_score(labels[val], predicted, average="macro"),
                "weighted_f1": f1_score(labels[val], predicted, average="weighted"),
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable").reset_index(drop=True)


def describe_text_choice(comparison):
    chosen, alternative = list(comparison.itertuples(index=False))
    if chosen.macro_f1 == alternative.macro_f1:
        return (
            f"Use **{chosen.representation}** as the main text representation. Both scored "
            f"{chosen.macro_f1:.4f} macro-F1. MiniLM gives a frozen semantic representation."
        )
    return (
        f"Use **{chosen.representation}** as the main text representation. It scored "
        f"{chosen.macro_f1:.4f} validation macro-F1 versus {alternative.macro_f1:.4f} for "
        f"{alternative.representation} with the same train-only logistic regression probe."
    )


def plot_image_pca(embeddings, labels, names, train_indices):
    pca = PCA(n_components=2, svd_solver="randomized", random_state=SEED)
    pca.fit(embeddings[train_indices])
    points = pca.transform(embeddings)
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    for index, name in enumerate(names):
        mask = labels == index
        ax.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.35, label=name, edgecolors="none")
    variance = 100 * pca.explained_variance_ratio_
    ax.set(
        xlabel=f"PC1 ({variance[0]:.1f}% of train variance)",
        ylabel=f"PC2 ({variance[1]:.1f}% of train variance)",
        title="CLIP image embeddings projected onto train-fitted PCA",
    )
    ax.legend(title="Usage", markerscale=1.6)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "image_clip_pca.png", dpi=160)
    return fig
