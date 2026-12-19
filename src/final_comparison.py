"""Make the required comparison and engineering decision from saved results."""

from io import StringIO
import json

import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR, ROOT, TABLES_DIR
from .robustness import preferred_by_scenario

CONFIGS = {
    "image_clip": ("Image only", "CLIP + logistic regression"),
    "text_tfidf_svd": ("Text only (TF-IDF+SVD)", "TF-IDF + SVD + logistic regression"),
    "text_minilm": ("Text only (MiniLM)", "MiniLM + logistic regression"),
    "tabular": ("Tabular only (additional modality)", "One-hot + scaled year + logistic regression"),
    "early_all": ("Multimodal fusion", "Early all-3"),
    "early_image_text": ("Multimodal fusion", "Early image + text"),
    "late_average": ("Multimodal fusion", "Late average"),
    "late_weighted": ("Multimodal fusion", "Late weighted"),
}


def read_results():
    full = pd.concat([pd.read_csv(TABLES_DIR / f"{name}_results.csv") for name in ("unimodal", "fusion")],
                     ignore_index=True)
    full["total_seconds"] = full.execution_seconds + full.extraction_seconds
    missing = pd.read_csv(TABLES_DIR / "missing_modality_results.csv")
    return full, missing


def save_final_comparison(full, missing):
    rows = []
    for config, (configuration, method) in CONFIGS.items():
        result = full.set_index("config").loc[config]
        rows.append((configuration, method, result))
    for result in preferred_by_scenario(missing).itertuples(index=False):
        rows.append((f"Missing modality ({result.scenario})", result.strategy, result))
    table = pd.DataFrame([
        {
            "Configuration": configuration,
            "Method": method,
            "Evaluation Result(s) (accuracy, macro-F1)": f"{r.accuracy:.4f}, {r.macro_f1:.4f}",
            "Feature Dimension": r.dimension,
            "Execution Time": f"{r.execution_seconds:,.3f} s train + infer / {r.total_seconds:,.3f} s total",
        }
        for configuration, method, r in rows
    ])
    table.to_csv(TABLES_DIR / "final_comparison.csv", index=False)
    with (TABLES_DIR / "final_comparison.md").open("w", encoding="utf-8") as output:
        output.write("# Final comparison\n\n")
        output.write("| " + " | ".join(table.columns) + " |\n")
        output.write("| " + " | ".join(["---"] * len(table.columns)) + " |\n")
        for row in table.itertuples(index=False, name=None):
            output.write("| " + " | ".join(map(str, row)) + " |\n")
        output.write("\nTotal includes extraction of the active feature blocks. Missing-modality rows use "
                     "the validation-selected strategy for each mask. No tabular and image + text only are the same mask.\n")
    return table


def export_text_probe():
    """Export the validation table already saved in the executed feature notebook."""
    path = ROOT / "notebooks" / "02_feature_extraction.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if "compare_text_on_validation" in "".join(cell["source"]))
    html = next(output["data"]["text/html"] for output in cell["outputs"] if "text/html" in output.get("data", {}))
    table = pd.read_html(StringIO("".join(html)), index_col=0)[0]
    table.to_csv(TABLES_DIR / "text_probe_results.csv", index=False)
    return table


def cost_benefit(full):
    reference = full.loc[(full.config == "text_minilm")].iloc[0]
    table = full[["config", "name", "macro_f1", "dimension", "execution_seconds", "total_seconds"]].copy()
    table["macro_f1_gain"] = table.macro_f1 - reference.macro_f1
    table["extra_seconds"] = table.total_seconds - reference.total_seconds
    table["extra_dimensions"] = table.dimension - reference.dimension
    table["gain_per_extra_second"] = table.macro_f1_gain / table.extra_seconds.where(table.extra_seconds > 0)
    table["gain_per_extra_dimension"] = table.macro_f1_gain / table.extra_dimensions.where(table.extra_dimensions > 0)
    table.to_csv(TABLES_DIR / "cost_benefit.csv", index=False)
    return table


def plot_cost(table):
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    colors = ["#2b6f9b" if config.startswith(("early", "late")) else "#994925" for config in table.config]
    ax.scatter(table.total_seconds, table.macro_f1, s=22 + table.dimension * 0.32, c=colors, alpha=0.75)
    groups = [
        (("early_all", "early_image_text", "late_weighted", "late_average", "image_clip"),
         ((-106, 33), (-125, 9), (-105, -14), (-103, -12), (-75, -10))),
        (("text_minilm", "text_tfidf_svd", "tabular"), ((-15, 14), (12, 6), (11, 6))),
    ]
    lookup = table.set_index("config")
    for names, offsets in groups:
        for key, offset in zip(names, offsets):
            row = lookup.loc[key]
            label = row["name"].replace(" fusion", "")
            if label.startswith("Text ("):
                label = label.removeprefix("Text (").removesuffix(")")
            ax.annotate(label, (row.total_seconds, row.macro_f1), xytext=offset, textcoords="offset points",
                        fontsize=8, arrowprops={"arrowstyle": "-", "color": "#737b82", "lw": 0.65})
    ax.set(xscale="log", xlabel="Training + test inference + extraction (seconds, log scale)",
           ylabel="Test macro-F1", ylim=(0.34, 0.95), title="Quality versus measured batch cost")
    fig.savefig(FIGURES_DIR / "cost_vs_macro_f1.png", dpi=160)
    return fig


def engineering_decision(full, missing):
    lookup = full.set_index("config")
    all3, pair, text = (lookup.loc[name] for name in ("early_all", "early_image_text", "text_minilm"))
    fallback = preferred_by_scenario(missing).set_index("scenario").loc["No image"]
    increment = all3.macro_f1 - pair.macro_f1
    return [
        f"Use two-block early fusion by default when image and text are available and CLIP features can "
        f"be cached. It reached {pair.macro_f1:.4f} macro-F1 versus {text.macro_f1:.4f} for MiniLM. Its "
        f"paired 95% interval for the gain was [{pair.difference_ci_low:+.4f}, {pair.difference_ci_high:+.4f}]. "
        f"The three-block model had the highest observed score ({all3.macro_f1:.4f}). Adding tabular raised "
        f"the observed score by {increment:+.4f} and added {all3.dimension - pair.dimension} dimensions. "
        "The paired intervals compare fusion with MiniLM, so the smaller tabular increment remains uncertain.",
        f"For unavailable images, use the validation-selected {fallback.strategy.lower()} policy "
        f"({fallback.macro_f1:.4f} test macro-F1 under the no-image mask). Keep metadata when that fallback "
        "is operationally useful. Weighted late fusion offers independent components, while early "
        "fusion uses one classifier and requires a fixed block layout.",
        f"CLIP alone took {lookup.loc['image_clip'].extraction_seconds:,.1f} seconds to extract on CPU. "
        f"The two-block route took {pair.total_seconds:,.1f} seconds including extraction and "
        f"{pair.execution_seconds:.2f} seconds after extraction. Prioritise MiniLM alone when the latency "
        "budget rules out image extraction. The extra pipelines add dependency and maintenance cost. "
        "Back-projected text weights and named tabular features are inspectable, while CLIP axes are latent.",
        "Repeated product names across splits may inflate text scores. The evaluation used one stratified "
        "10,000-row subset, one seed, frozen encoders, and four common usage classes. The controlled masks "
        "do not measure the missingness patterns of a deployed catalogue.",
    ]
