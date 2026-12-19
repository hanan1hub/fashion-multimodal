"""Tables and figures used by the Part 1 data audit."""

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .config import (
    EXCLUDED_COLUMNS,
    FIGURES_DIR,
    PROCESSED_DIR,
    SEED,
    TABLES_DIR,
    TABULAR_COLUMNS,
    TARGET,
    TEXT_COLUMN,
)
from .data_utils import missing_values


def dataset_schema(columns):
    roles = {
        "image": "Image",
        TEXT_COLUMN: "Text",
        **dict.fromkeys(TABULAR_COLUMNS, "Tabular"),
        **dict.fromkeys(EXCLUDED_COLUMNS, "Excluded catalog taxonomy"),
        TARGET: "Target",
        "id": "Product identifier",
    }
    return pd.DataFrame({"column": columns, "role": [roles.get(col, "Audit only") for col in columns]})


def missing_by_column(frame, images):
    missing = missing_values(frame).drop(columns="image_index")
    missing["image"] = images["image_status"].eq("missing")
    counts = missing.sum()
    return pd.DataFrame({"missing_rows": counts, "missing_pct": 100 * counts / len(frame)})


def image_dimensions(images):
    sizes = images.loc[images["image_status"].eq("ok"), ["width", "height"]]
    return sizes.value_counts().rename("count").reset_index()


def usage_distribution(raw, cleaned, subset, splits):
    counts = {
        "source": raw[TARGET].astype("string").str.strip().replace("", pd.NA).value_counts(),
        "retained_source": cleaned[TARGET].value_counts(),
        "subset": subset[TARGET].value_counts(),
        **{name: subset.loc[indices, TARGET].value_counts() for name, indices in splits.items()},
    }
    table = pd.DataFrame(counts).fillna(0).astype(int)
    return table.sort_values(["retained_source", "source"], ascending=False).rename_axis(TARGET)


def imbalance_ratios(distribution):
    positive = distribution.where(distribution > 0)
    return (positive.max() / positive.min()).rename("largest / smallest class")


def metadata_distributions(frame):
    missing = missing_values(frame)
    cardinalities = {}
    distributions = {}
    for name in TABULAR_COLUMNS:
        values = frame[name].mask(missing[name])
        cardinalities[name] = values.nunique()
        counts = values.astype("string").fillna("(missing)").value_counts()
        distributions[name] = pd.DataFrame({"count": counts, "pct": 100 * counts / len(frame)})
    return pd.Series(cardinalities, name="nonmissing unique values"), distributions


def text_statistics(frame):
    names = frame[TEXT_COLUMN].astype("string").str.strip().replace("", pd.NA).dropna()
    return pd.DataFrame(
        {"characters": names.str.len(), "words": names.str.split().str.len()}
    ).describe().astype(float)


def plot_usage(distribution):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ax = distribution[["source", "retained_source"]].plot.bar(
        figsize=(10, 4), color=["#6f8ba7", "#ad5e43"], rot=30
    )
    ax.set(xlabel="Usage", ylabel="Product count", title="Usage before and after class filtering")
    ax.legend(["All source labels", "Four retained classes"])
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES_DIR / "usage_distribution.png", dpi=150)
    return ax.figure


def plot_sample_images(subset, samples_per_class=4):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    groups = subset.groupby(TARGET, sort=True)
    fig, axes = plt.subplots(
        len(groups), samples_per_class, figsize=(9, 2.05 * len(groups)), squeeze=False
    )
    for (label, group), row in zip(groups, axes):
        for ax in row:
            ax.set_axis_off()
        sample = group.sample(min(samples_per_class, len(group)), random_state=SEED)
        for ax, item in zip(row, sample.itertuples(index=False)):
            with Image.open(PROCESSED_DIR / item.image_path) as image:
                ax.imshow(image)
            ax.set_title(f"{label} · {item.id}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "usage_sample_images.png", dpi=150)
    return fig


def save_audit_summary(frame, images, alignment, missing, dimensions, counts, subset, excluded_labels):
    names = frame[TEXT_COLUMN].astype("string").str.strip().replace("", pd.NA).dropna()
    rows = {
        "source_rows": len(frame),
        "source_columns": len(frame.columns),
        "complete_modality_rows": int(alignment["all_modalities"].sum()),
        "incomplete_modality_rows": int((~alignment["all_modalities"]).sum()),
        "missing_usage_rows": int(missing.loc[TARGET, "missing_rows"]),
        "duplicate_name_values": int(names[names.duplicated()].nunique()),
        "rows_with_duplicate_names": int(names.duplicated(keep=False).sum()),
        "duplicate_name_rows_beyond_first": int(names.duplicated().sum()),
        "missing_images": int(images["image_status"].eq("missing").sum()),
        "corrupt_images": int(images["image_status"].eq("corrupt").sum()),
        "most_common_image_size": f"{dimensions.iloc[0]['width']} × {dimensions.iloc[0]['height']}",
        "nonmodal_image_sizes": int(dimensions["count"].iloc[1:].sum()),
        "excluded_usage_labels": ", ".join(excluded_labels) or "(none)",
        "rows_with_excluded_usage": int((counts["source"] - counts["retained_source"]).sum()),
        "subset_rows": len(subset),
    }
    rows.update({f"missing_{col}": int(value) for col, value in missing["missing_rows"].items()})
    rows.update({f"{name}_rows": int(counts[name].sum()) for name in ("train", "val", "test")})
    rows.update({f"{stage}_imbalance_ratio": value for stage, value in imbalance_ratios(counts).items()})
    summary = pd.Series(rows, name="value").rename_axis("metric").to_frame()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "audit_summary.csv")
    return summary


def quality_summary(summary):
    values = summary["value"]
    return "\n".join(
        [
            f"- {values['missing_usage_rows']:,} products had missing usage and were dropped.",
            f"- {values['incomplete_modality_rows']:,} source rows lacked at least one usable modality.",
            f"- {values['rows_with_duplicate_names']:,} rows shared "
            f"{values['duplicate_name_values']:,} repeated product names. Repeated names were retained.",
            f"- {values['missing_images']:,} images were missing and "
            f"{values['corrupt_images']:,} failed to decode.",
            f"- {values['nonmodal_image_sizes']:,} decoded images differed from the most common size "
            f"({values['most_common_image_size']}). These were eligible for sampling.",
            f"- Excluded {values['rows_with_excluded_usage']:,} products with rare usage labels "
            f"({values['excluded_usage_labels']}). The largest-to-smallest class ratio is "
            f"{values['retained_source_imbalance_ratio']:.2f} across the retained classes.",
        ]
    )
