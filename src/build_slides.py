"""Build the project presentation from the verified experiment outputs."""
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.build_report import MEMBERS
from src.config import FIGURES_DIR, ROOT, TABLES_DIR
from src.final_comparison import read_results
from src.robustness import preferred_by_scenario

INK, MUTED, BLUE, PAPER = "143047", "43586B", "1C6881", "F4F8FA"
W, H = 13.333, 7.5


def color(value):
    return RGBColor.from_string(value)


def text(slide, value, x, y, w, h, size=20, shade=INK, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.name, p.font.size, p.font.bold = "Calibri", Pt(size), bold
        p.font.color.rgb = color(shade)
        p.space_after = Pt(7)
    return box


def image(slide, file, x, y, w, h):
    path = FIGURES_DIR / file
    with Image.open(path) as asset:
        ratio = asset.width / asset.height
    dw = min(w, h * ratio)
    dh = dw / ratio
    return slide.shapes.add_picture(str(path), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2),
                                    width=Inches(dw), height=Inches(dh))


def panel(slide, title, body, x, y, w, h):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color("E5EFF4")
    shape.line.fill.background()
    text(slide, title, x + .17, y + .15, w - .34, .48, 20, BLUE, True)
    text(slide, body, x + .17, y + .76, w - .34, h - .86, 17)


def table(slide, frame, x, y, widths, row_h=.49):
    shape = slide.shapes.add_table(len(frame) + 1, len(widths), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches((len(frame) + 1) * row_h))
    tab = shape.table
    for col, width in zip(tab.columns, widths):
        col.width = Inches(width)
    for i, row in enumerate([tuple(frame.columns), *frame.itertuples(index=False, name=None)]):
        tab.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            c = tab.cell(i, j)
            c.text = str(value)
            c.margin_bottom = c.margin_top = Inches(.05)
            c.fill.solid()
            c.fill.fore_color.rgb = color(BLUE if i == 0 else ("FFFFFF" if i % 2 else "E5EFF4"))
            for p in c.text_frame.paragraphs:
                p.font.name, p.font.size = "Calibri", Pt(15)
                p.font.bold = not i
                p.font.color.rgb = color("FFFFFF" if i == 0 else INK)


def slide(prs, heading, subtitle=None):
    result = prs.slides.add_slide(prs.slide_layouts[6])
    result.background.fill.solid()
    result.background.fill.fore_color.rgb = color(PAPER)
    text(result, heading, .55, .3, 12.2, .69, 32, INK, True)
    if subtitle:
        text(result, subtitle, .58, 1.02, 12.05, .46, 16, MUTED)
    text(result, f"DS311  /  NUST SEECS                                      {len(prs.slides):02}",
         .58, 7.03, 12.2, .35, 11, MUTED)
    return result


def build():
    full, missing = read_results()
    lookup = full.set_index("config")
    audit = pd.read_csv(TABLES_DIR / "audit_summary.csv", dtype=str).set_index("metric").value
    feature = pd.read_csv(TABLES_DIR / "feature_summary.csv")
    fallback = preferred_by_scenario(missing).set_index("scenario").loc["No image"]
    early, pair, text_only = (lookup.loc[key] for key in ("early_all", "early_image_text", "text_minilm"))
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    s = slide(prs, "Multimodal fashion usage classification", "DS311 Data Mining  •  BSDS-02  •  Fall 2026  •  Dr. Rabia Irfan")
    text(s, "Is combining image, text and metadata worth it?", .72, 1.72, 8.05, 1.48, 36, BLUE, True)
    text(s, "\n".join(f"{name}  •  {roll}" for name, roll in MEMBERS), .75, 3.56, 7.6, 1.65, 23)
    panel(s, "Prediction task", "Casual\nSports\nEthnic\nFormal", 9.1, 2.05, 3.5, 3.55)
    text(s, "Team and roles  |  Hanan: dataset, audit & features  •  Anas: baselines & fusion  •  "
         "Noor: robustness & final decision", .75, 5.96, 11.85, .66, 16, BLUE, True)

    s = slide(prs, "Dataset and audit", "Myntra Fashion Product Images (Small), accessed from Hugging Face")
    image(s, "usage_distribution.png", .45, 1.65, 8.1, 4.75)
    panel(s, "Aligned source", f"{int(audit.source_rows):,} rows\n{int(audit.subset_rows):,} sampled\n"
          f"{audit.train_rows} / {audit.val_rows} / {audit.test_rows} train / val / test", 8.75, 1.72, 4, 2.35)
    panel(s, "Audit finding", f"{int(audit.rows_with_duplicate_names):,} rows share names\n"
          f"{audit.nonmodal_image_sizes} nonmodal image sizes\n{audit.rows_with_excluded_usage} rare-label rows excluded", 8.75, 4.22, 4, 2.42)

    s = slide(prs, "Three input pipelines", "Frozen encoders and training-only fitted preprocessing")
    specs = [
        ("Image", f"RGB, resize and crop\nFrozen CLIP ViT-B/32\nL2-normalized, {feature.iloc[0].dimension:g} features"),
        ("Text", f"Lowercase and strip\nTF-IDF + SVD, {feature.iloc[2].dimension:g} features\n"
                 f"MiniLM alternate, {feature.iloc[1].dimension:g}"),
        ("Metadata", f"Gender, colour, season, year\nOne-hot and scaled year\n{feature.iloc[3].dimension:g} features"),
    ]
    for i, (title, detail) in enumerate(specs):
        panel(s, title, detail, .56 + 4.15*i, 1.78, 3.91, 2.9)
    text(s, "Catalogue taxonomy columns were excluded to reduce leakage. All classifiers share the saved split and class mapping.",
         .72, 5.12, 11.9, .88, 20)

    s = slide(prs, "Unimodal baselines", "Balanced multinomial logistic regression with validation-only C selection")
    uni = full.iloc[:4][["name", "accuracy", "macro_f1", "dimension"]].round(4)
    uni.columns = ["Input", "Accuracy", "Macro-F1", "Dim."]
    table(s, uni, .62, 1.65, [3.48, 1.27, 1.3, .8], .57)
    image(s, "unimodal_per_class_f1.png", 7.32, 1.62, 5.58, 4.77)
    text(s, f"MiniLM led validation and reached\n{text_only.macro_f1:.4f} test macro-F1.", .67, 4.8, 6.5, 1.1, 22, BLUE, True)

    s = slide(prs, "Combining the evidence", "Same training rows, C grid, class weights and test examples")
    image(s, "project_pipeline.png", .5, 1.6, 8.15, 4.8)
    panel(s, "Early fusion", "Standardise each block on train, concatenate, fit one classifier.", 8.86, 1.67, 3.88, 2.25)
    panel(s, "Late fusion", "Fit one classifier per modality. Average probabilities or choose weights on validation.", 8.86, 4.02, 3.88, 2.4)

    s = slide(prs, "Held-out fusion results", "Paired 95% bootstrap intervals use MiniLM as the validation-selected unimodal reference")
    fusion = full.iloc[4:].copy()
    fusion["Paired Δ interval"] = fusion.apply(lambda r: f"[{r.difference_ci_low:+.4f}, {r.difference_ci_high:+.4f}]", axis=1)
    view = fusion[["name", "accuracy", "macro_f1", "dimension", "Paired Δ interval"]].round(4)
    view.columns = ["Configuration", "Accuracy", "Macro-F1", "Dim.", "Paired Δ interval"]
    table(s, view, .65, 1.68, [4.27, 1.55, 1.55, 1.02, 3.53], .66)
    text(s, f"All-input early fusion led with {early.macro_f1:.4f} macro-F1. The equal-average interval includes zero.",
         .71, 5.43, 11.7, .86, 22, BLUE, True)

    s = slide(prs, "When a modality is unavailable", "Zero-fill, subset retraining, weighted probability fusion and dropout augmentation")
    image(s, "missing_modality_f1.png", .49, 1.55, 8.38, 5.04)
    panel(s, "No-image route", f"{fallback.strategy}\n{fallback.macro_f1:.4f} test macro-F1\nSelected on validation", 9.0, 2.02, 3.75, 3.05)

    s = slide(prs, "Cold-run cost changes the decision", "Marker area reflects feature dimension and the time axis uses a logarithmic scale")
    image(s, "cost_vs_macro_f1.png", .48, 1.55, 8.52, 5.14)
    panel(s, "CLIP dominates", f"{lookup.loc['image_clip'].extraction_seconds:,.1f} s image extraction\n"
          f"{pair.execution_seconds:.2f} s for image + text fit and inference with cached features", 9.13, 2.12, 3.6, 3.47)

    s = slide(prs, "Engineering decision", "Use cached image + text early fusion for the normal route")
    panel(s, "Performance", f"Macro-F1 {pair.macro_f1:.4f} vs {text_only.macro_f1:.4f} for MiniLM\n"
          f"Paired CI [{pair.difference_ci_low:+.4f}, {pair.difference_ci_high:+.4f}]", .62, 1.72, 5.94, 2.1)
    panel(s, "Metadata", f"All-3 gain over image + text: {early.macro_f1-pair.macro_f1:+.4f}\n"
          "Keep metadata for useful fallbacks. The incremental gain is uncertain.", 6.76, 1.72, 5.94, 2.1)
    panel(s, "Unavailable images", f"Route to {fallback.strategy.lower()} for the tested no-image mask. "
          "Use MiniLM when the CPU feature budget is tight.", .62, 4.03, 12.08, 2.0)

    s = slide(prs, "Limitations and next validation", "Current findings describe one catalogue snapshot and controlled masks")
    text(s, "Repeated names can cross splits. Test grouped product-family splits.\n"
         "One subset, one seed and four retained classes. Repeat on broader samples.\n"
         "CLIP axes are latent. Term weights give text associations rather than causes.\n"
         "Measure real outage patterns and online latency before field deployment.",
         .66, 1.95, 7.04, 4.75, 22)
    image(s, "modality_coefficients.png", 7.74, 2.11, 5.13, 3.65)

    output = ROOT / "slides" / "DS311_Multimodal_Project.pptx"
    output.parent.mkdir(exist_ok=True)
    prs.save(output)
    reopened = Presentation(output)
    assert len(reopened.slides) == 10
    for s in reopened.slides:
        for shape in s.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= reopened.slide_width + 100
            assert shape.top + shape.height <= reopened.slide_height + 100
    print(f"Verified {len(reopened.slides)} slides within slide bounds: {output}")
    return output


if __name__ == "__main__":
    build()
