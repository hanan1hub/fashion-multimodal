"""Build the DS311 Word report from saved experiment artifacts."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_URL, FIGURES_DIR, PREDICTIONS_DIR, ROOT, SEED, TABLES_DIR
from src.final_comparison import CONFIGS, engineering_decision, read_results
from src.models import C_GRID
from src.robustness import DROPOUT_FRACTION, STRATEGIES, preferred_by_scenario

TITLE = "Multimodal Fashion Product Usage Classification: Is Combining Image, Text and Metadata Worth It?"
MEMBERS = (("Hanan Majeed", "519166"), ("Anas Norani", "501231"), ("Noor ul Saba", "502321"))
TEAM_SECTION = "1.7 Team and Work Division"
TEAM_REVIEW = "All members reviewed the complete pipeline together and can explain every notebook."
CONTRIBUTIONS = (
    (
        "Dataset selection and understanding, audit and problem formulation, modality-specific preprocessing "
        "and feature extraction, reproducibility, README.md, DATASET_SOURCE.txt and submission packaging. "
        "Presents the problem, dataset, audit and features.",
        "01–02\nsrc/data_utils.py\nsrc/audit.py\nsrc/features.py",
        "Data and problem formulation, preprocessing, reproducibility",
        "Dataset, audit, features and submission",
        "01–02",
    ),
    (
        "Unimodal baselines, early and late fusion, and statistical comparison with bootstrap. "
        "Presents baselines and fusion design and results.",
        "03–04\nsrc/models.py\nsrc/fusion.py",
        "Baselines, fusion, statistical evaluation",
        "Baselines, fusion and bootstrap",
        "03–04",
    ),
    (
        "Missing-modality robustness, final comparison, cost analysis, interpretability, engineering decision, "
        "slides and project report. Presents robustness, the final comparison and the engineering decision.",
        "05–06\nsrc/robustness.py\nsrc/evaluation.py",
        "Robustness, final evaluation, engineering decision",
        "Robustness, final comparison, report and slides",
        "05–06",
    ),
)
REPORT_DIR = ROOT / "docs" / "report"
SOURCES = (
    ("Ashraq. Fashion Product Images (Small). Hugging Face.", DATASET_URL),
    ("Aggarwal, P. Fashion Product Images (Small). Kaggle.", "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small"),
    ("Baltrušaitis, T., Ahuja, C., and Morency, L.-P. (2019). Multimodal Machine Learning: A Survey and Taxonomy. IEEE TPAMI.",
     "https://doi.org/10.1109/TPAMI.2018.2798607"),
    ("Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.",
     "https://proceedings.mlr.press/v139/radford21a.html"),
    ("Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.",
     "https://aclanthology.org/D19-1410/"),
    ("Neverova, N., Wolf, C., Taylor, G., and Nebout, F. (2016). ModDrop: Adaptive Multi-Modal Gesture Recognition. IEEE TPAMI.",
     "https://doi.org/10.1109/TPAMI.2015.2461544"),
    ("Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.", "https://jmlr.org/papers/v12/pedregosa11a.html"),
    ("Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS.",
     "https://arxiv.org/abs/1912.01703"),
    ("Sentence Transformers. all-MiniLM-L6-v2 model card.", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
)


class Report:
    def __init__(self):
        self.doc = Document()
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.author = ", ".join(name for name, _ in MEMBERS)
        self.headings, self.figures, self.tables = [], [], []
        section = self.doc.sections[0]
        section.top_margin = section.bottom_margin = Inches(.78)
        section.left_margin = section.right_margin = Inches(.85)
        for name, size in (("Normal", 11), ("Title", 24), ("Heading 1", 18), ("Heading 2", 13), ("Caption", 11)):
            font = self.doc.styles[name].font
            font.name, font.size = "Calibri", Pt(size)
            font.color.rgb = RGBColor.from_string("17354D" if name != "Normal" else "202830")
        normal = self.doc.styles["Normal"].paragraph_format
        normal.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        normal.space_after, normal.line_spacing = Pt(7), 1.12
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        footer.add_run("DS311  |  ")
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)

    def para(self, *texts):
        for text in texts:
            self.doc.add_paragraph(text)

    def head(self, title, level=1):
        self.headings.append((level, title))
        self.doc.add_heading(title, level)

    def page(self, title, level=1):
        self.doc.add_page_break()
        self.head(title, level)

    def sections(self, items):
        for title, text in items:
            self.head(title, 2)
            self.para(text)

    def figure(self, filename, title, discussion, height=4.3):
        self.figures.append(title)
        number = len(self.figures)
        self.para(f"Figure {number} {discussion}")
        path = FIGURES_DIR / filename
        with Image.open(path) as image:
            width = min(6.0, height * image.width / image.height)
        self.doc.add_picture(str(path), width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.add_paragraph(f"Figure {number}: {title}", "Caption")

    def table(self, title, frame, discussion):
        self.tables.append(title)
        number = len(self.tables)
        self.para(f"Table {number} {discussion}")
        self.doc.add_paragraph(f"Table {number}: {title}", "Caption")
        table = self.doc.add_table(rows=1, cols=len(frame.columns))
        table.style = "Table Grid"
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, label in zip(table.rows[0].cells, frame.columns):
            cell.text = str(label)
            fill = OxmlElement("w:shd")
            fill.set(qn("w:fill"), "DCEAF2")
            cell._tc.get_or_add_tcPr().append(fill)
            cell.paragraphs[0].runs[0].bold = True
        for row in frame.itertuples(index=False, name=None):
            new = table.add_row()
            new._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell, value in zip(new.cells, row):
                cell.text = str(value)
        for row in table.rows:
            for cell in row.cells:
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.size = Pt(10)

    def index(self, anchors):
        lists = ([label for level, label in self.headings if level == 1 or label == TEAM_SECTION],
                 [f"Figure {i}. {label}" for i, label in enumerate(self.figures, 1)],
                 [f"Table {i}. {label}" for i, label in enumerate(self.tables, 1)])
        for anchor, items in zip(anchors, lists):
            for label in items:
                p = self.doc.add_paragraph(label)
                p.paragraph_format.space_after = Pt(3)
                if label == TEAM_SECTION:
                    p.paragraph_format.left_indent = Inches(0.25)
                anchor._p.addprevious(p._p)
            anchor._p.getparent().remove(anchor._p)


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")
    nodes = [
        ("Raw dataset", .8, 2.6), ("Audit, align\n& stratify", 2.5, 2.6), ("RGB → CLIP", 4.5, 4),
        ("Names → TF-IDF/SVD\nor MiniLM", 4.5, 2.6), ("Metadata → one-hot\n& scaled year", 4.5, 1.2),
        ("Unimodal models", 6.9, 4), ("Early / late fusion", 6.9, 2.6),
        ("Availability masks", 6.9, 1.2), ("Evaluation\n& bootstrap", 9.15, 2.6),
    ]
    for label, x, y in nodes:
        ax.text(x, y, label, ha="center", va="center", fontsize=10, zorder=3,
                bbox=dict(boxstyle="round,pad=.43", fc="#e7f0f5", ec="#366584"))
    points = [(x, y) for _, x, y in nodes]
    links = ((0,1),(1,2),(1,3),(1,4),(2,5),(3,5),(4,5),(5,6),(6,7),(5,8),(6,8),(7,8))
    for a, b in links:
        ax.annotate("", points[b], points[a], arrowprops=dict(arrowstyle="->", color="#577482", shrinkA=26, shrinkB=29))
    fig.savefig(FIGURES_DIR / "project_pipeline.png", dpi=160)
    plt.close(fig)


def scores(frame):
    result = frame[["name", "accuracy", "macro_f1", "weighted_f1", "dimension", "execution_seconds"]].round(4)
    result.columns = ["Configuration", "Accuracy", "Macro-F1", "Weighted F1", "Dim.", "Fit + infer (s)"]
    return result


def contribution_table(brief=False):
    rows = [
        (member, roll, short_role if brief else role, short_refs if brief else refs, areas)
        for (member, roll), (role, refs, areas, short_role, short_refs) in zip(MEMBERS, CONTRIBUTIONS, strict=True)
    ]
    return pd.DataFrame(rows, columns=["Member", "Roll No.", "Responsibilities", "Notebooks / modules", "Rubric areas"])


def build():
    if not (FIGURES_DIR / "project_pipeline.png").is_file():
        pipeline_figure()
    full, missing = read_results()
    full = full.set_index("config", drop=False)
    meta = {name: json.loads((PREDICTIONS_DIR / f"{name}.json").read_text(encoding="utf-8")) for name in CONFIGS}
    audit = pd.read_csv(TABLES_DIR / "audit_summary.csv", dtype=str).set_index("metric").value
    feature = pd.read_csv(TABLES_DIR / "feature_summary.csv")
    final = pd.read_csv(TABLES_DIR / "final_comparison.csv")
    terms = pd.read_csv(TABLES_DIR / "top_tfidf_terms.csv")
    mass = pd.read_csv(TABLES_DIR / "modality_coefficients.csv")
    probe = pd.read_csv(TABLES_DIR / "text_probe_results.csv")
    f, p, b = (full.loc[name] for name in ("early_all", "early_image_text", "text_minilm"))
    fallback = preferred_by_scenario(missing).set_index("scenario").loc["No image"]
    naive = missing[(missing.strategy == STRATEGIES[0]) & missing.scenario.isin(["No image", "No text", "No tabular"])]
    critical = naive.loc[naive.drop_macro_f1.idxmax()]
    averages = missing[missing.scenario != "Image + text only"].groupby("strategy").macro_f1.mean()
    d = Report()
    d.doc.add_heading(TITLE, 0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text in ("DS311 Data Mining  •  BSDS-02  •  Fall 2026",
                 "Lab Project / Complex Engineering Activity (CLO 4)", "Dr. Rabia Irfan", "NUST SEECS", "",
                 *(f"{name}  |  {roll}" for name, roll in MEMBERS), "", date.today().strftime("%d %B %Y")):
        d.doc.add_paragraph(text).alignment = WD_ALIGN_PARAGRAPH.CENTER
    anchors = []
    for label in ("Table of Contents", "List of Figures", "List of Tables"):
        if label != "List of Tables":
            d.doc.add_page_break()
        d.doc.add_heading(label, 1)
        anchors.append(d.doc.add_paragraph())

    d.page("Abstract")
    d.para(
        f"This study investigates whether image, product name and catalogue metadata justify their combined "
        f"engineering cost when predicting fashion product usage. We prepared a stratified subset of "
        f"{int(audit.subset_rows):,} products from the Hugging Face distribution of the Myntra catalogue. "
        "The models use frozen CLIP features, TF-IDF with truncated SVD or MiniLM text embeddings, and encoded "
        "catalogue attributes. Balanced logistic regression was tuned on validation and evaluated on a held-out test split. "
        f"MiniLM led the unimodal models with {b.macro_f1:.4f} test macro-F1. Three-block early fusion "
        f"reached {f.macro_f1:.4f}, and two-block early fusion reached {p.macro_f1:.4f}. The paired 95% "
        f"bootstrap interval for the two-block gain over MiniLM was [{p.difference_ci_low:+.4f}, {p.difference_ci_high:+.4f}]. "
        "Controlled availability masks compared mean imputation, specialist refitting, weighted late fusion and dropout training. "
        f"Image extraction accounted for {full.loc['image_clip'].extraction_seconds:,.1f} seconds of CPU work. "
        "The recommended complete-input route combines image and text when embeddings can be cached. A validation-selected "
        "fallback handles missing images. The evaluation measures this trade-off under a fixed protocol and identifies "
        "conditions that should be tested before transferring the system to a new catalogue."
    )
    d.head("1. Introduction")
    d.sections([
        ("1.1 Background and motivation", "Usage labels support search, filtering and merchandising. Images convey appearance, product names convey intended purpose, and structured attributes add contextual evidence."),
        ("1.2 Problem statement and engineering question", "Predict a single usage class and determine whether integrating heterogeneous inputs justifies the added engineering and compute costs."),
        ("1.3 Objectives", "Compare unimodal and fused predictors under one protocol. Measure classification quality, feature size, CPU cost and performance under controlled availability losses."),
        ("1.4 Complex Engineering Activity", "The signals have distinct representations and maintenance demands. Quality, robustness, dimensionality, preprocessing effort and interpretability require trade-offs that cannot be decided by one score."),
        ("1.5 Scope and contributions", "The work provides an audit, cached representations, matched baselines, paired statistical comparisons and a separate inference-time robustness experiment."),
        ("1.6 Report organisation", "Sections 2–4 describe background, data and methods. Sections 5–8 present results, the engineering decision, limitations and conclusions. The appendices contain reproduction and detailed evidence."),
    ])
    d.head(TEAM_SECTION, 2)
    d.table("Team and work division", contribution_table(brief=True),
            "summarises the work division. Appendix E records the individual responsibilities in detail.")
    d.page("2. Related Work and Background")
    d.para(
        "Baltrušaitis et al. [3] describe how multimodal systems align, represent and combine heterogeneous signals. "
        "Early fusion exposes a joint feature vector to a classifier. Late fusion combines model outputs. Hybrid fusion "
        "shares information at more than one stage and creates additional design and calibration decisions.",
        "CLIP [4] learns aligned image and text representations through contrastive supervision. A frozen vision encoder "
        "provides reusable product features without training on the catalogue images. Sentence-BERT [5] motivates compact "
        "sentence embeddings, and the MiniLM model card [9] documents the specific text checkpoint. TF-IDF instead "
        "weights observed terms by within-document frequency and collection rarity. Truncated SVD compresses the lexical space.",
        "Neverova et al. [6] show how dropping modalities during training can improve continuity under missing signals. "
        "This project applies a simpler block masking procedure to standardized features and a linear classifier. "
        "The implementation uses scikit-learn [7] for training and PyTorch [8] for CPU embedding inference.",
        "The comparative design keeps the downstream estimator family fixed. It isolates differences in input "
        "representations and aggregation while making the operational costs and failure routes visible."
    )
    d.page("3. Dataset and Problem Formulation")
    d.sections([
        ("3.1 Source, licence and access", "The pinned Hugging Face Parquet distribution [1] provides public access to the small Myntra catalogue documented by Kaggle [2]. The Hub card does not establish a separate blanket redistribution licence. Use remains subject to the original terms and image rights."),
        ("3.2 Modalities and alignment", f"Product IDs align each image, display name and metadata row. The audit found {int(audit.complete_modality_rows):,} complete rows and {audit.incomplete_modality_rows} incomplete rows. Processed RGB JPEGs preserve the product mapping."),
        ("3.3 Target and class definition", "The retained usage labels are Casual, Sports, Ethnic and Formal. They reflect catalogue attribution and can overlap semantically."),
        ("3.4 Audit findings", f"The audit found {int(audit.rows_with_duplicate_names):,} rows in repeated-name groups, and {audit.nonmodal_image_sizes} images outside the modal dimensions."),
    ])
    d.table("Audit indicators", pd.DataFrame([
        ("Source rows", audit.source_rows), ("Missing usage", audit.missing_usage_rows),
        ("Corrupt images", audit.corrupt_images), ("Distinct repeated names", audit.duplicate_name_values),
        ("Modal image size", audit.most_common_image_size), ("Nonmodal sizes", audit.nonmodal_image_sizes),
    ], columns=["Indicator", "Value"]), "summarises alignment and image integrity checks. Duplicate names remain a concern for split independence.")

    d.page("3.4 Class balance and filtering", 2)
    d.figure("usage_distribution.png", "Usage counts before and after filtering",
             "shows the dominance of Casual within the retained set and the low counts of excluded labels.", 2.8)
    d.sections([
        ("3.5 Leakage decision", "Exclude articleType, subCategory and masterCategory. Their catalogue taxonomy could act as a shortcut to Usage and undermine the intended assessment of images and display names."),
        ("3.6 Rare-class handling", f"Remove {audit.rows_with_excluded_usage} rows labelled {audit.excluded_usage_labels}. The former Other bucket grouped unrelated uses and was too sparse for stable evaluation."),
        ("3.7 Stratified subset and split", f"The {audit.subset_rows}-row subset preserves class proportions. The seed-{SEED} split contains {audit.train_rows} train, {audit.val_rows} validation and {audit.test_rows} test rows."),
        ("3.8 Evaluation metrics", "Accuracy is the share of correct predictions. Macro-F1 gives each class equal weight and drives selection. Weighted F1 additionally gives frequent classes greater influence."),
    ])

    d.page("4. Methodology")
    d.head("4.1 Overall pipeline", 2)
    d.figure("project_pipeline.png", "Architecture and evaluation branches",
             "traces shared features into unimodal learning, early and late fusion, and the separate availability evaluation.", 3.2)
    d.sections([
        ("4.2 Image preprocessing and CLIP", "Prepare RGB inputs with the ViT-B/32 checkpoint processor. Run the frozen image encoder on CPU and cache L2-normalized embeddings. Use training statistics for downstream scaling."),
        ("4.3 Text representations", "Strip and lowercase display names. Fit word unigrams and bigrams with minimum document frequency 2, followed by truncated SVD on training rows. MiniLM instead provides frozen L2-normalized sentence vectors."),
    ])
    d.page("4.3 Primary text selection and classifier setup", 2)
    d.table("Feature-stage text validation probe", probe[["representation", "dimension", "macro_f1"]].round(4),
            "documents the initial trade-off that motivated TF-IDF + SVD as the primary fusion text input.")
    d.sections([
        ("4.4 Tabular preprocessing", "Replace missing categories with Unknown. Fit one-hot encoding on training rows for gender, baseColour and season. Impute year with its training median and scale the value."),
        ("4.5 Classifier and hyperparameter selection", f"Use balanced multinomial logistic regression with L-BFGS and tune C over {', '.join(f'{c:g}' for c in C_GRID)}. Standardisation uses training data only. Select by validation macro-F1 and choose the smaller C on an exact tie."),
        ("4.6 Unimodal baselines", "Train separately on CLIP, TF-IDF + SVD, MiniLM and metadata. The common classifier and split expose differences in representation and extraction cost."),
        ("4.7 Fusion strategies", "Early fusion forms z = [z_image; z_text; z_metadata] and scores softmax(Wz + b). The image-text ablation omits the last block. Late fusion calculates p(y | x) = Σₘ wₘ pₘ(y | xₘ). The nonnegative weights sum to one and are either uniform or selected by validation grid search."),
    ])
    d.page("4.8 Missing-modality experiment design", 2)
    d.para(
        "Controlled inference masks remove image, text or metadata separately and include text-only and image-only situations. "
        "The image-plus-text label and no-metadata label denote the same mask.",
        "Mean imputation zeros absent standardized blocks. A specialist fit sees only available modalities and uses validation "
        "for C selection. Weighted late fusion drops missing streams and renormalises. A zero denominator triggers equal weighting of available streams.",
        f"Modality dropout randomly chooses one block to zero in {DROPOUT_FRACTION:.0%} of training rows. One classifier is "
        "selected by average validation macro-F1 over distinct masks."
    )
    d.sections([
        ("4.9 Statistical comparison", "Resample held-out test rows 1,000 times with replacement. Reuse each set of positions across models and take percentile intervals for macro-F1 and paired score differences. These intervals condition on the fitted models and the chosen split."),
        ("4.10 Experimental setup", f"CPU-only laptop runs used Python {platform.python_version()} and seed {SEED}. Installed libraries include " +
         ", ".join(f"{name} {importlib.metadata.version(name)}" for name in ("torch", "scikit-learn", "pandas", "sentence-transformers")) +
         ". Pinned inputs, cached arrays, saved split positions and prediction files support reproduction."),
    ])

    d.page("5. Results and Analysis")
    d.head("5.1 Feature representations", 2)
    d.table("Representation sizes and extraction time", feature.round(3),
            "shows that CLIP dominates the batch extraction cost. TF-IDF + SVD offers a smaller lexical block.")
    d.head("5.2 Unimodal results", 2)
    d.table("Held-out unimodal scores and execution cost", scores(full.iloc[:4]),
            f"shows that scaled and tuned MiniLM leads the baselines with {b.macro_f1:.4f} macro-F1. The feature-stage "
            "text probe uses a different downstream protocol, so its ranking can differ.")
    d.para("Metadata alone is inexpensive but has limited ability to distinguish usage. Image and language cues carry "
           "information beyond the available catalogue attributes.")

    d.page("5.2 Unimodal errors and class F1", 2)
    d.figure("unimodal_confusion.png", "Unimodal test confusion matrices",
             "uses identical class order and test supports. Diagonal cells count correct predictions.", 3.6)
    d.figure("unimodal_per_class_f1.png", "Class-level F1 across unimodal models",
             "shows the variation in performance across classes rather than collapsing to the dominant Casual category.", 2.15)

    d.page("5.3 Multimodal fusion results", 2)
    d.table("Held-out fusion scores and execution cost", scores(full.iloc[4:]),
            "shows that both early variants exceed the observed late-fusion macro-F1.")
    ci = full.iloc[4:][["name", "macro_f1_ci_low", "macro_f1_ci_high", "macro_f1_difference",
                         "difference_ci_low", "difference_ci_high"]].round(4)
    ci.columns = ["Fusion", "F1 low", "F1 high", "Δ F1", "Δ low", "Δ high"]
    d.table("Bootstrap intervals and paired differences versus MiniLM", ci,
            "compares fixed predictions. Both early variants and weighted late fusion have positive lower "
            "difference bounds. The equal-average interval includes zero.")
    d.para(f"The validation-selected all-input model reached {f.macro_f1:.4f} test macro-F1, a "
           f"{f.macro_f1_difference:+.4f} gain over the validation-selected unimodal reference.")

    d.page("5.3 Fusion class behaviour", 2)
    d.figure("best_fusion_confusion.png", "Confusion matrix of the selected complete-input fusion",
             "shows residual misclassifications despite higher aggregate performance.", 3.45)
    d.figure("fusion_vs_unimodal_per_class_f1.png", "Class-level fusion comparison with MiniLM",
             "shows which classes contribute to the change in macro-F1.", 2.25)

    d.page("5.4 Missing-modality robustness", 2)
    pivot = missing.pivot(index="scenario", columns="strategy", values="macro_f1").reset_index().round(4)
    d.table("Test macro-F1 by availability and strategy", pivot,
            "shows matched trials for all strategies. The two rows with the same availability mask agree exactly.")
    d.figure("missing_modality_f1.png", "Grouped test macro-F1 under missing inputs",
             "shows the performance of each strategy within each availability scenario. A fixed-width zero-fill "
             "model, a specialist and a probability ensemble respond differently as inputs disappear.", 3.0)

    d.page("5.4 Drop analysis and fallback selection", 2)
    d.figure("missing_modality_drop.png", "Drop relative to complete early fusion",
             f"shows that the largest single-block naive loss occurs for {critical.scenario.lower()} "
             f"({critical.drop_macro_f1:.4f}). Lower values indicate a smaller loss.", 3.15)
    descriptions = (
        "The full-input boundary receives training-mean values for absent blocks.",
        "A specialist can adapt to the available signals and adds model maintenance.",
        "Independent predictors can be recombined, although stored weights reflect full-input validation.",
        "One shared classifier sees artificial block loss during training.",
    )
    for strategy, description in zip(STRATEGIES, descriptions):
        d.para(f"{strategy} averaged {averages[strategy]:.4f} test macro-F1 over distinct masks. {description}")
    d.para(f"The validation-selected no-image route is {fallback.strategy.lower()} with "
           f"{fallback.macro_f1:.4f} test macro-F1. This route is chosen by validation rather than the maximum test result.")

    d.page("5.5 Interpretability", 2)
    largest = mass.loc[mass.mean_absolute_coefficient.idxmax(), "modality"]
    d.figure("modality_coefficients.png", "Mean absolute standardized coefficient by modality",
             f"shows that {largest.lower()} has the largest mean absolute coefficient per standardized feature. "
             "This is a descriptive property of the fitted linear model.", 2.5)
    term_table = terms.pivot(index="rank", columns="usage", values="term").reset_index()
    d.table("Highest positive back-projected TF-IDF terms", term_table,
            "shows class associations in the original vocabulary. The projection divides the model weights by "
            "the learned SVD feature scales, then maps them through the fitted SVD components.")
    d.para("Named text and metadata features can be inspected directly. CLIP axes are latent. Correlations among "
           "features and the class weighting scheme limit causal interpretations of these associations.")

    d.page("5.6 Complexity and cost", 2)
    d.figure("cost_vs_macro_f1.png", "Macro-F1 versus total CPU batch time",
             "shows that image-based routes are concentrated at the high-cost end because CLIP extraction is shared. "
             "The time axis is logarithmic and marker size reflects feature dimension.", 3.4)
    d.para(f"Relative to MiniLM, two-block early fusion adds {int(p.dimension-b.dimension)} features and "
           f"{p.total_seconds-b.total_seconds:,.1f} measured total seconds. The cost-benefit table divides the test "
           "macro-F1 gain by positive increments in time or dimension. A cached catalogue has a different marginal "
           "cost from a cold rebuild, so both timing views are retained.",
           "The fit-plus-inference view excludes feature extraction. Total time accounts for the extraction of the "
           "active feature blocks once and represents the measured experiment rather than an online service latency.")

    d.page("5.7 Final comparison", 2)
    compact = final.rename(columns={"Evaluation Result(s) (accuracy, macro-F1)": "Accuracy, F1",
                                     "Feature Dimension": "Dim.", "Execution Time": "Fit + infer / total"})
    d.table("Complete-input engineering comparison", compact.iloc[:8],
            "gives the required comparison for the eight complete-input configurations. Total includes extraction.")
    d.table("Validation-selected routes under missing inputs", compact.iloc[8:],
            "compares the selected strategies and active dimensions for the requested masks.")

    d.page("5.8 Ablation and additional observations", 2)
    weights = meta["late_weighted"]["weights"]
    d.para(f"Omitting the metadata block changes observed test macro-F1 from {f.macro_f1:.4f} to {p.macro_f1:.4f}. "
           "The paired intervals use MiniLM as their reference and therefore do not isolate the metadata increment.",
           "The late combination selected " + ", ".join(f"{name} {weight:.2f}" for name, weight in weights.items()) +
           ". These weights reflect probability aggregation under the chosen validation objective.")
    d.head("5.9 Error analysis", 2)
    classes = meta["early_all"]["class_names"]
    casual, formal = classes.index("Casual"), classes.index("Formal")
    cm = meta["early_all"]["confusion_matrix"]
    d.para(f"The all-input model predicted Casual for {cm[formal][casual]} Formal items and Formal for "
           f"{cm[casual][formal]} Casual items. Product names and appearances may support both occasions. "
           "The examples are qualitative evidence about this ambiguity.")
    d.figure("prediction_examples.png", "Corrected and persistent prediction errors",
             "shows examples corrected by fusion and examples missed by every complete-input model. The cases "
             "were chosen after evaluation and do not estimate error prevalence.", 3.55)

    d.page("6. Engineering Decision and Discussion")
    d.para(*engineering_decision(full, missing)[:3])
    d.table("Decision matrix for deployment routes", pd.DataFrame([
        ["Early image + text", f"{p.macro_f1:.4f}", p.dimension, "Default with cached CLIP", "Two pipelines"],
        ["Early all-3", f"{f.macro_f1:.4f}", f.dimension, "Highest full-input score", "Extra metadata block"],
        ["MiniLM", f"{b.macro_f1:.4f}", b.dimension, "Tighter feature budget", "Text only"],
        [fallback.strategy, f"{fallback.macro_f1:.4f}", fallback.dimension, "During image outage", "Validation-selected"],
    ], columns=["Route", "Macro-F1", "Dim.", "Use case", "Trade-off"]),
        "connects quality and dimensionality to serving context.")

    d.page("7. Limitations and Threats to Validity")
    d.para(
        "Repeated product names cross split boundaries and may inflate text performance. Grouping by normalized name or "
        "product family would offer a stricter assessment. The evaluation uses one stratified subset and one seed. "
        "Paired bootstrapping captures held-out product variation conditional on the fitted models rather than training variability.",
        "Frozen encoders limit compute but cannot adapt to the target catalogue. Names are short marketing strings, so "
        "lexical cues and near-duplicates may differ from longer descriptions or other repositories.",
        "The removal of rare classes narrows the target. Catalogue geography, photographic style, class imbalance and the "
        "source's categorization rules may influence results. Performance on later catalogues and other domains is untested.",
        "Controlled availability masks do not reproduce real outages correlated with product category or uploader behaviour. "
        "Production testing should include damaged inputs and availability shifts as well as missing fields.",
        "The coefficient analysis is associational. The qualitative examples do not represent error frequencies. "
        "The reported times describe CPU batch execution under cached and uncached accounting and exclude production overhead."
    )

    d.page("8. Conclusion and Future Work")
    d.para(f"The image and text model reached {p.macro_f1:.4f} test macro-F1, and its paired interval supported a gain "
           "over MiniLM on the fixed test split. The all-input configuration scored slightly higher. Two-block early fusion "
           "offers a useful cached-input deployment route, with a separately chosen policy during image outages.",
           "Future tests should use grouped and repeated splits, profile online latency, estimate the incremental "
           "metadata gain directly, and collect a larger balanced sample of rare classes.")
    d.head("References")
    for number, (citation, url) in enumerate(SOURCES, 1):
        d.para(f"[{number}] {citation} {url}")

    d.page("Appendix A. Reproducibility guide")
    d.para("Create the pinned environment in the project root and register fashion-mm. Run the six notebooks in order.")
    d.table("Notebook order and approximate timing", pd.DataFrame([
        ("01", "Data audit", "Minutes plus first dataset download"),
        ("02", "Feature extraction", f"About {feature.extraction_seconds.sum()/60:.0f} min measured extraction plus model downloads"),
        ("03", "Unimodal baselines", "Under two minutes with cached features"),
        ("04", "Multimodal fusion", "Under two minutes with saved models"),
        ("05", "Missing modality", "About one minute"),
        ("06", "Final comparison", "Under one minute"),
    ], columns=["Notebook", "Task", "Typical time"]), "gives planning times for the CPU workflow.")
    for line in ("src/               pipeline code and artifact builders", "notebooks/         six executed notebooks",
                 "data/processed/    subset, split manifest and images", "features/          arrays and preprocessors",
                 "results/           figures, tables, predictions and models", "docs/report/       Word report",
                 "slides/            PowerPoint deck", "scripts/           archive builder"):
        item = d.doc.add_paragraph(line)
        item.runs[0].font.name = "Consolas"
        item.paragraph_format.space_after = Pt(1)
    d.para("Run python src/build_report.py and python src/build_slides.py, then python scripts/make_submission_zip.py.")

    for index, keys in enumerate((list(CONFIGS)[:4], list(CONFIGS)[4:]), 1):
        d.page(f"Appendix B. Full per-class metrics ({index}/2)", 1 if index == 1 else 2)
        rows = [{"Configuration": CONFIGS[key][1], "Class": label, "Precision": m["precision"],
                 "Recall": m["recall"], "F1": m["f1"], "Support": m["support"]}
                for key in keys for label, m in meta[key]["per_class"].items()]
        d.table(f"Per-class precision, recall and F1 ({index}/2)", pd.DataFrame(rows).round(4),
                "reports complete test metrics. Support is constant across runs because all use the same test rows.")

    d.head("Appendix C. Hyperparameters and selected C")
    selected = pd.DataFrame([
        {"Configuration": CONFIGS[key][1], "Selected C": result["best_c"],
         "Validation macro-F1": round(result["validation_macro_f1"], 4)}
        for key, result in meta.items()
    ])
    dropout = json.loads((PREDICTIONS_DIR / "early_modality_dropout.json").read_text())
    selected.loc[len(selected)] = ["Early with dropout", dropout["best_c"], round(dropout["validation_macro_f1"], 4)]
    d.table("Regularization settings selected on validation", selected,
            "shows selected C values. Late rows list component C values, while the dropout score averages distinct masks.")
    d.para(f"Use a C grid of {', '.join(f'{c:g}' for c in C_GRID)}, balanced class weights, L-BFGS and seed {SEED}. "
           "The late simplex search uses a 0.1 step. Modality dropout masks one block in each selected training row.")

    d.page("Appendix D. Additional figures")
    d.figure("usage_sample_images.png", "Sample product images by usage",
             "shows the catalogue image format and some visual overlap between usages.", 3.4)
    d.figure("image_clip_pca.png", "Train-fitted PCA of CLIP embeddings",
             "shows the embedding geometry in two components. Overlap here does not determine separability in the full space.", 2.95)
    d.page("Appendix D. Remaining fusion confusion matrices", 2)
    from src.evaluation import plot_confusion_matrices

    if not (FIGURES_DIR / "additional_fusion_confusions.png").is_file():
        chart = plot_confusion_matrices({name: meta[name] for name in list(CONFIGS)[5:]},
                                       classes, "additional_fusion_confusions.png")
        plt.close(chart)
    d.figure("additional_fusion_confusions.png", "Confusions for the remaining fusion configurations",
             "completes the confusion matrices from Sections 5.2 and 5.3. Every panel uses the same test supports.", 5.65)

    d.page("Appendix E. Individual Contribution Statement")
    d.table("Individual contributions and rubric areas", contribution_table(),
            "records each member’s responsibilities, relevant notebooks and modules, and rubric areas.")
    d.para(TEAM_REVIEW)
    d.index(anchors)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "DS311_Multimodal_Project_Report.docx"
    d.doc.save(path)
    reopened = Document(path)
    captions = [para.text for para in reopened.paragraphs if para.style.name == "Caption"]
    assert len(reopened.inline_shapes) == len(d.figures) == sum(x.startswith("Figure ") for x in captions)
    assert len(reopened.tables) == len(d.tables) == sum(x.startswith("Table ") for x in captions)
    for kind, count in (("Figure", len(d.figures)), ("Table", len(d.tables))):
        assert all(any(p.text.startswith(f"{kind} {i} ") for p in reopened.paragraphs) for i in range(1, count + 1))
    print(f"Verified {path.name}: {len(d.figures)} figures, {len(d.tables)} tables.")
    converter = shutil.which("soffice") or shutil.which("libreoffice")
    if converter:
        subprocess.run([converter, "--headless", "--convert-to", "pdf", "--outdir", str(REPORT_DIR), str(path)],
                       check=True, timeout=120)
    else:
        print("LibreOffice unavailable. DOCX generated; PDF conversion skipped.")
    return path


if __name__ == "__main__":
    build()
