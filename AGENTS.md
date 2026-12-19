# Project context (read this first, every session)

Course project: DS311 Data Mining, Lab Project / Complex Engineering Activity. Spec is in docs/.

## Problem
Multimodal classification on Fashion Product Images (Myntra), Hugging Face dataset
`ashraq/fashion-product-images-small`.
- Target: `usage` with four classes: Casual, Sports, Ethnic, and Formal. Drop missing usage and the rare labels formerly grouped as "Other".
- Modalities:
  1. Image (product image)
  2. Text (`productDisplayName`)
  3. Tabular metadata (`gender`, `baseColour`, `season`, `year`)
- LEAKAGE RULE: never use `articleType`, `subCategory`, `masterCategory` as features in any modality. Document this in the audit.
- Work on a stratified subset of ~10,000 rows (random_state=42), saved to data/processed/.

## Constraints
- Runs in VS Code on a laptop, CPU only (no GPU). No training of deep nets; use frozen pretrained embeddings.
- Python 3.10+, a single `.venv`, deps pinned in requirements.txt.
- All randomness seeded with 42. Pipelines reproducible end to end.
- Every experiment must record: metrics (accuracy, macro-F1, weighted-F1), feature dimension, execution time (seconds).
- Same primary objective and same classifier family (Logistic Regression, optionally LinearSVC) across unimodal and multimodal so results are comparable. Same train/val/test split everywhere (saved indices).

## Folder structure
fashion_multimodal/
  AGENTS.md
  README.md
  requirements.txt
  docs/                  (project PDF)
  data/raw/              (downloaded, git-ignored)
  data/processed/        (subset, splits, labels)
  features/              (cached .npy embeddings)
  src/
    __init__.py
    config.py            (paths, seed, constants)
    data_utils.py        (download, load, subset, split)
    features.py          (image/text/tabular feature extractors)
    models.py            (train/eval helpers, timing)
    fusion.py            (early/late fusion)
    evaluation.py        (metrics, comparison table)
  notebooks/
    01_data_audit.ipynb
    02_feature_extraction.ipynb
    03_unimodal_baselines.ipynb
    04_multimodal_fusion.ipynb
    05_missing_modality.ipynb
    06_final_comparison.ipynb
  results/
    figures/
    tables/
    models/              (fitted classifiers and scalers)
    predictions/         (probabilities in saved split order)
  slides/

## Rules
- Put reusable logic in src/, notebooks only call src functions and show outputs/plots/markdown explanations.
- Notebooks must run top to bottom cleanly (Restart & Run All) and be well commented with markdown cells explaining design choices.
- Do only the part I ask for in each prompt. Do not start later parts.
- After each part, print a short summary of files created and what to run next.
