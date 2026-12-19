# Fashion Product Usage Classification

DS311 Data Mining lab project using [Fashion Product Images (Myntra), small edition](https://huggingface.co/datasets/ashraq/fashion-product-images-small) on Hugging Face. The project predicts product usage from the product image, display name, and selected catalog metadata.

**NUST SEECS · BSDS-02 · Fall 2026**  
**Instructor** Dr. Rabia Irfan  
**Group** Hanan Majeed (519166), Anas Norani (501231), and Noor ul Saba (502321)

## Data download

Run `notebooks/01_data_audit.ipynb` to download the pinned Hugging Face dataset revision automatically. The first run needs internet access. Both the downloaded Parquet files and the prepared dataset are cached under `data/raw/` for reuse.

The submission ZIP includes the processed subset, split manifests, and feature caches. Use those saved artifacts to reproduce the final comparison without downloading the raw dataset or generating embeddings. From a fresh Git checkout, run notebooks 01–06 in order to rebuild the local caches. Notebook 01 downloads the pinned Parquet files automatically. To pre-download them with the Hugging Face CLI, see [DATASET_SOURCE.txt](DATASET_SOURCE.txt).

The audit writes `data/processed/subset.parquet`, `data/processed/splits.json`, and JPEGs under `data/processed/images/`. The split lists contain zero-based row positions in the saved Parquet table. Each `image_path` is relative to `data/processed/`, and `image_index` is the original dataset row position. Only rows with a readable image, a nonblank name, all four metadata fields, and a known usage are eligible for the subset. The exported table omits the catalog taxonomy fields identified in the audit's leakage decision.

The target classes are **Casual, Sports, Ethnic, and Formal**. The former `Other` class had 28 subset rows and four test rows, so its F1 could swing sharply with a single prediction. The audit excludes those rare usages before drawing 10,000 examples and creating the stratified 70/15/15 splits with seed 42.

## VS Code setup

Open the project folder in VS Code with the Python and Jupyter extensions. Run these commands in its PowerShell terminal. The audited environment uses Python 3.13 and CPU PyTorch.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name fashion-mm --display-name "Python (fashion-mm)"
```

Select `.venv\Scripts\python.exe` with **Python: Select Interpreter**. Open the audit notebook, choose **Python (fashion-mm)** in the kernel picker, and select **Run All**. The notebook also runs from the terminal.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fashion-mm --ExecutePreprocessor.timeout=1800 notebooks/01_data_audit.ipynb
```

## Feature extraction

Run [02_feature_extraction.ipynb](notebooks/02_feature_extraction.ipynb) on `fashion-mm` after the audit. The first run downloads pinned [CLIP ViT-B/32](https://huggingface.co/sentence-transformers/clip-ViT-B-32) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) weights into `data/raw/models/`. CLIP processes batches of 64 on CPU and displays progress. The first embedding pass can take several minutes.

The notebook caches four arrays, integer labels, their class-name mapping, original extraction times, and fitted preprocessor pipelines under `features/`. Row positions match `subset.parquet` and `splits.json`. TF-IDF, SVD, and tabular preprocessing are fitted on training rows. TF-IDF + SVD is the primary text representation because its validation macro-F1 was 0.7801 versus 0.7738 for MiniLM with the same logistic regression probe.

Feature caches are reused for matching inputs. Set `force = True` in notebook 02 to regenerate them. The summary is written to `results/tables/feature_summary.csv` and the image PCA plot to `results/figures/image_clip_pca.png`.

## Unimodal baselines

Run [03_unimodal_baselines.ipynb](notebooks/03_unimodal_baselines.ipynb) on `fashion-mm` with the Part 2 caches. Image CLIP, text TF-IDF + SVD, tabular features, and text MiniLM each use balanced multinomial logistic regression. The scaler is fitted on training rows, and validation macro-F1 selects C from 0.01, 0.1, 1, and 10. The test metrics and bootstrap intervals are in [unimodal_results.csv](results/tables/unimodal_results.csv).

Fitted sklearn pipelines are saved to `results/models/`. Validation and test probability arrays are saved to `results/predictions/`, with columns in the order of `features/label_names.json` and rows in the corresponding order of `data/processed/splits.json`. The accompanying JSON files record metrics, settings, and timings.

## Multimodal fusion

Run [04_multimodal_fusion.ipynb](notebooks/04_multimodal_fusion.ipynb) after notebook 03. It reuses the unimodal results and compares image + text and image + text + tabular early fusion with equal-weight and validation-weighted late fusion. The preferred fusion and unimodal reference are selected on validation. [fusion_results.csv](results/tables/fusion_results.csv) reports test scores and paired bootstrap intervals for the macro-F1 differences. Late-fusion train and inference times include the corresponding component times and the fusion step. Feature extraction time is reported separately.

Early fusion with all three modalities led on validation and reached 0.8678 test macro-F1. MiniLM led the unimodal validation runs and reached 0.8205 test macro-F1. The paired 95% interval for the difference was [+0.0253, +0.0703].

## Missing inputs and final comparison

Notebook 05 compares mean imputation, availability-specific early fusion, reweighted late fusion, and modality-dropout training. Validation selects the route for each mask. The [robustness CSV](results/tables/missing_modality_results.csv) includes test scores, bootstrap intervals, active dimension, classifier input dimension and timings. No tabular and image + text only are identical masks. Dropout training reuses the original training-fitted scaler.

Notebook 06 builds the [final comparison](results/tables/final_comparison.md) and [CSV](results/tables/final_comparison.csv) from saved results. The total column includes feature extraction and the fit-plus-inference column isolates modelling time. To reproduce the final comparison from the submission, run 05 and then 06. With the included robustness CSV already in place, running 06 alone rebuilds the table and final figures.

For a cached catalogue, use image-and-text early fusion. It reached 0.8645 test macro-F1 and improved on MiniLM with a paired 95% interval of [+0.0214, +0.0682]. Three-block early fusion reached 0.8678. Keep metadata as an outage fallback where useful. For missing images, the validation-selected text-and-metadata specialist reached 0.8064 macro-F1.

## Execution order

| Step | Deliverable | Approximate CPU time |
| --- | --- | --- |
| 1 | [01_data_audit.ipynb](notebooks/01_data_audit.ipynb) | A few minutes, plus the first dataset download |
| 2 | [02_feature_extraction.ipynb](notebooks/02_feature_extraction.ipynb) | About 30 minutes for fresh extraction, plus the first model downloads |
| 3 | [03_unimodal_baselines.ipynb](notebooks/03_unimodal_baselines.ipynb) | 30–90 seconds with cached features |
| 4 | [04_multimodal_fusion.ipynb](notebooks/04_multimodal_fusion.ipynb) | 30–90 seconds with saved baselines |
| 5 | [05_missing_modality.ipynb](notebooks/05_missing_modality.ipynb) | About 40 seconds |
| 6 | [06_final_comparison.ipynb](notebooks/06_final_comparison.ipynb) | About 20 seconds |
| 7 | `python src/build_report.py` | Under 20 seconds for DOCX; PDF time depends on LibreOffice |
| 8 | `python src/build_slides.py` | Under 20 seconds |
| 9 | `python scripts/make_submission_zip.py` | Under one minute |

Run the Python commands with the project virtual environment active. The report builder includes a PDF when LibreOffice is available on PATH. The [Word report](docs/report/DS311_Multimodal_Project_Report.docx), [PowerPoint deck](slides/DS311_Multimodal_Project.pptx) and [demo outline](docs/demo_script.md) are included.

## Folder structure

```text
src/               data, models, robustness, evaluation and artifact builders
scripts/           submission archive builder
notebooks/         six notebooks with saved outputs
data/processed/    images, subset and split manifests
features/          arrays, label mapping, timing and fitted preprocessing
results/           tables, figures, probabilities and fitted models
docs/report/       report
slides/            presentation
```

## Known issues

On Windows, Jupyter may warn that Proactor lacks `add_reader` and that it is using an additional selector thread. The fallback completed all audited runs. Initial Hugging Face transfers may take several minutes. The saved feature caches allow the later experiments to run offline. Repeated names, one subset and seed, and excluded rare usages limit the conclusions.
