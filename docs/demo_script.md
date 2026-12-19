# DS311 demo and examiner preparation

## Demo schedule (9 minutes, 3 minutes per presenter)

| Time | Presenter | Demonstration |
| --- | --- | --- |
| 0:00–0:45 | Hanan Majeed | State the usage prediction task and the engineering question. Show the title slide. |
| 0:45–2:05 | Hanan Majeed | Open the audit. Show class imbalance, example images and the leakage decision. Explain the retained target and shared split. |
| 2:05–3:00 | Hanan Majeed | Trace the preprocessing and feature extraction in notebook 02. Show the feature summary and explain the cached CPU workflow. |
| 3:00–4:00 | Anas Norani | Compare the unimodal baselines in notebook 03 and identify the validation-selected MiniLM reference. |
| 4:00–6:00 | Anas Norani | Explain early and late fusion in notebook 04. Compare their results and interpret the paired bootstrap interval. |
| 6:00–7:10 | Noor ul Saba | Open notebook 05. Show how zero-fill, a specialist, late fusion and dropout respond when images are missing. |
| 7:10–8:10 | Noor ul Saba | Show notebook 06’s final comparison, timing scatter and qualitative examples. |
| 8:10–9:00 | Noor ul Saba | State the engineering decision, fallback route and limitations. Identify the report and deck. |

Use the executed notebook outputs in the demo. The feature caches and saved probabilities allow inspection without repeating the CLIP extraction.

## Likely examiner questions

1. **Why these modalities?** Images encode visible style, product names communicate intended use, and metadata adds structured context.
2. **Why use frozen embeddings?** They transfer learned representations to a small CPU experiment without the compute and training data required for fine-tuning.
3. **Which columns could leak the target?** The catalogue taxonomy fields articleType, subCategory and masterCategory could provide a shortcut to product usage, so they are excluded.
4. **Why drop the former Other bucket?** It pooled unrelated rare labels and had too little test support for stable per-class scoring.
5. **Why macro-F1?** It gives equal weight to each retained usage class. Accuracy and weighted F1 add context when Casual is common.
6. **Why compare both text models?** TF-IDF + SVD gives interpretable lexical features with low extraction cost. MiniLM captures semantic similarities and led the tuned unimodal experiment.
7. **How did you prevent train/test leakage in preprocessing?** Fit TF-IDF, SVD, encoders and scalers on training rows. Select C, fusion weights and fallback routes on validation rows.
8. **What distinguishes early and late fusion?** Early fusion learns one classifier over concatenated standardized blocks. Late fusion combines outputs from independently trained classifiers.
9. **How was missing input simulated?** Apply fixed masks to the same test products, then compare standardized zero-fill, specialist models, weighted late fusion and train-only modality dropout.
10. **Why zero after standardisation?** Zero in standardized space represents the training mean for each missing coordinate.
11. **What does the paired interval show?** Resample identical product positions for both models in each replicate. The percentile interval describes uncertainty in the macro-F1 difference for these fitted models.
12. **Does the interval establish that metadata helps?** The paired intervals compare each fusion with MiniLM. The small observed difference between the two early variants is descriptive.
13. **What would you deploy?** Use cached early image + text for normal inputs and the validation-selected text + metadata specialist for an image outage. MiniLM fits a tighter feature budget.
14. **What can you interpret?** TF-IDF class coefficients can be back-projected to terms, and metadata columns have names. CLIP axes and coefficient magnitudes do not establish causal importance.
15. **What most threatens generalisation?** Repeated names can cross splits, and the study uses one subset and seed, frozen encoders, four retained labels and catalogue-specific text. Grouped and external tests are next.
