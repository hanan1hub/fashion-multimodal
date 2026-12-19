# Final comparison

| Configuration | Method | Evaluation Result(s) (accuracy, macro-F1) | Feature Dimension | Execution Time |
| --- | --- | --- | --- | --- |
| Image only | CLIP + logistic regression | 0.8613, 0.7673 | 512 | 8.186 s train + infer / 1,593.809 s total |
| Text only (TF-IDF+SVD) | TF-IDF + SVD + logistic regression | 0.8600, 0.7872 | 128 | 1.098 s train + infer / 3.686 s total |
| Text only (MiniLM) | MiniLM + logistic regression | 0.8840, 0.8205 | 384 | 5.367 s train + infer / 242.672 s total |
| Tabular only (additional modality) | One-hot + scaled year + logistic regression | 0.4327, 0.3787 | 58 | 0.501 s train + infer / 1.082 s total |
| Multimodal fusion | Early all-3 | 0.9200, 0.8678 | 698 | 5.728 s train + infer / 1,594.519 s total |
| Multimodal fusion | Early image + text | 0.9173, 0.8645 | 640 | 5.569 s train + infer / 1,593.779 s total |
| Multimodal fusion | Late average | 0.8927, 0.8302 | 698 | 9.789 s train + infer / 1,598.581 s total |
| Multimodal fusion | Late weighted | 0.9127, 0.8580 | 698 | 10.059 s train + infer / 1,598.850 s total |
| Missing modality (No image) | Early retrained | 0.8760, 0.8064 | 186 | 1.591 s train + infer / 4.759 s total |
| Missing modality (No text) | Early dropout | 0.8747, 0.7932 | 570 | 4.915 s train + infer / 1,591.119 s total |
| Missing modality (No tabular) | Early retrained | 0.9173, 0.8645 | 640 | 5.569 s train + infer / 1,593.779 s total |
| Missing modality (Image + text only) | Early retrained | 0.9173, 0.8645 | 640 | 5.569 s train + infer / 1,593.779 s total |
| Missing modality (Text only) | Early retrained | 0.8600, 0.7872 | 128 | 1.098 s train + infer / 3.686 s total |
| Missing modality (Image only) | Early dropout | 0.8880, 0.7878 | 512 | 4.912 s train + infer / 1,590.535 s total |

Total includes extraction of the active feature blocks. Missing-modality rows use the validation-selected strategy for each mask. No tabular and image + text only are the same mask.
