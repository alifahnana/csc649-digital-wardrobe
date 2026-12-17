# MobileNetV2-Based Digital Wardrobe: Full Outfit Recommendation (CSC649)

## Setup
```
pip install -r requirements.txt
streamlit run app.py
```
First run downloads ImageNet weights (needs internet).

## Pipeline (maps to the proposal)
| Proposal item | Code |
|---|---|
| Upload images, assign top/bottom/shoes manually | `app.py`, `wardrobe/storage.py` (category = folder) |
| Remove corrupted images, resize 224x224, normalise | `wardrobe/preprocess.py` (+ model-specific normalisation in `features.py`) |
| Frozen pretrained MobileNetV2 embeddings; ResNet50 and EfficientNet-B0 as alternatives | `wardrobe/features.py` |
| Colour characteristics (k-means in LAB, harmony) | `wardrobe/colour.py` |
| Hybrid scoring: logistic regression on embedding + colour + category pair features, mean of 3 pair scores | `wardrobe/scoring.py` |
| Full outfit ranking (top + bottom + shoes) with explanation | `wardrobe/recommend.py` |
| Baseline: category rules + colour only | `BaselineScorer` |
| P@3, R@3, NDCG@3, Outfit Compatibility Accuracy | `wardrobe/evaluate.py` |

## Experiment workflow
1. `python scripts/prepare_hm_wardrobes.py --hm-dir <H&M folder> --n-wardrobes 20` (check `HM_TYPE_TO_CATEGORY` in `config.py` against your `articles.csv`). You can also add real wardrobes through the app.
2. `python scripts/make_label_sheets.py --per-wardrobe 30` creates `data/labels/candidates.csv` and preview images.
3. Each member copies it to `data/labels/labels_<name>.csv` and fills `label` (1 compatible, 0 not).
4. `python scripts/merge_labels.py` prints Cohen's kappa for each pair of annotators and writes `labels_final.csv` (majority vote).
5. `python scripts/run_experiments.py` runs everything below with 5-fold cross-validation split by wardrobe, writes tables and figures to `results/`, and saves the final models to `models/` for the app. `python scripts/make_plots.py` redraws the figures from the CSVs.

| Experiment | Question it answers | Output |
|---|---|---|
| Baseline vs MobileNetV2 / ResNet50 / EfficientNet-B0 | Do visual embeddings improve ranking over category + colour? Which backbone? | `summary.csv`, `significance_vs_baseline.csv` (Wilcoxon across wardrobes), `plots/main_comparison.png` |
| Ablation (MobileNetV2): colour only, embedding only, embedding + colour, full | Which feature group carries the performance? | `ablation.csv`, `plots/ablation.png` |
| Sensitivity: PCA components (8-64), regularisation C (0.01-10) | Are results robust to configuration? | `sensitivity.csv`, `plots/sensitivity.png` |
| Efficiency: parameters, fp32 size, ms per image, device | Is the lightweight choice justified? | `efficiency.csv`, `plots/efficiency.png` |
| Qualitative: best and worst outfits for a held-out wardrobe | Where does the model go wrong? | `plots/qualitative.png` |

## Design choices to justify in the report
- **Frozen backbone, trained head:** with a small hand-labelled set, fine-tuning would overfit; only the logistic regression is trained.
- **PCA (32 components) before pairwise features:** 1280-2048 dimensions against a few hundred labelled outfits would overfit.
- **|a-b|, a*b and cosine pair features:** capture difference and interaction between two items while staying symmetric in the inputs' scale.
- **Mean of pair scores:** needs no outfit-level model, which the label count could not support. Weakness: weak supervision (outfit label copied to its 3 pairs).
- **k-means in LAB:** distances in LAB are closer to perceived colour difference than in RGB.
- **Split by wardrobe, no item shared between wardrobes:** avoids leakage.
- **Threshold for accuracy tuned on training folds only**, for baseline and hybrid alike.

## Things to watch
- **Recall@3 is capped by label balance.** If a wardrobe has 20 compatible labelled outfits, Recall@3 cannot exceed 0.15. Report this, or label so each wardrobe has few positives.
- H&M images sometimes show a model wearing the item, which contaminates the dominant colour. Filter these out or use product-only shots.
- Run all experiments on the same machine and state the device (CPU/GPU) when you report timings.
- `python tests/smoke_test.py` checks the whole pipeline with a fake extractor (no TensorFlow).
