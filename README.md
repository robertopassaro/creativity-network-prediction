# How to predict creativity ratings from written narratives
### A comparison of co-occurrence and textual forma mentis networks

**Paper:** https://arxiv.org/abs/2601.07327

This repository implements a reproducible pipeline to build semantic networks from short creative texts and relate network-derived features to human creativity ratings. The workflow computes emotion features, constructs multiple network representations per story (TFMN and co-occurrence variants), extracts structural and spreading-activation measures, and runs cross-validated regression models with SHAP explainability and permutation baselines.

---

## Data

- **study2_OSF FINAL.csv** — original dataset (Johnson et al., 2023), publicly available at https://osf.io/5cn2y/overview
- **Data.xlsx** — derived dataset produced by `emotions.py` and included because emotion values can vary slightly across runs/environments; freezing this file ensures downstream results are reproducible.

---

## Installation

```bash
pip install -U pip
pip install pandas numpy tqdm openpyxl networkx matplotlib spacy nltk emoatlas SpreadPy
pip install scikit-learn shap xgboost joblib scipy statsmodels
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet')"
```

> **Note:** EmoAtlas may download additional resources on first use. See https://github.com/massimostel/emoatlas

**Python version:** 3.12

---

## Pipeline

The scripts are organized into four phases. Run them in order.

### Phase 1 — Data & Emotion Features

| Script | What it does |
|---|---|
| `emotions.py` | Computes EmoAtlas emotion scores (8 basic emotions) for each story and produces `Data.xlsx`, used throughout the pipeline. |

### Phase 2 — Network Construction

| Script | What it does |
|---|---|
| `network_builder.py` | Builds one lexical network per story using TFMN (via EmoAtlas) and co-occurrence networks with window sizes 2/3/4, in two variants (pronouns kept vs. dropped). |
| `net_representations.py` *(optional)* | Interactive script — prompts for a story ID and generates high-resolution visualizations across all network types for qualitative inspection. Not required for downstream steps. |

### Phase 3 — Feature Extraction & Descriptive Statistics

| Script | What it does |
|---|---|
| `net_features.py` | Computes structural graph measures (clustering, shortest paths, PageRank inequality, diameter, etc.) for every story network and merges them with creativity ratings and emotion scores. |
| `spreading_activation.py` | Runs spreading-activation dynamics seeded by story prompts and appends stationary activation ("alpha") features to the feature tables. |
| `distrib.py` | Aggregates structural features across stories and produces distribution plots and mean ± SD summary tables per builder. |
| `permutation_net_features.py` | Permutation-based pairwise comparisons across all network builders for each structural feature, corrected for multiple comparisons (BH-FDR). |

### Phase 4 — Regression & Evaluation

| Script | What it does |
|---|---|
| `reg_best_hparams.py` *(optional)* | Random-search hyperparameter tuning (4-fold CV) across multiple regressors. The best hyperparameters are already hardcoded in `regressionsSHAP.py`. |
| `regressionsSHAP.py` | Main regression script: 4-fold CV across all builders using structural + spreading activation + emotion features. Reports RMSE/MAE and Pearson/Spearman r, and generates SHAP importance plots. |
| `heatmaps.py` | Reads regression summaries and produces annotated heatmaps and ranking tables for all evaluation metrics across models and builders. |
| `permutation_regression_baseline.py` | Permutation baseline: independently shuffles each predictor and reruns CV, then compares against real performance with Wilcoxon tests. |
