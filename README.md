How to predict creativity ratings from written narratives: A comparison of co-occurrence and textual forma mentis networks


Introduction

This repository implements a reproducible pipeline to build semantic networks from short creative texts and relate network-derived features to human creativity ratings. The workflow computes emotion features, constructs multiple network representations per story (TFMN and co-occurrence variants), extracts structural and spreading-activation measures, and runs cross-validated regression models with SHAP explainability and permutation baselines.


Python version

Python 3.12


Data in this OSF package

- study2_OSF FINAL.csv: original dataset (Johnson et al., 2023), publicly available at https://osf.io/5cn2y/overview
- Data.xlsx: derived dataset produced by emotions.py and included because emotion values can vary slightly across runs/environments; freezing this file ensures downstream results are reproducible.
- All the codes for reproduce the pipeline
- The results folder
- A folder with the structural features of the networks.


Installation

pip install -U pip
pip install pandas numpy tqdm openpyxl networkx matplotlib spacy nltk emoatlas SpreadPy
pip install scikit-learn shap xgboost joblib scipy statsmodels
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet')"

Note: EmoAtlas may download or rely on additional resources on first use depending on version/environment. Look at https://github.com/massimostel/emoatlas


Run order

1) emotions.py
   Computes EmoAtlas emotion scores (8 basic emotions) for each story and produces the derived table used throughout the pipeline.
   This step standardizes emotion-feature computation for all downstream network and ML analyses.
   Data.xlsx is included in OSF to avoid run-to-run drift in emotion values (Semeraro et al., 2025).

2) network_builder.py
   Builds one lexical network per story using multiple text-to-network methods.
   It constructs TFMN networks (via EmoAtlas) and co-occurrence networks with window sizes 2/3/4.
   Co-occurrence networks are created in two variants (pronouns dropped vs kept) to test preprocessing choices.

3) net_representations.py 
   Generates high-resolution network visualizations for a chosen story ID across all builders.
   It can use a shared layout computed on the union graph so the different network variants are visually comparable.
   The script is interactive (it prompts for a story ID) and is intended for qualitative inspection/figures, not required for later computations.

4) net_features.py
   Computes structural graph measures for every story network across all builders.
   Measures include basic counts/connectivity (including LCC-based quantities) and topology descriptors (e.g., clustering, shortest paths, PageRank-based inequality, diameter).
   It merges these structural features with story metadata (creativity ratings) and emotion columns to create per-builder feature tables.

5) distrib.py
   Aggregates structural features across stories and produces distribution plots per features by builder/window setting.
   It also generates mean ± SD summary tables to support reporting and quick comparison of network-construction choices.
   This is the main descriptive-statistics step for the structural feature set.

6) permutation_net_features.py
   Performs permutation-based pairwise comparisons across all network builders for each structural features.
   It quantifies whether observed differences between builders are robust under permutation testing.
   Results are corrected for multiple comparisons (BH-FDR), producing an inferential comparison table across builders and features.

7) spreading_activation.py
   Runs spreading-activation dynamics on each story network (seeded by the 3 story’s prompts) to compute stationary activation (“alpha”) features.
   It appends alpha features to the per-story feature tables and produces diagnostics for missing/invalid seeds or network issues.
   These alpha features are later used as predictors in the regression analyses.

8) reg_best_hparams.py (optional)
   Runs random-search hyperparameter tuning (4-fold CV) across multiple regressors and builder-specific feature tables.
   It selects the best configuration per regressor using MAE as the primary criterion (with correlation-based tie-breaking, if configured).
   The resulting hyperparameter summary can be reused to standardize model settings in the main regression script.

9) regressionsSHAP.py
   Runs 4-fold cross-validated regression for each builder dataset using a fixed feature set (structural + spreading activation + emotions).
   It reports predictive performance (RMSE/MAE) and association metrics (Pearson/Spearman), and saves out-of-fold predictions.
   It generates SHAP explainability outputs (importances + plots) per model and dataset, optionally applying tuned hyperparameters.
   The script already contain the best hyperparameters for the all features prediction setup (networks’ structural features, emotion z-scores, spreading activation’s results).

10) heatmaps.py
   Reads the regression summaries produced by regressionsSHAP.py and creates compact visual comparisons across models/builders.
   It generates ranking tables and annotated heatmaps for key evaluation metrics (RMSE, MAE, Pearson r, Spearman r).
   This step is primarily for reporting and quickly identifying the best-performing model/builder combinations.

11) permutation_regression_baseline.py
   Computes a regression baseline by independently permuting each predictor column across stories and rerunning the same CV evaluation.
   It compares real vs permuted performance, produces summary tables/plots, and runs paired tests (e.g., Wilcoxon) to quantify improvement over chance.
   It also includes correlation sanity checks to confirm permuted predictors yield near-zero associations, validating the baseline.
