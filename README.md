# Diabetes Prediction & Risk Scoring Using Machine Learning

Multi-class (Healthy / Prediabetic / Diabetic) diabetes risk prediction on the **CDC BRFSS 2015** survey data, with leakage-free oversampling, seven models (five classical, two tabular transformers), SHAP explanations, and a Streamlit dashboard that turns the model output into a 0–100 risk index.

Summer Internship in Data Analytics and Intelligence · Department of Information Technology, JSS Academy of Technical Education, Noida · **Group 6**

| Authors | Guides |
|---|---|
| Anushka Gupta, Tanushi Taparia, Yati Rastogi | Dr. Sukhendra Singh, Dr. Prachi Chhabra |

> **Disclaimer.** This is an academic project. The risk index is a model-derived score for awareness and preliminary triage. It is **not** a clinically validated score and **not** a diagnostic tool. Always consult a clinician.


![Dashboard individual risk report](docs/dashboard_risk_report.jpg)

---

## What is in this project

- **Data:** CDC Diabetes Health Indicators (BRFSS 2015, 3-class `Diabetes_012`), 253,680 rows → 229,781 after removing duplicates (82.7 % Healthy, 2.0 % Prediabetic, 15.3 % Diabetic). 21 survey indicators + 3 engineered features (`BMI_Category`, `UnhealthyDays`, `BP_Chol_Risk`) = 24 inputs. Source: CDC BRFSS 2015, also on Kaggle ("Diabetes Health Indicators Dataset").
- **Protocol:** stratified 80/20 split (`random_state=42`) **first**, then oversampling on the training part only (SMOTE, Borderline-SMOTE or SMOTE-Tomek), then scaling fitted on the oversampled training data. Test set: 45,957 respondents.
- **Models:** Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost (this repo), plus FT-Transformer and TabTransformer (trained on a Colab GPU).
- **Extras:** validation-tuned class-weight decision rule, ordinal (Frank–Hall) models, Extra Trees leakage ablation, repeated cross-validation, bootstrap intervals, McNemar / paired-bootstrap tests, calibration, subgroup analysis, SHAP.
- **Dashboard:** manual input or health-report PDF upload → predicted class, confidence, 0–100 risk index, SHAP top factors, non-diagnostic recommendations, and a live model-comparison page.

### Headline results (test set, SMOTE; transformers = mean of 3 seeds)

| Model | Accuracy | F1 (weighted) | F1 (macro) | Recall (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.6270 | 0.7019 | 0.4252 | **0.5134** | 0.8038 |
| Random Forest | 0.8208 | 0.7895 | 0.3997 | 0.3918 | 0.7725 |
| XGBoost | **0.8355** | 0.8019 | 0.4139 | 0.4022 | **0.8091** |
| LightGBM | 0.8349 | 0.8004 | 0.4109 | 0.3996 | 0.8082 |
| CatBoost | 0.8148 | **0.8050** | **0.4428** | 0.4454 | 0.7979 |
| FT-Transformer | 0.6548 | 0.7305 | 0.4162 | 0.4881 | 0.8063 |
| TabTransformer | 0.6271 | 0.6940 | 0.4111 | 0.4870 | 0.7817 |

Always predicting "Healthy" already gives 0.8271 accuracy, so accuracy alone is not a meaningful measure here.

Main findings (details and caveats in the paper):

- No model is best on every criterion; the transformers do not beat the tree ensembles.
- A validation-tuned class-weight rule raises macro F1 for all seven models, but **Prediabetic detection stays weak** (recall ≈ 3–11 % at ≈ 3–5 % precision; average precision ≈ 0.03 vs 2 % prevalence). This looks like a limit of the survey features, not of one model. Pooling Prediabetic + Diabetic as "at risk" gives an AUC of about 0.8.
- Ordinal modelling does not help.
- Applying SMOTE **before** the split inflates Extra Trees accuracy from 81.4 % to 92.5 %.
- LightGBM / XGBoost probabilities are well calibrated; CatBoost and Logistic Regression inflate the risk index unless recalibrated.
- Error rates differ by age and income group (the at-risk AUC falls from about 0.83 for ages 18–44 to about 0.74 for 65+).

---

## Repository layout

```
app.py                      Streamlit dashboard
main.py                     Train the 5 classical models (Borderline-SMOTE), save models + plots
tune_models.py              RandomizedSearchCV hyperparameter tuning (weighted F1)
evaluate_cv.py              Quick repeated-CV demo on a 30k sample (3 models)
generate_extra_plots.py     Extra ROC / confusion-matrix plots
generate_transformer_plot.py  Plots for the transformer checkpoints
regenerate_comparison_charts.py  Re-draw model-comparison bar charts from outputs/metrics
transformer_metrics.csv     Transformer results (3-seed means, Borderline-SMOTE)
src/                        Data loading, preprocessing, models, evaluation, SHAP, PDF extraction
data/                       BRFSS 2015 CSV
experiments/revision/       Scripts + results behind the paper's tables (see below)
docs/                       Screenshots
```

`models/` and `outputs/` are generated and git-ignored.

## Setup

Python 3.10 or newer (the experiment scripts were checked with Python 3.13). On Windows (Git Bash):

```bash
python -m venv venv
source venv/Scripts/activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Train the classical models and generate plots (writes models/ and outputs/)
python main.py

# 2. Launch the dashboard
streamlit run app.py
```

Notes:

- `main.py` uses **Borderline-SMOTE** (the default of `DataPreprocessing.apply_smote`), so the dashboard's Model Comparison page corresponds to the Borderline-SMOTE columns of the paper's Table III. The paper's main comparison (Table II) uses plain SMOTE; reproduce it with `experiments/revision/`.
- The transformers are **not** trained by `main.py`. They were trained on Colab; the dashboard lists a transformer only if its checkpoint folder (`models/FT-Transformer_checkpoint`, `models/TabTransformer_checkpoint`) exists. Checkpoints are not in the repo.
- Uploaded report PDFs are read with `pdfplumber`.

## Reproducing the paper

All scripts live in `experiments/revision/` and read the data and `src/` package from the repo root; results are written to `experiments/revision/results/`. Run from anywhere, e.g. `python experiments/revision/exp_extra.py`.

| Script | What it produces | Paper |
|---|---|---|
| `exp_samplers.py` | All five classical models under SMOTE / Borderline-SMOTE / SMOTE-Tomek | Tables II, III |
| `exp_tune.py` | Validation-tuned decision rule, bootstrap CIs, ordinal models, test-set probabilities | Tables IV, VI, Fig. 2 |
| `exp_cv.py` | Repeated stratified 5-fold CV (2 repeats) on a 30k sample | Table V |
| `exp_leak2.py` | Extra Trees: SMOTE after vs before the split | Table VI |
| `exp_extra.py` | McNemar + paired-bootstrap tests, calibration, subgroup analysis (needs `tune_results.json`) | Tables VII, VIII, Section V-F |
| `exp_atrisk_shap.py` | At-risk AUC / sensitivity and global SHAP importance (run after `exp_extra.py`) | Sections V-C, V-G |
| `transformer_multiseed.py` | A comparable multi-seed FT-Transformer / TabTransformer script that also saves test probabilities. It is **not** the notebook that produced the paper's transformer table (see below) | — |

The `results/*.json` and `results/*.csv` files are the numbers reported in the paper. `exp_tune.py`, `exp_extra.py` and `exp_leak2.py` are memory-hungry (Random Forest / Extra Trees on roughly 450k oversampled rows), so use a machine with plenty of RAM. Exact numbers can vary slightly across library versions.

**Transformers (Colab, GPU runtime):**

```python
!pip install -q pytorch_tabular imbalanced-learn
!python transformer_multiseed.py --csv diabetes_012_health_indicators_BRFSS2015.csv --seeds 42 123 2024
```

The transformer numbers in the paper (seeds 42, 123, 2024; three samplers) come from the Colab run saved in `results/transformer_all_runs.csv` and `results/transformer_summary_mean_sd.csv`. `transformer_multiseed.py` is a separate script with the same protocol (same split, oversampling after the split, several seeds); its output will not be bit-identical to those CSVs.

## Known limitations

- Self-reported, single-year (2015) US survey data; no laboratory values (e.g. HbA1c). The public file has no BRFSS survey weights, so metrics are sample-level, not population estimates.
- Standard SMOTE (not SMOTE-NC) is applied to the unscaled features, so synthetic binary/ordinal values are fractional.
- The Prediabetic class is not usefully detectable from these features.
- Transformers: three seeds only; per-record predictions were not saved, so they are excluded from the paired tests.
- No external validation on other BRFSS years.
- The dashboard is local only and not clinically deployed.

## Citation

If you use this work, please cite this repository. Dataset: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015.
