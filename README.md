# Biomass gasification with interpretable and causal machine learning

This repository contains the calculation and plotting code for *Causal Machine Learning for Mechanistic Interpretation and Counterfactual Optimization of Hydrogen-Rich Biomass Gasification*. The workflow predicts gas composition and lower heating value, explains the predictions with SHAP, and estimates how responses vary with temperature, equivalence ratio and the steam-to-biomass ratio.

## Data access

The compiled experimental dataset is a research asset of the authors. It is available by application. Please contact **Zhiqiang Yin** at [YC67561@um.edu.mo](mailto:YC67561@um.edu.mo) and describe the data requested and the intended use. Access is subject to approval.

The repository contains source code, notebooks with cleared outputs, model settings and environment requirements. The experimental records, publication mapping, imputed tables, fitted models and numerical outputs are held separately. Running the analysis requires approved inputs.

## Run the analysis

Use Python 3.11. Install an OpenMP runtime for XGBoost and LightGBM if your system requires it. The figure templates use Times New Roman. Set up an isolated analysis kernel from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name gasification-dml --display-name "Gasification DML (Python 3.11)"
mkdir -p data
```

Open the [notebooks](notebooks/) in Jupyter or a compatible editor and select that kernel. Use a fresh kernel for each notebook. Run the cells in order. The source modules are in [src](src/), with separate [plot templates](src/templates/).

### Private input files

| Local path | Contents |
|---|---|
| `data/gasification.xlsx` | Original workbook, first sheet, header in the first row. Preserve the original row order and missing values. |
| `data/reference_map.csv` | Publication lookup for notebook 09. One row per original `Reference` label, with its normalized `Source_reference`. The `Grouping_basis` column is optional. |

The workbook needs the following fields.

| Variables | Meaning and unit |
|---|---|
| `C`, `H`, `O`, `N`, `S` | Feedstock elemental composition in wt.% |
| `Mois`, `Ash`, `VM`, `FC` | Moisture, ash, volatile matter and fixed carbon in wt.% |
| `Temp`, `ER`, `S/B` | Temperature in °C, dimensionless equivalence ratio and steam-to-biomass mass ratio in kg/kg |
| `Time`, `P`, `Size` | Time in min, pressure converted to kPa and particle size in mm |
| `LHV`, `H2`, `CO`, `CO2`, `CH4` | Lower heating value in MJ/kg and gas concentrations in vol.% |
| `Reference` | Original source publication label |

Stage 00 applies the study-specific parsing and pressure conversion to the original workbook. The analysis preserves the source ordering, fixed split and cohort sizes. Use the original input format when repeating the study.

### Notebook guide

| Notebook | Manuscript or supplement |
|---|---|
| [00 · Data preparation and splitting](notebooks/00_prepare.ipynb) | Table S4 |
| [01 · Predictive models](notebooks/01_prediction.ipynb) | Table 3 and Tables S2, S3, S5, S6 |
| [02 · SHAP values and dependence curves](notebooks/02_shap.ipynb) | Figures 3 and S1–S5 |
| [03 · Dual-model SHAP screening](notebooks/03_dual_shap.ipynb) | Figure S7 |
| [04 · Average treatment effects and bootstrap fits](notebooks/04_dml.ipynb) | Table 4 and Figure 4 |
| [05 · Sensitivity to perturbations](notebooks/05_refutations.ipynb) | Figure 4 |
| [06 · ATE distributions and refutation scores](notebooks/06_scores.ipynb) | Figure 4 and Table 4 |
| [07 · Conditional treatment effects](notebooks/07_cate.ipynb) | Figure 5 |
| [08 · Single-treatment counterfactuals](notebooks/08_counterfactual.ipynb) | Figure 6 |
| [09 · Validation by source publication](notebooks/09_validation.ipynb) | Tables S7 and S8 |
| [10 · Local support for CATE zero crossings](notebooks/10_crossings.ipynb) | Text S6 |
| [11 · Paired prediction responses](notebooks/11_surfaces.ipynb) | Figure 7 and Text S7 |
| [12 · Prediction and SHAP figures](notebooks/12_predictive_figures.ipynb) | Figures 2–3 and S1–S7 |
| [13 · Effect and response figures](notebooks/13_effect_figures.ipynb) | Figures 4–7 |

The main calculation runs from 00 through 08. Validation (09) and the paired response maps (11) can run after 01. The crossing analysis (10) uses the external bootstrap fits from 04 and the conditional effects from 07. The final two notebooks draw figures from saved outputs. Figure 1 and Figure S8 are conceptual diagrams. Table S9 is the literature inventory.

## Choices needed to reproduce the study

- **Prediction.** The analysis uses 653 records with all five measured outcomes. The original split assigns 522 to training and 131 to testing. Five-fold model comparison runs within the training set. Each fold fits its own five-neighbor imputer and min–max scaler. [Fixed hyperparameters](config/hyperparameters.json) cover eight model families and five outcomes. The selected models are KNN for LHV and H₂ and XGBoost for CO, CO₂ and CH₄.
- **Source validation.** The additional random and grouped five-fold comparisons both use the 653 records. GroupKFold keeps each publication together. The five selected models are refitted with training-fold preprocessing and unchanged hyperparameters.
- **Explanation.** Figure 3 and Figures S1–S5 share the same 120 test records. Kernel SHAP draws its background from 80 training records. Dual-model screening for Figure S7 uses separate treatment and outcome models.
- **Causal estimates.** The [DML configuration](config/dml.json) lists each moderator, the remaining controls and the family selected for each of the 15 relationships. Average and conditional effects use one population standard deviation of the treatment computed on the completed cohort. The three estimators use two-fold cross-fitting. Repeated copies of the same row stay in the same fold.
- **Intervals and sensitivity.** Notebook 06 summarizes the external bootstrap and the placebo, random common cause and data subset tests. It removes values outside the 3-IQR fences and values with magnitude at least 1000 within each group. Notebook 07 uses the linear-model and forest interval procedures for LDML and CFDML. The two linear temperature panels for CO₂ and CH₄ use the stored covariance with the HC1 correction. The forest panels for temperature and S/B against LHV use the stored forest variance. NPDML uses 100 internal bootstrap fits and pointwise 2.5th and 97.5th percentiles after excluding effects with magnitude at least 1000.
- **Responses.** Figure 6 adds the DML-estimated change to each observed outcome. Averages exclude negative predictions and gas concentrations above 100 vol.%. Figure 7 uses the fitted KNN predictors for H₂ and LHV on the temperature–ER and temperature–S/B grids. Each grid point averages predictions over the completed records. Text S7 compares equal-weight means over the specified regions.

### Optional parameter search

[The Optuna search](optional/optuna_search.py) preserves the original search spaces and cross-validation objective for Table S1. To explore a search separately, install `optuna` and call `search(X_train, y_tr, name)` on a prepared training matrix and one training outcome. It returns a study after 50 trials. The original sampler was unseeded. Use the stored settings for the reported analysis. The notebook sequence does not run a new search.

### Local outputs

`work/` holds cleaned inputs, row assignments and completed data. `results/` holds metrics, models, fitted effects, replicate arrays and plotting tables. `figures/` holds exported plots. These directories and `data/` are ignored by Git. Several stages reuse completed checkpoints. Use a fresh working copy for a new dataset or configuration. Run notebooks in a local working copy and keep populated notebooks private.
