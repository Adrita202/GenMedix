# GenMedix — Technical Details (`details.md`)

Extended research and reproduction reference for GenMedix. Complements `IMPLEMENTATION_DETAILS.md` with dataset provenance, problem formulation, experiments, results, ethics, and deployment specifics. All paths are relative to the repository root unless noted.

**Verification note:** Items marked **INFERRED** are not recorded in the repository and should be confirmed before publication.

---

## Datasets & data provenance

### Summary table

| Dataset | Task | Rows (final) | Features | Target | Stored in repo? |
|---------|------|--------------|----------|--------|-----------------|
| PharmGKB Warfarin | Regression | 842 (after cleaning) | 15 (base) / 49 (enhanced) | `Therapeutic Dose of Warfarin` (mg/week) | Yes |
| Synthetic Vancomycin | Regression | 5,000 | 8 | `Target_Vancomycin_Dose_mg` (mg/day) | Yes |
| Pima Indians Diabetes | Classification | 768 | 9 (incl. synthetic TCF7L2) | `Outcome` (0/1) | Models only; CSV downloaded at train time |

---

### 1. Warfarin — PharmGKB pharmacogenomics cohort

| Field | Detail |
|-------|--------|
| **Common name** | PharmGKB Warfarin therapeutic dose dataset |
| **Accession / ID** | Subject IDs in column `PharmGKB Subject ID` (e.g. `PA128919639`). **INFERRED:** Corresponds to the International Warfarin Pharmacogenetics Consortium (IWPC) / PharmGKB warfarin dosing study table. |
| **Download URL** | **Not scripted in repo.** Bundled as `data/warfarin.csv` and `data/warfarin1.html`. **INFERRED:** Originally obtained from [PharmGKB](https://www.pharmgkb.org/) warfarin dosing downloads or the IWPC supplementary data. Verify via PharmGKB search for warfarin dose + CYP2C9 + VKORC1. |
| **Version** | No version tag in CSV. File in git: `data/warfarin.csv` (273,823 bytes). |
| **Download date** | **INFERRED:** Not recorded in repository metadata. Use `git log -- data/warfarin.csv` for first commit date. |
| **Local paths** | `data/warfarin.csv` (canonical), `data/warfarin1.html` (HTML table export), `warfarin.csv` (duplicate at repo root) |
| **Format** | CSV, 843 raw rows × 69 columns → **842 rows × 68 columns** after cleaning |
| **Unique subjects** | **43** unique `PharmGKB Subject ID` values across **843** rows → heavy row duplication per subject (~19.6 rows/subject on average). Training treats rows as independent (**potential pseudo-replication bias**). |
| **Target distribution** | Continuous regression: mean ≈ 34.68 mg/week, std ≈ 8.57, min 17.5, max 52.5, median 35.0 |
| **Demographics** | Gender: male 444, female 399. Race: **White 843/843** (100%). Age bins: 60–69 (446), 70–79 (158), 50–59 (140), 80–89 (79), 40–49 (20). |
| **Genotype distribution (raw)** | CYP2C9: *1/*1 (724), *1/*2 (99), *1/*3 (20). |
| **Train / val / test** | 80% / 0% / 20% → **~673 train / ~169 test** (`random_state=42`, `n=842`). **No validation set.** |
| **Licensing / access** | PharmGKB data typically requires acceptance of [PharmGKB terms of use](https://www.pharmgkb.org/page/disclaimer). **INFERRED:** Academic/research use; confirm current PharmGKB license before redistribution. |

---

### 2. Vancomycin — synthetic PK/PGx dataset

| Field | Detail |
|-------|--------|
| **Common name** | `vancomycin_genomic_dataset.csv` (author-generated) |
| **Source** | Generated entirely in `notebooks/1_data_exploration.ipynb` (synthetic pharmacokinetic engine). **Not** derived from real trough levels or EHR extracts. |
| **Download URL** | N/A (generated locally) |
| **Version** | Single version; `np.random.seed(2026)`, `NUM_PATIENTS=5000` |
| **Download / generation date** | **INFERRED:** Not timestamped; file tracked in git at `data/vancomycin_genomic_dataset.csv` (182,726 bytes). |
| **Local paths** | `data/vancomycin_genomic_dataset.csv`, copy in `notebooks/vancomycin_genomic_dataset.csv` |
| **Format** | CSV, 5,000 × 9 columns |
| **Columns** | `Age`, `Weight_kg`, `Height_cm`, `Serum_Creatinine`, `Calculated_CrCl`, `HLA_A_32_01_Risk`, `agr_Group_II_Mutation`, `Target_Vancomycin_Dose_mg`, `Gender_Male` |
| **Target distribution** | Mean ≈ 1816.55 mg/day, std ≈ 860.24, min 500, max 5000; rounded to 250 mg steps (top doses: 1000, 1250, 1500, 1750, 2000 mg) |
| **Binary marker prevalence** | `HLA_A_32_01_Risk`: 239 positive (4.78%); `agr_Group_II_Mutation`: 750 positive (15%); `Gender_Male`: 2532 (50.6%) |
| **Train / val / test** | 80% / 0% / 20% → **4,000 train / 1,000 test** (`random_state=42` for production XGB; `random_state=2026` for leaderboard cell). **No validation set.** |
| **Licensing** | Author-owned synthetic data; no external restrictions. Must be disclosed as simulated in publications. |

---

### 3. Type 2 Diabetes — Pima Indians + synthetic TCF7L2

| Field | Detail |
|-------|--------|
| **Common name** | Pima Indians Diabetes Database |
| **Download URL** | `https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv` |
| **Original citation** | Smith, J.W. et al. (1988). *Diabetes* — National Institute of Diabetes and Digestive and Kidney Diseases Pima Indian study. |
| **Version** | jbrownlee/Datasets `master` branch mirror (no pinned commit hash in repo). |
| **Download date** | At notebook execution time only; not cached in `data/`. |
| **Local paths** | Not persisted; artifacts: `models/diabetes_model_v1.pkl`, `models/diabetes_model_columns.pkl`, duplicates in `notebooks/` |
| **Format** | CSV, no header in source; columns assigned in notebook |
| **Sample count** | 768 patients |
| **Class labels** | `Outcome`: 0 = non-diabetic (500, 65.1%), 1 = diabetic (268, 34.9%) |
| **Synthetic feature** | `TCF7L2_Risk_Variant` (binary): overall 354 positive / 414 negative; among diabetics ~74% positive, among non-diabetics ~26% positive (`np.random.seed(42)`) |
| **Train / val / test** | 80% / 0% / 20% → **~614 train / ~154 test** (`random_state=42`). **No validation set.** |
| **Licensing** | Public-domain style research dataset; widely used in ML benchmarks. jbrownlee mirror has no additional license file in repo. |

---

### Expected `data/` directory structure

```text
GenMedix/
├── data/
│   ├── warfarin.csv                      # PharmGKB warfarin cohort (required for warfarin training)
│   ├── warfarin1.html                    # HTML export (reference only)
│   └── vancomycin_genomic_dataset.csv    # Synthetic vancomycin data (required for vancomycin training)
├── models/                               # Trained artifacts (see Models section)
├── notebooks/
│   └── 1_data_exploration.ipynb          # All training / figure generation
└── warfarin.csv                          # Optional duplicate (not used by notebook; app uses data/)
```

Diabetes CSV is **not** required at runtime if `models/diabetes_model_v1.pkl` is present.

---

## Data preprocessing & augmentation

### Warfarin pipeline

| Step | Description | Code reference |
|------|-------------|----------------|
| 1. Load | `pd.read_csv('../data/warfarin.csv')` | `notebooks/1_data_exploration.ipynb` — first code cell (`file_path = '../data/warfarin.csv'`) |
| 2. Drop column | Remove `Comorbidities` | Same notebook — cleaning cell |
| 3. Drop NA rows | `dropna` on `Therapeutic Dose of Warfarin`, `VKORC1-1639.9`, `VKORC1-1639.10` → 843→842 rows | Cleaning cell |
| 4. Age encoding | `convert_age()`: `"60 - 69"` → `65`; `"90 or older"` → `90` | Notebook — "Feature Engineering: Convert Age column" cell |
| 5. Genetic one-hot | `pd.get_dummies()` on `CYP2C9 genotypes` and `VKORC1 genotype: -1639 G>A (...)` | Notebook — genetic encoding cell |
| 6. Categorical one-hot | `pd.get_dummies()` on `Race`, `Ethnicity`, `Indication for Warfarin Treatment`, `Gender` | Notebook — categorical encoding cell |
| 7. Drop object columns | Remove IDs, QC strings, consensus text columns | Notebook — "FINAL PREPARATION" cell |
| 8. Column sanitization | Non-alphanumeric → `_`: `Height (cm)` → `Height__cm_` | `X.columns = ["".join(c if c.isalnum() else '_' for c in str(x)) for x in X.columns]` |
| 9. Define X, y | `y = Therapeutic Dose of Warfarin`; `X` = all other columns (49 features) | FINAL PREPARATION cell |
| 10. Clinical subset | Drop columns containing `CYP2C9` or `VKORC1` → 15 features for base model | "TRUE Clinical-Only Base Model" cell |

**Normalization / scaling:** None. Tree models use raw numeric and binary features.

**Image resizing / sequence processing:** Not applicable (tabular only).

**Runtime inference preprocessing** (`app.py`):

| Step | Function | Lines |
|------|----------|-------|
| Form → dict | `process_prediction_data()` | 471–479 |
| Sparse reindex | `pd.DataFrame([dict]).reindex(columns=model_columns, fill_value=0)` | 406 |
| Model routing | Enhanced if any key starts with `CYP2C9` or `VKORC1` | 402–404 |

---

### Vancomycin pipeline

| Step | Description | Code reference |
|------|-------------|----------------|
| 1. Synthetic generation | Sample demographics + PGx flags | Notebook — `NUM_PATIENTS = 5000`, `np.random.seed(2026)` cell |
| 2. CrCl | Cockcroft–Gault: `((140-age)*wt)/(72*scr)`, ×0.85 if female | Notebook generation loop; `app.py:662–664` at inference |
| 3. Base dose | `wt * (10 + crcl/10)`, cap 4000 mg | Notebook |
| 4. PGx modifiers | HLA → ×0.80; agr → ×1.15 | Notebook |
| 5. Noise | `final_dose * (1 + N(0, 0.05))` | Notebook |
| 6. Rounding | Nearest 250 mg; minimum 500 mg | Notebook; `app.py:543–544` at inference |
| 7. Gender encoding | `Gender_Male` = 1/0; drop string `Gender` column | Notebook |
| 8. Train matrix | Strict column order (8 features) | Notebook — final XGB cell |

**Normalization:** None for tree models.

---

### Diabetes pipeline

| Step | Description | Code reference |
|------|-------------|----------------|
| 1. Download Pima CSV | `pd.read_csv(url, names=columns)` | Notebook — diabetes training cell |
| 2. Inject TCF7L2 | Conditional Bernoulli by `Outcome`, `np.random.seed(42)` | Same cell |
| 3. Split X/y | Drop `Outcome` from features | Same cell |

---

### Augmentation recipes

| Augmentation | Where | Hyperparameters |
|--------------|-------|-----------------|
| **Training-time** | None for any model | — |
| **Synthetic label noise (vancomycin only)** | Dataset generation | Gaussian multiplicative noise σ=0.05 |
| **Synthetic TCF7L2 (diabetes only)** | Feature injection | P(variant\|diabetic)=0.7, P(variant\|healthy)=0.3 |
| **Monte Carlo (inference only)** | `app.py:run_monte_carlo_simulation` | 100 iterations; per continuous feature σ = 0.05 × \|value\|; binary 0/1 columns excluded |
| **Image augmentation** | N/A | — |

---

## Problem formulation

### Task types

| Module | Task type | Learning paradigm |
|--------|-----------|-------------------|
| Warfarin | **Regression** | Supervised — predict weekly therapeutic dose (mg/week) |
| Vancomycin | **Regression** | Supervised — predict daily target dose (mg/day) |
| Diabetes | **Binary classification** | Supervised — predict diabetes outcome probability |
| SNNCap | **Metric learning / similarity** (prototype) | **Unsupervised — not trained in repo** |
| Confidence layer | **Heuristic scoring** | Post-hoc Monte Carlo + generative OOD (not learned end-to-end) |

### Input modalities

| Model | Modality | Format at inference |
|-------|----------|---------------------|
| Warfarin | Tabular clinical + optional PGx | HTML form → Python `dict` → `pandas.DataFrame` (1 row) |
| Vancomycin | Tabular clinical + PGx + derived CrCl | Form fields + computed CrCl |
| Diabetes | Tabular clinical + synthetic genomic flag | Form numeric fields |
| SNNCap | Tabular (subset of vancomycin features) | PyTorch `float32` tensors, batch size 1 |

**No images, sequences, VCF, or free-text clinical notes** are used as model inputs.

### Outputs / labels / evaluation targets

| Model | Model output | Clinical presentation | Primary training label |
|-------|--------------|----------------------|------------------------|
| Warfarin base/enhanced | Continuous mg/week | Rounded to 2 decimals + confidence + SHAP/LIME | `Therapeutic Dose of Warfarin` |
| Vancomycin XGB | Continuous mg/day | Rounded to 250 mg, clipped [500, 4000] | `Target_Vancomycin_Dose_mg` |
| Vancomycin SNNCap | Similarity % + mock dose 1250 | Displayed alongside XGB | N/A (not trained) |
| Diabetes RF | `predict_proba` → class 1 probability | Risk tier via thresholds (below) | `Outcome` |

**Diabetes decision rule** (`app.py:505–507`):

| Predicted probability | Risk label | Confidence |
|----------------------|------------|------------|
| ≥ 60% | High Risk | High if >80%, else Medium |
| 40–59% | Pre-Diabetic | Medium |
| < 40% | Low Risk | High if <20%, else Medium |

**Hybrid confidence (warfarin/vancomycin)** (`app.py:350–390`): High / Medium / Low from Monte Carlo CV threshold (15%) and Bayesian log-likelihood threshold (−50).

---

## Model details

### 1. Warfarin — Random Forest Regressor (Base)

| Item | Detail |
|------|--------|
| **Architecture** | `sklearn.ensemble.RandomForestRegressor` — bagged CART trees, default split criteria |
| **Custom changes** | None; clinical-only feature subset (15 columns) |
| **Implementation** | Training: `notebooks/1_data_exploration.ipynb` — "TRUE Clinical-Only Base Model" cell |
| **Production load** | `app.py:255–257` |
| **Features (15)** | `Age`, `Height__cm_`, `Weight__kg_`, `Target_INR`, `Measured_INR`, `INR_on_Reported_Therapeutic_Dose_of_Warfarin`, `Current_Smoker`, `Race_White`, `Ethnicity_Not_Hispanic_or_Latino`, four `Indication_for_Warfarin_Treatment_*`, `Gender_female`, `Gender_male` |
| **Parameters** | ~100 trees × variable nodes; artifact size **416,497 bytes** |
| **Pretrained backbone** | None |
| **Rationale** | Interpretable nonlinear baseline without PGx; deployed when no genomic fields submitted |

### 2. Warfarin — Random Forest Regressor (Enhanced)

| Item | Detail |
|------|--------|
| **Architecture** | Same RF with 49 features (15 clinical + 34 genomic CYP2C9/VKORC1 columns) |
| **Implementation** | `notebooks/1_data_exploration.ipynb` — RF training cell after column sanitization |
| **Production load** | `app.py:262–264` |
| **Artifact size** | **436,833 bytes** |
| **Rationale** | Incorporates CYP2C9 and VKORC1 for precision anticoagulation dosing |

### 3. Warfarin — Linear Regression (baseline experiment only)

| Item | Detail |
|------|--------|
| **Architecture** | `sklearn.linear_model.LinearRegression` |
| **Artifact** | `models/linear_regression_base_v1.pkl` (**not loaded** by `app.py`) |
| **Rationale** | Notebook baseline; RMSE ≈ 4.64 mg/week |

### 4. Vancomycin — XGBoost Regressor (production)

| Item | Detail |
|------|--------|
| **Architecture** | `xgboost.XGBRegressor` gradient boosted trees |
| **Custom changes** | **Monotonic constraints** `(-1, 1, 0, -1, 1, -1, 1, 0)` for (Age↓, Weight↑, Height neutral, Scr↓, CrCl↑, HLA↓, agr↑, Gender neutral) |
| **Implementation** | `notebooks/1_data_exploration.ipynb` — final XGB cell; `app.py:276–278` |
| **Class / function** | `xgb.XGBRegressor` (notebook); `run_vancomycin_prediction()` (inference) |
| **Artifact size** | **329,723 bytes** |
| **Pretrained backbone** | None |
| **Rationale** | Handles nonlinear PK; monotonic constraints encode clinical priors on synthetic/real-world-aligned relationships |

**Alternate experimental config (superseded, notebook earlier cell):** `objective='reg:tweedie'`, `tweedie_variance_power=1.5`, `n_estimators=150`, `learning_rate=0.05` — cell fails if run without prior split (`X_train` undefined).

### 5. Diabetes — Random Forest Classifier

| Item | Detail |
|------|--------|
| **Architecture** | `sklearn.ensemble.RandomForestClassifier` |
| **Implementation** | Notebook diabetes cell; `app.py:269–271`, `run_diabetes_prediction()` |
| **Artifact size** | **438,905 bytes** |
| **Rationale** | Nonlinear boundaries for metabolic risk with interpretable SHAP |

### 6. Bayesian Gaussian Mixture (OOD model)

| Item | Detail |
|------|--------|
| **Architecture** | `sklearn.mixture.BayesianGaussianMixture(n_components=3)` |
| **Implementation** | `notebooks/1_data_exploration.ipynb` — Bayesian training cell; `app.py:299–313`, `get_hybrid_confidence_score()` |
| **Not a dose predictor** | Used only for `score_samples()` log-likelihood at inference |
| **Parameters** | 3 mixture components, `max_iter=1000`, `n_init=3` |

### 7. SNNCap — Siamese Capsule Network (prototype)

| Item | Detail |
|------|--------|
| **Architecture** | `BiologicalCapsuleLayer` + shared-weight siamese encoder |
| **Layers** | Per branch: `Linear(3→16)→ReLU→Linear(16→8)` (clinical); `Linear(2→16)→ReLU→Linear(16→8)` (genomic); capsule **squash** activation; stack 2 capsules; Euclidean distance; similarity = `exp(-distance)×100` |
| **Implementation file** | `snncap_model.py` — classes `BiologicalCapsuleLayer` (L4–50), `GenMedixSiameseNetwork` (L52–97), `ContrastiveLoss` (L98–127, unused) |
| **Inference** | `app.py:run_snncap_twin_matching()` (L586–640) |
| **Approx. parameters** | **~400** trainable (two MLP branches in `BiologicalCapsuleLayer`; siamese shares weights) |
| **Pretrained checkpoint** | **None** — random initialization each request |
| **Rationale** | Patient–patient similarity for "twin" dosing; intended future extension |

---

## Training setup

### Training entry point

There is **no** `train.py`. All training occurs in:

```text
notebooks/1_data_exploration.ipynb
```

**Suggested execution:**

```bash
pip install jupyter pandas numpy scikit-learn xgboost matplotlib seaborn lime dill shap
jupyter notebook notebooks/1_data_exploration.ipynb
# Run cells sequentially from warfarin EDA through model export
```

### Training commands by experiment

| Experiment | Command equivalent (notebook cell) | Output artifacts |
|------------|-----------------------------------|------------------|
| Warfarin LR baseline | `LinearRegression().fit(X_train, y_train)` | `models/linear_regression_base_v1.pkl` |
| Warfarin RF enhanced | `RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)` | `models/random_forest_enhanced_v1.pkl`, `models/model_columns.pkl` |
| Warfarin RF base | `RandomForestRegressor(...).fit(X_train_cli, y_train_cli)` | `models/random_forest_base_v1.pkl`, `models/base_model_columns.pkl` |
| Vancomycin leaderboard | Loop over LR, RF, XGB | `vancomycin_rf_model_v1.pkl`, `vancomycin_xgb_model_v1.pkl` (notebook cwd) |
| Vancomycin production XGB | Final XGB cell with monotone constraints | `models/vancomycin/vancomycin_xgb_model_v1.pkl` |
| Diabetes RF | `RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(...)` | `models/diabetes_model_v1.pkl` |
| LIME explainers | `LimeTabularExplainer(...)` + `dill.dump` | `*_lime_explainer.pkl` |
| Bayesian OOD | `BayesianGaussianMixture.fit(...)` | `*_bayesian_net.pkl` |

### Hyperparameters (complete)

#### Warfarin Random Forest (base & enhanced)

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 100 |
| `random_state` | 42 |
| `max_depth` | None (default) |
| `max_features` | `"sqrt"` (sklearn default for regression) |
| Optimizer | N/A (tree bagging) |
| Learning rate | N/A |
| Batch size | N/A (full batch) |
| Epochs | N/A |
| Weight decay | N/A |
| Dropout | N/A |
| Gradient clipping | N/A |

#### Vancomycin XGBoost (deployed)

| Parameter | Value |
|-----------|-------|
| `objective` | `reg:squarederror` |
| `n_estimators` | 200 |
| `learning_rate` | 0.1 |
| `max_depth` | 4 |
| `monotone_constraints` | `(-1, 1, 0, -1, 1, -1, 1, 0)` |
| `random_state` | Not set in final cell (non-deterministic XGB possible) |
| Early stopping | None |
| Subsample / colsample | XGBoost defaults |

#### Vancomycin leaderboard XGBoost

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 100 |
| `learning_rate` | 0.1 |
| `random_state` | 2026 |

#### Diabetes Random Forest

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 100 |
| `max_depth` | 5 |
| `random_state` | 42 |

#### Bayesian GMM

| Parameter | Value |
|-----------|-------|
| `n_components` | 3 |
| `max_iter` | 1000 |
| `n_init` | 3 |
| `random_state` | 42 |

#### SNNCap (defined, not trained)

| Parameter | Value |
|-----------|-------|
| `clinical_dim` | 3 |
| `genomic_dim` | 2 |
| `vector_dim` | 8 |
| `ContrastiveLoss.margin` | 2.0 |
| Optimizer / epochs | **Not implemented** |

### Checkpointing

| Convention | Detail |
|------------|--------|
| **Frequency** | Once at end of each notebook training cell |
| **Format** | `joblib.dump()` for sklearn/XGB; `dill.dump()` for LIME |
| **Naming** | `{model}_{variant}_v1.pkl` (e.g. `random_forest_enhanced_v1.pkl`, `vancomycin_xgb_model_v1.pkl`) |
| **Column sidecars** | `*_model_columns.pkl`, `base_model_columns.pkl`, `model_columns.pkl` |
| **Versioning** | `_v1` suffix only; no epoch checkpoints |

### Seeds & reproducibility

| Component | Seed | Reproducible? |
|-----------|------|---------------|
| Warfarin split | 42 | Yes |
| Vancomycin synthesis | 2026 | Yes |
| Vancomycin production split | 42 | Yes |
| Vancomycin leaderboard split | 2026 | Yes |
| Diabetes TCF7L2 + split | 42 | Yes |
| Bayesian GMM | 42 | Mostly (convergence warnings observed) |
| Production XGB | unset | **Partial** |
| Monte Carlo at inference | unset | **No** |
| SNNCap PyTorch init | unset | **No** |

---

## Evaluation protocol

### Split methodology

| Dataset | Method | Train | Val | Test | CV |
|---------|--------|-------|-----|------|-----|
| Warfarin | `sklearn.model_selection.train_test_split`, `test_size=0.2` | ~673 | 0 | ~169 | None |
| Vancomycin | Same, `test_size=0.2` | 4000 | 0 | 1000 | None |
| Diabetes | Same, `test_size=0.2` | ~614 | 0 | ~154 | None |

**Important:** Warfarin rows are **not grouped by `PharmGKB Subject ID`** during splitting → same patient may appear in both train and test.

### Metrics and definitions

| Metric | Definition | Averaging | Used for |
|--------|------------|-----------|----------|
| **RMSE** | √(MSE) of dose predictions | N/A | Warfarin, Vancomycin regression |
| **MAE** | Mean absolute error (mg) | N/A | Vancomycin leaderboard |
| **R²** | `sklearn.metrics.r2_score`; reported as % in leaderboard | N/A | Vancomycin |
| **Accuracy** | `clf.score` or binned dose category match | N/A | Diabetes; Vancomycin figure |
| **F1** | `f1_score(..., average='weighted')` on binned vancomycin doses | **Weighted** | Vancomycin figure |
| **ROC AUC** | Per-class one-vs-rest on binned doses; **macro-average** across 3 classes | Macro | Vancomycin figure |
| **Monte Carlo CV** | std(predictions)/mean(predictions) over 100 noisy forward passes | N/A | Inference confidence |
| **Bayesian log-likelihood** | `BayesianGaussianMixture.score_samples` | N/A | Inference OOD flag |

**Vancomycin dose binning for classification metrics** (`notebooks/1_data_exploration.ipynb` — figure cell):

| Class | Rule |
|-------|------|
| Low (0) | dose < 1000 mg |
| Medium (1) | 1000 mg ≤ dose ≤ 2000 mg |
| High (2) | dose > 2000 mg |

### Statistical tests

- **No** paired t-tests, Wilcoxon, bootstrap CIs, or multiple-comparison correction in codebase.
- **No** repeated training runs with different seeds (except two vancomycin split seeds in different cells).

### Thresholding / decision rules

| System | Rule | Location |
|--------|------|----------|
| Warfarin model select | Enhanced if form dict contains `CYP2C9*` or `VKORC1*` keys | `app.py:403` |
| Vancomycin dose clip | `round(dose/250)*250`, clip [500, 4000] | `app.py:543–544` |
| Monte Carlo instability | CV > 0.15 → reduce confidence | `app.py:356` |
| Bayesian OOD | log-likelihood < −50 → reduce confidence | `app.py:374` |
| Diabetes risk tiers | 40% and 60% probability cutoffs | `app.py:505–507` |
| SHAP feature filter | Keep top 5 by \|SHAP\|; warfarin threshold \|value\|>0, diabetes >0.01 | `app.py:416–417`, 514–515 |
| LIME | Top 4 features from `as_list()` | `app.py:433`, 573 |

---

## Experiments and baselines

### Experiments performed (from notebook)

| ID | Experiment | Variables varied | Purpose |
|----|------------|------------------|---------|
| E1 | Warfarin Linear Regression | None | Linear baseline |
| E2 | Warfarin RF enhanced (49 feat) | vs E1 | Nonlinear full model |
| E3 | Warfarin RF base (15 feat) | Genomic on/off | Clinical-only vs PGx |
| E4 | Vancomycin LR vs RF vs XGB | Algorithm | Leaderboard (`random_state=2026`) |
| E5 | Vancomycin XGB + monotonic constraints | Constraint tuple, `n_estimators`, `objective` | Production model |
| E6 | Vancomycin XGB Tweedie (incomplete cell) | `reg:tweedie` | Abandoned/broken cell |
| E7 | Diabetes RF + synthetic TCF7L2 | Genomic feature injection | Disease risk module |
| E8 | Monte Carlo + Bayesian demo | Sample patient row | Confidence layer validation |
| E9 | SNNCap architecture | N/A | **Code only; no training experiment** |

### Baselines

| Baseline | Implementation | Reported performance |
|----------|----------------|---------------------|
| Linear Regression (warfarin) | `sklearn.linear_model.LinearRegression` | RMSE **4.64** mg/week |
| Random Forest clinical-only (warfarin) | RF on 15 features | Used as production "base" model |
| Random Forest enhanced (warfarin) | RF on 49 features | RMSE **0.14** mg/week (test, enhanced cell output) |
| Linear Regression (vancomycin) | `LinearRegression()` | MAE 140.32, RMSE 207.44, R² 94.14% |
| Random Forest (vancomycin) | `RandomForestRegressor(n_estimators=100)` | MAE 97.56, RMSE 136.31, R² 97.47% |
| XGBoost (vancomycin leaderboard) | `XGBRegressor(n_estimators=100, lr=0.1)` | MAE 97.11, RMSE 127.54, R² 97.78% |

### Mapping to planned paper figures/tables

| Artifact | Likely paper role | Path |
|----------|-------------------|------|
| `notebooks/vancomycin_performance_eval.png` | Figure: confusion matrix + multi-class ROC | `notebooks/vancomycin_performance_eval.png` |
| Vancomycin leaderboard stdout | Table: algorithm comparison | Notebook output cell |
| Warfarin RMSE comparison | Table: LR vs RF | Notebook output |
| Diabetes accuracy 83.12% | Table: classification performance | Notebook output |
| SHAP/LIME in PDF reports | Qualitative explainability figure | Generated per patient at runtime |
| Monte Carlo / Bayesian terminal logs | Supplementary confidence analysis | `app.py` stdout |

**INFERRED:** No LaTeX table files or paper draft included in repo.

---

## Results & figures

### Final performance numbers

#### Warfarin (test split, n≈169, `random_state=42`)

| Model | RMSE (mg/week) | Notes |
|-------|----------------|-------|
| Linear Regression | 4.64 | Notebook |
| Random Forest enhanced | 0.14 | Notebook; may reflect duplication/leakage risk |
| Random Forest base | Not separately printed | Deployed model |

#### Vancomycin — leaderboard (`random_state=2026`, test n=1000)

| Algorithm | MAE (mg) | RMSE (mg) | R² (%) |
|-----------|----------|-----------|--------|
| Linear Regression | 140.32 | 207.44 | 94.14 |
| Random Forest | 97.56 | 136.31 | 97.47 |
| XGBoost | 97.11 | 127.54 | 97.78 |

#### Vancomycin — production XGB (`random_state=42`, test n=1000)

| Metric | Value |
|--------|-------|
| MAE | **102.97** mg |
| RMSE | **136.38** mg |
| R² | **97.48%** |

*Recomputed from `models/vancomycin/vancomycin_xgb_model_v1.pkl` on held-out 20% split.*

#### Vancomycin — full-dataset evaluation (figure cell methodology)

Evaluates on **all 5,000 rows** (not held-out test only):

| Metric | Value |
|--------|-------|
| RMSE | **123.45** mg |
| Binned accuracy | **87.0%** |
| Weighted F1 | **0.874** |
| Macro-average ROC AUC | **INFERRED:** printed in figure text box (re-run notebook cell for exact value) |

#### Diabetes (test split, n≈154)

| Metric | Value |
|--------|-------|
| Accuracy | **83.12%** |

### Saved logs, checkpoints, results

| Type | Path |
|------|------|
| Warfarin models | `models/random_forest_base_v1.pkl`, `models/random_forest_enhanced_v1.pkl` |
| Warfarin columns | `models/base_model_columns.pkl`, `models/model_columns.pkl` |
| Vancomycin model | `models/vancomycin/vancomycin_xgb_model_v1.pkl` |
| Diabetes model | `models/diabetes_model_v1.pkl` |
| Explainers | `models/warfarin/warfarin_lime_explainer.pkl`, `models/vancomycin/vancomycin_lime_explainer.pkl` |
| Bayesian nets | `models/warfarin/warfarin_bayesian_net.pkl`, `models/vancomycin/vancomycin_bayesian_net.pkl` |
| Figure | `notebooks/vancomycin_performance_eval.png` |
| Training logs | **None** (notebook stdout only) |
| CSV results | **None** exported |

### Plot generation script

```bash
# Open notebook and run the cell titled (effectively) vancomycin performance evaluation:
# Uses matplotlib + seaborn; saves:
jupyter nbconvert --execute --to notebook notebooks/1_data_exploration.ipynb  # full execute
# Or manually run the last plotting cell in 1_data_exploration.ipynb
```

**Figure cell** (`notebooks/1_data_exploration.ipynb`):

- `plt.savefig('vancomycin_performance_eval.png', bbox_inches='tight', dpi=300)`
- Outputs: side-by-side **confusion matrix** (dose bins) and **multi-class ROC curves**

**No saved figures** for warfarin SHAP, diabetes ROC, or Grad-CAM (not applicable to tabular models).

---

## Explainability / analysis

### Methods used

| Method | Models | Library | Persisted? |
|--------|--------|---------|------------|
| **SHAP TreeExplainer** | Warfarin RF, Diabetes RF, Vancomycin XGB | `shap` | Explainer created at startup, not saved to disk |
| **LIME Tabular** | Warfarin, Vancomycin | `lime.lime_tabular` | Yes — `dill` pickles |
| **Monte Carlo sensitivity** | Warfarin, Vancomycin | Custom numpy | Runtime only |
| **Bayesian GMM OOD** | Warfarin, Vancomycin | sklearn | Pickled models |
| Grad-CAM / attention maps | N/A | — | Tabular data only |

### Code references

| Function | File | Lines |
|----------|------|-------|
| `run_monte_carlo_simulation` | `app.py` | 319–348 |
| `get_hybrid_confidence_score` | `app.py` | 350–390 |
| `run_model_prediction` (SHAP/LIME warfarin) | `app.py` | 402–444 |
| `run_diabetes_prediction` (SHAP) | `app.py` | 501–516 |
| `run_vancomycin_prediction` (SHAP/LIME) | `app.py` | 537–584 |
| LIME training | `notebooks/1_data_exploration.ipynb` | LIME explainer cell |
| `get_human_explanation` | `app.py` | 446–459 |

### How interpretability results are generated & saved

1. **At training:** LIME explainers fitted on full training matrices; saved to `models/*/ *_lime_explainer.pkl`.
2. **At inference:** SHAP computed per request; top 5 features stored in `report_data_json` inside `Report` DB row.
3. **LIME:** `explain_instance(data_row, predict_fn=wrapper)` — top 4 features added to report JSON.
4. **PDF/HTML:** `templates/display_report.html`, `display_disease_report.html` render SHAP/LIME bar explanations.
5. **No separate XAI export directory** — results live in SQLite/PostgreSQL `report_data_json` and generated PDFs.

### LIME hyperparameters

```python
lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values,
    feature_names=column_list,
    class_names=['...'],
    mode='regression'
)
```

**INFERRED defaults at explain time:** `num_samples=5000`, `num_features=10` (LIME library defaults) — not overridden in repo.

---

## Domain-specific / bioinformatics steps

### Pharmacogenomic features (not full bioinformatics pipelines)

| Feature | Biological meaning | Source |
|---------|-------------------|--------|
| **CYP2C9** *1/*2/*3 | Warfarin metabolism (CPIC guidelines) | PharmGKB CSV / clinician form |
| **VKORC1** −1639 G>A | Warfarin sensitivity | PharmGKB CSV / form |
| **HLA-A*32:01** | Vancomycin DRESS/toxicity risk flag | Synthetic binary in dataset; clinician Yes/No form |
| **agr Group II** | Bacterial vancomycin tolerance/resistance | Synthetic binary; clinician Yes/No form |
| **TCF7L2** risk variant | Type 2 diabetes genetic predisposition | **Synthetic** — not from VCF/genotyping |

### Clinical equations (domain knowledge)

| Equation | Use | Reference in code |
|----------|-----|-------------------|
| **Cockcroft–Gault CrCl** | Renal function for vancomycin | `app.py:662–664`, notebook synthesis |
| **Dose rounding to 250 mg IV bags** | Vancomycin clinical guardrail | `app.py:543–544` |
| **Warfarin interaction rules** | Rule-based alerts (not ML) | `app.py:392–400` |

### Tools **not** used

- No BLAST, Biopython, samtools, VCF parsing, PharmGKB API automation, or CPIC dose calculators as executable pipelines.
- No variant calling or HLA typing from raw sequencing reads.

### Domain knowledge sources (implicit)

- CPIC / PharmGKB warfarin PGx conventions (CYP2C9, VKORC1).
- Vancomycin trough/daily dose clinical rounding practices.
- HLA-A*32:01 literature for vancomycin hypersensitivity (referenced in UI copy).
- Pima diabetes epidemiology (classic UCI benchmark).

---

## Inference & deployment

### Inference entry points

There is **no** standalone `infer.py`. Inference runs inside Flask:

| Drug | Route | Core function |
|------|-------|---------------|
| Warfarin | `POST /patient/<id>/generate_warfarin_report` | `process_prediction_data()` → `run_model_prediction()` |
| Vancomycin | `POST /patient/<id>/generate_vancomycin_report` | `process_vancomycin_data()` → `run_vancomycin_prediction()` + `run_snncap_twin_matching()` |
| Diabetes | `POST /patient/<id>/generate_diabetes_report` | `process_diabetes_data()` → `run_diabetes_prediction()` |

### Start application

```bash
# Development
set SECRET_KEY=your-secret-key
python app.py

# Production (Docker)
docker build -t genmedix .
docker run -p 5000:5000 -e SECRET_KEY=... -e DATABASE_URL=... genmedix

# Production (Gunicorn)
gunicorn --bind 0.0.0.0:5000 app:app
```

### Input / output formats

**Input:** `application/x-www-form-urlencoded` HTML form fields (see `templates/warfarin_form.html`, `vancomycin_form.html`, `diabetes_form.html`).

**Output:** HTML report page + optional PDF (WeasyPrint) + JSON blob in `Report.report_data_json`.

**Example warfarin form fields:**

```text
Age, Height__cm_, Weight__kg_, Race (e.g. Race_White),
CYP2C9_genotypes (optional), VKORC1_genotype (optional),
is_pregnant, active_bleeding, platelet_count, baseline_inr
```

**Example JSON result keys:**

```json
{
  "predicted_dose_mg_per_week": 35.42,
  "model_used": "Enhanced (Clinical + Genome)",
  "confidence_score": "High",
  "shap_explanation": {"Weight__kg_": 1.25, "Age": -0.42},
  "lime_explanation": {"Age <= 65": 0.31}
}
```

### Programmatic single prediction (Python)

```python
import joblib, pandas as pd

model = joblib.load("models/random_forest_enhanced_v1.pkl")
cols = joblib.load("models/model_columns.pkl")
patient = {"Age": 65, "Height__cm_": 170, "Weight__kg_": 80, "CYP2C9__1__2": 1.0}
df = pd.DataFrame([patient]).reindex(columns=cols, fill_value=0)
dose = model.predict(df)[0]
print(f"Predicted warfarin dose: {dose:.2f} mg/week")
```

### Model export formats

| Format | Supported? | Conversion command |
|--------|------------|-------------------|
| `joblib` / pickle `.pkl` | **Yes** (only format) | N/A |
| ONNX | **No** | Not implemented |
| TensorFlow SavedModel | **No** | Not implemented |
| TorchScript (.pt) | **No** | SNNCap not saved |

### Latency / throughput benchmarks

**None recorded** in repository.

**INFERRED:** Single-threaded Flask/Gunicorn worker; model load at startup (~4 MB total pickles); per-request SHAP/LIME adds tens–hundreds of ms on CPU. No batch inference API.

---

## Reproducibility & tests

### Unit tests

| Scope | Status |
|-------|--------|
| GenMedix ML / Flask | **None** |
| OwlCarousel JS | `static/assets/libs/OwlCarousel-2/test/` (unrelated) |

### CI configuration

**None** for GenMedix (no `.github/workflows/`, no project `.travis.yml`).

### Reproduce exact training run

```bash
# 1. Fixed environment
pip install scikit-learn==1.7.2 xgboost pandas numpy jupyter joblib lime dill shap

# 2. Execute notebook with pinned data files in data/
jupyter execute notebooks/1_data_exploration.ipynb  # if jupyter installed
# OR run cells manually in order

# 3. Verify artifacts
python -c "import joblib; joblib.load('models/vancomycin/vancomycin_xgb_model_v1.pkl')"

# 4. Reproduce vancomycin figure
# Run final matplotlib cell → notebooks/vancomycin_performance_eval.png
```

### Reproduce inference

```bash
python app.py
# Login → add patient → submit warfarin/vancomycin/diabetes form
# Compare report_data_json SHAP values with notebook sample outputs
```

### Seed checklist for paper methods section

| Step | Seed |
|------|------|
| Warfarin `train_test_split` | 42 |
| Vancomycin data generation | 2026 |
| Vancomycin production split + TCF7L2 | 42 |
| Vancomycin leaderboard split | 2026 |
| Diabetes split + TCF7L2 | 42 |
| Bayesian GMM | 42 |
| Monte Carlo inference | **Not seeded** |
| XGBoost production `fit` | **Not set** |

---

## Ethics, limitations, and dataset bias

### Known limitations

| Limitation | Impact |
|------------|--------|
| **Warfarin cohort homogeneity** | 100% White race; poor generalization to diverse populations |
| **Warfarin row duplication** | 43 subjects / 842 rows; splits not subject-level → optimistic bias / leakage |
| **Inference feature mismatch** | UI collects ~6 fields; models trained on 15–49 (missing INR etc. zero-filled) |
| **CYP2C9 column name bug** | Form uses `CYP2C9_genotypes__*` vs model `CYP2C9__*` → PGx may not affect predictions |
| **Synthetic vancomycin data** | Labels from deterministic simulator, not observational PK |
| **Synthetic TCF7L2** | Diabetes genomic feature is simulated, not genotyped |
| **SNNCap untrained** | Similarity/dose outputs are demonstrative only |
| **No prospective validation** | All metrics are retrospective on static CSVs |
| **CDSS disclaimer** | UI states tool does not replace clinical judgment (`templates/base.html`) |

### Dataset bias

| Bias | Detail |
|------|--------|
| **Racial bias** | Warfarin training data exclusively White |
| **Gender** | Warfarin: balanced M/F; Vancomycin synthetic: ~50/50 |
| **Age bias** | Warfarin overweighted 60–69 age bin |
| **Pima dataset** | Historically criticized for excluding gestational diabetes cases; indigenous population specificity |
| **Class imbalance** | Diabetes 65% negative; vancomycin dose distribution skewed to 750–2250 mg |

### Potential harms

- Incorrect warfarin dose risks bleeding or thrombosis.
- Incorrect vancomycin dose risks nephrotoxicity or treatment failure.
- False diabetes risk labels may cause unnecessary testing or missed diagnosis.
- Storage of PHI (patient names, Aadhar IDs) in local/cloud DB without documented HIPAA compliance in code.

### Mitigations in software

- Legal disclaimer modal requiring acceptance (`templates/base.html:214–234`).
- Hybrid confidence scoring flags unstable or OOD predictions.
- Drug–drug interaction rule warnings (warfarin/vancomycin).
- Contraindication flags (pregnancy, active bleeding) in warfarin flow.
- Clinician must manually enter/genotype data (no automated mis-genotyping from VCF — but manual entry errors possible).

### IRB / data-use approvals

**None documented** in repository. No IRB protocol numbers, ethics statements, or DUA references in code or docs.

**INFERRED:** PharmGKB and Pima public research data may not require IRB; **clinical deployment with real PHI would require institutional review and compliance** — not evidenced in repo.

### Recommended disclosures for publication

1. Warfarin data: PharmGKB/IWPC attribution and terms.
2. Vancomycin: explicitly **simulated** labels.
3. TCF7L2: **synthetically injected** feature.
4. Subject-level duplication in warfarin CSV.
5. SNNCap: architecture-only, no trained weights.
6. Software is CDSS prototype, not FDA-cleared device.

---

## Quick reference: file → responsibility map

| File | Responsibility |
|------|----------------|
| `data/warfarin.csv` | Warfarin training/evaluation data |
| `data/vancomycin_genomic_dataset.csv` | Vancomycin training/evaluation data |
| `notebooks/1_data_exploration.ipynb` | All preprocessing, training, metrics, figures |
| `models/**/*.pkl` | Serialized models, explainers, column schemas |
| `app.py` | Inference, confidence, SHAP/LIME, web API |
| `snncap_model.py` | SNNCap network definition |
| `templates/*_form.html` | Clinical input collection |
| `templates/display_report.html` | Report + explainability visualization |
| `notebooks/vancomycin_performance_eval.png` | Primary saved performance figure |

---

*Last generated from repository source analysis. Re-run metric cells in `notebooks/1_data_exploration.ipynb` after dependency updates to refresh numeric results.*
