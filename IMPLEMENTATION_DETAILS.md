# GenMedix — Implementation Details

Technical reference for collaborators and paper authors to understand, reproduce, and describe the GenMedix pharmacogenomic dosing system without reading the full codebase.

---

## Project overview

### Short summary

GenMedix is a Flask web application for **precision-medicine dosing and risk assessment** that combines clinical demographics with pharmacogenomic markers. It deploys **scikit-learn** regressors/classifiers (Random Forest, XGBoost) for Warfarin weekly dose, Vancomycin daily dose, and Type 2 Diabetes risk, augmented at inference time with **SHAP**, **LIME**, **Monte Carlo stability simulation**, and **Bayesian Gaussian Mixture** out-of-distribution (OOD) scoring. A prototype **Siamese Capsule Network (SNNCap)** in PyTorch (`snncap_model.py`) supports patient–patient similarity matching for Vancomycin but is not yet trained or wired to real historical data. The main contribution is an integrated clinical decision-support pipeline: multi-model PGx dosing, hybrid confidence scoring, explainable AI reports, and PDF export within a doctor–patient dashboard.

### Top-level tree listing

| Path | Description |
|------|-------------|
| `app.py` | Main Flask application: auth, routes, ML inference, PDF reports, admin panel. |
| `snncap_model.py` | PyTorch `BiologicalCapsuleLayer`, `GenMedixSiameseNetwork`, and `ContrastiveLoss` definitions. |
| `requirements.txt` | Python dependencies (Flask, scikit-learn, XGBoost, SHAP, LIME, PyTorch CPU, WeasyPrint, etc.). |
| `Dockerfile` | Container build for deployment with Gunicorn on port 5000. |
| `project.db` | Local SQLite database (created at runtime if `DATABASE_URL` is unset). |
| `warfarin.csv` | Duplicate copy of warfarin data at repo root (primary copy is under `data/`). |
| `select_drug.html` | Standalone drug-selection page (also mirrored under `templates/`). |
| `.gitignore` | Ignores `venv/`, `__pycache__/`, `.env`, `*.pyc`. |
| `data/` | Training and display datasets (CSV/HTML). |
| `data/warfarin.csv` | PharmGKB-style warfarin cohort (843 rows, 69 columns). |
| `data/warfarin1.html` | HTML export of the same PharmGKB warfarin table. |
| `data/vancomycin_genomic_dataset.csv` | Synthetic vancomycin PK/PGx dataset (5,000 rows). |
| `models/` | Serialized ML models, column lists, LIME explainers, Bayesian nets. |
| `models/random_forest_base_v1.pkl` | Warfarin clinical-only Random Forest regressor. |
| `models/random_forest_enhanced_v1.pkl` | Warfarin clinical + genomic Random Forest regressor. |
| `models/base_model_columns.pkl` | Feature column order for base warfarin model (15 features). |
| `models/model_columns.pkl` | Feature column order for enhanced warfarin model (49 features). |
| `models/diabetes_model_v1.pkl` | Diabetes Random Forest classifier. |
| `models/diabetes_model_columns.pkl` | Diabetes feature names (9 columns). |
| `models/linear_regression_base_v1.pkl` | Legacy linear regression baseline (not used in production routes). |
| `models/vancomycin/` | Vancomycin XGBoost model, columns, LIME, and Bayesian net artifacts. |
| `models/warfarin/` | Duplicate warfarin artifacts (same filenames as parent `models/`). |
| `notebooks/` | Jupyter notebook for EDA, training, evaluation figures. |
| `notebooks/1_data_exploration.ipynb` | End-to-end data prep, training, metrics, and figure generation. |
| `notebooks/vancomycin_performance_eval.png` | Saved confusion matrix / ROC figure for vancomycin. |
| `templates/` | Jinja2 HTML templates for UI, forms, and PDF report layouts. |
| `static/` | CSS, JS, images, and third-party OwlCarousel assets. |

---

## Environment and dependencies

### Runtime

- **Python:** 3.11 (per `Dockerfile`; local development may use 3.10+).
- **Web server (production):** Gunicorn binding `0.0.0.0:5000`.
- **Database:** PostgreSQL via `DATABASE_URL` (Render/Heroku-style) or SQLite (`project.db`).
- **Optional services:** Stripe (subscriptions), Supabase (OTP password reset, PDF storage), Gmail SMTP (contact form).

### Install

```bash
# Create virtual environment (recommended)
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Key packages (`requirements.txt`)

| Package | Role |
|---------|------|
| `Flask`, `Flask-SQLAlchemy`, `Flask-Login` | Web app, ORM, authentication |
| `scikit-learn==1.7.2` | Random Forest, BayesianGaussianMixture, metrics, splits |
| `xgboost` | Vancomycin dose regressor |
| `torch` (CPU wheel) | SNNCap architecture (inference only, untrained) |
| `shap`, `lime`, `dill` | Explainability (TreeExplainer, LIME tabular, pickled LIME) |
| `joblib`, `pandas`, `numpy` | Model I/O and tabular data |
| `weasyprint` | HTML → PDF report generation |
| `gunicorn`, `psycopg2-binary` | Production server and PostgreSQL |
| `stripe`, `supabase` | Billing and cloud auth/storage |

### Environment variables

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Flask session signing (default: `default-dev-key`) |
| `DATABASE_URL` | PostgreSQL connection string |
| `STRIPE_SECRET_KEY`, `STRIPE_PUBLISHABLE_KEY`, `STRIPE_WEBHOOK_SECRET` | Payments |
| `SUPABASE_URL`, `SUPABASE_KEY` | Password reset OTP, PDF bucket `medical_reports` |
| `MAIL_USERNAME`, `MAIL_PASSWORD` | Gmail SMTP for contact form |
| `PORT` | HTTP port (default 5000) |

### Docker

```bash
docker build -t genmedix .
docker run -p 5000:5000 -e SECRET_KEY=your-secret genmedix
```

WeasyPrint system libraries (Pango, GDK-Pixbuf, etc.) are installed in the `Dockerfile`.

---

## Data

### Datasets used

#### 1. Warfarin (PharmGKB-style)

| Attribute | Value |
|-----------|-------|
| **Name** | Warfarin therapeutic dose cohort |
| **Source** | PharmGKB warfarin study data (exported as CSV/HTML in repo). Column `PharmGKB Subject ID` confirms provenance. **INFERRED:** Original download from [PharmGKB](https://www.pharmgkb.org/); verify against `data/warfarin1.html` header metadata. |
| **Path** | `data/warfarin.csv` (also `warfarin.csv` at repo root) |
| **Format** | CSV, 843 rows × 69 columns |
| **Target** | `Therapeutic Dose of Warfarin` (mg/week); mean ≈ 34.7, range 17.5–52.5 |
| **Class / label distribution** | Regression target. Cohort is homogeneous: **Race = White (843/843)**. CYP2C9: *1/*1 (724), *1/*2 (99), *1/*3 (20). |
| **Download** | Bundled in repo; no automated download script. |

#### 2. Vancomycin (synthetic)

| Attribute | Value |
|-----------|-------|
| **Name** | `vancomycin_genomic_dataset.csv` |
| **Source** | **Generated in-repo** (`notebooks/1_data_exploration.ipynb`, `np.random.seed(2026)`, `NUM_PATIENTS=5000`) |
| **Path** | `data/vancomycin_genomic_dataset.csv` |
| **Format** | CSV, 5,000 rows × 9 columns |
| **Target** | `Target_Vancomycin_Dose_mg` (daily dose, rounded to 250 mg); mean ≈ 1817 mg |
| **Binary marker prevalence** | `HLA_A_32_01_Risk`: 239 positive (4.8%); `agr_Group_II_Mutation`: 750 positive (15%) |

#### 3. Type 2 Diabetes (Pima + synthetic genomic feature)

| Attribute | Value |
|-----------|-------|
| **Name** | Pima Indians Diabetes Database |
| **Source** | `https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv` |
| **Format** | CSV, 768 rows; binary `Outcome` (0: 500, 1: 268) |
| **Synthetic extension** | `TCF7L2_Risk_Variant` injected with `np.random.seed(42)` (70% in diabetics, 30% in non-diabetics) |
| **Path at runtime** | Not stored in `data/`; downloaded during notebook training. Model artifacts in `models/`. |

### Data preprocessing pipeline

#### Warfarin (`notebooks/1_data_exploration.ipynb`)

1. **Load CSV** → `df = pd.read_csv('../data/warfarin.csv')`.
2. **Age binning → numeric:** `convert_age()` maps strings like `"60 - 69"` to midpoint (`int(split[0]) + 5`); `"90 or older"` → 90.
3. **One-hot encoding:** `pd.get_dummies()` on `Race`, `Ethnicity`, `Indication for Warfarin Treatment`, `Gender`.
4. **Genomic columns:** Pre-encoded binary columns from source (`CYP2C9 *1/*1`, `VKORC1-1639.*`, etc.) retained.
5. **Drop non-numeric object columns** (IDs, QC strings, consensus text).
6. **Column sanitization:** `X.columns = ["".join(c if c.isalnum() else '_' for c in str(x)) for x in X.columns]` → e.g. `Height (cm)` → `Height__cm_`.
7. **Target:** `y = df_processed['Therapeutic Dose of Warfarin']`.
8. **Clinical-only subset:** Drop all columns containing `CYP2C9` or `VKORC1` for base model.

**Runtime inference** (`app.py:471–479`, `402–406`): Form fields are mapped to a sparse dict; `pd.DataFrame([dict]).reindex(columns=model_columns, fill_value=0)`. Only Age, Height, Weight, Race, and optional genotypes are collected from the UI—other training features default to 0.

#### Vancomycin (synthetic generation + inference)

**Generation** (notebook):

1. Sample demographics: Age ∈ [18, 90], Weight ∈ [50, 140] kg, Height ∈ [150, 195] cm, Scr ∈ [0.5, 2.5].
2. **CrCl (Cockcroft–Gault):** `((140 - age) * wt) / (72 * scr)`, ×0.85 if female (`app.py:662–664` uses same formula at inference).
3. **Base dose:** `wt * (10 + crcl/10)`, cap 4000 mg.
4. **PGx modifiers:** HLA → ×0.80; agr → ×1.15.
5. **Noise:** `N(0, 0.05)` multiplicative; round to nearest 250 mg; minimum 500 mg.

**Inference guardrails** (`app.py:537–544`): Predicted dose rounded to 250 mg steps, clipped to [500, 4000] mg.

#### Diabetes

1. Download Pima CSV with named columns.
2. Append synthetic `TCF7L2_Risk_Variant`.
3. `X = df.drop('Outcome')`, `y = df['Outcome']`.

### Data-splitting and augmentation

| Model | Split | `random_state` | Augmentation |
|-------|-------|----------------|--------------|
| Warfarin (RF/LR) | 80/20 `train_test_split` | 42 | None |
| Warfarin enhanced RF | 80/20 | 42 | None |
| Vancomycin (leaderboard) | 80/20 | 2026 | None |
| Vancomycin (production XGB) | 80/20 | 42 | None |
| Diabetes RF classifier | 80/20 | 42 | Synthetic TCF7L2 only |
| SNNCap | N/A | N/A | **Not trained** |

**Monte Carlo at inference** (`app.py:319–348`): 100 iterations; continuous features perturbed with `σ = 0.05 × |value|`; coefficient of variation (CV) threshold 15% for confidence.

No k-fold cross-validation is implemented in the repository.

---

## Model architectures and training

### 1. Warfarin — Random Forest Regressor (Base, clinical-only)

| Item | Detail |
|------|--------|
| **Description** | Ensemble of 100 decision trees; 15 clinical features (no CYP2C9/VKORC1). |
| **Implementation** | `sklearn.ensemble.RandomForestRegressor(n_estimators=100, random_state=42)` in `notebooks/1_data_exploration.ipynb` |
| **Artifacts** | `models/random_forest_base_v1.pkl`, `models/base_model_columns.pkl` |
| **Hyperparameters** | `n_estimators=100`, default `max_depth=None`, `random_state=42` |
| **Loss** | MSE (built-in regression) |
| **Optimizer** | N/A (bagging) |

### 2. Warfarin — Random Forest Regressor (Enhanced, clinical + genomic)

| Item | Detail |
|------|--------|
| **Description** | Same RF settings on 49 features including CYP2C9 and VKORC1 one-hot columns. |
| **Artifacts** | `models/random_forest_enhanced_v1.pkl`, `models/model_columns.pkl` |
| **Selection at runtime** | `app.py:402–404` — enhanced model if any key starts with `CYP2C9` or `VKORC1` |

### 3. Warfarin — Linear Regression (baseline only)

| Item | Detail |
|------|--------|
| **Description** | `sklearn.linear_model.LinearRegression`; RMSE ≈ 4.64 mg/week on test split. |
| **Artifact** | `models/linear_regression_base_v1.pkl` (not loaded by `app.py`) |

### 4. Vancomycin — XGBoost Regressor (production)

| Item | Detail |
|------|--------|
| **Description** | Gradient boosted trees with **monotonic constraints** encoding clinical priors. |
| **Implementation** | `notebooks/1_data_exploration.ipynb` (final training cell) |
| **Artifacts** | `models/vancomycin/vancomycin_xgb_model_v1.pkl`, `vancomycin_model_columns.pkl` |
| **Hyperparameters** | `objective='reg:squarederror'`, `n_estimators=200`, `learning_rate=0.1`, `max_depth=4`, `monotone_constraints=(-1, 1, 0, -1, 1, -1, 1, 0)` for (Age, Weight, Height, Scr, CrCl, HLA, agr, Gender) |
| **Alternate config (earlier notebook cell)** | `objective='reg:tweedie'`, `tweedie_variance_power=1.5`, `n_estimators=150`, `learning_rate=0.05` — superseded by squared-error version in deployed artifact |

### 5. Diabetes — Random Forest Classifier

| Item | Detail |
|------|--------|
| **Description** | Binary classification with 9 tabular features. |
| **Artifacts** | `models/diabetes_model_v1.pkl`, `diabetes_model_columns.pkl` |
| **Hyperparameters** | `n_estimators=100`, `max_depth=5`, `random_state=42` |
| **Loss** | Gini impurity (default classifier) |

### 6. Bayesian Gaussian Mixture (OOD detector)

| Item | Detail |
|------|--------|
| **Description** | `sklearn.mixture.BayesianGaussianMixture(n_components=3, max_iter=1000, n_init=3, random_state=42)` fit on training feature matrices. |
| **Artifacts** | `models/warfarin/warfarin_bayesian_net.pkl`, `models/vancomycin/vancomycin_bayesian_net.pkl` |
| **Inference** | `score_samples()` log-likelihood; threshold **< -50** → OOD (`app.py:374`) |

### 7. SNNCap — Siamese Capsule Network (prototype)

| Item | Detail |
|------|--------|
| **Description** | `BiologicalCapsuleLayer`: two MLP branches (clinical 3→16→8, genomic 2→16→8) with capsule **squash** activation; stacked capsules compared via Euclidean distance. |
| **Implementation** | `snncap_model.py:4–97`, invoked from `app.py:586–640` |
| **Hyperparameters (architecture)** | `clinical_dim=3`, `genomic_dim=2`, `vector_dim=8`; `ContrastiveLoss(margin=2.0)` defined but **not used** (no training loop in repo) |
| **Status** | Randomly initialized weights; mock historical twin; fixed dose output 1250 mg |

### Training pipeline

All training is notebook-driven; there is no standalone `train.py`.

```bash
# From repository root
jupyter notebook notebooks/1_data_exploration.ipynb
# Execute cells in order: warfarin EDA → RF training → vancomycin synthesis → XGB training → LIME/BGM → figures
```

**Checkpoints saved via `joblib.dump()` / `dill.dump()` into `models/` (and subfolders).**

**Logging:** Print statements and notebook outputs only. No TensorBoard, WandB, or CSV training logs.

**Example reproduction commands (after notebook exports):**

```bash
# No CLI trainer; re-run notebook cells that call .fit() and joblib.dump()
python -c "import joblib; m=joblib.load('models/vancomycin/vancomycin_xgb_model_v1.pkl'); print(type(m))"
```

---

## Evaluation and metrics

### Evaluation protocol

| Task | Test usage | Validation |
|------|------------|------------|
| Warfarin RF | 20% hold-out, `random_state=42` | Single split; no CV |
| Vancomycin | 20% hold-out (`random_state=42` or `2026` depending on cell) | Leaderboard compares LR, RF, XGB on same split |
| Diabetes | 20% hold-out, `random_state=42` | Accuracy via `clf.score()` |
| Production inference | N/A | Hybrid confidence (Monte Carlo CV + Bayesian OOD), not accuracy |

### Metrics computed

| Model | Metrics | Where |
|-------|---------|-------|
| Warfarin LR | RMSE ≈ 4.64 | Notebook linear regression cell |
| Warfarin RF (enhanced) | RMSE ≈ 0.14 (test) | Notebook RF comparison cell |
| Vancomycin leaderboard | MAE, RMSE, R² (%) | Notebook; e.g. XGBoost RMSE ≈ 127.54 mg, R² ≈ 97.78% |
| Vancomycin figure | RMSE, binned accuracy %, weighted F1, macro ROC AUC | Notebook → `vancomycin_performance_eval.png`; bins: Low <1000, Medium 1000–2000, High >2000 mg |
| Diabetes | Accuracy ≈ 83.12% | Notebook classification cell |

### Code references

- **Vancomycin leaderboard:** `notebooks/1_data_exploration.ipynb` (cells with `mean_absolute_error`, `mean_squared_error`, `r2_score`).
- **Vancomycin figure:** Same notebook — `confusion_matrix`, `f1_score`, `roc_curve`, `auc`.
- **Runtime confidence:** `app.py:319–390` (`run_monte_carlo_simulation`, `get_hybrid_confidence_score`).

### Statistical tests

No formal hypothesis tests or confidence intervals for model comparison are implemented. Monte Carlo simulation provides a heuristic stability measure only.

---

## Experiments and results reproduction

### Step-by-step reproduction

1. **Clone and install**
   ```bash
   git clone <repository-url>
   cd GenMedix
   python -m venv venv && venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   pip install jupyter matplotlib seaborn
   ```

2. **Regenerate vancomycin synthetic data** (optional if using bundled CSV)
   - Open `notebooks/1_data_exploration.ipynb`.
   - Run cell with `NUM_PATIENTS = 5000` and `np.random.seed(2026)`.
   - Output: `vancomycin_genomic_dataset.csv` → copy to `data/`.

3. **Train warfarin models**
   - Run warfarin preprocessing cells (age conversion, one-hot, column clean).
   - Run RF training cells; saves `random_forest_enhanced_v1.pkl`, `random_forest_base_v1.pkl`, column pickles.

4. **Train vancomycin XGBoost**
   - Run final XGB cell (`random_state=42`, monotone constraints).
   - Saves `vancomycin_xgb_model_v1.pkl` to `models/vancomycin/`.

5. **Train diabetes model**
   - Run Pima download + TCF7L2 injection cell.
   - Saves `diabetes_model_v1.pkl`.

6. **Train explainers**
   - LIME: `lime.lime_tabular.LimeTabularExplainer` on training matrices → `*_lime_explainer.pkl`.
   - Bayesian: `BayesianGaussianMixture.fit` → `*_bayesian_net.pkl`.

7. **Generate paper figures**
   - Run vancomycin performance cell → `vancomycin_performance_eval.png`.

8. **Run web application**
   ```bash
   set SECRET_KEY=dev-secret-key
   python app.py
   # Or: gunicorn --bind 0.0.0.0:5000 app:app
   ```
   Navigate to `http://localhost:5000`, register/login, add patient, run Warfarin/Vancomycin/Diabetes assessment.

### Random seeds

| Component | Seed |
|-----------|------|
| Warfarin train/test split | 42 |
| Vancomycin synthesis | 2026 |
| Vancomycin leaderboard split | 2026 |
| Vancomycin production XGB split | 42 |
| Diabetes TCF7L2 synthesis | 42 |
| Diabetes train/test split | 42 |
| Bayesian GMM | 42 |
| Monte Carlo noise | **Unseeded** at runtime (`np.random.normal` in `app.py`) |

**Determinism note:** Model training is reproducible with fixed seeds. Live Monte Carlo and SNNCap (untrained PyTorch default init) are not fully deterministic.

### Pretrained weights / checkpoints

| Artifact | Load path (app.py) |
|----------|-------------------|
| Warfarin base RF | `models/random_forest_base_v1.pkl` |
| Warfarin enhanced RF | `models/random_forest_enhanced_v1.pkl` |
| Diabetes RF | `models/diabetes_model_v1.pkl` |
| Vancomycin XGB | `models/vancomycin/vancomycin_xgb_model_v1.pkl` |
| LIME explainers | `models/warfarin/warfarin_lime_explainer.pkl`, `models/vancomycin/vancomycin_lime_explainer.pkl` |
| Bayesian nets | `models/warfarin/warfarin_bayesian_net.pkl`, `models/vancomycin/vancomycin_bayesian_net.pkl` |
| SNNCap | **None** — architecture instantiated fresh each request |

```python
import joblib
model = joblib.load("models/random_forest_enhanced_v1.pkl")
columns = joblib.load("models/model_columns.pkl")
```

---

## Explainability and analysis

### Techniques

| Method | Models | Library |
|--------|--------|---------|
| **SHAP** (TreeExplainer) | Warfarin RF, Diabetes RF, Vancomycin XGB | `shap` |
| **LIME** (tabular, regression) | Warfarin, Vancomycin | `lime.lime_tabular`, persisted with `dill` |
| **Monte Carlo sensitivity** | Warfarin, Vancomycin | Custom `run_monte_carlo_simulation` |
| **Bayesian OOD** | Warfarin, Vancomycin | `BayesianGaussianMixture.score_samples` |

### Code references

- SHAP top-5 features: `app.py:414–417`, `550–557`, `508–515`.
- LIME top-4 features: `app.py:419–435`, `559–575`.
- LIME training: `notebooks/1_data_exploration.ipynb` (LIME explainer cells).
- Human-readable explanations: `app.py:446–469`, `get_clinical_suggestions`.

### Reproducing explanations

Explanations are generated automatically when a clinician submits a patient form (no separate CLI). To inspect in Python:

```python
import joblib, shap, pandas as pd

model = joblib.load("models/vancomycin/vancomycin_xgb_model_v1.pkl")
cols = joblib.load("models/vancomycin/vancomycin_model_columns.pkl")
explainer = shap.TreeExplainer(model)

patient = {"Age": 65, "Weight_kg": 80, "Height_cm": 170, "Serum_Creatinine": 1.2,
           "Calculated_CrCl": 55, "HLA_A_32_01_Risk": 0, "agr_Group_II_Mutation": 0, "Gender_Male": 1}
df = pd.DataFrame([patient]).reindex(columns=cols, fill_value=0)
shap_values = explainer.shap_values(df)
print(dict(zip(cols, shap_values[0])))
```

**INFERRED:** LIME uses default `LimeTabularExplainer` parameters (e.g. `num_samples=5000` library default) — not explicitly set in notebook.

---

## Bioinformatics / domain-specific processing

### Pharmacogenomic features

| Drug | Markers | Encoding |
|------|---------|----------|
| Warfarin | CYP2C9 (*1/*2/*3), VKORC1 (-1639 G>A) | One-hot from form or pre-encoded in CSV |
| Vancomycin | HLA-A*32:01 toxicity risk, agr Group II resistance | Binary 0/1 |
| Diabetes | TCF7L2 risk variant | Binary 0/1 (synthetic) |

### Renal function

**Cockcroft–Gault creatinine clearance** computed at vancomycin inference (`app.py:662–664`):

```text
CrCl = ((140 - age) × weight_kg) / (72 × serum_creatinine)
if female: CrCl × 0.85
```

### Drug–drug interaction rules (rule-based, not ML)

- Warfarin: Amiodarone, Fluconazole, Bactrim, Rifampin, Carbamazepine (`app.py:392–400`).
- Vancomycin: NSAIDs, Aminoglycosides, Piperacillin (`app.py:1239–1242`).

### Dose units

- Warfarin: **mg/week** (rounded to 2 decimals).
- Vancomycin: **mg/day** (250 mg clinical rounding, 500–4000 mg clip).
- Diabetes: risk category (High Risk / Pre-Diabetic / Low Risk) + probability %.

---

## Deployment / Inference

### Inference pipeline

Inference is **embedded in the Flask app**; there is no separate `infer.py`. Flow:

1. Clinician submits HTML form → POST to `generate_*_report` route.
2. `process_*_data()` builds feature dict → `run_*_prediction()`.
3. Model `.predict()` or `.predict_proba()` → SHAP/LIME/Monte Carlo/Bayesian.
4. Results rendered to HTML/PDF; optional Supabase PDF upload.

### Example routes (web UI, not CLI)

| Action | Route | Handler |
|--------|-------|---------|
| Warfarin report | `POST /patient/<id>/generate_warfarin_report` | `process_prediction_data` |
| Vancomycin report | `POST /patient/<id>/generate_vancomycin_report` | `process_vancomycin_data` |
| Diabetes report | `POST /patient/<id>/generate_diabetes_report` | `process_diabetes_data` |

### Expected inputs / outputs

**Warfarin form fields:** Age, Height__cm_, Weight__kg_, Race (one-hot key), optional CYP2C9/VKORC1, safety flags.  
**Output:** `predicted_dose_mg_per_week`, confidence, SHAP/LIME dicts, clinical suggestions.

**Vancomycin:** Age, Weight_kg, Height_cm, Serum_Creatinine, hla_risk, agr_mutation, gender → CrCl derived.  
**Output:** XGBoost dose, SNNCap twin dose/similarity, explanations.

**Diabetes:** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigree, Age, TCF7L2_Risk_Variant.  
**Output:** Risk level, probability %, SHAP.

### Batch vs single

**Single-patient only** (one row per request). No batch API.

### Runtime / performance

- Models loaded once at import (`app.py:253–313`).
- SNNCap re-instantiated per vancomycin request (lightweight, untrained).
- PDF generation via WeasyPrint adds latency per report.
- **INFERRED:** Suitable for interactive clinical use; no benchmarking in repo.

### Saved model formats

| Format | Extension | Conversion |
|--------|-----------|------------|
| scikit-learn / XGBoost | `.pkl` via `joblib` | None provided |
| LIME explainers | `.pkl` via `dill` | None |
| PyTorch SNNCap | Not saved | N/A |

---

## Tests and CI

### Unit / integration tests

**None** for GenMedix application code. The only tests in the repo belong to vendored `static/assets/libs/OwlCarousel-2/test/` (JavaScript carousel library).

```bash
# No pytest suite exists for ML or Flask routes
```

### CI configuration

**No** GenMedix GitHub Actions or GitLab CI. OwlCarousel includes `.travis.yml` (third-party, unrelated).

---

## Known issues and TODOs

| Issue | Location | Severity |
|-------|----------|----------|
| **SNNCap untrained**; mock historical patient and hard-coded dose 1250 mg | `app.py:591–639` | High — research/demo only |
| **Genomic feature name mismatch:** UI sends `CYP2C9_genotypes__1__1` but model expects `CYP2C9__1__1` | `templates/warfarin_form.html` vs `models/model_columns.pkl` | High — enhanced warfarin PGx may not activate correctly |
| **Inference feature gap:** UI supplies ~3–6 features; models trained on 15–49 (missing INR, indication, etc. filled with 0) | `app.py:402–406` | Medium — distribution shift |
| **Warfarin cohort homogeneity:** all White in bundled CSV | `data/warfarin.csv` | Medium — limits generalization claims |
| **Vancomycin data is synthetic** | Notebook generation cell | Medium — not real PK observations |
| **Diabetes TCF7L2 is synthetic** | Notebook | Medium |
| **Monte Carlo unseeded** at runtime | `app.py:330` | Low |
| **Bayesian GMM convergence warnings** during training | Notebook stderr | Low |
| **Notebook cell error:** `X_train` not defined in early vancomycin XGB cell | `notebooks/1_data_exploration.ipynb` | Low — superseded by later cell |
| **Default admin credentials** seeded on first run | `app.py:216–222` | Security — change in production |
| **No project LICENSE file** | Repo root | Legal — undetermined |
| **No README** | Repo root | Documentation gap |

Code comments explicitly mark SNNCap as future work: *"In a real scenario, you would load pre-trained weights here"* and *"MOCK DATABASE"*.

---

## Recommended citation & licenses

### License

**No LICENSE file** exists at the repository root for GenMedix itself. Third-party assets:

- **OwlCarousel 2:** MIT (`static/assets/libs/OwlCarousel-2/LICENSE`).

**INFERRED:** Contact repository maintainers for licensing terms before academic or commercial redistribution.

### How to cite

No `CITATION.cff` or README citation block is provided. Suggested acknowledgment text for a paper:

> GenMedix: a pharmacogenomic clinical decision-support web platform integrating Random Forest and XGBoost dosing models with SHAP/LIME explainability and hybrid Monte Carlo–Bayesian confidence scoring. Software available at [repository URL].

**Data citations:**

- Warfarin: PharmGKB warfarin pharmacogenomics cohort (via bundled `data/warfarin.csv`).
- Diabetes: Pima Indians Diabetes Database (Smith et al., 1988; via jbrownlee/Datasets mirror).
- Vancomycin: synthetic dataset generated by project authors (see `notebooks/1_data_exploration.ipynb`).

---

## Appendix: useful code excerpts

### 1. Model selection and warfarin prediction (`app.py`, ~402–444)

Routes patient features to base or enhanced Random Forest, runs Monte Carlo + Bayesian confidence, and extracts SHAP/LIME top features.

```python
def run_model_prediction(patient_data_dict):
    is_enhanced = any(key.startswith('CYP2C9') or key.startswith('VKORC1') for key in patient_data_dict.keys())
    model_to_use, columns_to_use, explainer_to_use, model_name = (
        (enhanced_model, enhanced_model_columns, enhanced_explainer, "Enhanced (Clinical + Genome)")
        if is_enhanced else (base_model, base_model_columns, base_explainer, "Base (Clinical-Only)")
    )
    patient_df = pd.DataFrame([patient_data_dict]).reindex(columns=columns_to_use, fill_value=0)
    predicted_dose = round(model_to_use.predict(patient_df)[0], 2)
    mc_cv = run_monte_carlo_simulation(model_to_use, patient_df)
    conf_score, conf_expl = get_hybrid_confidence_score(mc_cv, base_bayesian_net, patient_df)
    # ... SHAP and LIME ...
    return {"prediction": predicted_dose, "model_name": model_name, ...}
```

### 2. Vancomycin XGBoost with clinical guardrails (`app.py`, ~537–584)

Predicts continuous dose, applies 250 mg rounding and 500–4000 mg clinical bounds.

```python
def run_vancomycin_prediction(patient_data_dict):
    patient_df = pd.DataFrame([patient_data_dict]).reindex(columns=vancomycin_model_columns, fill_value=0)
    raw_dose = float(vancomycin_model.predict(patient_df)[0])
    rounded_dose = round(raw_dose / 250.0) * 250.0
    final_clinical_dose = max(500.0, min(4000.0, rounded_dose))
    mc_cv = run_monte_carlo_simulation(vancomycin_model, patient_df)
    conf_score, conf_expl = get_hybrid_confidence_score(mc_cv, vancomycin_bayesian_net, patient_df)
    return {"prediction": int(final_clinical_dose), ...}
```

### 3. Biological capsule layer (`snncap_model.py`, ~38–50)

Maps clinical and genomic vectors through separate MLPs, squash activation, and capsule stacking.

```python
def forward(self, clinical_data, genomic_data):
    renal_raw = self.renal_extractor(clinical_data)
    genomic_raw = self.genomic_extractor(genomic_data)
    renal_capsule = self.squash(renal_raw)
    genomic_capsule = self.squash(genomic_raw)
    patient_representation = torch.stack([renal_capsule, genomic_capsule], dim=1)
    return patient_representation
```

### 4. Hybrid confidence scoring (`app.py`, ~350–390)

Combines Monte Carlo CV threshold (15%) and Bayesian log-likelihood threshold (-50) into High/Medium/Low.

```python
def get_hybrid_confidence_score(mc_cv, bayesian_net, patient_df):
    score_value = 3
    if mc_cv > 0.15:
        score_value -= 1
    if bayesian_net is not None:
        log_likelihood = bayesian_net.score_samples(numeric_row)[0]
        if log_likelihood < -50.0:
            score_value -= 1
    if score_value == 3: return "High", ...
    elif score_value == 2: return "Medium", ...
    else: return "Low", ...
```

### 5. Warfarin age preprocessing (notebook `1_data_exploration.ipynb`)

Converts PharmGKB age range strings to numeric midpoints for regression.

```python
def convert_age(age_str):
    if age_str == '90 or older':
        return 90
    return int(age_str.split(' ')[0]) + 5

df_processed['Age'] = df_processed['Age'].apply(convert_age)
```

### 6. Vancomycin synthetic dose engine (notebook `1_data_exploration.ipynb`)

Pharmacokinetic baseline with PGx modifiers and clinical noise — defines the training label distribution.

```python
crcl = ((140 - age) * wt) / (72 * scr)
if gender == 'Female': crcl *= 0.85
base_dose = wt * (10 + (crcl / 10))
if hla == 1: base_dose *= 0.80
if agr == 1: base_dose *= 1.15
final_dose_rounded = round(base_dose * (1 + np.random.normal(0, 0.05)) / 250) * 250
```

### 7. Production vancomycin XGBoost training (notebook `1_data_exploration.ipynb`)

Final deployed regressor with monotonic clinical constraints.

```python
vancomycin_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    monotone_constraints=(-1, 1, 0, -1, 1, -1, 1, 0),
    n_estimators=200, learning_rate=0.1, max_depth=4
)
vancomycin_model.fit(X_train, y_train)
joblib.dump(vancomycin_model, 'vancomycin_xgb_model_v1.pkl')
```

### 8. Model loading at startup (`app.py`, ~253–278)

Isolated try/except blocks load each artifact so one failure does not crash the app.

```python
MODEL_DIR = os.path.join(BASE_DIR, 'models')
base_model = joblib.load(os.path.join(MODEL_DIR, 'random_forest_base_v1.pkl'))
base_model_columns = joblib.load(os.path.join(MODEL_DIR, 'base_model_columns.pkl'))
base_explainer = shap.TreeExplainer(base_model)
vancomycin_model = joblib.load(os.path.join(MODEL_DIR, 'vancomycin', 'vancomycin_xgb_model_v1.pkl'))
```

---

*Document generated from repository analysis. Verify INFERRED items against current code and data before publication.*
