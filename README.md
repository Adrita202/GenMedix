# GenMedix

GenMedix is a Flask web application for **precision-medicine dosing and risk assessment**. It combines clinical demographics with pharmacogenomic markers to support decisions for Warfarin weekly dose, Vancomycin daily dose, and Type 2 Diabetes risk.

The system uses scikit-learn and XGBoost models, augmented at inference time with **SHAP**, **LIME**, Monte Carlo stability simulation, and Bayesian out-of-distribution scoring. Doctors manage patients through a dashboard; patients can view and download PDF reports.

> **Disclaimer:** GenMedix is a research and decision-support prototype. It is not a substitute for clinical judgment or regulatory-approved medical devices. Do not use for real patient care without appropriate validation and oversight.

## Features

- **Multi-condition assessments** — Warfarin dose (clinical-only and PGx-enhanced models), Vancomycin dose, and Type 2 Diabetes risk
- **Explainable reports** — SHAP and LIME feature attributions with confidence and stability metrics
- **PDF export** — HTML-to-PDF reports via WeasyPrint
- **Doctor dashboard** — Patient records, assessment history, notes, and bulk export
- **Patient portal** — Login and download of assigned reports
- **Admin panel** — Doctor licensing, maintenance mode, system broadcasts
- **Optional integrations** — Stripe subscriptions, Supabase (OTP password reset, PDF storage), Gmail SMTP (contact form)

## Tech stack

| Layer | Technologies |
|-------|--------------|
| Backend | Python 3.11, Flask, Flask-Login, SQLAlchemy |
| ML | scikit-learn, XGBoost, SHAP, LIME, PyTorch (SNNCap prototype) |
| Database | SQLite (local) or PostgreSQL (`DATABASE_URL`) |
| Frontend | Jinja2 templates, Bootstrap-style static assets |
| Deployment | Gunicorn, Docker |

## Quick start

### Prerequisites

- Python 3.10+ (3.11 recommended)
- pip

For PDF generation on Linux/macOS, WeasyPrint may require system libraries (Pango, GDK-Pixbuf). These are installed automatically in the provided Dockerfile.

### Local development

```bash
# Clone the repository
git clone <repository-url>
cd GenMedix

# Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run the app
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

On first run, a local SQLite database (`project.db`) is created automatically when `DATABASE_URL` is not set.

### Docker

```bash
docker build -t genmedix .
docker run -p 5000:5000 -e SECRET_KEY=your-secret-key genmedix
```

The container runs Gunicorn on port 5000.

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SECRET_KEY` | Recommended | Flask session signing key (defaults to a dev value) |
| `DATABASE_URL` | Optional | PostgreSQL connection string; omit for SQLite |
| `PORT` | Optional | HTTP port (default: 5000) |
| `STRIPE_SECRET_KEY` | Optional | Stripe payments |
| `STRIPE_PUBLISHABLE_KEY` | Optional | Stripe client key |
| `STRIPE_WEBHOOK_SECRET` | Optional | Stripe webhook verification |
| `SUPABASE_URL` | Optional | Supabase project URL |
| `SUPABASE_KEY` | Optional | Supabase API key (OTP reset, PDF storage) |
| `MAIL_USERNAME` | Optional | Gmail address for contact form |
| `MAIL_PASSWORD` | Optional | Gmail app password |

Create a `.env` file locally or export variables in your shell. The `.env` file is gitignored.

## Project structure

```
GenMedix/
├── app.py                  # Main Flask application
├── snncap_model.py         # PyTorch Siamese Capsule Network (prototype)
├── requirements.txt        # Python dependencies
├── Dockerfile              # Production container build
├── data/                   # Training and reference datasets
│   ├── warfarin.csv
│   └── vancomycin_genomic_dataset.csv
├── models/                 # Serialized ML artifacts (joblib, dill)
├── notebooks/
│   └── 1_data_exploration.ipynb   # EDA, training, evaluation figures
├── templates/              # Jinja2 HTML templates
├── static/                 # CSS, JS, and images
├── IMPLEMENTATION_DETAILS.md   # Technical reference for developers
└── details.md              # Extended research and reproduction notes
```

## Models and datasets

| Condition | Task | Model | Data source |
|-----------|------|-------|-------------|
| Warfarin | Regression (mg/week) | Random Forest (base + PGx-enhanced) | PharmGKB-style cohort (`data/warfarin.csv`) |
| Vancomycin | Regression (mg/day) | XGBoost | Synthetic PK/PGx dataset (`data/vancomycin_genomic_dataset.csv`) |
| Type 2 Diabetes | Classification | Random Forest | Pima Indians dataset (downloaded during notebook training) |

Pre-trained model artifacts live under `models/`. To retrain or reproduce metrics, run `notebooks/1_data_exploration.ipynb`.

## User roles

- **Doctor** — Register, manage patients, run assessments, view and download reports
- **Patient** — Log in to view and download reports assigned by their doctor
- **Admin** — Manage doctors, licenses, maintenance mode, and system settings

## Documentation

For deeper technical detail, see:

- [`IMPLEMENTATION_DETAILS.md`](IMPLEMENTATION_DETAILS.md) — Architecture, routes, inference pipeline, and deployment
- [`details.md`](details.md) — Dataset provenance, preprocessing, experiments, and ethics notes

## License

No project-level license file is included in this repository. Confirm data licensing (especially PharmGKB warfarin data) before redistribution or publication.
