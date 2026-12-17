<div align="center">

<img src="public/logo.svg" alt="Pakistan WeatherWatch" width="72" />

# Pakistan WeatherWatch — Project 3 Web Application

**Historical Weather Intelligence Dashboard + PyTorch ML Prediction**

Next.js 16 web application for Project 3: a professional dark-theme analytics
dashboard over two years of weather observations for the five major cities of
Pakistan, with **live next-day maximum-temperature predictions** from an
existing **trained PyTorch neural network**, and **real MLflow experiment
tracking** data shown in the UI.

[![Next.js](https://img.shields.io/badge/Next.js-16-black)](https://nextjs.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6)](https://www.typescriptlang.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-Neural_Network-EE4C2C)](https://pytorch.org)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-019EDA)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## Architecture (actual)

This application is built around the **existing Project 3 ML artifacts** —
the trained network and preprocessor are loaded as-is, never retrained, and
every displayed metric comes from the real files:

```
┌──────────────────────────────────────────────────────────────────────┐
│  Next.js 16 + TypeScript frontend (port 3000)                        │
│  App Router · Tailwind CSS 4 · shadcn/ui · Recharts · Zustand        │
│                                                                      │
│  Dashboard sections (sidebar):                                       │
│  Overview · City Intelligence · Temperature · Precipitation · Wind    │
│  Seasonal · Weather Prediction (ML) · Data Explorer · Data Quality   │
│                                                                      │
│  Same-origin API routes (proxy to the ML service):                   │
│  POST /api/ml/predict   GET /api/ml/model-info                       │
│  GET  /api/ml/mlflow    GET  /api/weather/* (CSV analytics)          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP (localhost, server-side)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Python PyTorch ML inference service — mini-services/p3-ml (port 8006)│
│                                                                      │
│  Loads the EXISTING trained artifacts (no retraining):              │
│   • models/weather_pytorch_model.pth                                 │
│       Feedforward Neural Network: 15 → 64 (ReLU) → 32 (ReLU) → 1     │
│   • models/weather_preprocessor.joblib                               │
│       Fitted scikit-learn ColumnTransformer (StandardScaler +       │
│       OneHotEncoder) — identical transform as during training       │
│   • reports/ml_evaluation.json  (real held-out metrics)             │
│   • mlflow.db + mlruns/        (real MLflow tracking store produced  │
│                                 by src/train.py)                     │
│                                                                      │
│  Endpoints: /predict · /model-info · /mlflow · /latest-weather ·     │
│             /health                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

### The ML model (Project 3, unchanged)

| Property | Value |
|---|---|
| Framework | PyTorch (feedforward neural network) |
| Architecture | 15 inputs → 64 neurons (ReLU) → 32 neurons (ReLU) → 1 output |
| Input features | `year, month, day` + 7 previous-day weather features (max/min/mean temperature, precipitation, rain, max wind speed, max wind gusts) + one-hot city (5) = **15** |
| Training config | Adam optimizer · lr 0.001 · MSE loss · batch 32 · up to 100 epochs · early stopping (patience 10) · seed 42 |
| Tracking | MLflow experiment `Pakistan-WeatherWatch-PyTorch`, run `weather-neural-network-improved` |
| Dataset | `data/weather_clean.csv` — 3,655 raw records → **3,650 usable** after feature engineering · 5 cities · 2024-01-01 → 2025-12-31 · chronological 80/20 split (2,920 train / 730 test) |

### Evaluation results (from `reports/ml_evaluation.json` — not fabricated)

| Metric | Value |
|---|---|
| Test MAE | **1.5222 °C** |
| Test RMSE | **2.0331 °C** |
| Test MSE | **4.1336** |
| Best Validation MSE | **4.9115** |

**Model verification:** `mini-services/p3-ml/verify_model.py` runs the original
Project 3 pipeline (`src/data_loader.py` → `src/model.py` → the saved `.pth`)
against the web service's runtime on all 730 test records — predictions match
**exactly (max difference 0.0000000000 °C)**, with identical feature order
and preprocessing.

## Dashboard Sections

| Section | What it shows |
|---|---|
| **Overview** | Headline KPIs, monitored-cities map, monthly trends, city comparison |
| **City Intelligence** | Per-city deep dive: averages, extremes, precipitation profile |
| **Temperature Analysis** | Min / mean / max trends, warmest & coldest days |
| **Precipitation Analysis** | Rainfall totals, wet days, monthly patterns |
| **Wind Analysis** | Speed trends, gust extremes |
| **Seasonal Analysis** | Season comparison and monthly heatmap |
| **Weather Prediction** | Live PyTorch prediction, real held-out metrics, real MLflow experiment/run/curves |
| **Data Explorer** | Searchable, filterable record table with CSV export |
| **Data Quality** | Coverage, completeness and integrity metrics |

## Getting Started

### 1. Start the PyTorch ML service

The service loads the existing trained model and preprocessor as-is —
**no training step is required**.

```bash
cd mini-services/p3-ml
pip install -r requirements.txt   # torch, mlflow, pandas, numpy, scikit-learn, joblib
python index.py                    # serves http://localhost:8006
```

Optional verification that the service reproduces the original model exactly:

```bash
python verify_model.py             # compares all 730 test-set predictions
```

### 2. Run the web dashboard

```bash
npm install
npm run dev        # or: bun install && bun run dev
```

Open <http://localhost:3000> → sidebar → **Weather Prediction**.

## Running on Windows (PowerShell)

Open two PowerShell windows.

**Window 1 — PyTorch ML service:**

```powershell
cd path\to\pakistan-weatherwatch-project3-webapp\mini-services\p3-ml

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU-only PyTorch (recommended on Windows)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt

# no training needed — models\weather_pytorch_model.pth and
# models\weather_preprocessor.joblib are loaded as-is
python index.py        # serves http://localhost:8006
```

If script execution is blocked on first use, allow it once for this session:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

**Window 2 — dashboard:**

```powershell
cd path\to\pakistan-weatherwatch-project3-webapp

npm install

# (optional) create .env with ML_API_URL if the ML service runs on another
# host/port; the default is http://localhost:8006
#   ML_API_URL=http://localhost:8006

npm run dev            # open http://localhost:3000
```

If `npm run dev` complains about `tee` on older PowerShell versions, run
`npx next dev -p 3000` instead.

## Environment Variables

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | project root `.env` | `file:./db/custom.db` | Prisma/SQLite (optional; analytics read the CSV) |
| `ML_API_URL` | project root `.env` (server-side) | `http://localhost:8006` | Base URL of the PyTorch ML service used by the `/api/ml/*` proxy routes |

## Project Structure

```
├── mini-services/p3-ml/        # PyTorch ML inference service (port 8006)
│   ├── index.py               #   HTTP service: /predict · /model-info · /mlflow · /health
│   ├── runtime.py             #   loads weather_pytorch_model.pth + weather_preprocessor.joblib
│   ├── mlflow_runtime.py      #   reads the real mlflow.db / mlruns tracking store
│   ├── verify_model.py        #   proves the service == original Project 3 model
│   ├── src/                   #   the original Project 3 training sources (unmodified)
│   │   ├── model.py           #     WeatherNeuralNetwork (15 → 64 → 32 → 1)
│   │   ├── data_loader.py     #     feature engineering + chronological split
│   │   ├── train.py           #     training loop with MLflow tracking + early stopping
│   │   └── predict.py         #     original CLI prediction script
│   ├── models/                #   weather_pytorch_model.pth · weather_preprocessor.joblib
│   ├── data/                  #   weather_clean.csv (3,650 usable records, 5 cities)
│   ├── reports/               #   ml_evaluation.json (Test MAE 1.5222 °C, RMSE 2.0331 °C)
│   └── mlflow.db + mlruns/    #   real MLflow tracking data produced by src/train.py
├── data/processed/            # weather_clean.csv — the dashboard's analytics source
├── src/                       # Next.js app
│   ├── app/                   #   App Router root + API routes (/api/ml/*, /api/weather/*)
│   ├── components/dashboard/  #   header, sidebar, section components
│   ├── components/charts/     #   shared Recharts chart kit
│   └── lib/weather/           #   dataset loading, aggregation, formatting
├── prisma/                    # schema (SQLite)
└── public/                    # logo & static assets
```

## Design

- Professional dark theme: main background `#111827`, sidebar `#0B1220`,
  cards `#1F2937`, primary text `#F9FAFB`, secondary text `#9CA3AF`,
  accent `#22B8C7`, borders `#374151`
- Simple professional left sidebar with accent-highlighted navigation
- Fixed city identity colors used consistently across every chart and page
- Metric-family color ramps (temperature warm, precipitation teal, wind neutral)
- Fully responsive: sidebar collapses to a mobile drawer; 44px touch targets
- Loading, error and empty states for every async view

## Data & Attribution

Weather data provided by [Open-Meteo](https://open-meteo.com) (CC-BY 4.0).
This is a university demonstration project — not an official meteorological service.

## License

Released under the [MIT License](LICENSE).
