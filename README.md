# ICU Early Warning System

A full-stack research and demonstration application for ICU patient monitoring and early-warning risk visualization. The web application includes a React dashboard, a FastAPI backend, simulated patient telemetry, prediction endpoints, and analytics views.

> **Research/demo disclaimer:** This application is not a medical device and must not be used for diagnosis, treatment, or real patient-care decisions. Patient telemetry is simulated. The current live prediction service uses rule-based calculations; it does not load trained LSTM/GRU weights. Benchmark displays may use fallback/demo values when experiment output files are unavailable. Do not interpret these as clinically validated results.

## Application features

- **ICU Command Center** — simulated patient monitoring and alert feed.
- **Patient Deep-Dive** — patient vitals, trends, and scenario simulation.
- **Clinical Risk Predictor** — risk estimates from manually entered values.
- **Model Benchmarks** — model comparison and feature analytics views.

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Backend | Python, FastAPI, Uvicorn |
| Data / analytics | NumPy, Pandas, scikit-learn |
| Live updates | WebSocket |
| Research context | MIMIC-III v1.4, XGBoost, LSTM/GRU experiments |

## Run the full-stack application locally

### Prerequisites

- Python 3.11 or newer
- Node.js 20 or newer (npm included)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/saranshvaidya0/ICU_Early_Warning_System_Presentation.git
cd ICU_Early_Warning_System_Presentation
```

### 2. Install and start the backend

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install backend dependencies and start FastAPI:

```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend endpoints:

- API health: http://127.0.0.1:8000/api/health
- Interactive API documentation: http://127.0.0.1:8000/docs
- WebSocket telemetry: ws://127.0.0.1:8000/ws/vitals

Keep this terminal running.

### 3. Install and start the frontend

Open a second terminal, go to the repository's `frontend` directory, and install dependencies:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser.

The Vite development server proxies `/api` requests and `/ws` WebSocket connections to the local backend at `127.0.0.1:8000`. For local development, you do not need to set `VITE_API_URL` or `VITE_WS_URL`.

### 4. Build the frontend for production

From the `frontend` directory:

```bash
npm run build
npm run preview
```

The production build is generated in `frontend/dist`.

## Deployment

### Backend — Render

The FastAPI backend is deployed on Render:

- **Base URL:** https://icu-early-warning-system-presentation.onrender.com
- **Health check:** https://icu-early-warning-system-presentation.onrender.com/api/health
- **API documentation:** https://icu-early-warning-system-presentation.onrender.com/docs

Render configuration:

| Setting | Value |
|---|---|
| Root directory | Repository root |
| Build command | `pip install -r backend/requirements.txt` |
| Start command | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |

### Frontend — Vercel

To deploy the frontend separately on Vercel, import this repository and configure:

| Setting | Value |
|---|---|
| Root directory | `frontend` |
| Framework preset | Vite |
| Build command | `npm run build` |
| Output directory | `dist` |

Add these Vercel environment variables, using the deployed backend URL:

```env
VITE_API_URL=https://icu-early-warning-system-presentation.onrender.com
VITE_WS_URL=wss://icu-early-warning-system-presentation.onrender.com
```

Redeploy the frontend after setting environment variables. The WebSocket URL must use `wss://` for the secure deployed connection.

## Research pipeline and MIMIC-III

The repository also contains research code for sepsis prediction experiments using MIMIC-III v1.4, including XGBoost and recurrent neural network experiments. This research workflow is separate from the currently deployed demonstration API.

MIMIC-III is a restricted-access clinical dataset. Data files are not included in this repository. Access requires PhysioNet credentialing, required training, and acceptance of the applicable data use agreement. Follow the official [MIMIC-III access instructions](https://physionet.org/content/mimiciii/1.4/).

The original experiment commands, where the required data, configuration, and research dependencies are available, are:

| Model | Experiment | Command |
|---|---|---|
| XGBoost | Tuning | `python3 ./src/experiments/xgboost_experiments.py tuning` |
| XGBoost | Test | `python3 ./src/experiments/xgboost_experiments.py test` |
| RNN | Tuning | `python3 ./src/experiments/rnn_experiments.py tuning` |
| RNN | Test | `python3 ./src/experiments/rnn_experiments.py test` |

Consult the project configuration and research scripts before running these experiments. They may require additional dependencies and locally prepared MIMIC-III-derived input files that are not part of the web application's backend requirements.

## Repository structure

```text
.
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   ├── schemas/
│   └── services/
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
├── configs/
├── notebooks/
├── src/
├── models/
├── input/       # Local research data; not committed
└── output/      # Local experiment outputs; not committed
```

## Acknowledgements

This research builds on prior work in sepsis prediction and the MIMIC-III critical-care database:

- Moor, M. et al. (2019). [Early Recognition of Sepsis with Gaussian Process Temporal Convolutional Networks and Dynamic Time Warping](http://proceedings.mlr.press/v106/moor19a/moor19a.pdf).
- Johnson, A. E. W. et al. (2016). [MIMIC-III, a freely accessible critical care database](https://doi.org/10.1038/sdata.2016.35).
- [PhysioNet — MIMIC-III Clinical Database v1.4](https://physionet.org/content/mimiciii/1.4/).
- [MIMIC Code Repository](https://github.com/MIT-LCP/mimic-code).
- [BorgwardtLab — mgp-tcn](https://github.com/BorgwardtLab/mgp-tcn).
