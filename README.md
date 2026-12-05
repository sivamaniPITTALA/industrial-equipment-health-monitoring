# Industrial Equipment Health Monitoring System

A predictive maintenance and real-time sensor telemetry monitoring system for industrial machinery. It combines multi-sensor anomaly detection, a 1D Convolutional Neural Network (CNN) / ML health-state classifier, Remaining Useful Life (RUL) risk estimation, a FastAPI backend, and a zero-dependency live monitoring dashboard.

---

## Architecture

```mermaid
flowchart LR
    S["Multi-Sensor Telemetry<br/>(Temp, Vibration, Pressure, RPM, Current)"] --> W["Sliding-Window Feature Extractor"]
    W --> M["Health Scoring & 1D-CNN Classifier<br/>(Healthy / Warning / Critical)"]
    M --> A["Alert & Maintenance Scheduler"]
    M --> API["FastAPI REST Service"]
    API --> UI["Live Monitoring Dashboard"]
```

---

## Key Features

- **Synthetic Multi-Sensor Telemetry Generator (`src/data_generator.py`):** Simulates normal operation, gradual bearing/thermal wear, and acute fault regimes across temperature (°C), RMS vibration (mm/s), pressure (bar), spindle RPM, and motor current (A).
- **Predictive Health & Fault Classifier (`src/model.py`):**
  - 1D-CNN sequence model (PyTorch) for time-window fault classification (`Healthy`, `Warning`, `Critical`).
  - Lightweight deterministic/statistical fallback scorer (`compute_health_score`) that works with standard library Python when PyTorch is unavailable.
- **Real-Time Alert Engine (`src/monitor.py`):** Evaluates sliding telemetry windows, computes Equipment Health Index (`0–100`), flags threshold breaches, and prioritizes maintenance actions.
- **REST API (`src/app.py`):** FastAPI endpoints for equipment status, single-window health prediction, and active maintenance alerts.
- **Standalone Web Dashboard (`dashboard/index.html`):** Interactive browser dashboard with live simulated sensor streams, equipment cards, and alert logs.

---

## Project Structure

```text
industrial-equipment-health-monitoring/
├── dashboard/
│   └── index.html          # Zero-dependency live monitoring UI
├── src/
│   ├── __init__.py
│   ├── app.py              # FastAPI service
│   ├── data_generator.py   # Multi-sensor telemetry simulator
│   ├── model.py            # 1D-CNN model & health-index scorer
│   └── monitor.py          # Sliding-window monitor & alert engine
├── tests/
│   └── test_monitor.py     # Unit tests for scoring and alerts
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate sample telemetry & run unit tests

```bash
python -m src.data_generator --samples 500 --out data/telemetry.csv
pytest
```

### 3. Start the FastAPI server

```bash
uvicorn src.app:app --reload --port 8000
```

Then open `dashboard/index.html` in your browser (or visit `http://localhost:8000/docs` for interactive API docs).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service liveness check |
| `GET` | `/equipment` | Current fleet telemetry snapshot and health scores |
| `POST` | `/predict` | Predict health state (`Healthy` / `Warning` / `Critical`) from sensor readings |
| `GET` | `/alerts` | Active predictive maintenance alerts sorted by severity |
