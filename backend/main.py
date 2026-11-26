"""FastAPI server for Real-Time Patient Monitoring & Early Warning Vitals Predictor.

Note: Intentionally launches directly into the clinical dashboard with NO authentication,
login, or token middleware per project requirements.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    AlertItem,
    PatientCreate,
    PatientDetail,
    PatientSummary,
    PredictRequest,
    PredictionResult,
    SimulateEventRequest,
    VitalsReading,
)
from backend.services.analytics import load_feature_importances, load_model_benchmarks
from backend.services.predictor import predict_patient_risk
from backend.services.simulator import ICUSimulator


simulator = ICUSimulator()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Background telemetry loop advancing ICU patient vitals every 2.5 seconds."""
    stop_event = asyncio.Event()

    async def stream_loop() -> None:
        while not stop_event.is_set():
            await asyncio.sleep(2.5)
            simulator.tick()

    task = asyncio.create_task(stream_loop())
    try:
        yield
    finally:
        stop_event.set()
        task.cancel()


app = FastAPI(
    title="ICU Early Warning System API",
    description="Real-Time Patient Monitoring & Multi-Task LSTM/GRU + Attention Early Warning Predictor",
    version="1.0.0",
    lifespan=lifespan,
)

# Open CORS for seamless local React/Vite frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    """System health & active model status."""
    patients = simulator.list_patients()
    active_alerts = sum(1 for a in simulator.alerts if not a.acknowledged)
    return {
        "status": "healthy",
        "models_loaded": ["LSTM/GRU + Temporal Attention (Multi-Task)", "XGBoost Ensemble", "NEWS2 / Sepsis-3 SOFA"],
        "monitored_beds": len(patients),
        "active_alerts": active_alerts,
        "auth_required": False,
    }


@app.get("/api/patients", response_model=List[PatientSummary])
def get_patients():
    """Return all monitored ICU beds with latest vitals and early-warning predictions."""
    return simulator.list_patients()


@app.post("/api/patients", response_model=PatientDetail, status_code=201)
def create_patient(payload: PatientCreate):
    """Admit a new ICU patient bed into real-time monitoring."""
    return simulator.add_patient(payload)


@app.get("/api/patients/{patient_id}", response_model=PatientDetail)
def get_patient_detail(patient_id: str):
    """Return full longitudinal vitals, risk trajectory, and attention weights for a bed."""
    patient = simulator.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found")
    return patient


@app.post("/api/patients/{patient_id}/vitals", response_model=PatientDetail)
def ingest_patient_vitals(patient_id: str, reading: VitalsReading):
    """Push a new vital/lab observation for a patient and recompute risk."""
    patient = simulator.push_vitals(patient_id, reading)
    if not patient:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found")
    return patient


@app.post("/api/patients/{patient_id}/simulate-event", response_model=PatientDetail)
def simulate_patient_event(patient_id: str, body: SimulateEventRequest):
    """Switch a patient's clinical trajectory (e.g. septic_shock, cardiac_arrest, recovering, stable)."""
    patient = simulator.set_scenario(patient_id, body.scenario)
    if not patient:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found")
    return patient


@app.post("/api/predict", response_model=PredictionResult)
def adhoc_predict(request: PredictRequest):
    """Run standalone multi-task prediction + attention attribution on manual vitals/labs."""
    return predict_patient_risk(request.vitals, request.history)


@app.get("/api/alerts", response_model=List[AlertItem])
def get_alerts(unacknowledged_only: bool = Query(False)):
    """Fetch early-warning clinical alerts."""
    if unacknowledged_only:
        return [a for a in simulator.alerts if not a.acknowledged]
    return simulator.alerts


@app.post("/api/alerts/{alert_id}/acknowledge", response_model=AlertItem)
def acknowledge_alert(alert_id: str):
    """Acknowledge an active early-warning alert."""
    alert = simulator.acknowledge_alert(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found")
    return alert


@app.get("/api/analytics/models")
def get_model_analytics(split: int = Query(0, ge=0, le=2)):
    """Return XGBoost vs. LSTM/GRU + Attention benchmarks from output/ artifacts."""
    return load_model_benchmarks(split=split)


@app.get("/api/analytics/features")
def get_feature_analytics(
    importance_type: str = Query("gain", pattern="^(gain|weight|cover)$"),
    limit: int = Query(15, ge=5, le=44),
):
    """Return top clinical feature importances from XGBoost MIMIC-III evaluation."""
    return {
        "importance_type": importance_type,
        "features": load_feature_importances(importance_type=importance_type, limit=limit),
    }


@app.websocket("/ws/vitals")
async def websocket_vitals_stream(websocket: WebSocket):
    """Push real-time patient summaries and alerts over WebSocket every 2.5 seconds."""
    await websocket.accept()
    try:
        while True:
            payload = {
                "patients": [p.model_dump() for p in simulator.list_patients()],
                "alerts": [a.model_dump() for a in simulator.alerts[:15]],
            }
            await websocket.send_json(payload)
            await asyncio.sleep(2.5)
    except WebSocketDisconnect:
        return
