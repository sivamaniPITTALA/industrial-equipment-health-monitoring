"""FastAPI service exposing equipment telemetry status, prediction, and alerts."""

from __future__ import annotations

from dataclasses import asdict
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data_generator import SensorReading, generate_equipment_stream
from src.model import compute_health_prediction
from src.monitor import EquipmentMonitor

app = FastAPI(
    title="Industrial Equipment Health Monitoring API",
    version="1.0.0",
    description="Predictive maintenance health scoring and alerting service.",
)

monitor = EquipmentMonitor(window_size=5)

# Seed demo fleet telemetry at startup so /equipment and /alerts return live data.
for asset_id, seed, deg_start in (
    ("CNC-Spindle-01", 11, 180),
    ("Hydraulic-Press-02", 22, 95),
    ("Turbine-Blower-03", 33, 60),
    ("Conveyor-Drive-04", 44, 150),
):
    for sample in generate_equipment_stream(asset_id, steps=160, seed=seed, degradation_start=deg_start):
        monitor.ingest(sample)


class SensorPayload(BaseModel):
    equipment_id: str = Field(..., examples=["CNC-Spindle-01"])
    temperature_c: float = Field(..., examples=[72.5])
    vibration_rms: float = Field(..., examples=[2.3])
    pressure_bar: float = Field(..., examples=[5.8])
    rpm: float = Field(..., examples=[1760.0])
    current_amp: float = Field(..., examples=[13.4])


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/equipment")
def get_equipment_status() -> dict[str, dict]:
    return {eq_id: asdict(pred) for eq_id, pred in monitor.fleet_status().items()}


@app.post("/predict")
def predict_equipment_health(payload: SensorPayload) -> dict:
    reading = SensorReading(
        equipment_id=payload.equipment_id,
        step=0,
        temperature_c=payload.temperature_c,
        vibration_rms=payload.vibration_rms,
        pressure_bar=payload.pressure_bar,
        rpm=payload.rpm,
        current_amp=payload.current_amp,
        health_state="Unknown",
    )
    summary = monitor.ingest(reading)
    instant = compute_health_prediction(
        temperature_c=payload.temperature_c,
        vibration_rms=payload.vibration_rms,
        pressure_bar=payload.pressure_bar,
        rpm=payload.rpm,
        current_amp=payload.current_amp,
    )
    return {
        "equipment_id": payload.equipment_id,
        "instant": asdict(instant),
        "rolling_summary": asdict(summary),
    }


@app.get("/alerts")
def get_active_alerts() -> List[dict]:
    return [asdict(alert) for alert in monitor.active_alerts()]
