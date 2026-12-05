"""Unit tests for predictive health scoring and rolling alert engine."""

from src.data_generator import SensorReading, generate_equipment_stream
from src.model import compute_health_prediction
from src.monitor import EquipmentMonitor


def test_healthy_reading_scores_high() -> None:
    pred = compute_health_prediction(
        temperature_c=63.0,
        vibration_rms=1.7,
        pressure_bar=6.1,
        rpm=1800.0,
        current_amp=12.4,
    )
    assert pred.health_state == "Healthy"
    assert pred.health_score >= 90.0
    assert pred.anomalies == ()


def test_degraded_reading_triggers_critical_state() -> None:
    pred = compute_health_prediction(
        temperature_c=98.0,
        vibration_rms=7.4,
        pressure_bar=3.9,
        rpm=1400.0,
        current_amp=19.8,
    )
    assert pred.health_state == "Critical"
    assert pred.health_score < 45.0
    assert len(pred.anomalies) >= 3


def test_monitor_prioritizes_critical_alerts_first() -> None:
    monitor = EquipmentMonitor(window_size=3)
    for step in range(3):
        monitor.ingest(
            SensorReading(
                equipment_id="Pump-Warn",
                step=step,
                temperature_c=80.0,
                vibration_rms=4.2,
                pressure_bar=5.1,
                rpm=1680.0,
                current_amp=15.5,
                health_state="Warning",
            )
        )
        monitor.ingest(
            SensorReading(
                equipment_id="Turbine-Crit",
                step=step,
                temperature_c=99.0,
                vibration_rms=7.6,
                pressure_bar=3.8,
                rpm=1390.0,
                current_amp=20.0,
                health_state="Critical",
            )
        )

    alerts = monitor.active_alerts()
    assert len(alerts) == 2
    assert alerts[0].equipment_id == "Turbine-Crit"
    assert alerts[0].severity == "Critical"


def test_synthetic_stream_progresses_into_degradation() -> None:
    stream = generate_equipment_stream("CNC-01", steps=100, seed=7, degradation_start=50)
    assert len(stream) == 100
    assert stream[0].health_state == "Healthy"
    assert stream[-1].health_state == "Critical"
