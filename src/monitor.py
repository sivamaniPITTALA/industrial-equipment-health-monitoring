"""Sliding-window equipment telemetry monitor and maintenance alert scheduler."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List

from src.data_generator import SensorReading
from src.model import HealthPrediction, compute_health_prediction, summarize_window


@dataclass(frozen=True)
class MaintenanceAlert:
    """Actionable maintenance alert generated when equipment degrades."""

    equipment_id: str
    severity: str  # Warning | Critical
    health_score: float
    estimated_rul_hours: float
    recommended_action: str
    flagged_channels: tuple[str, ...]


class EquipmentMonitor:
    """Tracks rolling telemetry windows and emits prioritized maintenance alerts."""

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = window_size
        self._windows: Dict[str, Deque[HealthPrediction]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._latest_reading: Dict[str, SensorReading] = {}

    def ingest(self, reading: SensorReading) -> HealthPrediction:
        """Ingest one sensor reading and return the updated rolling health summary."""
        pred = compute_health_prediction(
            temperature_c=reading.temperature_c,
            vibration_rms=reading.vibration_rms,
            pressure_bar=reading.pressure_bar,
            rpm=reading.rpm,
            current_amp=reading.current_amp,
        )
        self._windows[reading.equipment_id].append(pred)
        self._latest_reading[reading.equipment_id] = reading
        return summarize_window(list(self._windows[reading.equipment_id]))

    def fleet_status(self) -> Dict[str, HealthPrediction]:
        """Return the latest aggregated health prediction for every tracked asset."""
        return {
            eq_id: summarize_window(list(window))
            for eq_id, window in self._windows.items()
            if window
        }

    def active_alerts(self) -> List[MaintenanceAlert]:
        """Return alerts sorted with Critical issues first."""
        alerts: List[MaintenanceAlert] = []
        for eq_id, summary in self.fleet_status().items():
            if summary.health_state == "Healthy":
                continue
            action = (
                "Schedule immediate inspection and halt high-load operation"
                if summary.health_state == "Critical"
                else "Plan preventive bearing/thermal check on next shift"
            )
            alerts.append(
                MaintenanceAlert(
                    equipment_id=eq_id,
                    severity=summary.health_state,
                    health_score=summary.health_score,
                    estimated_rul_hours=summary.estimated_rul_hours,
                    recommended_action=action,
                    flagged_channels=summary.anomalies,
                )
            )
        severity_rank = {"Critical": 0, "Warning": 1}
        alerts.sort(key=lambda a: (severity_rank.get(a.severity, 2), a.health_score))
        return alerts
