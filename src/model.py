"""Predictive maintenance health scoring and optional 1D-CNN fault classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

HEALTH_LABELS = ("Healthy", "Warning", "Critical")

# Nominal operating baselines and penalty weights for each sensor channel.
SENSOR_WEIGHTS = {
    "temperature_c": (65.0, 32.0, 0.30),
    "vibration_rms": (1.8, 5.2, 0.35),
    "pressure_bar": (6.0, 2.2, 0.15),
    "current_amp": (12.5, 6.5, 0.20),
}


@dataclass(frozen=True)
class HealthPrediction:
    """Predicted equipment health score, state label, and estimated RUL."""

    health_score: float
    health_state: str
    estimated_rul_hours: float
    anomalies: tuple[str, ...]


def compute_health_prediction(
    temperature_c: float,
    vibration_rms: float,
    pressure_bar: float,
    rpm: float,
    current_amp: float,
) -> HealthPrediction:
    """Score a single sensor reading into a 0-100 health index and fault state."""
    values = {
        "temperature_c": temperature_c,
        "vibration_rms": vibration_rms,
        "pressure_bar": pressure_bar,
        "current_amp": current_amp,
    }

    weighted_penalty = 0.0
    anomalies: list[str] = []

    for channel, (baseline, span, weight) in SENSOR_WEIGHTS.items():
        val = values[channel]
        if channel == "pressure_bar":
            deviation = max(0.0, baseline - val)
        else:
            deviation = max(0.0, val - baseline)
        ratio = min(1.25, deviation / span)
        weighted_penalty += ratio * weight * 100.0
        if ratio >= 0.45:
            anomalies.append(f"{channel}={val}")

    if rpm < 1450.0:
        weighted_penalty += min(20.0, (1450.0 - rpm) / 25.0)
        anomalies.append(f"rpm={rpm}")

    score = round(max(0.0, min(100.0, 100.0 - weighted_penalty)), 2)

    if score < 45.0:
        state = "Critical"
    elif score < 75.0:
        state = "Warning"
    else:
        state = "Healthy"

    estimated_rul_hours = round(max(2.0, (score / 100.0) ** 1.4 * 720.0), 1)
    return HealthPrediction(
        health_score=score,
        health_state=state,
        estimated_rul_hours=estimated_rul_hours,
        anomalies=tuple(anomalies),
    )


def build_cnn_classifier(num_features: int = 5, num_classes: int = 3):
    """Build a lightweight 1D-CNN classifier for multi-sensor time windows.

    Requires PyTorch when called; kept optional so core scoring works standalone.
    """
    import torch.nn as nn

    class EquipmentHealthCNN(nn.Module):
        """1D-CNN over sliding telemetry windows (batch, channels, window_len)."""

        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(num_features, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    return EquipmentHealthCNN()


def summarize_window(predictions: Sequence[HealthPrediction]) -> HealthPrediction:
    """Aggregate a sliding window of predictions into the latest consolidated state."""
    if not predictions:
        raise ValueError("predictions window must not be empty")

    avg_score = round(sum(p.health_score for p in predictions) / len(predictions), 2)
    min_rul = min(p.estimated_rul_hours for p in predictions)
    seen_anomalies = tuple(dict.fromkeys(a for p in predictions for a in p.anomalies))

    if avg_score < 45.0:
        state = "Critical"
    elif avg_score < 75.0:
        state = "Warning"
    else:
        state = "Healthy"

    return HealthPrediction(
        health_score=avg_score,
        health_state=state,
        estimated_rul_hours=min_rul,
        anomalies=seen_anomalies,
    )
