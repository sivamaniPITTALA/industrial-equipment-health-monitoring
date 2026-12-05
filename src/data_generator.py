"""Synthetic multi-sensor industrial equipment telemetry generator."""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class SensorReading:
    """Single timestamped telemetry sample from an industrial asset."""

    equipment_id: str
    step: int
    temperature_c: float
    vibration_rms: float
    pressure_bar: float
    rpm: float
    current_amp: float
    health_state: str  # Healthy | Warning | Critical


def generate_equipment_stream(
    equipment_id: str,
    steps: int = 200,
    seed: int = 42,
    degradation_start: int | None = None,
) -> List[SensorReading]:
    """Generate a synthetic sensor stream with optional progressive wear."""
    rng = random.Random(seed)
    deg_start = degradation_start if degradation_start is not None else int(steps * 0.55)
    readings: List[SensorReading] = []

    for step in range(steps):
        wear = 0.0
        if step >= deg_start:
            wear = min(1.0, (step - deg_start) / max(1, steps - deg_start))

        cycle = math.sin(step * 0.15)
        temp = 62.0 + 4.0 * cycle + 34.0 * wear + rng.gauss(0.0, 1.2)
        vibration = 1.6 + 0.3 * abs(cycle) + 5.8 * (wear ** 1.3) + rng.gauss(0.0, 0.15)
        pressure = 6.2 - 1.9 * wear + rng.gauss(0.0, 0.08)
        rpm = 1800.0 - 240.0 * wear + 18.0 * cycle + rng.gauss(0.0, 10.0)
        current = 12.5 + 6.5 * wear + rng.gauss(0.0, 0.35)

        if wear >= 0.72:
            state = "Critical"
        elif wear >= 0.32:
            state = "Warning"
        else:
            state = "Healthy"

        readings.append(
            SensorReading(
                equipment_id=equipment_id,
                step=step,
                temperature_c=round(temp, 2),
                vibration_rms=round(max(0.1, vibration), 3),
                pressure_bar=round(max(0.5, pressure), 2),
                rpm=round(max(0.0, rpm), 1),
                current_amp=round(max(0.5, current), 2),
                health_state=state,
            )
        )
    return readings


def write_csv(readings: Iterable[SensorReading], output_path: Path) -> None:
    """Write generated readings to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(readings)
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic equipment telemetry CSV.")
    parser.add_argument("--equipment-id", default="CNC-Spindle-01")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/telemetry.csv"))
    args = parser.parse_args()

    stream = generate_equipment_stream(args.equipment_id, steps=args.samples, seed=args.seed)
    write_csv(stream, args.out)
    print(f"Wrote {len(stream)} samples to {args.out}")


if __name__ == "__main__":
    main()
