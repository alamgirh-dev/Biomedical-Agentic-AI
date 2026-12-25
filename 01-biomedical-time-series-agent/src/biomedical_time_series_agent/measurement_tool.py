from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import neurokit2 as nk
import numpy as np


class ECGMeasurementError(ValueError):
    """Raised when ECG measurement input or processing is invalid."""


@dataclass(frozen=True, slots=True)
class ECGMeasurementResult:
    """Structured measurements extracted from one ECG lead."""

    record_name: str
    lead_name: str
    sampling_frequency_hz: int
    number_of_samples: int
    duration_seconds: float
    heart_rate_bpm: float | None
    r_peak_count: int
    wave_peaks_samples: dict[str, tuple[int, ...]]
    intervals_ms: dict[str, tuple[float, ...]]
    median_intervals_ms: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible measurement result."""

        return asdict(self)


def _extract_sample_positions(
    value: Any,
    signal_length: int,
) -> list[int | None]:
    """Convert NeuroKit event positions while preserving missing entries."""

    if value is None:
        return []

    try:
        positions = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return []

    result: list[int | None] = []

    for position in positions:
        if not np.isfinite(position):
            result.append(None)
            continue

        sample_index = int(position)

        if (
            not np.isclose(position, sample_index)
            or sample_index < 0
            or sample_index >= signal_length
        ):
            result.append(None)
            continue

        result.append(sample_index)

    return result


def _extract_wave_peaks(
    info: dict[str, Any],
    signal_length: int,
) -> dict[str, tuple[int, ...]]:
    """Extract available P, Q, R, S and T peak locations."""

    peak_keys = {
        "P": "ECG_P_Peaks",
        "Q": "ECG_Q_Peaks",
        "R": "ECG_R_Peaks",
        "S": "ECG_S_Peaks",
        "T": "ECG_T_Peaks",
    }

    peaks: dict[str, tuple[int, ...]] = {}

    for wave, key in peak_keys.items():
        positions = _extract_sample_positions(
            info.get(key),
            signal_length,
        )

        peaks[wave] = tuple(position for position in positions if position is not None)

    return peaks


def _calculate_aligned_intervals(
    start_positions: list[int | None],
    end_positions: list[int | None],
    sampling_frequency: int,
) -> tuple[float, ...]:
    """Calculate intervals only where NeuroKit event positions align."""

    if len(start_positions) != len(end_positions):
        return ()

    intervals: list[float] = []

    for start, end in zip(start_positions, end_positions, strict=True):
        if start is None or end is None:
            continue

        if end <= start:
            continue

        interval_ms = (end - start) * 1000.0 / sampling_frequency

        intervals.append(round(interval_ms, 3))

    return tuple(intervals)


def _extract_intervals(
    info: dict[str, Any],
    signal_length: int,
    sampling_frequency: int,
) -> dict[str, tuple[float, ...]]:
    """Extract PQRST and RR intervals from NeuroKit2 event positions."""

    event_keys = (
        "ECG_P_Onsets",
        "ECG_P_Offsets",
        "ECG_R_Onsets",
        "ECG_R_Offsets",
        "ECG_T_Onsets",
        "ECG_T_Offsets",
        "ECG_R_Peaks",
    )

    events = {
        key: _extract_sample_positions(
            info.get(key),
            signal_length,
        )
        for key in event_keys
    }

    rr_intervals: tuple[float, ...] = ()

    r_peaks = [position for position in events["ECG_R_Peaks"] if position is not None]

    if len(r_peaks) >= 2:
        rr_intervals = _calculate_aligned_intervals(
            r_peaks[:-1],
            r_peaks[1:],
            sampling_frequency,
        )

    return {
        "RR": rr_intervals,
        "PR": _calculate_aligned_intervals(
            events["ECG_P_Onsets"],
            events["ECG_R_Onsets"],
            sampling_frequency,
        ),
        "P_duration": _calculate_aligned_intervals(
            events["ECG_P_Onsets"],
            events["ECG_P_Offsets"],
            sampling_frequency,
        ),
        "QRS_duration": _calculate_aligned_intervals(
            events["ECG_R_Onsets"],
            events["ECG_R_Offsets"],
            sampling_frequency,
        ),
        "QT": _calculate_aligned_intervals(
            events["ECG_R_Onsets"],
            events["ECG_T_Offsets"],
            sampling_frequency,
        ),
        "T_duration": _calculate_aligned_intervals(
            events["ECG_T_Onsets"],
            events["ECG_T_Offsets"],
            sampling_frequency,
        ),
    }


def _calculate_medians(
    intervals: dict[str, tuple[float, ...]],
) -> dict[str, float | None]:
    """Calculate median values without inventing missing measurements."""

    return {
        name: (round(float(np.median(values)), 3) if values else None)
        for name, values in intervals.items()
    }


def measure_ecg_lead(
    signal: np.ndarray,
    sampling_frequency: float,
    *,
    record_name: str,
    lead_name: str,
) -> ECGMeasurementResult:
    """Measure PQRST-related features from one ECG lead using NeuroKit2."""

    if not isinstance(record_name, str) or not record_name.strip():
        raise ECGMeasurementError("Record name must not be empty.")

    if not isinstance(lead_name, str) or not lead_name.strip():
        raise ECGMeasurementError("Lead name must not be empty.")

    if isinstance(sampling_frequency, bool):
        raise ECGMeasurementError("Sampling frequency must be numeric.")

    try:
        frequency = float(sampling_frequency)
    except (TypeError, ValueError) as exc:
        raise ECGMeasurementError("Sampling frequency must be numeric.") from exc

    if not np.isfinite(frequency) or frequency <= 0 or not frequency.is_integer():
        raise ECGMeasurementError("Sampling frequency must be a positive integer.")

    sampling_rate = int(frequency)

    try:
        values = np.asarray(signal, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ECGMeasurementError("ECG signal must contain numeric values.") from exc

    if values.ndim != 1:
        raise ECGMeasurementError(
            f"Expected a single ECG lead; got shape {values.shape}."
        )

    if values.size == 0:
        raise ECGMeasurementError("ECG signal contains no samples.")

    if not np.isfinite(values).all():
        raise ECGMeasurementError("ECG signal contains NaN or infinite values.")

    try:
        processed_signals, info = nk.ecg_process(
            values,
            sampling_rate=sampling_rate,
        )
    except Exception as exc:
        raise ECGMeasurementError(
            f"NeuroKit2 ECG processing failed for "
            f"{record_name}, lead {lead_name}: {exc}"
        ) from exc

    if not isinstance(info, dict):
        raise ECGMeasurementError("NeuroKit2 returned invalid ECG metadata.")

    wave_peaks = _extract_wave_peaks(
        info,
        len(values),
    )

    intervals = _extract_intervals(
        info,
        len(values),
        sampling_rate,
    )

    heart_rate: float | None = None

    if "ECG_Rate" in processed_signals:
        rates = np.asarray(
            processed_signals["ECG_Rate"],
            dtype=np.float64,
        )

        finite_rates = rates[np.isfinite(rates)]

        if finite_rates.size:
            heart_rate = round(float(np.mean(finite_rates)), 3)

    result = ECGMeasurementResult(
        record_name=record_name,
        lead_name=lead_name,
        sampling_frequency_hz=sampling_rate,
        number_of_samples=int(values.size),
        duration_seconds=round(
            values.size / sampling_rate,
            3,
        ),
        heart_rate_bpm=heart_rate,
        r_peak_count=len(wave_peaks["R"]),
        wave_peaks_samples=wave_peaks,
        intervals_ms=intervals,
        median_intervals_ms=_calculate_medians(intervals),
    )

    return result
