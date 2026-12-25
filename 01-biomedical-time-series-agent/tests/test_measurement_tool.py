from __future__ import annotations

from pathlib import Path

import pytest

from biomedical_time_series_agent.ecg_signal_reader import read_ecg_record
from biomedical_time_series_agent.measurement_tool import measure_ecg_lead

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_DIR / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

RECORDS = [
    pytest.param(
        DATASET_DIR / "records100" / "00000" / "00001_lr",
        100,
        id="ptbxl-100hz",
    ),
    pytest.param(
        DATASET_DIR / "records500" / "00000" / "00001_hr",
        500,
        id="ptbxl-500hz",
    ),
]


@pytest.mark.parametrize(
    ("record_path", "expected_sampling_frequency"),
    RECORDS,
)
def test_measurement_tool_on_real_ptbxl_record(
    record_path: Path,
    expected_sampling_frequency: int,
) -> None:
    """Verify ECG reading and measurement on an actual PTB-XL record."""

    ecg = read_ecg_record(record_path)

    assert ecg.sampling_frequency == expected_sampling_frequency
    assert ecg.duration_seconds == 10.0
    assert ecg.number_of_leads == 12

    lead_index = ecg.lead_names.index("II")

    result = measure_ecg_lead(
        ecg.signal[:, lead_index],
        ecg.sampling_frequency,
        record_name=ecg.record_name,
        lead_name="II",
    )

    assert result.record_name == ecg.record_name
    assert result.lead_name == "II"
    assert result.sampling_frequency_hz == expected_sampling_frequency
    assert result.number_of_samples == ecg.number_of_samples
    assert result.duration_seconds == 10.0

    assert result.heart_rate_bpm is not None
    assert result.heart_rate_bpm > 0

    assert result.r_peak_count > 0

    expected_waves = {"P", "Q", "R", "S", "T"}

    assert set(result.wave_peaks_samples) == expected_waves

    for wave in expected_waves:
        assert result.wave_peaks_samples[wave]
        assert all(
            0 <= position < ecg.number_of_samples
            for position in result.wave_peaks_samples[wave]
        )

    expected_intervals = {
        "RR",
        "PR",
        "P_duration",
        "QRS_duration",
        "QT",
        "T_duration",
    }

    assert set(result.intervals_ms) == expected_intervals

    for interval_name, values in result.intervals_ms.items():
        assert all(value > 0 for value in values), interval_name

    assert set(result.median_intervals_ms) == expected_intervals

    serialized = result.to_dict()

    assert serialized["sampling_frequency_hz"] == expected_sampling_frequency
    assert serialized["record_name"] == ecg.record_name
