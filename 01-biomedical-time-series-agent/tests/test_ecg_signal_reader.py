from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from biomedical_time_series_agent import ecg_signal_reader

LEADS = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)


def create_record_files(base_path: Path) -> None:
    """Create temporary files required by the reader."""

    base_path.with_suffix(".hea").write_text(
        "sample 12 100 1000\n",
        encoding="utf-8",
    )
    base_path.with_suffix(".dat").write_bytes(b"test")


def create_fake_record(
    signal: np.ndarray | None = None,
    *,
    sampling_frequency: float = 100.0,
    number_of_samples: int = 1000,
    number_of_leads: int = 12,
) -> SimpleNamespace:
    """Create a fake WFDB RecordData response."""

    if signal is None:
        signal = np.zeros(
            (number_of_samples, number_of_leads),
            dtype=np.float64,
        )

    channels = tuple(
        SimpleNamespace(name=lead, units="mV") for lead in LEADS[:number_of_leads]
    )

    return SimpleNamespace(
        signals=SimpleNamespace(values=signal),
        metadata=SimpleNamespace(
            fs=sampling_frequency,
            n_frames=number_of_samples,
            n_signals=number_of_leads,
            signals=channels,
        ),
    )


def test_read_ecg_record_returns_valid_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid WFDB record must return waveform and metadata."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    fake_record = create_fake_record()
    mock_reader = Mock(return_value=fake_record)

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        mock_reader,
    )

    ecg = ecg_signal_reader.read_ecg_record(base_path)

    assert ecg.record_name == "sample"
    assert ecg.signal.shape == (1000, 12)
    assert ecg.signal.dtype == np.float64
    assert ecg.number_of_samples == 1000
    assert ecg.number_of_leads == 12
    assert ecg.sampling_frequency == 100.0
    assert ecg.duration_seconds == 10.0
    assert ecg.lead_names == LEADS
    assert ecg.units == ("mV",) * 12

    mock_reader.assert_called_once_with(
        str(base_path),
        kind="physical",
        layout="uniform",
    )


def test_read_ecg_record_accepts_header_file_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path ending in .hea must resolve to the same record."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    mock_reader = Mock(return_value=create_fake_record())

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        mock_reader,
    )

    ecg_signal_reader.read_ecg_record(base_path.with_suffix(".hea"))

    mock_reader.assert_called_once_with(
        str(base_path),
        kind="physical",
        layout="uniform",
    )


@pytest.mark.parametrize(
    ("missing_extension", "existing_extension"),
    [
        (".hea", ".dat"),
        (".dat", ".hea"),
    ],
)
def test_read_ecg_record_rejects_missing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_extension: str,
    existing_extension: str,
) -> None:
    """Missing WFDB files must produce a clear error."""

    base_path = tmp_path / "sample"

    base_path.with_suffix(existing_extension).write_bytes(b"test")

    mock_reader = Mock()

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        mock_reader,
    )

    with pytest.raises(FileNotFoundError):
        ecg_signal_reader.read_ecg_record(base_path)

    mock_reader.assert_not_called()


def test_read_ecg_record_rejects_missing_signal_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing waveform values must be rejected."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    fake_record = create_fake_record(signal=None)
    fake_record.signals.values = None

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(
        ValueError,
        match="no signal values",
    ):
        ecg_signal_reader.read_ecg_record(base_path)


def test_read_ecg_record_rejects_invalid_signal_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A signal must be a two-dimensional array."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    invalid_signal = np.zeros(1000, dtype=np.float64)
    fake_record = create_fake_record(signal=invalid_signal)

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(ValueError, match="2D ECG signal"):
        ecg_signal_reader.read_ecg_record(base_path)


def test_read_ecg_record_rejects_non_finite_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NaN and infinite waveform values must be rejected."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    invalid_signal = np.zeros((1000, 12), dtype=np.float64)
    invalid_signal[0, 0] = np.nan

    fake_record = create_fake_record(signal=invalid_signal)

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        ecg_signal_reader.read_ecg_record(base_path)


def test_read_ecg_record_rejects_metadata_sample_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal sample count must match WFDB metadata."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    fake_record = create_fake_record(
        number_of_samples=999,
    )

    # Create a deliberate mismatch:
    # Signal contains 999 samples, but metadata declares 1000.
    fake_record.metadata.n_frames = 1000

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(
        ValueError,
        match="sample count does not match",
    ):
        ecg_signal_reader.read_ecg_record(base_path)


def test_read_ecg_record_rejects_invalid_sampling_frequency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sampling frequency must be positive and finite."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    fake_record = create_fake_record(
        sampling_frequency=0.0,
    )

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(
        ValueError,
        match="Invalid sampling frequency",
    ):
        ecg_signal_reader.read_ecg_record(base_path)


def test_read_ecg_record_rejects_metadata_lead_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal lead count must match WFDB metadata."""

    base_path = tmp_path / "sample"
    create_record_files(base_path)

    fake_record = create_fake_record(
        number_of_leads=11,
    )

    fake_record.signals.values = np.zeros(
        (1000, 12),
        dtype=np.float64,
    )

    monkeypatch.setattr(
        ecg_signal_reader.wfdb,
        "read_record",
        Mock(return_value=fake_record),
    )

    with pytest.raises(
        ValueError,
        match="lead count does not match",
    ):
        ecg_signal_reader.read_ecg_record(base_path)
