from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

# File is inside src/biomedical_time_series_agent/.
# parents[2] resolves to the project root.
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_DIR / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

DEFAULT_RECORD_PATH = DATASET_DIR / "records100" / "00000" / "00001_lr"


@dataclass(frozen=True, slots=True)
class ECGSignal:
    """Loaded ECG waveform and its recording metadata."""

    record_name: str
    signal: np.ndarray
    sampling_frequency: float
    lead_names: tuple[str, ...]
    units: tuple[str, ...]

    @property
    def number_of_samples(self) -> int:
        return int(self.signal.shape[0])

    @property
    def number_of_leads(self) -> int:
        return int(self.signal.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.number_of_samples / self.sampling_frequency


def normalize_record_path(record_path: str | Path) -> Path:
    """Normalize a WFDB record path without its file extension."""

    path = Path(record_path).expanduser()

    if path.suffix.lower() in {".hea", ".dat"}:
        path = path.with_suffix("")

    return path


def read_ecg_record(record_path: str | Path) -> ECGSignal:
    """Read one ECG record using the current WFDB RecordData API."""

    base_path = normalize_record_path(record_path)

    header_path = base_path.with_suffix(".hea")
    signal_path = base_path.with_suffix(".dat")

    if not header_path.is_file():
        raise FileNotFoundError(f"ECG header file not found: {header_path}")

    if not signal_path.is_file():
        raise FileNotFoundError(f"ECG signal file not found: {signal_path}")

    record = wfdb.read_record(
        str(base_path),
        kind="physical",
        layout="uniform",
    )

    if record.signals.values is None:
        raise ValueError(f"WFDB returned no signal values: {base_path}")

    raw_signal = record.signals.values

    if np.ma.isMaskedArray(raw_signal):
        signal = np.asarray(
            np.ma.filled(raw_signal, np.nan),
            dtype=np.float64,
        )
    else:
        signal = np.asarray(raw_signal, dtype=np.float64)

    if signal.ndim != 2:
        raise ValueError(f"Expected a 2D ECG signal array; got shape {signal.shape}.")

    if signal.shape[0] == 0 or signal.shape[1] == 0:
        raise ValueError("ECG signal contains no samples or leads.")

    if not np.isfinite(signal).all():
        raise ValueError("ECG signal contains NaN or infinite values.")

    metadata = record.metadata

    sampling_frequency = float(metadata.fs)

    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError(f"Invalid sampling frequency: {sampling_frequency}")

    if signal.shape[0] != metadata.n_frames:
        raise ValueError(
            "Signal sample count does not match WFDB metadata: "
            f"{signal.shape[0]} vs {metadata.n_frames}."
        )

    if signal.shape[1] != metadata.n_signals:
        raise ValueError(
            "Signal lead count does not match WFDB metadata: "
            f"{signal.shape[1]} vs {metadata.n_signals}."
        )

    signal_metadata = metadata.signals

    lead_names = tuple(channel.name for channel in signal_metadata)
    units = tuple(channel.units for channel in signal_metadata)

    if len(lead_names) != signal.shape[1]:
        raise ValueError("Lead metadata does not match signal channel count.")

    if len(units) != signal.shape[1]:
        raise ValueError("Unit metadata does not match signal channel count.")

    return ECGSignal(
        record_name=base_path.name,
        signal=signal,
        sampling_frequency=sampling_frequency,
        lead_names=lead_names,
        units=units,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read and inspect a PTB-XL ECG record."
    )

    parser.add_argument(
        "record_path",
        nargs="?",
        type=Path,
        default=DEFAULT_RECORD_PATH,
        help=(
            "WFDB record base path. The default is the PTB-XL "
            "100 Hz sample record 00001_lr."
        ),
    )

    args = parser.parse_args()

    try:
        ecg = read_ecg_record(args.record_path)

        print("ECG SIGNAL READER")
        print("-----------------")
        print(f"Record name          : {ecg.record_name}")
        print(f"Signal shape         : {ecg.signal.shape}")
        print(f"Number of samples    : {ecg.number_of_samples}")
        print(f"Number of leads      : {ecg.number_of_leads}")
        print(f"Sampling frequency   : {ecg.sampling_frequency:g} Hz")
        print(f"Duration             : {ecg.duration_seconds:.2f} seconds")
        print(f"Signal data type     : {ecg.signal.dtype}")
        print(f"Lead names           : {', '.join(ecg.lead_names)}")
        print(f"Signal units         : {', '.join(ecg.units)}")

        print()
        print("ECG SIGNAL READING COMPLETED")

        return 0

    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    except Exception as exc:
        print(
            f"UNEXPECTED WFDB ERROR: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
