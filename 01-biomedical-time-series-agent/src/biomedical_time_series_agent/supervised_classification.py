"""Train, evaluate, and run a PTB-XL five-superclass ECG classifier."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wfdb
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_DIR = (
    PROJECT_ROOT / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)
DEFAULT_LABELS_CSV = PROJECT_ROOT / "artifacts" / "ptbxl_labels.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "supervised_classification"

LABEL_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
LABEL_COLUMNS = tuple(f"label_{name}" for name in LABEL_NAMES)

SAMPLE_RATE_HZ = 100
EXPECTED_SAMPLES = 1000
EXPECTED_LEADS = 12

# Bounded smoke-test configuration.
SMOKE_MAX_RECORDS_PER_SPLIT = 16
SMOKE_EPOCHS = 1
SMOKE_BATCH_SIZE = 8
SMOKE_RUNTIME_LIMIT_SECONDS = 15 * 60


def _check_deadline(
    deadline: float | None,
    stage: str,
) -> None:
    """Stop a bounded smoke test when its runtime deadline is exceeded."""

    if deadline is None:
        return

    if time.monotonic() >= deadline:
        raise TimeoutError(
            f"Smoke test exceeded its "
            f"{SMOKE_RUNTIME_LIMIT_SECONDS}-second runtime limit "
            f"during: {stage}."
        )


@dataclass(frozen=True)
class ECGRecord:
    ecg_id: int
    fold: int
    record_path: Path
    labels: tuple[int, ...]


@dataclass(frozen=True)
class Standardizer:
    mean: tuple[float, ...]
    std: tuple[float, ...]


class ECGMultiLabelCNN(nn.Module):
    """12-lead 1D CNN returning five independent class logits."""

    def __init__(self, num_classes: int = len(LABEL_NAMES)) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                EXPECTED_LEADS,
                32,
                kernel_size=15,
                stride=2,
                padding=7,
                bias=False,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        if signals.ndim != 3:
            raise ValueError("ECG batch must have shape [batch, leads, samples].")

        if signals.shape[1] != EXPECTED_LEADS:
            raise ValueError(
                f"Expected {EXPECTED_LEADS} leads, received {signals.shape[1]}."
            )

        return self.classifier(self.features(signals))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)

        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        return list(reader)


def _parse_integer(value: Any, field_name: str) -> int:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer value in {field_name}: {value!r}") from exc

    if not math.isfinite(parsed) or not parsed.is_integer():
        raise ValueError(f"Invalid integer value in {field_name}: {value!r}")

    return int(parsed)


def _parse_binary_label(
    value: Any,
    column: str,
    ecg_id: int,
) -> int:
    normalized = str(value).strip().lower()

    if normalized in {"true", "yes"}:
        return 1

    if normalized in {"false", "no"}:
        return 0

    try:
        number = float(normalized)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid value for {column} in ECG {ecg_id}: {value!r}"
        ) from exc

    if not math.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError(
            f"{column} must contain only 0/1 values; ECG {ecg_id} has {value!r}."
        )

    return int(number)


def _resolve_record_path(
    dataset_dir: Path,
    relative_path: str,
    ecg_id: int,
) -> Path:
    normalized = relative_path.strip().replace("\\", "/")

    if not normalized:
        raise ValueError(f"Missing filename_lr for ECG {ecg_id}.")

    record_path = (dataset_dir / normalized).resolve()
    resolved_root = dataset_dir.resolve()

    if not record_path.is_relative_to(resolved_root):
        raise ValueError(f"ECG {ecg_id} record path escapes the dataset directory.")

    if record_path.suffix.lower() in {".hea", ".dat"}:
        record_path = record_path.with_suffix("")

    header_path = record_path.with_suffix(".hea")
    signal_path = record_path.with_suffix(".dat")

    if not header_path.is_file() or not signal_path.is_file():
        raise FileNotFoundError(
            f"ECG {ecg_id} is missing its WFDB .hea/.dat pair: {record_path}"
        )

    return record_path


def load_records(
    dataset_dir: Path,
    metadata_csv: Path,
    labels_csv: Path,
    deadline: float | None = None,
) -> tuple[list[ECGRecord], int]:
    """Join PTB-XL metadata and prepared labels by ecg_id."""

    _check_deadline(deadline, "loading PTB-XL metadata")

    metadata_rows = _read_csv(metadata_csv)
    label_rows = _read_csv(labels_csv)

    if not metadata_rows:
        raise ValueError("PTB-XL metadata contains no records.")

    if not label_rows:
        raise ValueError("Prepared PTB-XL labels contain no records.")

    metadata_required = {
        "ecg_id",
        "strat_fold",
        "filename_lr",
    }

    label_required = {
        "ecg_id",
        *LABEL_COLUMNS,
    }

    metadata_fields = set(metadata_rows[0])
    label_fields = set(label_rows[0])

    missing_metadata = metadata_required - metadata_fields
    missing_labels = label_required - label_fields

    if missing_metadata:
        raise ValueError(
            "PTB-XL metadata is missing required columns: "
            + ", ".join(sorted(missing_metadata))
        )

    if missing_labels:
        raise ValueError(
            "Prepared label CSV is missing required columns: "
            + ", ".join(sorted(missing_labels))
        )

    metadata_by_id: dict[int, dict[str, str]] = {}

    for row in metadata_rows:
        _check_deadline(deadline, "processing PTB-XL metadata")

        ecg_id = _parse_integer(
            row.get("ecg_id"),
            "metadata.ecg_id",
        )

        if ecg_id in metadata_by_id:
            raise ValueError(f"Duplicate ecg_id in PTB-XL metadata: {ecg_id}")

        metadata_by_id[ecg_id] = row

    labels_by_id: dict[int, tuple[int, ...]] = {}

    for row in label_rows:
        _check_deadline(deadline, "processing prepared ECG labels")

        ecg_id = _parse_integer(
            row.get("ecg_id"),
            "labels.ecg_id",
        )

        if ecg_id in labels_by_id:
            raise ValueError(f"Duplicate ecg_id in prepared labels: {ecg_id}")

        labels_by_id[ecg_id] = tuple(
            _parse_binary_label(
                row.get(column),
                column,
                ecg_id,
            )
            for column in LABEL_COLUMNS
        )

    # Every metadata record must have a corresponding prepared-label row.
    missing_label_ids = sorted(set(metadata_by_id) - set(labels_by_id))

    if missing_label_ids:
        preview = ", ".join(str(item) for item in missing_label_ids[:10])

        raise ValueError(
            f"{len(missing_label_ids)} metadata ECG IDs are absent "
            f"from prepared labels: {preview}"
        )

    # Every prepared-label record must have a corresponding metadata row.
    unknown_ids = sorted(set(labels_by_id) - set(metadata_by_id))

    if unknown_ids:
        preview = ", ".join(str(item) for item in unknown_ids[:10])

        raise ValueError(
            f"{len(unknown_ids)} prepared-label ECG IDs are absent "
            f"from metadata: {preview}"
        )

    records: list[ECGRecord] = []
    excluded_unlabelled = 0

    for ecg_id, labels in labels_by_id.items():
        _check_deadline(deadline, "resolving ECG record paths")

        # All-zero targets are not silently treated as confirmed negatives.
        if not any(labels):
            excluded_unlabelled += 1
            continue

        metadata = metadata_by_id[ecg_id]

        fold = _parse_integer(
            metadata.get("strat_fold"),
            "metadata.strat_fold",
        )

        if fold not in range(1, 11):
            raise ValueError(f"Unexpected strat_fold={fold} for ECG {ecg_id}.")

        record_path = _resolve_record_path(
            dataset_dir,
            metadata.get("filename_lr", ""),
            ecg_id,
        )

        records.append(
            ECGRecord(
                ecg_id=ecg_id,
                fold=fold,
                record_path=record_path,
                labels=labels,
            )
        )

    if not records:
        raise ValueError(
            "No labelled PTB-XL records remain after joining metadata and labels."
        )

    return (
        sorted(records, key=lambda item: item.ecg_id),
        excluded_unlabelled,
    )


def read_ecg_signal(
    record_path: Path,
    ecg_id: int,
) -> np.ndarray:
    """Read one 100 Hz, 12-lead, 10-second ECG."""

    record = wfdb.rdrecord(
        str(record_path),
        physical=True,
    )

    signal = record.p_signal

    if signal is None:
        raise ValueError(f"WFDB returned no physical signal for ECG {ecg_id}.")

    signal = np.asarray(signal, dtype=np.float32)

    if signal.shape != (
        EXPECTED_SAMPLES,
        EXPECTED_LEADS,
    ):
        raise ValueError(
            f"ECG {ecg_id} has shape {signal.shape}; expected "
            f"({EXPECTED_SAMPLES}, {EXPECTED_LEADS}) from records100."
        )

    if not np.isclose(float(record.fs), SAMPLE_RATE_HZ):
        raise ValueError(
            f"ECG {ecg_id} has sampling frequency {record.fs}; "
            f"expected {SAMPLE_RATE_HZ} Hz."
        )

    if not np.isfinite(signal).all():
        raise ValueError(f"ECG {ecg_id} contains non-finite signal values.")

    return signal


class ECGClassifier:
    """Load a saved PTB-XL classifier and predict five independent labels.

    The checkpoint must be produced by ``train_and_evaluate`` in this module.
    Input signals use the same physical-unit, 100 Hz, 12-lead, 10-second
    representation used by the training pipeline.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: torch.device | str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Classifier checkpoint does not exist: {self.checkpoint_path}"
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for ECG inference, but CUDA is unavailable."
            )

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            raise ValueError(
                f"Unable to read classifier checkpoint: {self.checkpoint_path}"
            ) from exc

        self._validate_checkpoint_metadata(checkpoint)

        raw_standardizer = checkpoint["standardizer"]
        self.standardizer = self._restore_standardizer(raw_standardizer)

        state_dict = checkpoint["model_state_dict"]
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint model_state_dict must be a mapping.")

        self.model = ECGMultiLabelCNN()

        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                "Checkpoint weights do not match the ECGMultiLabelCNN architecture."
            ) from exc

        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _validate_checkpoint_metadata(checkpoint: Any) -> None:
        if not isinstance(checkpoint, dict):
            raise ValueError("Classifier checkpoint must contain a mapping.")

        if checkpoint.get("format_version") != 1:
            raise ValueError(
                "Unsupported classifier checkpoint format; expected format_version=1."
            )

        if checkpoint.get("architecture") != "ECGMultiLabelCNN":
            raise ValueError(
                "Unsupported classifier architecture; expected ECGMultiLabelCNN."
            )

        expected_metadata = {
            "input_leads": EXPECTED_LEADS,
            "input_samples": EXPECTED_SAMPLES,
            "sample_rate_hz": SAMPLE_RATE_HZ,
        }

        for field_name, expected_value in expected_metadata.items():
            if checkpoint.get(field_name) != expected_value:
                raise ValueError(
                    f"Checkpoint {field_name} is {checkpoint.get(field_name)!r}; "
                    f"expected {expected_value}."
                )

        label_names = checkpoint.get("label_names")
        if not isinstance(label_names, (list, tuple)):
            raise ValueError("Checkpoint label_names must be a list or tuple.")

        if tuple(label_names) != LABEL_NAMES:
            raise ValueError(
                "Checkpoint labels do not match the expected PTB-XL native "
                "five-superclass order: " + ", ".join(LABEL_NAMES) + "."
            )

        if "standardizer" not in checkpoint:
            raise ValueError("Checkpoint is missing its saved standardizer.")

        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint is missing model_state_dict.")

    @staticmethod
    def _restore_standardizer(raw_standardizer: Any) -> Standardizer:
        if not isinstance(raw_standardizer, dict):
            raise ValueError("Checkpoint standardizer must be a mapping.")

        if "mean" not in raw_standardizer or "std" not in raw_standardizer:
            raise ValueError("Checkpoint standardizer must contain mean and std.")

        try:
            mean = tuple(float(value) for value in raw_standardizer["mean"])
            std = tuple(float(value) for value in raw_standardizer["std"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint standardizer values must be numeric sequences."
            ) from exc

        if len(mean) != EXPECTED_LEADS or len(std) != EXPECTED_LEADS:
            raise ValueError(
                f"Checkpoint standardizer must contain {EXPECTED_LEADS} "
                "per-lead mean and standard-deviation values."
            )

        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Checkpoint standardizer contains non-finite values.")

        if any(value <= 0 for value in std):
            raise ValueError(
                "Checkpoint standardizer standard deviations must be positive."
            )

        mean_float32 = np.asarray(mean, dtype=np.float32)
        std_float32 = np.asarray(std, dtype=np.float32)
        if not np.isfinite(mean_float32).all() or not np.isfinite(std_float32).all():
            raise ValueError(
                "Checkpoint standardizer values cannot be represented as float32."
            )

        if np.any(std_float32 <= 0):
            raise ValueError(
                "Checkpoint standardizer standard deviations must remain positive "
                "when represented as float32."
            )

        return Standardizer(mean=mean, std=std)

    def predict_record(
        self,
        record_path: Path | str,
        ecg_id: int,
    ) -> dict[str, float]:
        """Read a WFDB record and return its five label probabilities."""

        signal = read_ecg_signal(
            Path(record_path).expanduser(),
            ecg_id,
        )

        return self.predict_signal(
            signal,
            sampling_frequency_hz=SAMPLE_RATE_HZ,
        )

    def predict_signal(
        self,
        signal: np.ndarray,
        sampling_frequency_hz: float,
    ) -> dict[str, float]:
        """Predict five independent labels for one physical ECG signal.

        Args:
            signal: ECG samples shaped ``[1000, 12]`` in the same physical
                units and lead order used by the training records.
            sampling_frequency_hz: Sampling frequency of ``signal``.

        Returns:
            A mapping from each PTB-XL native superclass name to its sigmoid
            probability. The values are independent and do not sum to one.
        """

        try:
            actual_sampling_frequency = float(sampling_frequency_hz)
        except (TypeError, ValueError) as exc:
            raise ValueError("Sampling frequency must be numeric.") from exc

        if not math.isfinite(actual_sampling_frequency) or not math.isclose(
            actual_sampling_frequency,
            SAMPLE_RATE_HZ,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f"ECG sampling frequency is {sampling_frequency_hz!r}; "
                f"expected {SAMPLE_RATE_HZ} Hz."
            )

        try:
            signal_array = np.asarray(signal, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("ECG signal must be a numeric array.") from exc

        expected_shape = (EXPECTED_SAMPLES, EXPECTED_LEADS)
        if signal_array.shape != expected_shape:
            raise ValueError(
                f"ECG signal has shape {signal_array.shape}; expected {expected_shape}."
            )

        if not np.isfinite(signal_array).all():
            raise ValueError("ECG signal contains non-finite values.")

        mean = np.asarray(self.standardizer.mean, dtype=np.float32)
        std = np.asarray(self.standardizer.std, dtype=np.float32)
        normalized_signal = (signal_array - mean) / std

        if not np.isfinite(normalized_signal).all():
            raise ValueError("Normalized ECG signal contains non-finite values.")

        model_input = torch.from_numpy(
            np.ascontiguousarray(normalized_signal.T, dtype=np.float32)
        ).unsqueeze(0)
        model_input = model_input.to(self.device)

        with torch.inference_mode():
            logits = self.model(model_input)

            expected_output_shape = (1, len(LABEL_NAMES))
            if tuple(logits.shape) != expected_output_shape:
                raise RuntimeError(
                    f"Classifier returned shape {tuple(logits.shape)}; "
                    f"expected {expected_output_shape}."
                )

            probabilities = torch.sigmoid(logits)[0].cpu().numpy()

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Classifier returned non-finite probabilities.")

        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise RuntimeError("Classifier returned probabilities outside [0, 1].")

        return {
            label: float(probabilities[index])
            for index, label in enumerate(LABEL_NAMES)
        }


def _select_spread_records(
    records: Sequence[ECGRecord],
    max_records: int,
) -> list[ECGRecord]:
    """Select a deterministic, evenly distributed subset of a split."""

    if max_records < 1:
        raise ValueError("max_records must be at least 1.")

    if len(records) <= max_records:
        return list(records)

    indices = np.linspace(
        0,
        len(records) - 1,
        num=max_records,
        dtype=np.int64,
    )

    return [records[int(index)] for index in indices]


def _select_smoke_training_records(
    records: Sequence[ECGRecord],
    max_records: int,
) -> list[ECGRecord]:
    """Select a bounded training subset covering positive and negative labels."""

    if max_records < 1:
        raise ValueError("max_records must be at least 1.")

    if not records:
        raise ValueError("Smoke training split contains no records.")

    required_coverage = {
        (label_index, label_value)
        for label_index in range(len(LABEL_NAMES))
        for label_value in (0, 1)
    }

    remaining = list(records)
    selected: list[ECGRecord] = []

    while required_coverage and len(selected) < max_records:
        best_record: ECGRecord | None = None
        best_gain = 0

        for record in remaining:
            if len(record.labels) != len(LABEL_NAMES):
                raise ValueError(
                    f"ECG {record.ecg_id} does not contain {len(LABEL_NAMES)} labels."
                )

            gain = sum(
                (label_index, label_value) in required_coverage
                for label_index, label_value in enumerate(record.labels)
            )

            if gain > best_gain or (
                gain == best_gain
                and gain > 0
                and best_record is not None
                and record.ecg_id < best_record.ecg_id
            ):
                best_record = record
                best_gain = gain

        if best_record is None or best_gain == 0:
            break

        selected.append(best_record)
        remaining.remove(best_record)

        for label_index, label_value in enumerate(best_record.labels):
            required_coverage.discard((label_index, label_value))

    if required_coverage:
        missing = [
            f"{LABEL_NAMES[label_index]}={'positive' if label_value else 'negative'}"
            for label_index, label_value in sorted(required_coverage)
        ]

        raise ValueError(
            "Unable to build the smoke training subset within "
            f"{max_records} records. Missing label coverage: " + ", ".join(missing)
        )

    selected_ids = {record.ecg_id for record in selected}

    for record in records:
        if len(selected) >= max_records:
            break

        if record.ecg_id not in selected_ids:
            selected.append(record)
            selected_ids.add(record.ecg_id)

    return sorted(selected, key=lambda item: item.ecg_id)


def _summarize_label_coverage(
    records: Sequence[ECGRecord],
) -> dict[str, dict[str, int]]:
    """Count positive and negative examples for each label."""

    if not records:
        raise ValueError("Cannot summarize label coverage for an empty split.")

    targets = np.asarray(
        [record.labels for record in records],
        dtype=np.int64,
    )

    return {
        label: {
            "positive": int(targets[:, index].sum()),
            "negative": int(len(records) - targets[:, index].sum()),
        }
        for index, label in enumerate(LABEL_NAMES)
    }


def fit_standardizer(
    train_records: Sequence[ECGRecord],
    deadline: float | None = None,
) -> Standardizer:
    """Fit per-lead statistics using training-fold ECGs only."""

    if not train_records:
        raise ValueError("Cannot fit signal normalization without training records.")

    sums = np.zeros(EXPECTED_LEADS, dtype=np.float64)
    squared_sums = np.zeros(EXPECTED_LEADS, dtype=np.float64)
    sample_count = 0

    for index, item in enumerate(train_records, start=1):
        _check_deadline(deadline, "fitting signal normalization")

        signal = read_ecg_signal(
            item.record_path,
            item.ecg_id,
        ).astype(np.float64)

        sums += signal.sum(axis=0)
        squared_sums += np.square(signal).sum(axis=0)
        sample_count += signal.shape[0]

        if index % 2000 == 0:
            print(f"Normalization scan: {index}/{len(train_records)} training ECGs")

    _check_deadline(deadline, "completing signal normalization")

    mean = sums / sample_count

    variance = np.maximum(
        (squared_sums / sample_count) - np.square(mean),
        1e-8,
    )

    std = np.sqrt(variance)

    return Standardizer(
        mean=tuple(float(value) for value in mean),
        std=tuple(float(value) for value in std),
    )


class PTBXLDataset(Dataset):
    def __init__(
        self,
        records: Sequence[ECGRecord],
        standardizer: Standardizer,
    ) -> None:
        self.records = tuple(records)

        self.mean = np.asarray(
            standardizer.mean,
            dtype=np.float32,
        )

        self.std = np.asarray(
            standardizer.std,
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.records[index]

        signal = read_ecg_signal(
            item.record_path,
            item.ecg_id,
        )

        signal = (signal - self.mean) / self.std

        signal = np.ascontiguousarray(
            signal.T,
            dtype=np.float32,
        )

        labels = np.asarray(
            item.labels,
            dtype=np.float32,
        )

        return (
            torch.from_numpy(signal),
            torch.from_numpy(labels),
        )


def _calculate_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int64)

    actual = targets.astype(np.int64)

    per_class: dict[str, dict[str, float | int]] = {}

    total_tp = 0
    total_fp = 0
    total_fn = 0

    class_f1_scores: list[float] = []

    for index, label in enumerate(LABEL_NAMES):
        truth = actual[:, index]
        predicted = predictions[:, index]

        tp = int(
            np.logical_and(
                truth == 1,
                predicted == 1,
            ).sum()
        )

        fp = int(
            np.logical_and(
                truth == 0,
                predicted == 1,
            ).sum()
        )

        fn = int(
            np.logical_and(
                truth == 1,
                predicted == 0,
            ).sum()
        )

        precision = tp / (tp + fp) if tp + fp else 0.0

        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        per_class[label] = {
            "support": int(truth.sum()),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        class_f1_scores.append(f1)

        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0

    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0

    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )

    return {
        "threshold": threshold,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(class_f1_scores)),
        "exact_match_accuracy": float(np.all(predictions == actual, axis=1).mean()),
        "per_class": per_class,
    }


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    deadline: float | None = None,
) -> tuple[
    float,
    np.ndarray | None,
    np.ndarray | None,
]:
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_items = 0

    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    for signals, targets in loader:
        _check_deadline(
            deadline,
            "model training" if training else "model evaluation",
        )

        signals = signals.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(signals)
            loss = criterion(logits, targets)

            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    "Model produced a non-finite loss during "
                    f"{'training' if training else 'evaluation'}."
                )

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

        batch_size = targets.shape[0]

        total_loss += float(loss.detach().item()) * batch_size

        total_items += batch_size

        if not training:
            probabilities = torch.sigmoid(logits).detach().cpu().numpy()

            if not np.isfinite(probabilities).all():
                raise FloatingPointError(
                    "Model produced non-finite probabilities during evaluation."
                )

            all_targets.append(targets.detach().cpu().numpy())
            all_probabilities.append(probabilities)

    if total_items == 0:
        raise ValueError("A data split produced no batches.")

    average_loss = total_loss / total_items

    if not math.isfinite(average_loss):
        raise FloatingPointError("Epoch produced a non-finite average loss.")

    if training:
        return average_loss, None, None

    return (
        average_loss,
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_probabilities, axis=0),
    )


def _save_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def train_and_evaluate(
    args: argparse.Namespace,
) -> dict[str, Any]:
    smoke_test = bool(getattr(args, "smoke_test", False))

    started_at = time.monotonic() if smoke_test else None
    deadline = (
        started_at + SMOKE_RUNTIME_LIMIT_SECONDS if started_at is not None else None
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    _check_deadline(deadline, "starting the training pipeline")

    dataset_dir = args.dataset_dir.resolve()

    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"PTB-XL dataset directory does not exist: {dataset_dir}"
        )

    metadata_csv = dataset_dir / "ptbxl_database.csv"

    records, excluded_unlabelled = load_records(
        dataset_dir=dataset_dir,
        metadata_csv=metadata_csv,
        labels_csv=args.labels_csv.resolve(),
        deadline=deadline,
    )

    _check_deadline(deadline, "loading the PTB-XL record index")

    # Fold-based split:
    # 1-8: train
    # 9: validation
    # 10: test

    all_train_records = [item for item in records if 1 <= item.fold <= 8]

    all_validation_records = [item for item in records if item.fold == 9]

    all_test_records = [item for item in records if item.fold == 10]

    if not all_train_records or not all_validation_records or not all_test_records:
        raise ValueError(
            "The PTB-XL strat_fold split must contain "
            "folds 1-8 (train), 9 (validation), "
            "and 10 (test)."
        )

    if smoke_test:
        train_records = _select_smoke_training_records(
            all_train_records,
            SMOKE_MAX_RECORDS_PER_SPLIT,
        )

        validation_records = _select_spread_records(
            all_validation_records,
            SMOKE_MAX_RECORDS_PER_SPLIT,
        )

        test_records = _select_spread_records(
            all_test_records,
            SMOKE_MAX_RECORDS_PER_SPLIT,
        )

        epochs = SMOKE_EPOCHS
        batch_size = SMOKE_BATCH_SIZE
        output_dir = args.output_dir / "smoke_test"
    else:
        train_records = all_train_records
        validation_records = all_validation_records
        test_records = all_test_records

        epochs = args.epochs
        batch_size = args.batch_size
        output_dir = args.output_dir

    _check_deadline(deadline, "selecting the training and evaluation records")

    train_targets = np.asarray(
        [item.labels for item in train_records],
        dtype=np.float32,
    )

    positive_counts = train_targets.sum(axis=0)

    if np.any(positive_counts == 0):
        missing = [
            LABEL_NAMES[i] for i, value in enumerate(positive_counts) if value == 0
        ]

        raise ValueError(
            "Training folds contain no positive examples for: " + ", ".join(missing)
        )

    negative_counts = len(train_records) - positive_counts

    if smoke_test and np.any(negative_counts == 0):
        missing = [
            LABEL_NAMES[i] for i, value in enumerate(negative_counts) if value == 0
        ]

        raise ValueError(
            "Smoke training subset contains no negative examples for: "
            + ", ".join(missing)
        )

    positive_weights = negative_counts / positive_counts

    standardizer = fit_standardizer(
        train_records,
        deadline=deadline,
    )

    _check_deadline(deadline, "creating the normalized ECG datasets")

    train_dataset = PTBXLDataset(
        train_records,
        standardizer,
    )

    validation_dataset = PTBXLDataset(
        validation_records,
        standardizer,
    )

    test_dataset = PTBXLDataset(
        test_records,
        standardizer,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ECGMultiLabelCNN().to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(
            positive_weights,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = output_dir / "ptbxl_five_superclass_cnn.pt"

    # In smoke mode, write an incomplete checkpoint first.
    # It is promoted to the final checkpoint only after evaluation completes.
    working_checkpoint_path = (
        output_dir / "ptbxl_five_superclass_cnn.incomplete.pt"
        if smoke_test
        else checkpoint_path
    )

    history: list[dict[str, float | int]] = []

    best_validation_loss = float("inf")
    best_epoch = 0

    print(
        "Dataset split: "
        f"train={len(train_records)}, "
        f"validation={len(validation_records)}, "
        f"test={len(test_records)}, "
        f"excluded_all_zero={excluded_unlabelled}"
    )

    if smoke_test:
        print(
            "Smoke test: "
            f"max_records_per_split={SMOKE_MAX_RECORDS_PER_SPLIT}, "
            f"epochs={epochs}, "
            f"batch_size={batch_size}, "
            f"runtime_limit_seconds={SMOKE_RUNTIME_LIMIT_SECONDS}"
        )

        print(
            "Available split sizes: "
            f"train={len(all_train_records)}, "
            f"validation={len(all_validation_records)}, "
            f"test={len(all_test_records)}"
        )

        print(
            "Smoke training label coverage: "
            + json.dumps(
                _summarize_label_coverage(train_records),
                ensure_ascii=False,
            )
        )

    print(f"Device: {device}; classes: {', '.join(LABEL_NAMES)}")

    for epoch in range(1, epochs + 1):
        _check_deadline(deadline, f"starting epoch {epoch}")

        train_loss, _, _ = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            deadline=deadline,
        )

        (
            validation_loss,
            validation_targets,
            validation_probabilities,
        ) = _run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            deadline=deadline,
        )

        if validation_targets is None or validation_probabilities is None:
            raise RuntimeError("Validation did not return predictions.")

        validation_metrics = _calculate_metrics(
            validation_targets,
            validation_probabilities,
        )

        history_item: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_micro_f1": validation_metrics["micro_f1"],
            "validation_macro_f1": validation_metrics["macro_f1"],
        }

        history.append(history_item)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.5f} | "
            f"validation_loss={validation_loss:.5f} | "
            f"validation_micro_f1="
            f"{validation_metrics['micro_f1']:.4f} | "
            f"validation_macro_f1="
            f"{validation_metrics['macro_f1']:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch

            checkpoint = {
                "format_version": 1,
                "model_state_dict": model.state_dict(),
                "architecture": "ECGMultiLabelCNN",
                "input_leads": EXPECTED_LEADS,
                "input_samples": EXPECTED_SAMPLES,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "label_names": list(LABEL_NAMES),
                "standardizer": asdict(standardizer),
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "training_config": {
                    "run_mode": "smoke_test" if smoke_test else "full_training",
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                },
                "smoke_test": smoke_test,
            }

            temporary_checkpoint = working_checkpoint_path.with_suffix(
                working_checkpoint_path.suffix + ".tmp"
            )

            torch.save(
                checkpoint,
                temporary_checkpoint,
            )

            temporary_checkpoint.replace(working_checkpoint_path)

        _check_deadline(deadline, f"completing epoch {epoch}")

    if not working_checkpoint_path.is_file():
        raise RuntimeError("Training ended without producing a model checkpoint.")

    _check_deadline(deadline, "loading the best validation checkpoint")

    best_checkpoint = torch.load(
        working_checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(best_checkpoint["model_state_dict"])

    (
        test_loss,
        test_targets,
        test_probabilities,
    ) = _run_epoch(
        model,
        test_loader,
        criterion,
        device,
        deadline=deadline,
    )

    if test_targets is None or test_probabilities is None:
        raise RuntimeError("Test evaluation did not return predictions.")

    test_metrics = _calculate_metrics(
        test_targets,
        test_probabilities,
    )

    _check_deadline(deadline, "building the evaluation report")

    elapsed_seconds = time.monotonic() - started_at if started_at is not None else None

    report: dict[str, Any] = {
        "task": "PTB-XL native five-superclass multi-label ECG classification",
        "run_mode": "smoke_test" if smoke_test else "full_training",
        "classes": list(LABEL_NAMES),
        "target_columns": list(LABEL_COLUMNS),
        "dataset_dir": str(dataset_dir),
        "labels_csv": str(args.labels_csv.resolve()),
        "metadata_csv": str(metadata_csv),
        "split": {
            "train_folds": "1-8",
            "validation_fold": 9,
            "test_fold": 10,
            "train_records": len(train_records),
            "validation_records": len(validation_records),
            "test_records": len(test_records),
            "available_train_records": len(all_train_records),
            "available_validation_records": len(all_validation_records),
            "available_test_records": len(all_test_records),
            "excluded_all_zero_label_records": excluded_unlabelled,
        },
        "input": {
            "sampling_frequency_hz": SAMPLE_RATE_HZ,
            "samples_per_lead": EXPECTED_SAMPLES,
            "lead_count": EXPECTED_LEADS,
            "normalization": (
                "training-fold global per-lead mean and standard deviation"
            ),
        },
        "training": {
            "device": str(device),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "positive_weights": {
                label: float(positive_weights[index])
                for index, label in enumerate(LABEL_NAMES)
            },
            "history": history,
        },
        "test": {
            "loss": test_loss,
            "metrics": test_metrics,
        },
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "report": str(output_dir / "evaluation_report.json"),
            "training_history": str(output_dir / "training_history.json"),
        },
        "smoke_test_details": (
            {
                "max_records_per_split": SMOKE_MAX_RECORDS_PER_SPLIT,
                "epochs": SMOKE_EPOCHS,
                "batch_size": SMOKE_BATCH_SIZE,
                "runtime_limit_seconds": SMOKE_RUNTIME_LIMIT_SECONDS,
                "elapsed_seconds": elapsed_seconds,
                "train_label_coverage": _summarize_label_coverage(train_records),
            }
            if smoke_test
            else None
        ),
        "limitations": [
            (
                "Targets are PTB-XL native superclasses, "
                "not verified ECG-Agent official classes."
            ),
            ("This is a research prototype and not a medical diagnostic device."),
            (
                "Reported threshold-based metrics use "
                "a fixed probability threshold of 0.5."
            ),
            (
                "Smoke-test metrics from a small selected subset "
                "must not be interpreted as representative model performance."
            ),
        ],
    }

    history_payload = {
        "run_mode": "smoke_test" if smoke_test else "full_training",
        "epochs": history,
        "elapsed_seconds": elapsed_seconds,
    }

    _save_json(
        output_dir / "evaluation_report.json",
        report,
    )

    _save_json(
        output_dir / "training_history.json",
        history_payload,
    )

    _check_deadline(deadline, "finalizing smoke-test artifacts")

    if smoke_test:
        working_checkpoint_path.replace(checkpoint_path)

    print(
        json.dumps(
            report["test"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Evaluation report: {output_dir / 'evaluation_report.json'}")
    print(f"Training history: {output_dir / 'training_history.json'}")

    if elapsed_seconds is not None:
        print(f"Smoke-test elapsed time: {elapsed_seconds:.2f} seconds")

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a PTB-XL five-superclass multi-label ECG classifier."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
    )

    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=DEFAULT_LABELS_CSV,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run a bounded one-epoch smoke test using at most "
            "16 records per split and a 15-minute runtime limit."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be a finite positive number")

    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be a finite non-negative number")

    try:
        train_and_evaluate(args)
    except TimeoutError as exc:
        if args.smoke_test:
            incomplete_checkpoint = (
                args.output_dir
                / "smoke_test"
                / "ptbxl_five_superclass_cnn.incomplete.pt"
            )

            incomplete_checkpoint.unlink(missing_ok=True)

        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
