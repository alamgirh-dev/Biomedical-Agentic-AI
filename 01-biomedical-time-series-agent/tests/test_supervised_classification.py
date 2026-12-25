from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import biomedical_time_series_agent.supervised_classification as classification


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def _metadata_row(
    ecg_id: int,
    fold: int,
    filename: str,
) -> dict:
    return {
        "ecg_id": str(ecg_id),
        "strat_fold": str(fold),
        "filename_lr": filename,
    }


def _label_row(
    ecg_id: int,
    labels: tuple[int, int, int, int, int],
) -> dict:
    return {
        "ecg_id": str(ecg_id),
        **{
            column: str(value)
            for column, value in zip(
                classification.LABEL_COLUMNS,
                labels,
                strict=True,
            )
        },
    }


def _create_record_pair(
    dataset_dir: Path,
    relative_path: str,
) -> Path:
    record_path = dataset_dir / relative_path

    record_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    record_path.with_suffix(".hea").write_text(
        "dummy header",
        encoding="utf-8",
    )

    record_path.with_suffix(".dat").write_bytes(
        b"dummy signal",
    )

    return record_path


def test_model_returns_five_class_logits() -> None:
    model = classification.ECGMultiLabelCNN()
    signals = torch.randn(2, 12, 1000)

    logits = model(signals)

    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "shape",
    [
        (2, 1000),
        (2, 11, 1000),
        (2, 13, 1000),
    ],
)
def test_model_rejects_invalid_input_shape(
    shape: tuple[int, ...],
) -> None:
    model = classification.ECGMultiLabelCNN()
    signals = torch.randn(*shape)

    with pytest.raises(ValueError):
        model(signals)


def test_load_records_joins_metadata_and_labels_by_ecg_id(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    relative_path = "records100/00000/00001_lr"

    _create_record_pair(
        dataset_dir,
        relative_path,
    )

    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    _write_csv(
        metadata_csv,
        [
            _metadata_row(1, 1, relative_path),
            _metadata_row(2, 9, "records100/00000/00002_lr"),
        ],
    )

    _write_csv(
        labels_csv,
        [
            _label_row(1, (1, 0, 0, 0, 0)),
            _label_row(2, (0, 0, 0, 0, 0)),
        ],
    )

    records, excluded = classification.load_records(
        dataset_dir,
        metadata_csv,
        labels_csv,
    )

    assert len(records) == 1
    assert excluded == 1

    assert records[0].ecg_id == 1
    assert records[0].fold == 1
    assert records[0].labels == (1, 0, 0, 0, 0)
    assert records[0].record_path == (dataset_dir / relative_path).resolve()


def test_load_records_rejects_duplicate_metadata_ids(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    relative_path = "records100/00000/00001_lr"

    _create_record_pair(dataset_dir, relative_path)

    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    _write_csv(
        metadata_csv,
        [
            _metadata_row(1, 1, relative_path),
            _metadata_row(1, 2, relative_path),
        ],
    )

    _write_csv(
        labels_csv,
        [
            _label_row(1, (1, 0, 0, 0, 0)),
        ],
    )

    with pytest.raises(ValueError, match="Duplicate ecg_id"):
        classification.load_records(
            dataset_dir,
            metadata_csv,
            labels_csv,
        )


def test_load_records_rejects_label_id_missing_from_metadata(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    dataset_dir.mkdir(parents=True)

    _write_csv(
        metadata_csv,
        [
            _metadata_row(
                1,
                1,
                "records100/00000/00001_lr",
            ),
        ],
    )

    _write_csv(
        labels_csv,
        [
            _label_row(1, (1, 0, 0, 0, 0)),
            _label_row(2, (1, 0, 0, 0, 0)),
        ],
    )

    with pytest.raises(
        ValueError,
        match="absent from metadata",
    ):
        classification.load_records(
            dataset_dir,
            metadata_csv,
            labels_csv,
        )


def test_load_records_rejects_metadata_id_missing_from_labels(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    dataset_dir.mkdir(parents=True)

    _write_csv(
        metadata_csv,
        [
            _metadata_row(
                1,
                1,
                "records100/00000/00001_lr",
            ),
            _metadata_row(
                2,
                1,
                "records100/00000/00002_lr",
            ),
        ],
    )

    _write_csv(
        labels_csv,
        [
            _label_row(2, (1, 0, 0, 0, 0)),
        ],
    )

    with pytest.raises(
        ValueError,
        match="absent from prepared labels",
    ):
        classification.load_records(
            dataset_dir,
            metadata_csv,
            labels_csv,
        )


def test_load_records_rejects_invalid_binary_label(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    dataset_dir.mkdir(parents=True)

    _write_csv(
        metadata_csv,
        [
            _metadata_row(
                1,
                1,
                "records100/00000/00001_lr",
            ),
        ],
    )

    row = _label_row(1, (1, 0, 0, 0, 0))
    row["label_MI"] = "2"

    _write_csv(labels_csv, [row])

    with pytest.raises(
        ValueError,
        match="only 0/1",
    ):
        classification.load_records(
            dataset_dir,
            metadata_csv,
            labels_csv,
        )


def test_load_records_rejects_missing_signal_files(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True)

    metadata_csv = dataset_dir / "ptbxl_database.csv"
    labels_csv = tmp_path / "ptbxl_labels.csv"

    _write_csv(
        metadata_csv,
        [
            _metadata_row(
                1,
                1,
                "records100/00000/00001_lr",
            ),
        ],
    )

    _write_csv(
        labels_csv,
        [
            _label_row(1, (1, 0, 0, 0, 0)),
        ],
    )

    with pytest.raises(FileNotFoundError):
        classification.load_records(
            dataset_dir,
            metadata_csv,
            labels_csv,
        )


def test_load_records_rejects_path_traversal(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True)

    with pytest.raises(
        ValueError,
        match="escapes the dataset directory",
    ):
        classification._resolve_record_path(
            dataset_dir,
            "../outside/record",
            1,
        )


def test_read_ecg_signal_returns_valid_signal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected = np.ones((1000, 12), dtype=np.float32)

    monkeypatch.setattr(
        classification.wfdb,
        "rdrecord",
        lambda *args, **kwargs: SimpleNamespace(
            p_signal=expected,
            fs=100,
        ),
    )

    signal = classification.read_ecg_signal(
        tmp_path / "record",
        1,
    )

    assert signal.shape == (1000, 12)
    assert signal.dtype == np.float32
    np.testing.assert_array_equal(signal, expected)


def test_read_ecg_signal_rejects_invalid_sampling_frequency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        classification.wfdb,
        "rdrecord",
        lambda *args, **kwargs: SimpleNamespace(
            p_signal=np.ones((1000, 12)),
            fs=500,
        ),
    )

    with pytest.raises(
        ValueError,
        match="sampling frequency",
    ):
        classification.read_ecg_signal(
            tmp_path / "record",
            1,
        )


def test_read_ecg_signal_rejects_non_finite_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal = np.ones((1000, 12), dtype=np.float32)
    signal[0, 0] = np.nan

    monkeypatch.setattr(
        classification.wfdb,
        "rdrecord",
        lambda *args, **kwargs: SimpleNamespace(
            p_signal=signal,
            fs=100,
        ),
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        classification.read_ecg_signal(
            tmp_path / "record",
            1,
        )


def test_dataset_returns_channel_first_signal_and_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    signal = np.full(
        (1000, 12),
        3.0,
        dtype=np.float32,
    )

    monkeypatch.setattr(
        classification,
        "read_ecg_signal",
        lambda *args: signal,
    )

    record = classification.ECGRecord(
        ecg_id=1,
        fold=1,
        record_path=tmp_path / "record",
        labels=(1, 0, 1, 0, 0),
    )

    standardizer = classification.Standardizer(
        mean=(1.0,) * 12,
        std=(2.0,) * 12,
    )

    dataset = classification.PTBXLDataset(
        [record],
        standardizer,
    )

    ecg, labels = dataset[0]

    assert ecg.shape == (12, 1000)
    assert labels.shape == (5,)

    assert ecg.dtype == torch.float32
    assert labels.dtype == torch.float32

    torch.testing.assert_close(
        ecg,
        torch.ones((12, 1000)),
    )

    torch.testing.assert_close(
        labels,
        torch.tensor([1, 0, 1, 0, 0], dtype=torch.float32),
    )


def test_metrics_calculate_per_class_and_micro_scores() -> None:
    targets = np.asarray(
        [
            [1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0],
        ],
        dtype=np.float32,
    )

    probabilities = np.asarray(
        [
            [0.9, 0.1, 0.9, 0.1, 0.9],
            [0.1, 0.9, 0.1, 0.9, 0.1],
        ],
        dtype=np.float32,
    )

    metrics = classification._calculate_metrics(
        targets,
        probabilities,
    )

    assert metrics["micro_precision"] == 1.0
    assert metrics["micro_recall"] == 1.0
    assert metrics["micro_f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["exact_match_accuracy"] == 1.0

    assert set(metrics["per_class"]) == set(classification.LABEL_NAMES)


def test_metrics_apply_probability_threshold() -> None:
    targets = np.asarray(
        [[1, 0, 0, 0, 0]],
        dtype=np.float32,
    )

    probabilities = np.asarray(
        [[0.49, 0.51, 0.1, 0.1, 0.1]],
        dtype=np.float32,
    )

    metrics = classification._calculate_metrics(
        targets,
        probabilities,
        threshold=0.5,
    )

    assert metrics["per_class"]["NORM"]["false_negative"] == 1
    assert metrics["per_class"]["MI"]["false_positive"] == 1
    assert metrics["exact_match_accuracy"] == 0.0


def test_save_json_creates_parent_directory(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "reports" / "result.json"

    classification._save_json(
        output_path,
        {
            "task": "PTB-XL classification",
            "classes": list(classification.LABEL_NAMES),
        },
    )

    assert output_path.is_file()

    content = output_path.read_text(
        encoding="utf-8",
    )

    assert "PTB-XL classification" in content


def _classifier_checkpoint_payload() -> dict:
    model = classification.ECGMultiLabelCNN()

    return {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "architecture": "ECGMultiLabelCNN",
        "input_leads": classification.EXPECTED_LEADS,
        "input_samples": classification.EXPECTED_SAMPLES,
        "sample_rate_hz": classification.SAMPLE_RATE_HZ,
        "label_names": list(classification.LABEL_NAMES),
        "standardizer": {
            "mean": (1.0,) * classification.EXPECTED_LEADS,
            "std": (2.0,) * classification.EXPECTED_LEADS,
        },
    }


def _write_classifier_checkpoint(
    tmp_path: Path,
    overrides: dict | None = None,
) -> Path:
    checkpoint_path = tmp_path / "classifier.pt"
    payload = _classifier_checkpoint_payload()

    if overrides:
        payload.update(overrides)

    torch.save(payload, checkpoint_path)
    return checkpoint_path


def test_ecg_classifier_loads_checkpoint_and_restores_standardizer(
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)

    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )

    assert classifier.device == torch.device("cpu")
    assert classifier.model.training is False
    assert classifier.standardizer.mean == (1.0,) * 12
    assert classifier.standardizer.std == (2.0,) * 12


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("format_version", 2, "format_version"),
        ("architecture", "UnsupportedCNN", "architecture"),
        ("input_leads", 8, "input_leads"),
        ("input_samples", 500, "input_samples"),
        ("sample_rate_hz", 500, "sample_rate_hz"),
        ("label_names", list(reversed(classification.LABEL_NAMES)), "labels"),
    ],
)
def test_ecg_classifier_rejects_invalid_checkpoint_metadata(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(
        tmp_path,
        overrides={field: value},
    )

    with pytest.raises(ValueError, match=message):
        classification.ECGClassifier(
            checkpoint_path,
            device="cpu",
        )


def test_ecg_classifier_rejects_missing_checkpoint(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        classification.ECGClassifier(
            tmp_path / "missing.pt",
            device="cpu",
        )


def test_ecg_classifier_rejects_incompatible_model_weights(
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(
        tmp_path,
        overrides={"model_state_dict": {"unexpected.weight": torch.zeros(1)}},
    )

    with pytest.raises(ValueError, match="do not match"):
        classification.ECGClassifier(
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("standardizer", "message"),
    [
        (None, "standardizer must be a mapping"),
        ({"mean": (1.0,) * 12}, "mean and std"),
        (
            {"mean": (1.0,) * 11, "std": (2.0,) * 12},
            "must contain 12",
        ),
        (
            {"mean": (1.0,) * 12, "std": (0.0,) * 12},
            "must be positive",
        ),
        (
            {"mean": (1.0,) * 12, "std": (float("nan"),) * 12},
            "non-finite",
        ),
    ],
)
def test_ecg_classifier_rejects_invalid_saved_standardizer(
    tmp_path: Path,
    standardizer: object,
    message: str,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(
        tmp_path,
        overrides={"standardizer": standardizer},
    )

    with pytest.raises(ValueError, match=message):
        classification.ECGClassifier(
            checkpoint_path,
            device="cpu",
        )


def test_ecg_classifier_predict_signal_returns_five_independent_probabilities(
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )

    probabilities = classifier.predict_signal(
        np.zeros((1000, 12), dtype=np.float32),
        sampling_frequency_hz=100,
    )

    assert tuple(probabilities) == classification.LABEL_NAMES
    assert len(probabilities) == 5
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())


def test_ecg_classifier_predict_signal_restores_saved_normalization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )
    captured: dict[str, torch.Tensor] = {}

    def capture_model_input(model_input: torch.Tensor) -> torch.Tensor:
        captured["input"] = model_input.detach().cpu()
        return torch.zeros((1, len(classification.LABEL_NAMES)))

    monkeypatch.setattr(
        classifier.model,
        "forward",
        capture_model_input,
    )

    signal = np.full(
        (1000, 12),
        3.0,
        dtype=np.float32,
    )

    probabilities = classifier.predict_signal(
        signal,
        sampling_frequency_hz=100,
    )

    assert captured["input"].shape == (1, 12, 1000)
    torch.testing.assert_close(
        captured["input"],
        torch.ones((1, 12, 1000)),
    )
    assert set(probabilities.values()) == {0.5}
    assert sum(probabilities.values()) == 2.5


@pytest.mark.parametrize(
    "shape",
    [
        (999, 12),
        (1000, 11),
        (1000, 13),
        (1000,),
    ],
)
def test_ecg_classifier_predict_signal_rejects_invalid_shape(
    tmp_path: Path,
    shape: tuple[int, ...],
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )

    with pytest.raises(ValueError, match="ECG signal has shape"):
        classifier.predict_signal(
            np.ones(shape, dtype=np.float32),
            sampling_frequency_hz=100,
        )


@pytest.mark.parametrize(
    "sampling_frequency_hz",
    [500, 0, float("nan"), float("inf"), "invalid"],
)
def test_ecg_classifier_predict_signal_rejects_invalid_sampling_frequency(
    tmp_path: Path,
    sampling_frequency_hz: object,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )

    with pytest.raises(ValueError, match="frequency"):
        classifier.predict_signal(
            np.ones((1000, 12), dtype=np.float32),
            sampling_frequency_hz=sampling_frequency_hz,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_ecg_classifier_predict_signal_rejects_non_finite_values(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )
    signal = np.ones((1000, 12), dtype=np.float32)
    signal[0, 0] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        classifier.predict_signal(
            signal,
            sampling_frequency_hz=100,
        )


def test_ecg_classifier_predict_record_uses_wfdb_reader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )
    record_path = tmp_path / "record"
    expected_signal = np.ones((1000, 12), dtype=np.float32)
    observed: dict[str, object] = {}
    expected_probabilities = {label: 0.5 for label in classification.LABEL_NAMES}

    def fake_read_ecg_signal(path: Path, ecg_id: int) -> np.ndarray:
        observed["record_path"] = path
        observed["ecg_id"] = ecg_id
        return expected_signal

    def fake_predict_signal(
        signal: np.ndarray,
        sampling_frequency_hz: float,
    ) -> dict[str, float]:
        observed["signal"] = signal
        observed["sampling_frequency_hz"] = sampling_frequency_hz
        return expected_probabilities

    monkeypatch.setattr(
        classification,
        "read_ecg_signal",
        fake_read_ecg_signal,
    )
    monkeypatch.setattr(
        classifier,
        "predict_signal",
        fake_predict_signal,
    )

    result = classifier.predict_record(
        record_path,
        ecg_id=123,
    )

    assert observed["record_path"] == record_path
    assert observed["ecg_id"] == 123
    np.testing.assert_array_equal(observed["signal"], expected_signal)
    assert observed["sampling_frequency_hz"] == 100
    assert result == expected_probabilities


def test_ecg_classifier_rejects_unexpected_model_output_shape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_path = _write_classifier_checkpoint(tmp_path)
    classifier = classification.ECGClassifier(
        checkpoint_path,
        device="cpu",
    )

    def invalid_forward(model_input: torch.Tensor) -> torch.Tensor:
        return torch.zeros((1, 4), device=model_input.device)

    monkeypatch.setattr(
        classifier.model,
        "forward",
        invalid_forward,
    )

    with pytest.raises(RuntimeError, match=r"expected \(1, 5\)"):
        classifier.predict_signal(
            np.zeros((1000, 12), dtype=np.float32),
            sampling_frequency_hz=100,
        )
