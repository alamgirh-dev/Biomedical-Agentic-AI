from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

from biomedical_time_series_agent import prepare_labels


def write_metadata_csv(
    path: Path,
    records: list[dict[str, str]],
) -> None:
    """Create a temporary metadata CSV for isolated tests."""

    fieldnames = [
        "ecg_id",
        "patient_id",
        "filename_lr",
        "filename_hr",
        "strat_fold",
        "scp_codes",
    ]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def test_load_scp_statement_mapping_normalizes_blank_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The blank first SCP CSV header must become scp_code."""

    statements_path = tmp_path / "scp_statements.csv"

    statements_path.write_text(
        ",description,diagnostic,diagnostic_class\n"
        "NORM,normal ECG,1,NORM\n"
        "PVC,premature ventricular contraction,0,\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        prepare_labels,
        "STATEMENTS_PATH",
        statements_path,
    )

    mapping = prepare_labels.load_scp_statement_mapping()

    assert mapping == {
        "NORM": (True, "NORM"),
        "PVC": (False, ""),
    }


def test_parse_scp_codes_returns_numeric_scores() -> None:
    """SCP code dictionaries must be parsed safely."""

    result = prepare_labels.parse_scp_codes(
        "{'NORM': 100.0, 'PVC': 0.0}",
        ecg_id="1",
    )

    assert result == {
        "NORM": 100.0,
        "PVC": 0.0,
    }


def test_parse_scp_codes_rejects_invalid_data() -> None:
    """Malformed SCP data must raise a clear validation error."""

    with pytest.raises(ValueError, match="Invalid SCP code data"):
        prepare_labels.parse_scp_codes(
            "invalid-data",
            ecg_id="999",
        )


def test_multi_label_preparation_and_non_diagnostic_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostic labels must be multi-hot and non-diagnostic codes excluded."""

    metadata_path = tmp_path / "ptbxl_database.csv"

    write_metadata_csv(
        metadata_path,
        [
            {
                "ecg_id": "1",
                "patient_id": "101",
                "filename_lr": "records100/00000/00001_lr",
                "filename_hr": "records500/00000/00001_hr",
                "strat_fold": "1",
                "scp_codes": "{'A': 100.0, 'RHY': 0.0}",
            },
            {
                "ecg_id": "2",
                "patient_id": "102",
                "filename_lr": "records100/00000/00002_lr",
                "filename_hr": "records500/00000/00002_hr",
                "strat_fold": "2",
                "scp_codes": "{'B': 100.0, 'C': 100.0}",
            },
            {
                "ecg_id": "3",
                "patient_id": "103",
                "filename_lr": "records100/00000/00003_lr",
                "filename_hr": "records500/00000/00003_hr",
                "strat_fold": "3",
                "scp_codes": "{'RHY': 100.0}",
            },
        ],
    )

    monkeypatch.setattr(
        prepare_labels,
        "METADATA_PATH",
        metadata_path,
    )

    statement_mapping = {
        "A": (True, "NORM"),
        "B": (True, "MI"),
        "C": (True, "STTC"),
        "RHY": (False, ""),
    }

    fields, rows, label_counts, summary = prepare_labels.load_and_prepare_labels(
        statement_mapping
    )

    assert summary == {
        "total_records": 3,
        "labelled_records": 2,
        "unlabelled_records": 1,
        "multi_label_records": 1,
        "unmapped_codes": 0,
    }

    assert label_counts == Counter({"NORM": 1, "MI": 1, "STTC": 1})

    assert len(rows) == 3

    assert rows[0]["has_diagnostic_label"] == "1"
    assert rows[0]["label_NORM"] == "1"
    assert rows[0]["label_MI"] == "0"

    assert rows[1]["diagnostic_label_count"] == "2"
    assert rows[1]["label_MI"] == "1"
    assert rows[1]["label_STTC"] == "1"

    assert rows[2]["has_diagnostic_label"] == "0"
    assert rows[2]["diagnostic_label_count"] == "0"
    assert all(rows[2][f"label_{label}"] == "0" for label in prepare_labels.LABELS)

    assert "strat_fold" in fields
    assert "filename_lr" in fields


def test_unknown_positive_scp_code_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmapped positive codes must never be silently ignored."""

    metadata_path = tmp_path / "ptbxl_database.csv"

    write_metadata_csv(
        metadata_path,
        [
            {
                "ecg_id": "999",
                "patient_id": "199",
                "filename_lr": "records100/00000/00999_lr",
                "filename_hr": "records500/00000/00999_hr",
                "strat_fold": "1",
                "scp_codes": "{'UNKNOWN': 100.0}",
            }
        ],
    )

    monkeypatch.setattr(
        prepare_labels,
        "METADATA_PATH",
        metadata_path,
    )

    with pytest.raises(
        ValueError,
        match="no mapping: UNKNOWN",
    ):
        prepare_labels.load_and_prepare_labels({"NORM": (True, "NORM")})


def test_write_output_creates_csv_without_changing_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared rows must be written to the configured output path."""

    output_dir = tmp_path / "artifacts"
    output_path = output_dir / "ptbxl_labels.csv"

    monkeypatch.setattr(
        prepare_labels,
        "OUTPUT_DIR",
        output_dir,
    )

    monkeypatch.setattr(
        prepare_labels,
        "OUTPUT_PATH",
        output_path,
    )

    fields = [
        "ecg_id",
        "has_diagnostic_label",
        "label_NORM",
        "label_MI",
        "label_STTC",
        "label_CD",
        "label_HYP",
    ]

    rows = [
        {
            "ecg_id": "1",
            "has_diagnostic_label": "1",
            "label_NORM": "1",
            "label_MI": "0",
            "label_STTC": "0",
            "label_CD": "0",
            "label_HYP": "0",
        }
    ]

    prepare_labels.write_output(fields, rows)

    assert output_path.is_file()

    with output_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        result = list(reader)

    assert len(result) == 1
    assert result[0]["ecg_id"] == "1"
    assert result[0]["label_NORM"] == "1"
