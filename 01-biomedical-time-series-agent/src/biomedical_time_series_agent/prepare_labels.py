from __future__ import annotations

import ast
import csv
import sys
from collections import Counter
from pathlib import Path

# File is inside src/biomedical_time_series_agent/.
# parents[2] resolves to the project root.
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_DIR / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

METADATA_PATH = DATASET_DIR / "ptbxl_database.csv"
STATEMENTS_PATH = DATASET_DIR / "scp_statements.csv"

OUTPUT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_PATH = OUTPUT_DIR / "ptbxl_labels.csv"

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")

EXPECTED_RECORDS = 21799
EXPECTED_LABELLED_RECORDS = 21375
EXPECTED_UNLABELLED_RECORDS = 424
EXPECTED_MULTI_LABEL_RECORDS = 5068

EXPECTED_LABEL_COUNTS = {
    "NORM": 9514,
    "MI": 5469,
    "STTC": 5108,
    "CD": 4898,
    "HYP": 2649,
}


def load_scp_statement_mapping() -> dict[str, tuple[bool, str]]:
    """Load SCP code metadata, handling the blank first CSV header."""

    if not STATEMENTS_PATH.is_file():
        raise FileNotFoundError(f"SCP statements file not found: {STATEMENTS_PATH}")

    mapping: dict[str, tuple[bool, str]] = {}

    with STATEMENTS_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("SCP statements CSV has no header.")

        normalized_fields = []

        for index, field_name in enumerate(reader.fieldnames):
            if field_name is None or not field_name.strip():
                if index != 0:
                    raise ValueError("Unexpected blank column in SCP statements CSV.")

                normalized_fields.append("scp_code")
            else:
                normalized_fields.append(field_name.strip())

        reader.fieldnames = normalized_fields

        if "scp_code" not in normalized_fields:
            raise ValueError("Could not identify the SCP code column.")

        required_columns = {
            "scp_code",
            "diagnostic",
            "diagnostic_class",
        }

        missing_columns = required_columns.difference(normalized_fields)

        if missing_columns:
            raise ValueError(
                f"Missing SCP statement columns: {sorted(missing_columns)}"
            )

        for line_number, row in enumerate(reader, start=2):
            code = (row.get("scp_code") or "").strip()

            if not code:
                raise ValueError(f"Empty SCP code at CSV line {line_number}.")

            if code in mapping:
                raise ValueError(f"Duplicate SCP code found: {code}")

            diagnostic_raw = (row.get("diagnostic") or "").strip()

            try:
                diagnostic_value = float(diagnostic_raw) if diagnostic_raw else 0.0
            except ValueError as exc:
                raise ValueError(
                    f"Invalid diagnostic flag for SCP code {code}."
                ) from exc

            diagnostic_class = (row.get("diagnostic_class") or "").strip()

            mapping[code] = (
                diagnostic_value == 1.0,
                diagnostic_class,
            )

    if not mapping:
        raise ValueError("No SCP statement mappings were loaded.")

    return mapping


def parse_scp_codes(raw_value: str, ecg_id: str) -> dict[str, float]:
    """Parse the SCP code dictionary stored in the metadata CSV."""

    try:
        parsed = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid SCP code data for ECG ID {ecg_id}.") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"SCP codes must be a dictionary for ECG ID {ecg_id}.")

    result: dict[str, float] = {}

    for code, score in parsed.items():
        if not isinstance(code, str):
            raise ValueError(f"Invalid SCP code key for ECG ID {ecg_id}.")

        try:
            numeric_score = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid score for SCP code {code}, ECG ID {ecg_id}."
            ) from exc

        result[code] = numeric_score

    return result


def load_and_prepare_labels(
    statement_mapping: dict[str, tuple[bool, str]],
) -> tuple[list[str], list[dict[str, str]], Counter[str], dict[str, int]]:
    """Prepare multi-label classification rows."""

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    output_rows: list[dict[str, str]] = []
    label_counts: Counter[str] = Counter()

    summary = {
        "total_records": 0,
        "labelled_records": 0,
        "unlabelled_records": 0,
        "multi_label_records": 0,
        "unmapped_codes": 0,
    }

    with METADATA_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Metadata CSV has no header.")

        original_fields = list(reader.fieldnames)

        required_columns = {
            "ecg_id",
            "patient_id",
            "filename_lr",
            "filename_hr",
            "strat_fold",
            "scp_codes",
        }

        missing_columns = required_columns.difference(original_fields)

        if missing_columns:
            raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")

        additional_fields = [
            "has_diagnostic_label",
            "diagnostic_label_count",
            *(f"label_{label}" for label in LABELS),
        ]

        output_fields = original_fields + additional_fields

        for row in reader:
            ecg_id = (row.get("ecg_id") or "").strip()

            if not ecg_id:
                raise ValueError("Metadata contains an empty ECG ID.")

            scp_codes = parse_scp_codes(
                row.get("scp_codes") or "",
                ecg_id,
            )

            record_labels: set[str] = set()

            for code, score in scp_codes.items():
                if score <= 0:
                    continue

                mapping = statement_mapping.get(code)

                if mapping is None:
                    summary["unmapped_codes"] += 1
                    raise ValueError(
                        f"Positive SCP code has no mapping: {code} (ECG ID: {ecg_id})"
                    )

                is_diagnostic, diagnostic_class = mapping

                if not is_diagnostic:
                    continue

                if not diagnostic_class:
                    raise ValueError(f"Diagnostic class is empty for SCP code {code}.")

                if diagnostic_class not in LABELS:
                    raise ValueError(
                        f"Unexpected diagnostic class "
                        f"{diagnostic_class} for SCP code {code}."
                    )

                record_labels.add(diagnostic_class)

            summary["total_records"] += 1

            if record_labels:
                summary["labelled_records"] += 1
            else:
                summary["unlabelled_records"] += 1

            if len(record_labels) > 1:
                summary["multi_label_records"] += 1

            for label in record_labels:
                label_counts[label] += 1

            output_row = dict(row)

            output_row["has_diagnostic_label"] = "1" if record_labels else "0"

            output_row["diagnostic_label_count"] = str(len(record_labels))

            for label in LABELS:
                output_row[f"label_{label}"] = "1" if label in record_labels else "0"

            output_rows.append(output_row)

    return output_fields, output_rows, label_counts, summary


def validate_results(
    label_counts: Counter[str],
    summary: dict[str, int],
) -> None:
    """Validate generated labels against the audited dataset baseline."""

    if summary["total_records"] != EXPECTED_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_RECORDS} records, got {summary['total_records']}."
        )

    if summary["labelled_records"] != EXPECTED_LABELLED_RECORDS:
        raise RuntimeError("Labelled record count does not match the audited baseline.")

    if summary["unlabelled_records"] != EXPECTED_UNLABELLED_RECORDS:
        raise RuntimeError(
            "Unlabelled record count does not match the audited baseline."
        )

    if summary["multi_label_records"] != EXPECTED_MULTI_LABEL_RECORDS:
        raise RuntimeError(
            "Multi-label record count does not match the audited baseline."
        )

    for label, expected_count in EXPECTED_LABEL_COUNTS.items():
        actual_count = label_counts[label]

        if actual_count != expected_count:
            raise RuntimeError(
                f"Label count mismatch for {label}: "
                f"expected {expected_count}, got {actual_count}."
            )

    if summary["unmapped_codes"] != 0:
        raise RuntimeError("Unmapped positive SCP codes detected.")


def write_output(
    output_fields: list[str],
    output_rows: list[dict[str, str]],
) -> None:
    """Write the prepared dataset to the artifacts directory."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=output_fields,
            )

            writer.writeheader()
            writer.writerows(output_rows)

        temporary_path.replace(OUTPUT_PATH)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    try:
        print("Loading SCP statement mappings...")

        statement_mapping = load_scp_statement_mapping()

        print(f"SCP mappings loaded: {len(statement_mapping)}")

        print("Preparing ECG multi-label dataset...")

        output_fields, output_rows, label_counts, summary = load_and_prepare_labels(
            statement_mapping
        )

        print("Validating generated labels...")

        validate_results(label_counts, summary)

        write_output(output_fields, output_rows)

        print()
        print("LABEL PREPARATION COMPLETED")
        print("---------------------------")

        print(f"Total records       : {summary['total_records']}")
        print(f"Labelled records    : {summary['labelled_records']}")
        print(f"Unlabelled records  : {summary['unlabelled_records']}")
        print(f"Multi-label records : {summary['multi_label_records']}")

        print()
        print("CLASS DISTRIBUTION")
        print("------------------")

        for label in LABELS:
            print(f"{label:8}: {label_counts[label]}")

        print()
        print(f"Output file: {OUTPUT_PATH}")

        return 0

    except (OSError, csv.Error, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
