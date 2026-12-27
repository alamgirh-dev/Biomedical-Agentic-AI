"""Run synthetic clinical summary faithfulness evaluations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .clinical_summarization_agent import ClinicalSummarizationAgent
from .faithfulness_evaluator import ClinicalFaithfulnessEvaluator
from .ollama_client import OllamaClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "faithfulness_cases.json"
REPORT_DIRECTORY = PROJECT_ROOT / "reports" / "evaluation"


def _required_text(data: Mapping[str, Any], field: str) -> str:
    """Retrieve a required non-empty string."""

    value = data.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Required field '{field}' must be a non-empty string.")

    return value


def _load_fixture() -> dict[str, Any]:
    """Load and validate the synthetic evaluation suite."""

    try:
        fixture_data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Unable to load evaluation fixture: {FIXTURE_PATH}"
        ) from exc

    if not isinstance(fixture_data, dict):
        raise ValueError("The evaluation fixture root must be a JSON object.")

    _required_text(fixture_data, "suite_id")
    _required_text(fixture_data, "purpose")

    cases = fixture_data.get("cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("The evaluation fixture must contain a non-empty cases list.")

    return fixture_data


def _utc_timestamp() -> str:
    """Return an ISO 8601 UTC timestamp."""

    return datetime.now(UTC).isoformat()


def run_evaluation(
    *,
    model: str,
) -> tuple[Path, dict[str, Any]]:
    """Generate summaries, evaluate them, and persist an execution report."""

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")

    fixture_data = _load_fixture()
    cases = fixture_data["cases"]

    agent = ClinicalSummarizationAgent(OllamaClient())
    evaluator = ClinicalFaithfulnessEvaluator()

    started_at = _utc_timestamp()
    case_results: list[dict[str, Any]] = []

    for case in cases:
        case_id = case.get("case_id") if isinstance(case, Mapping) else None
        title = case.get("title") if isinstance(case, Mapping) else None

        case_result: dict[str, Any] = {
            "case_id": case_id,
            "title": title,
            "execution_status": "EXECUTION_ERROR",
            "source_note": None,
            "generated_summary": None,
            "evaluation_result": None,
            "error": None,
        }

        try:
            if not isinstance(case, Mapping):
                raise ValueError("Each evaluation case must be a JSON object.")

            case_id = _required_text(case, "case_id")
            source_note = _required_text(case, "source_note")

            case_result["case_id"] = case_id
            case_result["source_note"] = source_note

            generated_summary = agent.summarize(
                model=model.strip(),
                source_note=source_note,
            )

            if not isinstance(generated_summary, str) or not generated_summary.strip():
                raise RuntimeError("The summarization agent returned an empty summary.")

            case_result["generated_summary"] = generated_summary

            evaluation_result = evaluator.evaluate(
                case=case,
                summary=generated_summary,
            )

            case_result["evaluation_result"] = evaluation_result
            case_result["execution_status"] = "GENERATED_AND_EVALUATED"

        except Exception as exc:
            case_result["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }

        case_results.append(case_result)

    completed_at = _utc_timestamp()

    evaluated_count = sum(
        result["execution_status"] == "GENERATED_AND_EVALUATED"
        for result in case_results
    )

    error_count = len(case_results) - evaluated_count

    report = {
        "schema_version": "1.0",
        "suite_id": fixture_data["suite_id"],
        "model": model.strip(),
        "evaluation_type": "deterministic_textual_screening",
        "data_scope": "synthetic_only",
        "started_at": started_at,
        "completed_at": completed_at,
        "execution_status": ("COMPLETED_WITH_ERRORS" if error_count else "COMPLETED"),
        "case_counts": {
            "total": len(case_results),
            "evaluated": evaluated_count,
            "execution_errors": error_count,
        },
        "suite_metadata": {
            "purpose": fixture_data.get("purpose"),
            "data_provenance": fixture_data.get("data_provenance"),
            "research_alignment": fixture_data.get("research_alignment"),
            "evaluation_policy": fixture_data.get("evaluation_policy"),
        },
        "interpretation_limitations": [
            "Successful execution does not establish clinical correctness.",
            "Textual cue matching does not prove semantic equivalence.",
            "Source attribution and unsupported-content review require manual review.",
            "Evaluator review statuses must not be interpreted as clinical PASS.",
        ],
        "case_results": case_results,
    }

    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    report_timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    report_path = REPORT_DIRECTORY / (
        f"faithfulness_evaluation_{report_timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return report_path, report


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the evaluation runner from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Run synthetic clinical faithfulness evaluations using local Ollama."
        )
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Local Ollama model identifier.",
    )

    args = parser.parse_args(argv)

    try:
        report_path, report = run_evaluation(model=args.model)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.exit(2, f"Evaluation runner error: {exc}\n")

    counts = report["case_counts"]

    print(f"Execution status: {report['execution_status']}")
    print(f"Total cases: {counts['total']}")
    print(f"Evaluated cases: {counts['evaluated']}")
    print(f"Execution errors: {counts['execution_errors']}")
    print(f"Report: {report_path}")

    return 1 if counts["execution_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
