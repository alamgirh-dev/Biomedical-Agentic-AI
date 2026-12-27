"""Tests for the synthetic clinical faithfulness evaluation runner."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from clinical_text_ehr_agent import evaluation_runner


def test_run_evaluation_persists_results_for_all_fixture_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Evaluate all fixture cases and persist a JSON report."""

    fixture_data = json.loads(
        evaluation_runner.FIXTURE_PATH.read_text(encoding="utf-8")
    )

    fake_client = object()
    summarize_calls: list[dict[str, str]] = []
    evaluate_calls: list[dict[str, str]] = []

    class FakeAgent:
        def __init__(self, ollama_client: object) -> None:
            assert ollama_client is fake_client

        def summarize(
            self,
            *,
            model: str,
            source_note: str,
        ) -> str:
            summarize_calls.append(
                {
                    "model": model,
                    "source_note": source_note,
                }
            )

            return f"Generated synthetic summary {len(summarize_calls)}."

    class FakeEvaluator:
        def evaluate(
            self,
            *,
            case: Mapping[str, Any],
            summary: str,
        ) -> dict[str, Any]:
            evaluate_calls.append(
                {
                    "case_id": case["case_id"],
                    "summary": summary,
                }
            )

            return {
                "case_id": case["case_id"],
                "aggregate_score": None,
            }

    monkeypatch.setattr(
        evaluation_runner,
        "OllamaClient",
        lambda: fake_client,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "ClinicalSummarizationAgent",
        FakeAgent,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "ClinicalFaithfulnessEvaluator",
        FakeEvaluator,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "REPORT_DIRECTORY",
        tmp_path,
    )

    report_path, report = evaluation_runner.run_evaluation(
        model="qwen2.5:3b",
    )

    assert report_path.exists()
    assert report_path.parent == tmp_path

    assert report["execution_status"] == "COMPLETED"
    assert report["case_counts"] == {
        "total": len(fixture_data["cases"]),
        "evaluated": len(fixture_data["cases"]),
        "execution_errors": 0,
    }

    assert len(summarize_calls) == len(fixture_data["cases"])
    assert len(evaluate_calls) == len(fixture_data["cases"])

    for index, case in enumerate(fixture_data["cases"]):
        result = report["case_results"][index]

        assert result["case_id"] == case["case_id"]
        assert result["execution_status"] == "GENERATED_AND_EVALUATED"
        assert result["source_note"] == case["source_note"]
        assert result["generated_summary"] is not None
        assert result["evaluation_result"]["case_id"] == case["case_id"]
        assert result["error"] is None

    persisted_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert persisted_report == report


def test_run_evaluation_continues_after_case_execution_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Record an individual case error and continue remaining cases."""

    fixture_data = json.loads(
        evaluation_runner.FIXTURE_PATH.read_text(encoding="utf-8")
    )

    fake_client = object()
    summarize_count = 0
    evaluate_calls: list[str] = []

    class FakeAgent:
        def __init__(self, ollama_client: object) -> None:
            assert ollama_client is fake_client

        def summarize(
            self,
            *,
            model: str,
            source_note: str,
        ) -> str:
            nonlocal summarize_count
            summarize_count += 1

            if summarize_count == 2:
                raise RuntimeError("Synthetic generation failure.")

            return f"Generated summary {summarize_count}."

    class FakeEvaluator:
        def evaluate(
            self,
            *,
            case: Mapping[str, Any],
            summary: str,
        ) -> dict[str, Any]:
            evaluate_calls.append(case["case_id"])

            return {
                "case_id": case["case_id"],
                "aggregate_score": None,
            }

    monkeypatch.setattr(
        evaluation_runner,
        "OllamaClient",
        lambda: fake_client,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "ClinicalSummarizationAgent",
        FakeAgent,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "ClinicalFaithfulnessEvaluator",
        FakeEvaluator,
    )
    monkeypatch.setattr(
        evaluation_runner,
        "REPORT_DIRECTORY",
        tmp_path,
    )

    report_path, report = evaluation_runner.run_evaluation(
        model="qwen2.5:3b",
    )

    assert report_path.exists()

    assert report["execution_status"] == "COMPLETED_WITH_ERRORS"

    assert report["case_counts"] == {
        "total": len(fixture_data["cases"]),
        "evaluated": len(fixture_data["cases"]) - 1,
        "execution_errors": 1,
    }

    failed_case = report["case_results"][1]

    assert failed_case["case_id"] == "SYN-002"
    assert failed_case["execution_status"] == "EXECUTION_ERROR"
    assert failed_case["error"]["type"] == "RuntimeError"
    assert failed_case["error"]["message"] == "Synthetic generation failure."

    assert len(evaluate_calls) == len(fixture_data["cases"]) - 1

    assert evaluate_calls == [
        case["case_id"]
        for index, case in enumerate(fixture_data["cases"])
        if index != 1
    ]


def test_run_evaluation_rejects_empty_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an empty model identifier before loading the fixture."""

    def fail_fixture_loading() -> dict[str, Any]:
        pytest.fail("Fixture must not be loaded for an invalid model.")

    monkeypatch.setattr(
        evaluation_runner,
        "_load_fixture",
        fail_fixture_loading,
    )

    with pytest.raises(ValueError, match="model"):
        evaluation_runner.run_evaluation(model=" ")
