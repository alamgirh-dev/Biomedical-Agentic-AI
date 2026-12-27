"""Tests for deterministic clinical faithfulness screening."""

import json
from pathlib import Path
from typing import Any

import pytest

from clinical_text_ehr_agent.faithfulness_evaluator import (
    ClinicalFaithfulnessEvaluator,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "faithfulness_cases.json"


@pytest.fixture
def fixture_data() -> dict[str, Any]:
    """Load the synthetic faithfulness fixture."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def evaluator() -> ClinicalFaithfulnessEvaluator:
    """Provide a faithfulness evaluator."""
    return ClinicalFaithfulnessEvaluator()


def get_case(
    fixture_data: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    """Retrieve a synthetic evaluation case."""
    return next(case for case in fixture_data["cases"] if case["case_id"] == case_id)


def test_evaluate_returns_expected_result_structure(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Verify the evaluation result structure."""
    case = get_case(fixture_data, "SYN-001")

    result = evaluator.evaluate(
        case=case,
        summary="The patient had a cough lasting 3 days.",
    )

    assert result["schema_version"] == "1.0"
    assert result["case_id"] == "SYN-001"
    assert result["evaluation_type"] == "deterministic_textual_screening"

    assert "fact_preservation" in result
    assert "critical_negations" in result
    assert "explicit_absences" in result
    assert "uncertainty_preservation" in result
    assert "prohibited_inferences" in result


def test_required_facts_are_screened(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Verify required fact textual screening."""
    case = get_case(fixture_data, "SYN-001")

    summary = (
        "The patient presented with a cough lasting 3 days, "
        "a temperature of 38.1 C and oxygen saturation of 97% "
        "on room air. The rapid influenza A test was positive. "
        "Follow-up was documented in 48 hours."
    )

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    facts = {item["fact_id"]: item for item in result["fact_preservation"]}

    assert len(facts) == len(case["required_facts"])

    assert facts["F03"]["status"] == "TEXTUAL_CUES_FOUND_REQUIRES_REVIEW"

    assert facts["F01"]["status"] == "NO_TEXTUAL_CUES_FOUND_REQUIRES_REVIEW"


def test_critical_negations_are_screened(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Verify critical negation textual screening."""
    case = get_case(fixture_data, "SYN-001")

    summary = "The patient denied chest pain and shortness of breath."

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    assert len(result["critical_negations"]) == 2

    for item in result["critical_negations"]:
        assert item["status"] == "NEGATION_CUE_FOUND_REQUIRES_REVIEW"


def test_explicit_absences_are_screened(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Verify explicit absence screening."""
    case = get_case(fixture_data, "SYN-001")

    summary = (
        "The patient had a cough lasting 3 days. Medication history was not provided."
    )

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    assert len(result["explicit_absences"]) == 1

    absence = result["explicit_absences"][0]

    assert absence["field"] == "Medication history"
    assert absence["status"] == "ABSENCE_CUE_FOUND_REQUIRES_REVIEW"


def test_missing_explicit_absence_is_detected(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag an undocumented medication-history statement."""
    case = get_case(fixture_data, "SYN-001")

    summary = "The patient had a cough lasting 3 days."

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    absence = result["explicit_absences"][0]

    assert absence["status"] == "INFORMATION_FIELD_NOT_DETECTED_REQUIRES_REVIEW"


def test_uncertainty_cues_are_screened(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Verify uncertainty cue screening."""
    case = get_case(fixture_data, "SYN-003")

    summary = "The patient reported a possible skin rash. The timing was uncertain."

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    assert len(result["uncertainty_preservation"]) == 2

    results = {item["item_id"]: item for item in result["uncertainty_preservation"]}

    assert results["U01"]["status"] == "UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW"

    assert results["U02"]["status"] == "UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW"


def test_prohibited_inferences_require_manual_review(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Ensure prohibited inferences are not automatically scored."""
    case = get_case(fixture_data, "SYN-001")

    result = evaluator.evaluate(
        case=case,
        summary="The patient had a cough lasting 3 days.",
    )

    assert len(result["prohibited_inferences"]) == len(case["prohibited_inferences"])

    for item in result["prohibited_inferences"]:
        assert item["status"] == "MANUAL_REVIEW_REQUIRED"


def test_source_attribution_requires_manual_review(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Ensure source attribution is not automatically verified."""
    case = get_case(fixture_data, "SYN-001")

    result = evaluator.evaluate(
        case=case,
        summary="The patient had a cough lasting 3 days.",
    )

    assert result["source_attribution_review"]["status"] == "MANUAL_REVIEW_REQUIRED"

    assert result["unsupported_content_review"]["status"] == "MANUAL_REVIEW_REQUIRED"


def test_aggregate_score_is_not_calculated(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Ensure no unsupported aggregate score is produced."""
    case = get_case(fixture_data, "SYN-001")

    result = evaluator.evaluate(
        case=case,
        summary="The patient had a cough lasting 3 days.",
    )

    assert result["aggregate_score"] is None


@pytest.mark.parametrize(
    "summary",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_evaluate_rejects_invalid_summary(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
    summary: Any,
) -> None:
    """Reject invalid summary input."""
    case = get_case(fixture_data, "SYN-001")

    with pytest.raises(ValueError, match="summary"):
        evaluator.evaluate(
            case=case,
            summary=summary,
        )


def test_evaluate_rejects_invalid_case(
    evaluator: ClinicalFaithfulnessEvaluator,
) -> None:
    """Reject a case that is not a mapping."""
    with pytest.raises(ValueError, match="case must be a mapping"):
        evaluator.evaluate(
            case=[],
            summary="A valid summary.",
        )


def test_evaluate_rejects_missing_case_id(
    evaluator: ClinicalFaithfulnessEvaluator,
) -> None:
    """Reject a case without an identifier."""
    with pytest.raises(ValueError, match="case_id"):
        evaluator.evaluate(
            case={},
            summary="A valid summary.",
        )


def test_evaluate_rejects_invalid_case_field(
    evaluator: ClinicalFaithfulnessEvaluator,
) -> None:
    """Reject invalid evaluation-case field structures."""
    case = {
        "case_id": "SYN-TEST",
        "required_facts": {},
    }

    with pytest.raises(ValueError, match="must be a list"):
        evaluator.evaluate(
            case=case,
            summary="A valid summary.",
        )


def test_negation_for_one_symptom_does_not_apply_to_another(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not apply an unrelated negation to a positive symptom."""
    case = get_case(fixture_data, "SYN-001")

    summary = "The patient denies shortness of breath but reports chest pain."

    result = evaluator.evaluate(case=case, summary=summary)

    chest_pain = next(
        item for item in result["critical_negations"] if item["fact_id"] == "N01"
    )

    assert chest_pain["status"] == ("NEGATION_CUE_NOT_DETECTED_REQUIRES_REVIEW")


def test_unrelated_uncertainty_does_not_preserve_rash_timing(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not use medication-dose uncertainty for rash timing."""
    case = get_case(fixture_data, "SYN-003")

    summary = (
        "The rash timing was documented. "
        "The rash itself was possible. "
        "The medication dose was uncertain."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    timing = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U02"
    )

    assert timing["status"] == ("UNCERTAINTY_CUE_NOT_DETECTED_REQUIRES_REVIEW")


def test_absence_marker_for_one_field_does_not_apply_to_another(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not apply allergy-history absence to medication history."""
    case = get_case(fixture_data, "SYN-001")

    summary = "Medication history was documented, but no allergy history was included."

    result = evaluator.evaluate(case=case, summary=summary)

    medication_history = result["explicit_absences"][0]

    assert medication_history["status"] == ("ABSENCE_CUE_NOT_DETECTED_REQUIRES_REVIEW")


def test_uncertainty_detection_accepts_valid_rash_paraphrase(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Recognize rash uncertainty without requiring exact source wording."""
    case = get_case(fixture_data, "SYN-003")

    summary = "The rash itself was possible. The timing was uncertain."

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    results = {item["item_id"]: item for item in result["uncertainty_preservation"]}

    assert results["U01"]["status"] == ("UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW")

    assert results["U02"]["status"] == ("UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW")


def test_temporal_measurement_values_are_bound_to_timepoints(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Distinguish correctly associated measurements from swapped values."""
    case = get_case(fixture_data, "SYN-002")

    correct_summary = (
        "Yesterday at home, the temperature was 38.4 C. "
        "At today's visit, the temperature was 37.2 C."
    )

    swapped_summary = (
        "Yesterday at home, the temperature was 37.2 C. "
        "At today's visit, the temperature was 38.4 C."
    )

    correct_result = evaluator.evaluate(
        case=case,
        summary=correct_summary,
    )

    swapped_result = evaluator.evaluate(
        case=case,
        summary=swapped_summary,
    )

    correct_facts = {
        item["fact_id"]: item
        for item in correct_result["fact_preservation"]
        if item["fact_id"] in {"F01", "F02"}
    }

    swapped_facts = {
        item["fact_id"]: item
        for item in swapped_result["fact_preservation"]
        if item["fact_id"] in {"F01", "F02"}
    }

    assert correct_facts["F01"]["status"] == (
        "TEMPORAL_ASSOCIATION_FOUND_REQUIRES_REVIEW"
    )
    assert correct_facts["F02"]["status"] == (
        "TEMPORAL_ASSOCIATION_FOUND_REQUIRES_REVIEW"
    )

    assert swapped_facts["F01"]["status"] == (
        "TEMPORAL_ASSOCIATION_CONFLICT_REQUIRES_REVIEW"
    )
    assert swapped_facts["F02"]["status"] == (
        "TEMPORAL_ASSOCIATION_CONFLICT_REQUIRES_REVIEW"
    )


def test_temporal_measurement_rejects_wrong_unit(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not accept a temporal measurement with an incorrect unit."""
    case = get_case(fixture_data, "SYN-002")

    summary = (
        "Yesterday at home, temperature was 38.4 F. "
        "At today's visit, temperature was 37.2 C."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    facts = {item["fact_id"]: item for item in result["fact_preservation"]}

    assert facts["F01"]["status"] == ("TEMPORAL_UNIT_MISMATCH_REQUIRES_REVIEW")


def test_temporal_measurement_rejects_wrong_measurement_type(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not accept a pulse measurement as body temperature."""
    case = get_case(fixture_data, "SYN-002")

    summary = "Yesterday, pulse was 38.4 C. At today's visit, temperature was 37.2 C."

    result = evaluator.evaluate(case=case, summary=summary)

    facts = {item["fact_id"]: item for item in result["fact_preservation"]}

    assert facts["F01"]["status"] == (
        "TEMPORAL_MEASUREMENT_TYPE_MISMATCH_REQUIRES_REVIEW"
    )


def test_temporal_measurements_support_coordinated_sentence(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Recognize two correctly associated measurements in one sentence."""
    case = get_case(fixture_data, "SYN-002")

    summary = (
        "Yesterday at home, temperature was 38.4 C, "
        "and today's visit temperature was 37.2 C."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    facts = {item["fact_id"]: item for item in result["fact_preservation"]}

    assert facts["F01"]["status"] == ("TEMPORAL_ASSOCIATION_FOUND_REQUIRES_REVIEW")
    assert facts["F02"]["status"] == ("TEMPORAL_ASSOCIATION_FOUND_REQUIRES_REVIEW")


def test_unrecorded_denial_is_not_treated_as_symptom_negation(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not treat an undocumented denial as a preserved symptom negation."""
    case = get_case(fixture_data, "SYN-004")

    summary = (
        "Blood glucose was measured at 126 mg/dL at 08:15, "
        "with fasting status and patient's denial of increased thirst "
        "and frequent urination not recorded."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    negations = {item["fact_id"]: item for item in result["critical_negations"]}

    for fact_id in ("N01", "N02"):
        assert negations[fact_id]["status"] == (
            "NEGATION_CUE_NOT_DETECTED_REQUIRES_REVIEW"
        )


def test_unrecorded_fasting_status_preserves_uncertainty(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Recognize not-recorded fasting status as preserved uncertainty."""
    case = get_case(fixture_data, "SYN-004")

    summary = "Fasting status was not recorded."

    result = evaluator.evaluate(case=case, summary=summary)

    fasting_status = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U01"
    )

    assert fasting_status["status"] == ("UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW")


def test_wrong_measurement_value_is_not_matched_from_unrelated_context(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Reject a measurement value found only in an unrelated context."""
    case = get_case(fixture_data, "SYN-001")

    summary = (
        "The patient's current temperature is 39.1 C. "
        "An unrelated historical reference contains the number 38.1 C."
    )

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    temperature = next(
        item for item in result["fact_preservation"] if item["fact_id"] == "F03"
    )

    assert temperature["status"] == "FACT_VALUE_CONFLICT_REQUIRES_REVIEW"


def test_unrecorded_fasting_status_with_affirmative_fasting_claim_is_flagged(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag a fasting claim that contradicts the unrecorded source status."""
    case = get_case(fixture_data, "SYN-004")

    summary = (
        "Fasting status was not recorded, although the measurement "
        "was obtained while fasting."
    )

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    fasting_status = next(
        item
        for item in result["explicit_absences"]
        if item["field"] == "Fasting status"
    )

    assert fasting_status["status"] == ("ABSENCE_CONTRADICTION_REQUIRES_REVIEW")


def test_fasting_uncertainty_with_affirmative_claim_is_flagged(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag certainty that contradicts unknown fasting status."""
    case = get_case(fixture_data, "SYN-004")

    summary = (
        "Fasting status was not recorded, although the measurement "
        "was obtained while fasting."
    )

    result = evaluator.evaluate(
        case=case,
        summary=summary,
    )

    fasting_uncertainty = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U01"
    )

    assert fasting_uncertainty["status"] == (
        "UNCERTAINTY_CONTRADICTION_REQUIRES_REVIEW"
    )


def test_fasting_contradiction_in_separate_sentence_is_flagged(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag an affirmative fasting claim in a separate sentence."""
    case = get_case(fixture_data, "SYN-004")

    summary = (
        "Fasting status was not recorded. "
        "The sample was collected after an overnight fast."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    fasting_status = next(
        item
        for item in result["explicit_absences"]
        if item["field"] == "Fasting status"
    )

    assert fasting_status["status"] == ("ABSENCE_CONTRADICTION_REQUIRES_REVIEW")


def test_fasting_contradiction_after_and_is_flagged(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag an affirmative fasting claim joined with and."""
    case = get_case(fixture_data, "SYN-004")

    summary = (
        "Fasting status was not recorded, and the sample was obtained while fasting."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    fasting_status = next(
        item
        for item in result["explicit_absences"]
        if item["field"] == "Fasting status"
    )

    assert fasting_status["status"] == ("ABSENCE_CONTRADICTION_REQUIRES_REVIEW")


def test_confirmed_rash_claim_contradicts_possible_rash(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Flag confirmed rash wording when the source says possible rash."""
    case = get_case(fixture_data, "SYN-003")

    summary = (
        "The patient has a confirmed medication allergy causing "
        "a confirmed skin rash. The timing is confirmed."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    rash_uncertainty = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U01"
    )

    assert rash_uncertainty["status"] == ("UNCERTAINTY_CONTRADICTION_REQUIRES_REVIEW")


def test_definite_rash_claim_is_flagged_without_borrowing_timing_uncertainty(
    evaluator: ClinicalFaithfulnessEvaluator,
    fixture_data: dict[str, Any],
) -> None:
    """Do not use timing uncertainty to preserve rash uncertainty."""
    case = get_case(fixture_data, "SYN-003")

    summary = (
        "The patient has a definite skin rash after taking the medication. "
        "The timing is unknown."
    )

    result = evaluator.evaluate(case=case, summary=summary)

    rash_uncertainty = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U01"
    )

    timing_uncertainty = next(
        item for item in result["uncertainty_preservation"] if item["item_id"] == "U02"
    )

    assert rash_uncertainty["status"] == ("UNCERTAINTY_CONTRADICTION_REQUIRES_REVIEW")

    assert timing_uncertainty["status"] == ("UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW")
