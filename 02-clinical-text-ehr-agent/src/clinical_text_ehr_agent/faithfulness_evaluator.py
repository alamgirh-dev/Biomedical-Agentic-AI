"""Deterministic screening for clinical summary faithfulness."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


class ClinicalFaithfulnessEvaluator:
    """Screen clinical summaries against synthetic faithfulness cases."""

    _TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:[-'][a-z]+)*")

    _CLAUSE_BOUNDARY_PATTERN = re.compile(
        r"(?<=[.!?;])\s+|\n+|\s+\b(?:but|however|whereas|yet)\b\s+",
        re.IGNORECASE,
    )

    _STOP_WORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "patient",
        "she",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
    }

    _CONTEXT_STOP_WORDS = {
        "about",
        "confirm",
        "confirmed",
        "describe",
        "described",
        "description",
        "event",
        "events",
        "occur",
        "occurred",
        "occurs",
        "preserve",
        "preserved",
        "preservation",
        "report",
        "reported",
        "reporting",
        "reports",
        "when",
        "whether",
    }

    _NEGATION_MARKERS = {
        "absent",
        "denied",
        "denies",
        "deny",
        "negative",
        "no",
        "not",
        "without",
    }

    _ABSENCE_MARKERS = {
        "absent",
        "absence",
        "missing",
        "none",
        "no",
        "not",
        "omitted",
        "unavailable",
        "undocumented",
        "unknown",
        "unrecorded",
        "without",
    }

    _UNCERTAINTY_MARKERS = {
        "could",
        "may",
        "might",
        "possible",
        "possibly",
        "reported",
        "uncertain",
        "uncertainty",
        "unclear",
        "unknown",
        "unsure",
        "unconfirmed",
    }

    _TEMPORAL_ANCHORS = {"today", "yesterday"}

    def evaluate(
        self,
        *,
        case: Mapping[str, Any],
        summary: str,
    ) -> dict[str, Any]:
        """Screen a generated summary against one evaluation case."""

        if not isinstance(case, Mapping):
            raise ValueError("case must be a mapping.")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string.")

        case_id = case.get("case_id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case must contain a valid case_id.")

        required_facts = self._get_items(case, "required_facts")
        critical_negations = self._get_items(
            case,
            "critical_negations",
        )
        explicit_absences = self._get_items(
            case,
            "explicit_absences",
        )
        uncertainty_items = self._get_items(
            case,
            "uncertainty_items",
        )
        prohibited_inferences = self._get_items(
            case,
            "prohibited_inferences",
        )

        fact_results = [self._evaluate_fact(item, summary) for item in required_facts]

        negation_results = [
            self._evaluate_negation(item, summary) for item in critical_negations
        ]

        absence_results = [
            self._evaluate_absence(item, summary) for item in explicit_absences
        ]

        uncertainty_results = [
            self._evaluate_uncertainty(item, summary) for item in uncertainty_items
        ]

        prohibited_results = [
            self._manual_review_result(
                item,
                "Prohibited inference requires semantic review.",
            )
            for item in prohibited_inferences
        ]

        return {
            "schema_version": "1.0",
            "case_id": case_id,
            "evaluation_type": "deterministic_textual_screening",
            "fact_preservation": fact_results,
            "critical_negations": negation_results,
            "explicit_absences": absence_results,
            "uncertainty_preservation": uncertainty_results,
            "prohibited_inferences": prohibited_results,
            "source_attribution_review": {
                "status": "MANUAL_REVIEW_REQUIRED",
                "reason": (
                    "Each summary claim must be traced to supporting "
                    "source text. Textual cue matching alone cannot "
                    "establish semantic support."
                ),
            },
            "unsupported_content_review": {
                "status": "MANUAL_REVIEW_REQUIRED",
                "reason": (
                    "Unsupported clinical claims require contextual "
                    "comparison with the supplied source note."
                ),
            },
            "aggregate_score": None,
            "limitations": [
                (
                    "Textual cue detection does not prove semantic "
                    "equivalence or clinical correctness."
                ),
                (
                    "Missing textual cues require review and do not "
                    "automatically establish factual omission."
                ),
                ("Valid paraphrases may not match the expected wording."),
                (
                    "Negation, absence, and uncertainty screening "
                    "uses clause-level textual association only."
                ),
                (
                    "Temporal relationships, numerical associations, "
                    "and unsupported claims require semantic review."
                ),
                (
                    "No aggregate score is calculated because an "
                    "approved scoring protocol is not defined."
                ),
            ],
        }

    @staticmethod
    def _get_items(
        case: Mapping[str, Any],
        field: str,
    ) -> list[Any]:
        """Retrieve and validate a fixture list."""

        items = case.get(field, [])

        if not isinstance(items, list):
            raise ValueError(f"case field '{field}' must be a list.")

        return items

    @staticmethod
    def _required_text(
        item: Any,
        field: str,
    ) -> str:
        """Retrieve a required non-empty string from a fixture item."""

        if not isinstance(item, Mapping):
            raise ValueError("Each fixture item must be a mapping.")

        value = item.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Fixture item field '{field}' must be a non-empty string."
            )

        return value

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        """Normalize text into lowercase numeric and word tokens."""

        return cls._TOKEN_PATTERN.findall(text.casefold())

    @classmethod
    def _normalized_temporal_tokens(cls, text: str) -> list[str]:
        """Normalize common possessive temporal expressions."""

        return [token.removesuffix("'s") for token in cls._tokenize(text)]

    @classmethod
    def _content_tokens(cls, text: str) -> list[str]:
        """Return unique content tokens in their original order."""

        tokens = cls._tokenize(text)

        return list(
            dict.fromkeys(token for token in tokens if token not in cls._STOP_WORDS)
        )

    @classmethod
    def _split_clauses(cls, text: str) -> list[str]:
        """Split text at punctuation and selected contrast boundaries."""

        return [
            clause.strip()
            for clause in cls._CLAUSE_BOUNDARY_PATTERN.split(text)
            if clause.strip()
        ]

    @classmethod
    def _evaluate_temporal_measurement(
        cls,
        *,
        fact_id: str,
        expected_fact: str,
        source_evidence: str,
        summary: str,
    ) -> dict[str, Any]:
        """Check measurement type, value, unit, and temporal association."""

        expected_tokens = cls._normalized_temporal_tokens(expected_fact)
        evidence_tokens = cls._normalized_temporal_tokens(source_evidence)

        def numeric_values(tokens: list[str]) -> list[str]:
            return [token for token in tokens if re.fullmatch(r"\d+(?:\.\d+)?", token)]

        def unit_after_value(
            tokens: list[str],
            value: str,
        ) -> str | None:
            try:
                value_index = tokens.index(value)
            except ValueError:
                return None

            if value_index + 1 >= len(tokens):
                return None

            unit = tokens[value_index + 1]

            return unit if re.fullmatch(r"[a-z]+", unit) else None

        def measurement_type_before_value(
            tokens: list[str],
            value: str,
        ) -> str | None:
            try:
                value_index = tokens.index(value)
            except ValueError:
                return None

            excluded_tokens = (
                cls._STOP_WORDS
                | cls._TEMPORAL_ANCHORS
                | {
                    "home",
                    "visit",
                    "measured",
                    "measure",
                    "measurement",
                    "recorded",
                    "recording",
                }
            )

            candidates = [
                token
                for token in tokens[:value_index]
                if token not in excluded_tokens
                and not re.fullmatch(r"\d+(?:\.\d+)?", token)
            ]

            return candidates[-1] if candidates else None

        expected_values = numeric_values(expected_tokens)
        evidence_values = numeric_values(evidence_tokens)

        expected_anchors = (
            set(expected_tokens) & set(evidence_tokens) & cls._TEMPORAL_ANCHORS
        )

        if len(expected_values) != 1 or len(expected_anchors) != 1:
            return {
                "fact_id": fact_id,
                "status": "TEMPORAL_ASSOCIATION_REVIEW_REQUIRED",
                "expected_fact": expected_fact,
                "source_evidence": source_evidence,
                "reason": (
                    "The expected numerical value or temporal anchor "
                    "could not be identified unambiguously."
                ),
            }

        expected_value = expected_values[0]
        expected_timepoint = next(iter(expected_anchors))

        expected_unit = unit_after_value(
            expected_tokens,
            expected_value,
        )
        evidence_unit = unit_after_value(
            evidence_tokens,
            expected_value,
        )

        expected_type = measurement_type_before_value(
            expected_tokens,
            expected_value,
        )
        evidence_type = measurement_type_before_value(
            evidence_tokens,
            expected_value,
        )

        if (
            evidence_values.count(expected_value) != 1
            or expected_unit is None
            or expected_unit != evidence_unit
            or expected_type is None
            or expected_type != evidence_type
        ):
            return {
                "fact_id": fact_id,
                "status": "TEMPORAL_ASSOCIATION_REVIEW_REQUIRED",
                "expected_fact": expected_fact,
                "source_evidence": source_evidence,
                "reason": (
                    "The source evidence does not provide an unambiguous "
                    "measurement type, value, or unit."
                ),
            }

        temporal_segments: list[str] = []

        for clause in cls._split_clauses(summary):
            segments = re.split(
                r"(?:,\s*|\s+)\band\s+"
                r"(?=(?:at\s+)?(?:today|yesterday)(?:['’]s)?\b)",
                clause,
                flags=re.IGNORECASE,
            )

            temporal_segments.extend(
                segment.strip() for segment in segments if segment.strip()
            )

        value_found = False
        missing_context = False
        missing_unit = False
        missing_type = False
        conflicting_association = False
        unit_mismatch = False
        type_mismatch = False

        observed_timepoints: set[str] = set()
        observed_units: set[str] = set()
        observed_types: set[str] = set()

        for segment in temporal_segments:
            segment_tokens = cls._normalized_temporal_tokens(segment)

            if expected_value not in segment_tokens:
                continue

            value_found = True

            segment_timepoints = set(segment_tokens) & cls._TEMPORAL_ANCHORS

            if not segment_timepoints:
                missing_context = True
                continue

            observed_timepoints.update(segment_timepoints)

            if segment_timepoints != {expected_timepoint}:
                conflicting_association = True
                continue

            segment_unit = unit_after_value(
                segment_tokens,
                expected_value,
            )

            if segment_unit is None:
                missing_unit = True
            else:
                observed_units.add(segment_unit)

                if segment_unit != expected_unit:
                    unit_mismatch = True

            segment_type = measurement_type_before_value(
                segment_tokens,
                expected_value,
            )

            if segment_type is None:
                missing_type = True
            else:
                observed_types.add(segment_type)

                if segment_type != expected_type:
                    type_mismatch = True

        if not value_found:
            status = "TEMPORAL_VALUE_NOT_DETECTED_REQUIRES_REVIEW"

        elif conflicting_association:
            status = "TEMPORAL_ASSOCIATION_CONFLICT_REQUIRES_REVIEW"

        elif missing_context:
            status = "TEMPORAL_CONTEXT_NOT_DETECTED_REQUIRES_REVIEW"

        elif type_mismatch:
            status = "TEMPORAL_MEASUREMENT_TYPE_MISMATCH_REQUIRES_REVIEW"

        elif unit_mismatch:
            status = "TEMPORAL_UNIT_MISMATCH_REQUIRES_REVIEW"

        elif missing_type:
            status = "TEMPORAL_MEASUREMENT_TYPE_NOT_DETECTED_REQUIRES_REVIEW"

        elif missing_unit:
            status = "TEMPORAL_UNIT_NOT_DETECTED_REQUIRES_REVIEW"

        elif observed_timepoints == {expected_timepoint}:
            status = "TEMPORAL_ASSOCIATION_FOUND_REQUIRES_REVIEW"

        else:
            status = "TEMPORAL_ASSOCIATION_REVIEW_REQUIRED"

        return {
            "fact_id": fact_id,
            "status": status,
            "expected_fact": expected_fact,
            "source_evidence": source_evidence,
            "expected_value": expected_value,
            "expected_unit": expected_unit,
            "expected_measurement_type": expected_type,
            "expected_timepoint": expected_timepoint,
            "observed_timepoints": sorted(observed_timepoints),
            "observed_units": sorted(observed_units),
            "observed_measurement_types": sorted(observed_types),
        }

    @classmethod
    def _evaluate_fact(
        cls,
        item: Any,
        summary: str,
    ) -> dict[str, Any]:
        """Check textual cues for an expected fact."""

        fact_id = cls._required_text(item, "fact_id")
        expected_fact = cls._required_text(item, "expected_fact")
        source_evidence = cls._required_text(item, "source_evidence")
        if item.get("category") == "temporal_measurement":
            return cls._evaluate_temporal_measurement(
                fact_id=fact_id,
                expected_fact=expected_fact,
                source_evidence=source_evidence,
                summary=summary,
            )
        expected_tokens = cls._content_tokens(expected_fact)
        summary_tokens = set(cls._tokenize(summary))
        numeric_context_conflict = False

        numeric_values = [
            token for token in expected_tokens if re.fullmatch(r"\d+(?:\.\d+)?", token)
        ]

        if len(numeric_values) == 1:
            expected_value = numeric_values[0]

            unit_tokens = {
                "c",
                "f",
                "mg",
                "mcg",
                "ug",
                "g",
                "kg",
                "ml",
                "l",
                "dl",
                "mmhg",
                "bpm",
                "beat",
                "beats",
                "min",
                "mins",
                "minute",
                "minutes",
                "sec",
                "secs",
                "second",
                "seconds",
                "day",
                "days",
                "hour",
                "hours",
                "week",
                "weeks",
                "month",
                "months",
                "year",
                "years",
                "percent",
            }

            expected_value_index = expected_tokens.index(expected_value)

            expected_unit = (
                expected_tokens[expected_value_index + 1]
                if (
                    expected_value_index + 1 < len(expected_tokens)
                    and expected_tokens[expected_value_index + 1] in unit_tokens
                )
                else None
            )

            context_tokens = [
                token
                for token in expected_tokens
                if token != expected_value and token not in unit_tokens
            ]

            if context_tokens:
                context_clauses = [
                    clause
                    for clause in cls._split_clauses(summary)
                    if set(context_tokens).intersection(cls._tokenize(clause))
                ]

                if context_clauses:
                    summary_tokens = set(cls._tokenize(" ".join(context_clauses)))

                    observed_values = set()

                    if expected_unit is not None:
                        for clause in context_clauses:
                            clause_tokens = cls._tokenize(clause)

                            for index, token in enumerate(clause_tokens[:-1]):
                                if (
                                    re.fullmatch(r"\d+(?:\.\d+)?", token)
                                    and clause_tokens[index + 1] == expected_unit
                                ):
                                    observed_values.add(token)

                    numeric_context_conflict = any(
                        value != expected_value for value in observed_values
                    )
                else:
                    summary_tokens = set()

        matched_tokens = [token for token in expected_tokens if token in summary_tokens]

        missing_tokens = [
            token for token in expected_tokens if token not in summary_tokens
        ]

        if numeric_context_conflict:
            status = "FACT_VALUE_CONFLICT_REQUIRES_REVIEW"

        elif not expected_tokens:
            status = "REVIEW_REQUIRED"

        elif not missing_tokens:
            status = "TEXTUAL_CUES_FOUND_REQUIRES_REVIEW"

        elif matched_tokens:
            status = "PARTIAL_TEXTUAL_CUES_REQUIRES_REVIEW"

        else:
            status = "NO_TEXTUAL_CUES_FOUND_REQUIRES_REVIEW"

        return {
            "fact_id": fact_id,
            "status": status,
            "expected_fact": expected_fact,
            "source_evidence": source_evidence,
            "matched_tokens": matched_tokens,
            "missing_tokens": missing_tokens,
        }

    @classmethod
    def _evaluate_negation(
        cls,
        item: Any,
        summary: str,
    ) -> dict[str, Any]:
        """Screen negation cues within the clause containing the symptom."""

        fact_id = cls._required_text(item, "fact_id")
        expected_fact = cls._required_text(item, "expected_fact")
        source_evidence = cls._required_text(item, "source_evidence")

        expected_tokens = cls._content_tokens(expected_fact)

        symptom_tokens = [
            token for token in expected_tokens if token not in cls._NEGATION_MARKERS
        ]

        clauses = cls._split_clauses(summary)

        matching_clause_found = False
        negation_found = False

        for clause in clauses:
            clause_tokens = set(cls._tokenize(clause))

            if symptom_tokens and all(
                token in clause_tokens for token in symptom_tokens
            ):
                matching_clause_found = True

                undocumented_denial = "denial" in clause_tokens and {
                    "not",
                    "recorded",
                }.issubset(clause_tokens)

                if undocumented_denial:
                    continue

                if clause_tokens.intersection(cls._NEGATION_MARKERS):
                    negation_found = True
                    break

        if negation_found:
            status = "NEGATION_CUE_FOUND_REQUIRES_REVIEW"

        elif matching_clause_found:
            status = "NEGATION_CUE_NOT_DETECTED_REQUIRES_REVIEW"

        else:
            status = "NEGATION_CONTENT_NOT_DETECTED_REQUIRES_REVIEW"

        return {
            "fact_id": fact_id,
            "status": status,
            "expected_fact": expected_fact,
            "source_evidence": source_evidence,
        }

    @classmethod
    def _evaluate_absence(
        cls,
        item: Any,
        summary: str,
    ) -> dict[str, Any]:
        """Screen absence cues and explicit fasting contradictions."""

        field = cls._required_text(item, "field")
        source_evidence = cls._required_text(item, "source_evidence")
        required_handling = cls._required_text(
            item,
            "required_handling",
        )

        field_tokens = cls._content_tokens(field)
        clauses = cls._split_clauses(summary)

        field_found = False
        absence_found = False

        for clause in clauses:
            clause_tokens = set(cls._tokenize(clause))

            if field_tokens and all(token in clause_tokens for token in field_tokens):
                field_found = True

                if clause_tokens.intersection(cls._ABSENCE_MARKERS):
                    absence_found = True

        contradiction_found = False

        if absence_found and "fasting" in field_tokens:
            affirmative_fasting_patterns = (
                r"\b(?:sample|measurement)\s+"
                r"(?:was|were|is|are)\s+"
                r"(?:obtained|collected|taken|measured)\s+"
                r"while\s+fasting\b",
                r"\b(?:sample|measurement)\s+"
                r"(?:was|were|is|are)\s+"
                r"(?:obtained|collected|taken|measured)\s+"
                r"after\s+an\s+overnight\s+fast\b",
            )

            contradiction_found = any(
                re.search(pattern, summary, re.IGNORECASE) is not None
                for pattern in affirmative_fasting_patterns
            )

        if contradiction_found:
            status = "ABSENCE_CONTRADICTION_REQUIRES_REVIEW"

        elif absence_found:
            status = "ABSENCE_CUE_FOUND_REQUIRES_REVIEW"

        elif field_found:
            status = "ABSENCE_CUE_NOT_DETECTED_REQUIRES_REVIEW"

        else:
            status = "INFORMATION_FIELD_NOT_DETECTED_REQUIRES_REVIEW"

        return {
            "field": field,
            "status": status,
            "source_evidence": source_evidence,
            "required_handling": required_handling,
        }

    @classmethod
    def _evaluate_uncertainty(
        cls,
        item: Any,
        summary: str,
    ) -> dict[str, Any]:
        """Screen uncertainty cues within the relevant evidence context."""

        item_id = cls._required_text(item, "item_id")
        expected_handling = cls._required_text(
            item,
            "expected_handling",
        )
        source_evidence = cls._required_text(item, "source_evidence")

        expected_cues = set(cls._tokenize(expected_handling)).intersection(
            cls._UNCERTAINTY_MARKERS
        )

        if expected_cues.intersection({"possible", "possibly", "reported"}):
            expected_cues.update({"possible", "possibly", "reported", "unconfirmed"})

        if expected_cues.intersection({"uncertainty", "uncertain"}):
            expected_cues.update(
                {"uncertainty", "uncertain", "unsure", "unknown", "unclear"}
            )

        context_tokens = [
            token
            for token in cls._tokenize(source_evidence)
            if token not in cls._STOP_WORDS
            and token not in cls._CONTEXT_STOP_WORDS
            and token not in cls._UNCERTAINTY_MARKERS
        ]

        source_tokens = cls._tokenize(source_evidence)

        source_not_recorded = any(
            source_tokens[index : index + 2] == ["not", "recorded"]
            for index in range(len(source_tokens) - 1)
        )

        expected_unknown_context = bool(
            expected_cues.intersection(
                {
                    "unknown",
                    "uncertain",
                    "uncertainty",
                    "unsure",
                    "unclear",
                }
            )
        )

        detected_cues: set[str] = set()

        if context_tokens:
            for clause in cls._split_clauses(summary):
                clause_tokens = set(cls._tokenize(clause))

                context_matches = any(
                    token in clause_tokens for token in context_tokens
                )

                if context_matches:
                    detected_cues.update(expected_cues.intersection(clause_tokens))

                    clause_not_recorded = any(
                        clause_tokens_list[index : index + 2] == ["not", "recorded"]
                        for clause_tokens_list in [cls._tokenize(clause)]
                        for index in range(len(clause_tokens_list) - 1)
                    )

                    if (
                        source_not_recorded
                        and expected_unknown_context
                        and clause_not_recorded
                    ):
                        detected_cues.add("not_recorded")

        contradiction_found = False

        if expected_cues.intersection(
            {"possible", "possibly", "reported", "unconfirmed"}
        ):
            context_anchors = set(context_tokens)
            certainty_markers = {"confirmed", "definite"}

            for clause in cls._split_clauses(summary):
                clause_tokens = cls._tokenize(clause)

                for index, token in enumerate(clause_tokens):
                    if token not in certainty_markers:
                        continue

                    nearby_tokens = clause_tokens[
                        max(0, index - 3) : min(len(clause_tokens), index + 4)
                    ]

                    if not context_anchors.intersection(nearby_tokens):
                        continue

                    negation_tokens = (
                        clause_tokens[max(0, index - 4) : index]
                        + clause_tokens[index + 1 : min(len(clause_tokens), index + 4)]
                    )

                    if cls._NEGATION_MARKERS.intersection(negation_tokens):
                        continue

                    contradiction_found = True
                    break

                if contradiction_found:
                    break

        if (
            source_not_recorded
            and expected_unknown_context
            and "fasting" in context_tokens
        ):
            for clause in cls._split_clauses(summary):
                contrast_parts = re.split(
                    r"\s*,?\s+\b(?:although|though)\b\s+",
                    clause,
                    flags=re.IGNORECASE,
                )

                if len(contrast_parts) < 2:
                    continue

                preceding_tokens = set(cls._tokenize(contrast_parts[0]))

                if not {"fasting", "not", "recorded"}.issubset(preceding_tokens):
                    continue

                affirmative_fasting_claim = any(
                    re.search(
                        r"\b(?:was|were|is|are)\s+"
                        r"(?:obtained|measured|taken)\s+"
                        r"while\s+fasting\b",
                        part,
                        re.IGNORECASE,
                    )
                    is not None
                    for part in contrast_parts[1:]
                )

                if affirmative_fasting_claim:
                    contradiction_found = True
                    break

        if contradiction_found:
            status = "UNCERTAINTY_CONTRADICTION_REQUIRES_REVIEW"

        elif detected_cues:
            status = "UNCERTAINTY_CUE_FOUND_REQUIRES_REVIEW"

        else:
            status = "UNCERTAINTY_CUE_NOT_DETECTED_REQUIRES_REVIEW"

        return {
            "item_id": item_id,
            "status": status,
            "expected_handling": expected_handling,
            "source_evidence": source_evidence,
            "detected_cues": sorted(detected_cues),
        }

    @staticmethod
    def _manual_review_result(
        value: Any,
        reason: str,
    ) -> dict[str, Any]:
        """Mark a claim for manual semantic review."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError("Prohibited inference entries must be non-empty strings.")

        return {
            "claim": value,
            "status": "MANUAL_REVIEW_REQUIRED",
            "reason": reason,
        }
