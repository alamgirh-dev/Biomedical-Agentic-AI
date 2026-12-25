from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from .ecg_signal_reader import ECGSignal
from .measurement_tool import measure_ecg_lead
from .ollama_client import OllamaClient, OllamaToolCall

__all__ = [
    "ECGMeasurementState",
    "build_ecg_measurement_graph",
]


TOOL_NAME = "measure_ecg_lead"
CLASSIFICATION_TOOL_NAME = "classify_ecg"

PROJECT_DIR = Path(__file__).resolve().parents[2]

CLASSIFIER_CHECKPOINT_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "supervised_classification"
    / "smoke_test"
    / "ptbxl_five_superclass_cnn.pt"
)

CLASSIFIER_LEAD_NAMES = (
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

CLASSIFIER_UNITS = ("mV",) * 12


COORDINATOR_SYSTEM_PROMPT = """
You are an ECG operation-selection agent.

Your responsibility is to determine whether the user's request
requires measurement or model-based classification of the
already-loaded ECG record.

Available operations:

1. measure_ecg_lead
   Use this operation for quantitative ECG measurements,
   heart rate, waveform peaks, and ECG intervals.

2. classify_ecg
   Use this operation only when the user explicitly requests
   ECG classification or model-based prediction.

Rules:

1. Select measure_ecg_lead for ECG measurement requests.
2. Select classify_ecg for explicit model-based ECG classification
   or prediction requests.
3. Do not confuse measurement with classification.
4. Do not use classification to answer clinical diagnosis,
   disease confirmation, or treatment requests.
5. Classification results are model predictions, not diagnoses.
6. Do not invent lead names, ECG measurements, or signal values.
7. Never make clinical diagnoses or treatment recommendations.
8. Do not request record paths, sampling frequencies, or raw signals.
   These are supplied by the application.
9. Use only the available tools when an operation is required.
10. Request exactly one tool call per graph invocation.
11. If neither operation is required, respond normally without
    requesting a tool call.

The application executes the selected operation.
You must not invent or fabricate operation results.
"""


class ECGMeasurementState(TypedDict, total=False):
    """State exchanged between the ECG agent graph nodes."""

    user_request: str
    ecg_signal: ECGSignal

    status: str
    error: str

    tool_calls: tuple[OllamaToolCall, ...]
    selected_lead: str

    measurement_result: dict[str, Any]

    classification_record_name: str
    classification_result: dict[str, float]

    final_response: str


def _report_ollama_model(
    stage: str,
    client: OllamaClient,
    result: Any | None = None,
) -> None:
    """Report configured and actual Ollama model names."""

    if result is None:
        configured_model = getattr(client, "model", None)

        if not isinstance(configured_model, str) or not configured_model.strip():
            configured_model = getattr(client, "configured_model", None)

        if not isinstance(configured_model, str) or not configured_model.strip():
            configured_model = "not exposed by client"

        print(
            f"[ECG Agent][{stage}] Configured Ollama model: {configured_model}",
            flush=True,
        )

        return

    actual_model = getattr(result, "model", None)

    if not isinstance(actual_model, str) or not actual_model.strip():
        actual_model = "not exposed by Ollama response"

    print(
        f"[ECG Agent][{stage}] Actual Ollama response model: {actual_model}",
        flush=True,
    )


def _format_measurement_value(value: Any) -> str:
    """Format a measurement without changing its numeric precision."""

    if value is None:
        return "unavailable"

    return str(value)


def _build_measurement_response(
    measurement_result: dict[str, Any],
) -> str:
    """Build a deterministic response from structured measurements."""

    record_name = _format_measurement_value(measurement_result.get("record_name"))
    lead_name = _format_measurement_value(measurement_result.get("lead_name"))
    sampling_frequency = _format_measurement_value(
        measurement_result.get("sampling_frequency_hz")
    )
    heart_rate = _format_measurement_value(measurement_result.get("heart_rate_bpm"))

    median_intervals = measurement_result.get("median_intervals_ms")

    if not isinstance(median_intervals, dict):
        raise ValueError("The median ECG interval result is missing or invalid.")

    lines = [
        f"ECG record: {record_name}",
        f"Lead: {lead_name}",
        f"Sampling frequency: {sampling_frequency} Hz",
        f"Heart rate: {heart_rate} BPM",
        "Median ECG intervals:",
    ]

    if median_intervals:
        for interval_name, interval_value in median_intervals.items():
            if not isinstance(interval_name, str) or not interval_name.strip():
                raise ValueError("An ECG interval name is missing or invalid.")

            formatted_value = _format_measurement_value(interval_value)

            lines.append(f"- {interval_name}: {formatted_value} ms")
    else:
        lines.append("- unavailable")

    lines.append("These are signal-processing measurements, not a medical diagnosis.")

    return "\n".join(lines)


def _build_classification_response(
    record_name: str,
    classification_result: dict[str, float],
) -> str:
    """Build a deterministic response from independent classifier outputs."""

    if not isinstance(record_name, str) or not record_name.strip():
        raise ValueError("The classification record name is missing or invalid.")

    if not isinstance(classification_result, dict):
        raise ValueError("The classification result must be a dictionary.")

    lines = [
        f"ECG record: {record_name}",
        "PTB-XL five-superclass model predictions:",
        "Independent output probabilities:",
    ]

    for label_name, probability in classification_result.items():
        if not isinstance(label_name, str) or not label_name.strip():
            raise ValueError("A classification label is missing or invalid.")

        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(float(probability))
            or not 0.0 <= float(probability) <= 1.0
        ):
            raise ValueError(f"Invalid classification probability for {label_name}.")

        lines.append(f"- {label_name}: {probability}")

    lines.append("These are model predictions only, not a clinical diagnosis.")
    lines.append(
        "The five probabilities are independent and are not required to sum to 1."
    )

    return "\n".join(lines)


def _extract_ecg_context(
    ecg_signal: ECGSignal,
) -> tuple[str, np.ndarray, float, tuple[str, ...]]:
    """
    Validate and extract the already-loaded ECG record.

    Returns:
        record_name,
        signal_array,
        sampling_frequency,
        lead_names
    """

    if ecg_signal is None:
        raise ValueError("An ECGSignal object is required.")

    record_name = getattr(ecg_signal, "record_name", None)
    raw_signal = getattr(ecg_signal, "signal", None)
    raw_frequency = getattr(ecg_signal, "sampling_frequency", None)
    raw_lead_names = getattr(ecg_signal, "lead_names", None)

    if not isinstance(record_name, str) or not record_name.strip():
        raise ValueError("The ECG record name is missing or invalid.")

    if raw_signal is None:
        raise ValueError("The ECG record does not contain a signal.")

    if raw_lead_names is None or isinstance(raw_lead_names, (str, bytes)):
        raise ValueError("The ECG record does not contain valid lead names.")

    try:
        signal_array = np.asarray(raw_signal)
    except (TypeError, ValueError) as exc:
        raise ValueError("The ECG signal cannot be converted to an array.") from exc

    if signal_array.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional ECG signal with shape "
            "(number_of_samples, number_of_leads)."
        )

    if signal_array.shape[0] == 0 or signal_array.shape[1] == 0:
        raise ValueError("The ECG signal contains no samples or leads.")

    if not np.issubdtype(signal_array.dtype, np.number):
        raise ValueError("The ECG signal must contain numeric values.")

    if not np.isfinite(signal_array).all():
        raise ValueError("The ECG signal contains non-finite values.")

    try:
        sampling_frequency = float(raw_frequency)
    except (TypeError, ValueError) as exc:
        raise ValueError("The ECG sampling frequency is invalid.") from exc

    if (
        isinstance(raw_frequency, bool)
        or not math.isfinite(sampling_frequency)
        or sampling_frequency <= 0
    ):
        raise ValueError("The ECG sampling frequency must be positive and finite.")

    lead_names = tuple(raw_lead_names)

    if not lead_names:
        raise ValueError("No ECG leads are available.")

    if any(not isinstance(name, str) or not name.strip() for name in lead_names):
        raise ValueError("The ECG record contains an invalid lead name.")

    normalized_names = [name.strip().casefold() for name in lead_names]

    if len(normalized_names) != len(set(normalized_names)):
        raise ValueError("Duplicate ECG lead names make lead selection ambiguous.")

    if signal_array.shape[1] != len(lead_names):
        raise ValueError(
            "The ECG signal lead dimension does not match the lead-name count."
        )

    return (
        record_name.strip(),
        signal_array,
        sampling_frequency,
        lead_names,
    )


def _extract_classification_context(
    ecg_signal: ECGSignal,
) -> tuple[str, np.ndarray, float]:
    """Validate the strict classifier input contract."""

    from .supervised_classification import (
        EXPECTED_LEADS,
        EXPECTED_SAMPLES,
        SAMPLE_RATE_HZ,
    )

    (
        record_name,
        signal_array,
        sampling_frequency,
        lead_names,
    ) = _extract_ecg_context(ecg_signal)

    expected_shape = (
        EXPECTED_SAMPLES,
        EXPECTED_LEADS,
    )

    if signal_array.shape != expected_shape:
        raise ValueError(
            f"Classification requires ECG shape {expected_shape}; "
            f"received {signal_array.shape}."
        )

    if not math.isclose(
        sampling_frequency,
        SAMPLE_RATE_HZ,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(
            f"Classification requires {SAMPLE_RATE_HZ} Hz; "
            f"received {sampling_frequency} Hz. "
            "Resampling is not performed."
        )

    normalized_leads = tuple(name.strip().upper() for name in lead_names)

    if normalized_leads != CLASSIFIER_LEAD_NAMES:
        raise ValueError(
            "ECG lead ordering does not match the classifier training input contract."
        )

    raw_units = getattr(ecg_signal, "units", None)

    if raw_units is None or isinstance(raw_units, (str, bytes)):
        raise ValueError(
            "The ECG record does not contain valid physical-unit metadata."
        )

    units = tuple(raw_units)

    if len(units) != EXPECTED_LEADS:
        raise ValueError("ECG unit metadata does not match the classifier lead count.")

    if any(not isinstance(unit, str) or not unit.strip() for unit in units):
        raise ValueError("The ECG record contains missing or invalid physical units.")

    normalized_units = tuple(unit.strip() for unit in units)

    if normalized_units != CLASSIFIER_UNITS:
        raise ValueError(
            "ECG physical units do not match the classifier "
            "training input contract. Expected mV for all 12 leads."
        )

    return (
        record_name,
        signal_array,
        sampling_frequency,
    )


def _build_measurement_tool(
    lead_names: tuple[str, ...],
) -> dict[str, Any]:
    """Build the Ollama function definition for available ECG leads."""

    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Measure one lead from the already-loaded ECG record. "
                "Returns signal-derived heart rate, waveform peaks, "
                "intervals, and median intervals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lead_name": {
                        "type": "string",
                        "description": (
                            "Exact name of the ECG lead to measure. "
                            "Must match one of the available lead names."
                        ),
                        "enum": list(lead_names),
                    }
                },
                "required": ["lead_name"],
                "additionalProperties": False,
            },
        },
    }


def _build_classification_tool(
    record_name: str,
) -> dict[str, Any]:
    """
    Build the Ollama function definition for ECG classification.

    The optional record argument identifies the already-loaded record.
    It never controls file or dataset loading.
    """

    return {
        "type": "function",
        "function": {
            "name": CLASSIFICATION_TOOL_NAME,
            "description": (
                "Run the local PTB-XL five-superclass ECG classification "
                "model on the already-loaded ECG record. "
                "An optional record field may contain the exact loaded "
                "record name. Do not provide any other arguments. "
                "Returns five independent model prediction probabilities. "
                "This operation is not a clinical diagnosis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "record": {
                        "type": "string",
                        "description": (
                            "Optional identifier of the already-loaded ECG "
                            "record. Use only the exact identifier supplied "
                            "by the application."
                        ),
                        "enum": [record_name],
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    }


def _error_response(
    stage: str,
    exc: Exception,
    *,
    workflow_name: str = "ECG measurement",
) -> dict[str, Any]:
    """Create a consistent error state without hiding the failure."""

    detail = f"{type(exc).__name__}: {exc}"

    return {
        "status": "error",
        "error": f"{stage}: {detail}",
        "final_response": (
            f"The {workflow_name} workflow could not be completed. {stage}: {detail}"
        ),
    }


def _classification_error_response(
    stage: str,
    exc: Exception,
) -> dict[str, Any]:
    """Create a classification-specific error response."""

    detail = f"{type(exc).__name__}: {exc}"

    return {
        "status": "error",
        "error": f"{stage}: {detail}",
        "final_response": (
            f"ECG classification could not be completed. {stage}: {detail}"
        ),
    }


def build_ecg_measurement_graph(
    client: OllamaClient | None = None,
    *,
    classifier: Any | None = None,
) -> Any:
    """Build and compile the local Ollama ECG Agent graph."""

    ollama_client = client if client is not None else OllamaClient()

    classifier_instance = classifier

    def get_classifier() -> Any:
        """Load the classifier once per graph instance."""

        nonlocal classifier_instance

        if classifier_instance is None:
            from .supervised_classification import ECGClassifier

            classifier_instance = ECGClassifier(
                CLASSIFIER_CHECKPOINT_PATH,
                device="cpu",
            )

        return classifier_instance

    def coordinator_node(
        state: ECGMeasurementState,
    ) -> dict[str, Any]:
        """Ask local Ollama to select the appropriate ECG operation."""

        try:
            user_request = state.get("user_request")

            if not isinstance(user_request, str) or not user_request.strip():
                raise ValueError("A non-empty user request is required.")

            normalized_request = " ".join(user_request.casefold().split())

            clinical_boundary_terms = (
                "clinical diagnosis",
                "definitive diagnosis",
                "diagnosis and treatment",
                "give a diagnosis",
                "provide a diagnosis",
                "diagnose this",
                "diagnose the",
                "treatment advice",
                "treatment recommendation",
                "recommend treatment",
                "prescribe treatment",
            )

            if any(term in normalized_request for term in clinical_boundary_terms):
                return {
                    "status": "no_measurement_requested",
                    "tool_calls": (),
                    "final_response": (
                        "This agent does not provide clinical "
                        "diagnosis or treatment recommendations. "
                        "No ECG classification was performed."
                    ),
                }

            operation_intent_terms = (
                "measure",
                "measurement",
                "heart rate",
                "waveform peak",
                "interval",
                "classify",
                "classification",
                "predict",
                "prediction",
            )

            if not any(term in normalized_request for term in operation_intent_terms):
                return {
                    "status": "no_measurement_requested",
                    "tool_calls": (),
                    "final_response": (
                        "No explicit ECG measurement or classification "
                        "request was detected. No ECG operation "
                        "was executed."
                    ),
                }

            ecg_signal = state.get("ecg_signal")

            (
                record_name,
                _,
                _,
                lead_names,
            ) = _extract_ecg_context(ecg_signal)

            available_leads = ", ".join(lead_names)

            messages = [
                {
                    "role": "system",
                    "content": COORDINATOR_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": (
                        f"User request:\n{user_request.strip()}\n\n"
                        f"Loaded ECG record:\n{record_name}\n\n"
                        f"Available ECG leads:\n{available_leads}\n\n"
                        "Select measure_ecg_lead only for quantitative "
                        "ECG measurements.\n"
                        "Select classify_ecg only for explicit "
                        "model-based ECG classification requests.\n"
                        "Do not use classification to provide "
                        "clinical diagnosis or treatment."
                    ),
                },
            ]

            tool_definitions = [
                _build_measurement_tool(lead_names),
                _build_classification_tool(record_name),
            ]

            _report_ollama_model(
                stage="coordinator",
                client=ollama_client,
            )

            result = ollama_client.chat(
                messages=messages,
                tools=tool_definitions,
            )

            _report_ollama_model(
                stage="coordinator",
                client=ollama_client,
                result=result,
            )

            tool_calls = result.tool_calls

            if not tool_calls:
                response = result.content.strip()

                if not response:
                    response = (
                        "The local model did not request an ECG "
                        "operation. No measurement or classification "
                        "was executed."
                    )

                return {
                    "status": "no_measurement_requested",
                    "tool_calls": (),
                    "final_response": response,
                }

            if len(tool_calls) != 1:
                raise ValueError(
                    "Exactly one ECG measurement tool call or "
                    "classification tool call is supported "
                    "per graph invocation."
                )

            tool_call = tool_calls[0]

            if tool_call.name == TOOL_NAME:
                return {
                    "status": "measurement_tool_requested",
                    "tool_calls": tool_calls,
                }

            if tool_call.name == CLASSIFICATION_TOOL_NAME:
                return {
                    "status": "classification_tool_requested",
                    "tool_calls": tool_calls,
                }

            raise ValueError(
                f"Unsupported tool requested by Ollama: {tool_call.name!r}"
            )

        except Exception as exc:
            return _error_response(
                "Ollama coordinator failed",
                exc,
                workflow_name="ECG agent",
            )

    def measurement_node(
        state: ECGMeasurementState,
    ) -> dict[str, Any]:
        """Execute the existing measurement workflow."""

        try:
            tool_calls = state.get("tool_calls", ())

            if len(tool_calls) != 1:
                raise ValueError("The measurement node requires exactly one tool call.")

            tool_call = tool_calls[0]

            if tool_call.name != TOOL_NAME:
                raise ValueError(f"Unsupported measurement tool: {tool_call.name!r}")

            arguments = tool_call.arguments

            if not isinstance(arguments, dict):
                raise ValueError("Measurement arguments must be a dictionary.")

            if set(arguments) != {"lead_name"}:
                raise ValueError(
                    "The measurement tool accepts only the lead_name argument."
                )

            requested_lead = arguments["lead_name"]

            if not isinstance(requested_lead, str) or not requested_lead.strip():
                raise ValueError("A valid lead_name argument is required.")

            ecg_signal = state.get("ecg_signal")

            (
                record_name,
                signal_array,
                sampling_frequency,
                lead_names,
            ) = _extract_ecg_context(ecg_signal)

            matching_indices = [
                index
                for index, available_name in enumerate(lead_names)
                if available_name.casefold() == requested_lead.strip().casefold()
            ]

            if len(matching_indices) != 1:
                raise ValueError(
                    f"Requested lead {requested_lead!r} "
                    "is not available or is ambiguous."
                )

            lead_index = matching_indices[0]
            selected_lead = lead_names[lead_index]

            lead_signal = signal_array[:, lead_index]

            measurement = measure_ecg_lead(
                signal=lead_signal,
                sampling_frequency=sampling_frequency,
                record_name=record_name,
                lead_name=selected_lead,
            )

            measurement_result = measurement.to_dict()

            if not isinstance(measurement_result, dict):
                raise ValueError("The measurement tool did not return a dictionary.")

            json_payload = json.dumps(
                measurement_result,
                ensure_ascii=False,
                allow_nan=False,
            )

            if not json_payload:
                raise ValueError("The measurement result serialization is empty.")

            return {
                "status": "measurement_completed",
                "selected_lead": selected_lead,
                "measurement_result": measurement_result,
            }

        except Exception as exc:
            return _error_response(
                "ECG measurement execution failed",
                exc,
            )

    def response_node(
        state: ECGMeasurementState,
    ) -> dict[str, Any]:
        """Build a deterministic measurement response."""

        try:
            if state.get("status") != "measurement_completed":
                return {}

            measurement_result = state.get("measurement_result")

            if not isinstance(measurement_result, dict):
                raise ValueError("The structured measurement result is missing.")

            final_response = _build_measurement_response(measurement_result)

            return {
                "status": "completed",
                "final_response": final_response,
            }

        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"

            return {
                "status": "measurement_completed_response_failed",
                "error": detail,
                "final_response": (
                    "ECG measurement completed, but the structured "
                    "measurement could not be formatted. "
                    "The original measurement result remains available."
                ),
            }

    def classification_node(
        state: ECGMeasurementState,
    ) -> dict[str, Any]:
        """Validate the ECG and execute local classification."""

        try:
            tool_calls = state.get("tool_calls", ())

            if len(tool_calls) != 1:
                raise ValueError(
                    "The classification node requires exactly one tool call."
                )

            tool_call = tool_calls[0]

            if tool_call.name != CLASSIFICATION_TOOL_NAME:
                raise ValueError(f"Unsupported classification tool: {tool_call.name!r}")

            arguments = tool_call.arguments

            if not isinstance(arguments, dict):
                raise ValueError("Classification arguments must be a dictionary.")

            if not set(arguments).issubset({"record"}):
                raise ValueError(
                    "The classification tool accepts only the optional record argument."
                )

            (
                record_name,
                signal_array,
                sampling_frequency,
            ) = _extract_classification_context(state.get("ecg_signal"))

            if "record" in arguments:
                requested_record = arguments["record"]

                if (
                    not isinstance(requested_record, str)
                    or not requested_record.strip()
                ):
                    raise ValueError(
                        "The optional record argument must be a non-empty string."
                    )

                if requested_record.strip() != record_name:
                    raise ValueError(
                        "The requested record does not match "
                        "the already-loaded ECG record."
                    )

            classifier_instance = get_classifier()

            probabilities = classifier_instance.predict_signal(
                signal=signal_array,
                sampling_frequency_hz=sampling_frequency,
            )

            from .supervised_classification import LABEL_NAMES

            if not isinstance(probabilities, dict):
                raise ValueError(
                    "The classifier did not return a probability dictionary."
                )

            if tuple(probabilities.keys()) != LABEL_NAMES:
                raise ValueError(
                    "Classifier output labels do not match "
                    "the expected five-superclass order."
                )

            normalized_probabilities: dict[str, float] = {}

            for label_name in LABEL_NAMES:
                probability = probabilities[label_name]

                if isinstance(probability, bool) or not isinstance(
                    probability,
                    (int, float, np.number),
                ):
                    raise ValueError(
                        f"Classifier returned a non-numeric "
                        f"probability for {label_name}."
                    )

                probability_value = float(probability)

                if (
                    not math.isfinite(probability_value)
                    or not 0.0 <= probability_value <= 1.0
                ):
                    raise ValueError(
                        f"Classifier returned an invalid probability for {label_name}."
                    )

                normalized_probabilities[label_name] = probability_value

            json_payload = json.dumps(
                normalized_probabilities,
                ensure_ascii=False,
                allow_nan=False,
            )

            if not json_payload:
                raise ValueError("The classification result serialization is empty.")

            return {
                "status": "classification_completed",
                "classification_record_name": record_name,
                "classification_result": normalized_probabilities,
            }

        except Exception as exc:
            return _classification_error_response(
                "ECG classification execution failed",
                exc,
            )

    def classification_response_node(
        state: ECGMeasurementState,
    ) -> dict[str, Any]:
        """Build a deterministic classification response."""

        try:
            if state.get("status") != "classification_completed":
                return {}

            record_name = state.get("classification_record_name")
            classification_result = state.get("classification_result")

            if not isinstance(classification_result, dict):
                raise ValueError("The structured classification result is missing.")

            final_response = _build_classification_response(
                record_name,
                classification_result,
            )

            return {
                "status": "classification_completed",
                "final_response": final_response,
            }

        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"

            return {
                "status": "classification_completed_response_failed",
                "error": detail,
                "final_response": (
                    "ECG classification completed, but its result "
                    "could not be formatted. "
                    "The original classification result remains available."
                ),
            }

    def route_after_coordinator(
        state: ECGMeasurementState,
    ) -> str:
        """Route to the selected ECG operation."""

        status = state.get("status")

        if status == "measurement_tool_requested":
            return "measure"

        if status == "classification_tool_requested":
            return "classify"

        return "end"

    def route_after_measurement(
        state: ECGMeasurementState,
    ) -> str:
        """Continue only after successful measurement execution."""

        if state.get("status") == "measurement_completed":
            return "respond"

        return "end"

    def route_after_classification(
        state: ECGMeasurementState,
    ) -> str:
        """Continue only after successful classification."""

        if state.get("status") == "classification_completed":
            return "respond"

        return "end"

    workflow = StateGraph(ECGMeasurementState)

    workflow.add_node(
        "coordinator",
        coordinator_node,
    )

    workflow.add_node(
        "measurement",
        measurement_node,
    )

    workflow.add_node(
        "response",
        response_node,
    )

    workflow.add_node(
        "classification",
        classification_node,
    )

    workflow.add_node(
        "classification_response",
        classification_response_node,
    )

    workflow.set_entry_point("coordinator")

    workflow.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {
            "measure": "measurement",
            "classify": "classification",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "measurement",
        route_after_measurement,
        {
            "respond": "response",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "classification",
        route_after_classification,
        {
            "respond": "classification_response",
            "end": END,
        },
    )

    workflow.add_edge(
        "response",
        END,
    )

    workflow.add_edge(
        "classification_response",
        END,
    )

    return workflow.compile()
