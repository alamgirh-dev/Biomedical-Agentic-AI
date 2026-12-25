from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import biomedical_time_series_agent.ecg_agent_graph as graph_module
from biomedical_time_series_agent.ollama_client import (
    OllamaChatResult,
    OllamaToolCall,
)

EXPECTED_LEADS = (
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

EXPECTED_LABELS = (
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP",
)


def _chat_result(
    *,
    content: str = "",
    tool_calls: tuple[OllamaToolCall, ...] = (),
) -> OllamaChatResult:
    return OllamaChatResult(
        model="mock-model",
        content=content,
        tool_calls=tool_calls,
        done=True,
        total_duration=None,
        prompt_eval_count=None,
        eval_count=None,
    )


def _tool_call(
    *,
    name: str = "measure_ecg_lead",
    arguments: dict[str, Any] | None = None,
) -> OllamaToolCall:
    return OllamaToolCall(
        name=name,
        arguments=(arguments if arguments is not None else {"lead_name": "I"}),
    )


def _measurement_tool_call() -> OllamaToolCall:
    return _tool_call(
        name="measure_ecg_lead",
        arguments={"lead_name": "I"},
    )


def _classification_tool_call(
    arguments: dict[str, Any] | None = None,
) -> OllamaToolCall:
    return _tool_call(
        name="classify_ecg",
        arguments=arguments if arguments is not None else {},
    )


def _measurement_payload() -> dict[str, Any]:
    return {
        "record_name": "00001_lr",
        "lead_name": "I",
        "sampling_frequency_hz": 100,
        "number_of_samples": 1000,
        "duration_seconds": 10.0,
        "heart_rate_bpm": 63.916,
        "r_peak_count": 10,
        "wave_peaks_samples": {
            "ECG_R_Peaks": (100, 200, 300),
        },
        "intervals_ms": {
            "RR": (930.0, 940.0, 950.0),
        },
        "median_intervals_ms": {
            "RR": 940.0,
            "PR": 65.0,
            "P_duration": 90.0,
            "QRS_duration": 150.0,
            "QT": 445.0,
            "T_duration": 120.0,
        },
    }


def _classification_probabilities() -> dict[str, float]:
    return {
        "NORM": 0.40,
        "MI": 0.50,
        "STTC": 0.60,
        "CD": 0.70,
        "HYP": 0.80,
    }


def _ecg_signal() -> SimpleNamespace:
    """Return the original minimal two-lead measurement fixture."""

    return SimpleNamespace(
        record_name="00001_lr",
        signal=np.array(
            [
                [0.10, 0.20],
                [0.30, 0.40],
                [0.50, 0.60],
                [0.70, 0.80],
            ],
            dtype=np.float64,
        ),
        sampling_frequency=100,
        lead_names=("I", "II"),
    )


def _classification_ecg_signal(
    *,
    signal: np.ndarray | None = None,
    sampling_frequency: float = 100,
    lead_names: tuple[str, ...] = EXPECTED_LEADS,
    units: tuple[str, ...] | None = ("mV",) * 12,
) -> SimpleNamespace:
    """Return a valid synthetic ECG fixture for classification tests."""

    if signal is None:
        signal = np.zeros(
            (1000, 12),
            dtype=np.float32,
        )

    return SimpleNamespace(
        record_name="00009_lr",
        signal=signal,
        sampling_frequency=sampling_frequency,
        lead_names=lead_names,
        units=units,
    )


def _graph_input(
    *,
    user_request: str = "Measure heart rate for lead I.",
) -> dict[str, Any]:
    return {
        "user_request": user_request,
        "ecg_signal": _ecg_signal(),
    }


def _classification_graph_input(
    *,
    user_request: str = "Classify this ECG using the local model.",
    ecg_signal: SimpleNamespace | None = None,
) -> dict[str, Any]:
    return {
        "user_request": user_request,
        "ecg_signal": (
            ecg_signal if ecg_signal is not None else _classification_ecg_signal()
        ),
    }


class FakeOllamaClient:
    """Deterministic Ollama client for graph regression tests."""

    def __init__(
        self,
        *,
        coordinator_result: OllamaChatResult | None = None,
    ) -> None:
        self.coordinator_result = (
            coordinator_result
            if coordinator_result is not None
            else _chat_result(
                tool_calls=(_measurement_tool_call(),),
            )
        )

        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: Any,
        tools: Any = None,
        options: Any = None,
    ) -> OllamaChatResult:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "options": options,
            }
        )

        if tools is None:
            raise AssertionError(
                "Unexpected second Ollama call: "
                "the final response must be deterministic."
            )

        return self.coordinator_result


class FakeECGClassifier:
    """Deterministic classifier for graph integration tests."""

    def __init__(
        self,
        *,
        probabilities: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.probabilities = (
            probabilities
            if probabilities is not None
            else _classification_probabilities()
        )

        self.error = error
        self.calls: list[dict[str, Any]] = []

    def predict_signal(
        self,
        signal: np.ndarray,
        sampling_frequency_hz: float,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "signal": signal.copy(),
                "sampling_frequency_hz": sampling_frequency_hz,
            }
        )

        if self.error is not None:
            raise self.error

        return self.probabilities


def _install_measurement_stub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    error: Exception | None = None,
) -> list[dict[str, Any]]:
    """Replace the real measurement function with a controlled test double."""

    calls: list[dict[str, Any]] = []
    payload = _measurement_payload()

    def fake_measure_ecg_lead(
        signal: np.ndarray,
        sampling_frequency: float,
        *,
        record_name: str,
        lead_name: str,
    ) -> SimpleNamespace:
        calls.append(
            {
                "signal": signal.copy(),
                "sampling_frequency": sampling_frequency,
                "record_name": record_name,
                "lead_name": lead_name,
            }
        )

        if error is not None:
            raise error

        return SimpleNamespace(
            to_dict=lambda: payload.copy(),
        )

    monkeypatch.setattr(
        graph_module,
        "measure_ecg_lead",
        fake_measure_ecg_lead,
    )

    return calls


# ============================================================
# EXISTING MEASUREMENT REGRESSION TESTS
# ============================================================


def test_valid_tool_call_executes_measurement_and_generates_deterministic_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    client = FakeOllamaClient()
    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    expected_response = "\n".join(
        [
            "ECG record: 00001_lr",
            "Lead: I",
            "Sampling frequency: 100 Hz",
            "Heart rate: 63.916 BPM",
            "Median ECG intervals:",
            "- RR: 940.0 ms",
            "- PR: 65.0 ms",
            "- P_duration: 90.0 ms",
            "- QRS_duration: 150.0 ms",
            "- QT: 445.0 ms",
            "- T_duration: 120.0 ms",
            ("These are signal-processing measurements, not a medical diagnosis."),
        ]
    )

    assert result["status"] == "completed"
    assert result["selected_lead"] == "I"
    assert result["measurement_result"] == _measurement_payload()
    assert result["final_response"] == expected_response

    assert len(client.calls) == 1
    assert client.calls[0]["tools"] is not None
    assert len(measurement_calls) == 1

    np.testing.assert_array_equal(
        measurement_calls[0]["signal"],
        _ecg_signal().signal[:, 0],
    )

    assert measurement_calls[0]["sampling_frequency"] == 100
    assert measurement_calls[0]["record_name"] == "00001_lr"
    assert measurement_calls[0]["lead_name"] == "I"


def test_deterministic_response_preserves_numeric_precision() -> None:
    measurement = _measurement_payload()

    measurement["heart_rate_bpm"] = 63.916
    measurement["median_intervals_ms"]["RR"] = 940.125

    response = graph_module._build_measurement_response(measurement)

    assert "Heart rate: 63.916 BPM" in response
    assert "- RR: 940.125 ms" in response

    assert "Heart rate: 63.9 BPM" not in response
    assert "RR: 940 ms" not in response


def test_deterministic_response_reports_null_measurements_as_unavailable() -> None:
    measurement = _measurement_payload()

    measurement["heart_rate_bpm"] = None
    measurement["median_intervals_ms"]["PR"] = None

    response = graph_module._build_measurement_response(measurement)

    assert "Heart rate: unavailable BPM" in response
    assert "- PR: unavailable ms" in response


def test_no_tool_call_returns_direct_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            content="No ECG measurement is required.",
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "no_measurement_requested"
    assert result["final_response"] == "No ECG measurement is required."

    assert len(client.calls) == 1
    assert measurement_calls == []
    assert "measurement_result" not in result


def test_invalid_tool_name_is_rejected() -> None:
    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_tool_call(name="unknown_tool"),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "error"
    assert "Unsupported tool requested" in result["error"]
    assert len(client.calls) == 1


def test_invalid_tool_arguments_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(
                _tool_call(
                    arguments={
                        "lead_name": "I",
                        "unexpected_argument": "value",
                    }
                ),
            ),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "error"
    assert "accepts only the lead_name argument" in result["error"]
    assert measurement_calls == []
    assert len(client.calls) == 1


def test_unavailable_lead_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(
                _tool_call(
                    arguments={"lead_name": "V5"},
                ),
            ),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "error"
    assert "is not available or is ambiguous" in result["error"]
    assert measurement_calls == []
    assert len(client.calls) == 1


def test_multiple_tool_calls_are_rejected() -> None:
    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(
                _measurement_tool_call(),
                _measurement_tool_call(),
            ),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "error"
    assert "Exactly one ECG measurement tool call" in result["error"]
    assert len(client.calls) == 1


def test_measurement_failure_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(
        monkeypatch,
        error=RuntimeError("Simulated measurement failure."),
    )

    client = FakeOllamaClient()
    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "error"
    assert "Simulated measurement failure" in result["error"]

    assert len(measurement_calls) == 1
    assert len(client.calls) == 1


def test_response_formatting_failure_preserves_measurement_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    def fail_response_formatting(
        measurement_result: dict[str, Any],
    ) -> str:
        raise RuntimeError("Simulated response formatting failure.")

    monkeypatch.setattr(
        graph_module,
        "_build_measurement_response",
        fail_response_formatting,
    )

    client = FakeOllamaClient()
    graph = graph_module.build_ecg_measurement_graph(client=client)

    result = graph.invoke(_graph_input())

    assert result["status"] == "measurement_completed_response_failed"

    assert "Simulated response formatting failure" in result["error"]

    assert result["measurement_result"] == _measurement_payload()

    assert "measurement completed" in result["final_response"].lower()

    assert len(client.calls) == 1
    assert len(measurement_calls) == 1


# ============================================================
# CLASSIFICATION GRAPH INTEGRATION TESTS
# ============================================================


def test_classification_tool_is_registered_and_executes_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measurement_calls = _install_measurement_stub(monkeypatch)

    expected_probabilities = _classification_probabilities()

    classifier = FakeECGClassifier(
        probabilities=expected_probabilities,
    )

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call(),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    ecg_signal = _classification_ecg_signal()

    result = graph.invoke(
        _classification_graph_input(
            ecg_signal=ecg_signal,
        )
    )

    assert result["status"] == "classification_completed"

    assert result["classification_record_name"] == "00009_lr"
    assert result["classification_result"] == expected_probabilities

    assert tuple(result["classification_result"]) == EXPECTED_LABELS

    assert "PTB-XL five-superclass model predictions:" in (result["final_response"])

    assert "NORM: 0.4" in result["final_response"]
    assert "MI: 0.5" in result["final_response"]

    assert "not a clinical diagnosis" in result["final_response"]
    assert "independent" in result["final_response"]

    assert len(client.calls) == 1

    registered_tools = client.calls[0]["tools"]

    assert isinstance(registered_tools, list)

    registered_tool_names = tuple(item["function"]["name"] for item in registered_tools)

    assert registered_tool_names == (
        "measure_ecg_lead",
        "classify_ecg",
    )

    classification_schema = registered_tools[1]["function"]["parameters"]

    assert classification_schema["required"] == []
    assert classification_schema["properties"]["record"]["enum"] == ["00009_lr"]

    assert classifier.calls
    assert len(classifier.calls) == 1

    np.testing.assert_array_equal(
        classifier.calls[0]["signal"],
        ecg_signal.signal,
    )

    assert classifier.calls[0]["sampling_frequency_hz"] == 100

    assert measurement_calls == []
    assert len(client.calls) == 1


def test_classification_accepts_exact_loaded_record_argument() -> None:
    classifier = FakeECGClassifier()

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call({"record": "00009_lr"}),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "classification_completed"
    assert result["classification_record_name"] == "00009_lr"

    assert len(classifier.calls) == 1
    assert len(client.calls) == 1


def test_classification_rejects_mismatched_record_argument() -> None:
    classifier = FakeECGClassifier()

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call({"record": "00010_lr"}),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "error"

    assert "does not match" in result["error"]

    # A mismatched identifier must never trigger inference.
    assert classifier.calls == []

    assert len(client.calls) == 1


def test_classification_probabilities_remain_independent() -> None:
    probabilities = _classification_probabilities()

    response = graph_module._build_classification_response(
        record_name="00009_lr",
        classification_result=probabilities,
    )

    assert tuple(probabilities) == EXPECTED_LABELS

    assert sum(probabilities.values()) != pytest.approx(1.0)

    for label_name, probability in probabilities.items():
        assert f"{label_name}: {probability}" in response

    assert "not required to sum to 1" in response


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        (
            {"sampling_frequency": 500},
            "requires 100 Hz",
        ),
        (
            {
                "signal": np.zeros(
                    (999, 12),
                    dtype=np.float32,
                )
            },
            "requires ECG shape",
        ),
        (
            {"lead_names": tuple(reversed(EXPECTED_LEADS))},
            "lead ordering",
        ),
        (
            {"units": ("uV",) * 12},
            "physical units",
        ),
        (
            {"units": None},
            "physical-unit metadata",
        ),
    ],
)
def test_classification_rejects_incompatible_ecg_input(
    overrides: dict[str, Any],
    expected_error: str,
) -> None:
    ecg_signal = _classification_ecg_signal(
        **overrides,
    )

    classifier = FakeECGClassifier()

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call(),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(
            ecg_signal=ecg_signal,
        )
    )

    assert result["status"] == "error"

    assert expected_error.casefold() in (result["error"].casefold())

    assert classifier.calls == []
    assert len(client.calls) == 1


def test_classification_rejects_invalid_tool_arguments() -> None:
    classifier = FakeECGClassifier()

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call({"unexpected": "value"}),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "error"

    assert "accepts only the optional record argument" in (result["error"])

    assert classifier.calls == []


def test_classification_failure_returns_specific_error() -> None:
    classifier = FakeECGClassifier(
        error=RuntimeError("Simulated classifier inference failure."),
    )

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call(),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "error"

    assert "Simulated classifier inference failure" in result["error"]

    assert "classification" in result["final_response"].lower()

    assert len(classifier.calls) == 1


@pytest.mark.parametrize(
    ("probabilities", "expected_error"),
    [
        (
            {
                "NORM": 0.5,
            },
            "output labels",
        ),
        (
            {
                **_classification_probabilities(),
                "MI": float("nan"),
            },
            "invalid probability",
        ),
        (
            {
                **_classification_probabilities(),
                "MI": 1.5,
            },
            "invalid probability",
        ),
        (
            {
                **_classification_probabilities(),
                "MI": -0.1,
            },
            "invalid probability",
        ),
    ],
)
def test_classification_rejects_invalid_classifier_outputs(
    probabilities: dict[str, Any],
    expected_error: str,
) -> None:
    classifier = FakeECGClassifier(
        probabilities=probabilities,
    )

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call(),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "error"

    assert expected_error.casefold() in (result["error"].casefold())

    assert len(classifier.calls) == 1


def test_classification_response_failure_preserves_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_probabilities = _classification_probabilities()

    classifier = FakeECGClassifier(
        probabilities=expected_probabilities,
    )

    def fail_classification_response(
        record_name: str,
        classification_result: dict[str, float],
    ) -> str:
        raise RuntimeError("Simulated classification response failure.")

    monkeypatch.setattr(
        graph_module,
        "_build_classification_response",
        fail_classification_response,
    )

    client = FakeOllamaClient(
        coordinator_result=_chat_result(
            tool_calls=(_classification_tool_call(),),
        ),
    )

    graph = graph_module.build_ecg_measurement_graph(
        client=client,
        classifier=classifier,
    )

    result = graph.invoke(
        _classification_graph_input(),
    )

    assert result["status"] == "classification_completed_response_failed"

    assert "Simulated classification response failure" in (result["error"])

    assert result["classification_result"] == expected_probabilities

    assert "classification completed" in (result["final_response"].lower())

    assert len(classifier.calls) == 1
    assert len(client.calls) == 1
