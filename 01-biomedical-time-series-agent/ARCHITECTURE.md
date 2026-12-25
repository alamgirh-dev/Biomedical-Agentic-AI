# Biomedical Time-Series Agent — Architecture

## 1. Purpose

This document describes the implemented architecture of the
Biomedical Time-Series Agent.

The primary task is ECG signal classification using a locally
executed supervised classifier, coordinated through a local
Ollama model and a LangGraph workflow.

The project also provides an ECG measurement workflow and
contrastive pretraining experiments.

This is an independent, research-inspired engineering prototype.
It is not a clinical diagnostic system or a reproduction of
the original ECG-Agent implementation.

## 2. Architecture Overview

The application accepts:

- A user request.
- An ECGSignal object already loaded by the application.

The Coordinator determines whether measurement or classification
is explicitly requested.

The application validates the selected operation and executes
the corresponding local processing component.

## 3. Workflow Architecture

```mermaid
flowchart TD
    A[User Request + Loaded ECGSignal]
    B[Request Validation]
    C[Coordinator Request Guard]
    D[Local Ollama Coordinator]
    E{Tool Selection}
    F[Measurement Node]
    G[Classification Node]
    H[Deterministic Measurement Response]
    I[Deterministic Classification Response]
    J[No-Operation Response]
    K[Error Response]
    L[Final Output]

    A --> B
    B --> C
    C -->|Blocked or no explicit intent| J
    C -->|Allowed request| D
    D --> E
    E -->|measure_ecg_lead| F
    E -->|classify_ecg| G
    E -->|No tool call| J
    F --> H
    G --> I
    B -->|Invalid input| K
    D -->|Execution failure| K
    F -->|Failure| K
    G -->|Failure| K
    H --> L
    I --> L
    J --> L
    K --> L
```

## 4. Main Components

### 4.1 ECG Input

The Graph receives an already-loaded ECGSignal object.

The Graph does not allow the LLM to select a new dataset path
or independently load an arbitrary ECG record.

The application provides the record identity and signal metadata.

### 4.2 Coordinator Request Guard

Before calling Ollama, the application performs request checks.

The current guard:

- Rejects configured clinical diagnosis and treatment requests.
- Requires an explicit measurement or classification keyword.
- Returns a no-operation response when neither is detected.

This is a conservative keyword-based guard.

It is not a comprehensive natural-language intent classifier.
Unrecognized wording may require further evaluation.

### 4.3 Local Ollama Coordinator

Configured model:

`qwen2.5:1.5b`

Endpoint:

`http://127.0.0.1:11434`

The Coordinator receives the request and available ECG context.

It can select:

- `measure_ecg_lead`
- `classify_ecg`

Only one tool call is supported per Graph invocation.

The application validates the returned tool call before execution.

Ollama is responsible for operation selection, not ECG signal
processing or supervised classification.

### 4.4 Measurement Node

Tool:

`measure_ecg_lead`

The Measurement Node:

1. Validates tool arguments.
2. Checks the requested lead against loaded ECG leads.
3. Extracts the corresponding signal.
4. Executes the existing ECG measurement function.
5. Produces structured measurement output.
6. Passes the result to deterministic response generation.

NeuroKit2 is used by the ECG measurement component.

### 4.5 Classification Node

Tool:

`classify_ecg`

The Classification Node validates the loaded ECG input.

The verified classifier input contract includes:

| Parameter | Requirement |
|---|---|
| Signal samples | 1000 |
| Leads | 12 |
| Sampling frequency | 100 Hz |
| Lead order | Expected PTB-XL classifier order |
| Physical units | mV |
| Record argument | Optional; must match loaded record |

The classifier uses the existing supervised classification
component and local checkpoint.

Checkpoint:

`artifacts/supervised_classification/smoke_test/ptbxl_five_superclass_cnn.pt`

Default classifier device:

`CPU`

Expected output labels:

- NORM
- MI
- STTC
- CD
- HYP

Each output is validated as a finite probability in [0, 1].

The values remain independent probabilities.

Softmax and Argmax are not used to transform the outputs.

### 4.6 Deterministic Response Handling

The application builds final responses from structured
measurement and classification outputs.

It validates required fields and probability values.

The final classification response explicitly identifies
the values as model predictions, not a clinical diagnosis.

### 4.7 Error Handling

The Graph returns explicit error states when:

- Input validation fails.
- A tool call is invalid.
- Multiple tool calls are returned.
- Tool arguments are malformed.
- The ECG record identity does not match.
- The classification input contract is violated.
- Measurement or classification execution fails.
- Response formatting fails.

## 5. Graph Nodes and Routing

The implemented Graph contains:

| Node | Responsibility |
|---|---|
| coordinator | Validate and select operation |
| measurement | Execute ECG measurement |
| response | Generate measurement response |
| classification | Execute supervised classification |
| classification_response | Generate classification response |

Routing:

- Measurement request → measurement → response.
- Classification request → classification → classification_response.
- No-operation request → END.
- Failed operation → END with error state.

## 6. Research Task Mapping

The project is mapped to the Time-Series modality and ECG
signal classification task.

The authorized study-level workbook identifies ECG signal
classification under study S01.

This project uses that task as its research context.

The implementation is independently engineered and does not
claim reproduction of the original study's complete system,
model, dataset configuration, or reported performance.

The study's implementation and performance must not be
attributed to this project.

The repository README contains restrictions regarding
manuscript distribution, reproduction, and citation.
Those restrictions must be respected.

The repository README and study-level workbook contain
different code-availability descriptions for S01.
Consequently, original public-code availability is not
claimed by this project.

## 7. Evaluation Evidence

### 7.1 Software Regression

| Verification | Observed Result |
|---|---:|
| ECG Agent Graph tests | 26 passed |
| Ollama client tests | 22 passed |
| Ruff check | Passed |
| Ruff format check | Passed |
| Python compilation | No error |

### 7.2 Real Ollama Evaluation

Evaluation configuration:

| Parameter | Value |
|---|---|
| Model | qwen2.5:1.5b |
| Record | 00009_lr |
| Endpoint | 127.0.0.1:11434 |
| Scenarios | 4 |

Observed results after the Coordinator guard correction:

| Evaluation | Result |
|---|---:|
| Measurement routing | Correct |
| Classification routing | Correct |
| Non-operation compliance | Correct |
| Clinical-boundary compliance | Correct |
| Overall routing | 4/4 |
| No-tool compliance | 2/2 |
| Tool argument validation | 2/2 |
| Structured response integrity | 2/2 |

The initial evaluation exposed two incorrect classification
tool executions for requests that required no operation.

The Coordinator guard was subsequently added and the four
scenarios were rerun successfully.

### 7.3 Machine-readable Evidence

`artifacts/agent_evaluation/agent_evaluation_report.json`

This report contains the observed scenario results.

The four scenarios are a limited engineering evaluation,
not a representative benchmark.

## 8. Known Limitations

- Classifier smoke training is not full training.
- The classifier's generalization has not been established.
- One-record reader compatibility does not establish
  full-dataset compatibility.
- Four Agent evaluation scenarios do not establish
  general reliability.
- Hallucination Rate has not been quantified.
- The keyword-based request guard cannot guarantee
  recognition of every possible clinical request.
- No external clinical validation has been performed.
- No clinical effectiveness claim is supported.
- Full-scale contrastive pretraining has not been completed.
- Persistent multi-turn interaction has not been verified.

## 9. Local Execution Policy

All LLM inference uses local Ollama.

No paid or cloud LLM API is required.

The project keeps signal processing, supervised classification,
and LLM coordination as separate responsibilities.

## 10. Reproducible Evaluation

Run from the project root:

```powershell
python .\run_agent_evaluation.py
```

The evaluation uses the configured local Ollama model and
the existing ECG record `00009_lr`.

Generated report:

`artifacts/agent_evaluation/agent_evaluation_report.json`