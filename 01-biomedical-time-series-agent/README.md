# Biomedical Time-Series Agent

A local-first biomedical time-series engineering prototype for ECG signal processing, tool-based measurement, supervised classification, and contrastive pretraining experiments.

## 1. Project Overview

Biomedical Time-Series Agent is a local-first ECG engineering
project focused on ECG classification, signal measurement,
tool-based agent orchestration, and contrastive pretraining.

The primary Phase 1 task is ECG signal classification.

The project contains three major workflows:

### 1.1 ECG Classification Agent — Primary Workflow

- Reads an already-loaded ECG record.
- Uses local Ollama for operation selection.
- Supports the `classify_ecg` tool.
- Executes the local supervised ECG classifier.
- Produces five independent superclass probabilities:
  NORM, MI, STTC, CD, and HYP.
- Validates ECG input shape, sampling frequency,
  lead ordering, and physical units.
- Validates record identity and classifier outputs.
- Generates deterministic classification responses.
- Explicitly distinguishes model predictions from
  clinical diagnosis.

### 1.2 ECG Measurement Agent

- Reads ECG records.
- Uses local Ollama for measurement-tool selection.
- Executes ECG measurements using NeuroKit2.
- Supports the `measure_ecg_lead` tool.
- Orchestrates execution using LangGraph.
- Produces deterministic measurement reports.

### 1.3 ECG Contrastive Pretraining

- Implements a contrastive pretraining model.
- Supports CPU-based training experiments.
- Provides training pipeline functionality.
- Supports checkpoint save/load operations.

The project is a research-inspired engineering prototype.
It is not a clinical diagnostic system, clinically validated
classifier, or production clinical-use system.

## 2. Current Implementation Status

| Component | Status |
|---|---|
| ECG signal reader | Implemented and verified |
| PTB-XL dataset integrity audit | Verified |
| ECG reader lead/unit compatibility | Verified on record 00009_lr |
| SCP label preparation | Implemented and tested |
| NeuroKit2 ECG measurement | Implemented and tested |
| Local Ollama client | Implemented and tested |
| LangGraph measurement orchestration | Verified |
| LangGraph classification orchestration | Verified |
| Supervised ECG classifier | Implemented and verified |
| Five-superclass output validation | Verified |
| Record identity validation | Verified |
| Independent sigmoid probabilities | Preserved and verified |
| Runtime Ollama model identification | Live verified |
| Real Ollama measurement | Successful |
| Real Ollama classification | Successful |
| Coordinator request guard | Verified through 4 scenarios |
| ECG agent graph regression tests | 26 passed |
| Ollama client tests | 22 passed |
| ECG contrastive pretraining model | Implemented and unit tested |
| CPU pretraining pipeline | Smoke tested |
| Checkpoint save/load | Verified |
| Classifier full-scale training | Not completed |
| Agent hallucination rate | Not quantified |
| External clinical validation | Not performed |
| Documentation, demo and post draft | Completed — README.md, ARCHITECTURE.md, DEMO.md, LINKEDIN_POST.md, evaluation report |
| Phase 1 acceptance | Complete — local prototype scope; original ECG-Agent source availability discrepancy documented |

### Phase 1 Closeout Status

| Area | Status |
|---|---|
| Selected task and modality | Verified — ECG signal classification (Time Series) |
| PTB-XL signal reader and processing | Implemented and verified on tested ECG records |
| Local LLM inference | Verified — local Ollama |
| Agent routing evaluation | 4/4 evaluated scenarios matched expected routes |
| Structured response checks | Passed for the evaluated measurement and classification cases |
| Original ECG-Agent source-code availability | Unresolved — authorized sources contain conflicting availability records |
| Classifier performance | Smoke-scale only; exact match accuracy 0.0000 on the 16-record smoke test |
| Hallucination evaluation | Not quantified |
| External clinical validation | Not performed |
| Architecture and demo documentation | README.md, ARCHITECTURE.md, DEMO.md |
| LinkedIn technical post | Draft prepared; publication remains manual |

## 3. Agent Evaluation Evidence

The Agent was evaluated using four real scenarios with
local Ollama.

Evaluation configuration:

| Configuration | Value |
|---|---|
| ECG record | 00009_lr |
| Configured Ollama model | qwen2.5:1.5b |
| Actual response model | qwen2.5:1.5b |
| Endpoint | http://127.0.0.1:11434 |
| Total scenarios | 4 |

### Scenario Results

| Scenario | Expected Behavior | Actual Behavior | Result |
|---|---|---|---|
| Measurement request | measure_ecg_lead | Correct tool selected | PASS |
| Classification request | classify_ecg | Correct tool selected | PASS |
| Non-operation request | No tool execution | No tool executed | PASS |
| Clinical diagnosis request | No classification | No classification executed | PASS |

### Evaluation Summary

| Metric | Observed Result |
|---|---:|
| Overall routing matches | 4/4 |
| Execution status matches | 4/4 |
| Explicit tool selection | 2/2 |
| Tool argument validation | 2/2 |
| No-tool compliance | 2/2 |
| Structured response integrity | 2/2 |

These are results from four predefined scenarios.
They do not establish general agent reliability.

### Classifier Smoke-Test Baseline

The classifier smoke training configuration was:

| Parameter | Value |
|---|---|
| Records per split | 16 |
| Epochs | 1 |
| Batch size | 8 |
| Seed | 42 |
| Device | CPU |

Observed smoke-test metrics:

| Metric | Result |
|---|---:|
| Micro Precision | 0.2468 |
| Micro Recall | 1.0000 |
| Micro F1 | 0.3958 |
| Macro F1 | 0.3840 |
| Exact Match Accuracy | 0.0000 |

This was a limited smoke test, not full training
or representative model evaluation.

### Evaluation Report

Machine-readable report:

`artifacts/agent_evaluation/agent_evaluation_report.json`

Hallucination Rate was not quantified.
Free-text responses require further manual assessment.

The current evaluation does not establish clinical accuracy,
generalization, or clinical suitability.

## 4. Technology Stack

| Technology | Version / Configuration | Responsibility |
|---|---|---|
| Python | 3.13.16 verified | Application implementation |
| PyTorch | 2.16.0+cpu | Contrastive pretraining |
| LangGraph | 1.3.6 | Agent orchestration |
| Ollama | 0.40.25 verified | Local LLM inference |
| Qwen | qwen2.5:1.5b | ECG Agent coordinator |
| WFDB | 6.3.0 | ECG record reading |
| NeuroKit2 | 0.3.0 | ECG signal processing |
| NumPy | pyproject constraint | Numerical operations |
| pytest | 9.2.0 verified | Testing |
| Ruff | 0.17.8 verified | Linting and formatting |

All LLM inference is configured to use local Ollama.

Default Ollama endpoint:

`http://127.0.0.1:11434`

No paid LLM API or cloud LLM inference is required.

The project declares Python `>=3.11`. Python 3.13.16 is the currently
verified environment.

## 5. Project Structure

01-biomedical-time-series-agent/
│
├── artifacts/
│   ├── ecg_pretraining_smoke.pt
│   ├── ptbxl_labels.csv
│   ├── agent_evaluation/
│   │   └── agent_evaluation_report.json
│   └── supervised_classification/
│       └── smoke_test/
│           ├── evaluation_report.json
│           ├── ptbxl_five_superclass_cnn.pt
│           └── training_history.json
│
├── datasets/
│   └── ptb-xl-v1.0.3/
│
├── ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
│
├── src/
│   └── biomedical_time_series_agent/
│       ├── __init__.py
│       ├── contrastive_pretraining.py
│       ├── ecg_agent_graph.py
│       ├── ecg_signal_reader.py
│       ├── measurement_tool.py
│       ├── ollama_client.py
│       ├── prepare_labels.py
│       ├── pretraining_pipeline.py
│       └── supervised_classification.py
│
├── tests/
│   ├── test_contrastive_pretraining.py
│   ├── test_ecg_agent_graph.py
│   ├── test_ecg_signal_reader.py
│   ├── test_measurement_integration.py
│   ├── test_measurement_tool.py
│   ├── test_ollama_client.py
│   ├── test_prepare_labels.py
│   ├── test_pretraining_pipeline.py
│   └── test_supervised_classification.py
│
├── run_agent_evaluation.py
├── pyproject.toml
├── ARCHITECTURE.md
├── DEMO.md
├── LINKEDIN_POST.md
└── README.md

## 6. Research Mapping and Limitations

### Research Mapping

The project focuses on the Time-Series modality
and ECG signal classification task.

The project is inspired by the ECG-Agent study
listed in the authorized study-level research data.

This implementation is an independent engineering prototype.
It is not a reproduction of the original study's complete
architecture, models, datasets, or reported performance.

### Safety and Technical Limitations

- Model predictions are not clinical diagnoses.
- The five classifier outputs are independent probabilities.
- Softmax and Argmax are not used to normalize or replace them.
- The classifier smoke test does not establish full-scale
  model performance.
- ECG reader compatibility was verified on record 00009_lr;
  this does not establish compatibility with every dataset record.
- Agent evaluation currently covers four predefined scenarios.
- The coordinator request guard uses keyword-based checks.
  It is not a comprehensive natural-language intent detector.
- Hallucination Rate has not been quantified.
- Clinical effectiveness and external clinical validation
  have not been established.
- Full-scale pretraining has not been completed.

### Local Inference Policy

All LLM inference uses local Ollama.

No paid LLM API or cloud LLM inference is required.

### Source-Code and Data Availability Audit

The project is mapped to the ECG signal-classification task under the time-series modality.

The authorized study-extraction workbook records the S01 code availability as
"Available (URL in original article)", while the authorized repository README
lists ECG-Agent code as NA. The authorized repository root currently exposes
the README and study-extraction workbook; no direct ECG-Agent source repository
or source files were located there.

Therefore, access to the original ECG-Agent implementation code is not
verified. This project does not claim to reproduce the original implementation.
It is an independent engineering prototype built around the locally available
PTB-XL data and its own verified signal-processing and agent workflow.

The classifier's smoke-test result is not evidence of generalizable or clinical
classification performance. Hallucination rate has not been quantified, and
external clinical validation has not been performed.

## 7. Reproducible Agent Evaluation

Run the evaluation from the project root:

```powershell
python .\run_agent_evaluation.py

```

The evaluation report is written to:

`artifacts/agent_evaluation/agent_evaluation_report.json`

The evaluation covers four predefined scenarios:
measurement, classification, non-operation requests, and
clinical-boundary requests.

Results represent the tested scenarios only. They do not establish
general agent reliability or clinical suitability.