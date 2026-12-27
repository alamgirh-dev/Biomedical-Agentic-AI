# Research-to-Project Mapping
## Clinical Text & EHR Agent

**Project:** Phase 2 — Biomedical Agentic AI

**Status:** Research audit completed; independent engineering prototype
implemented; synthetic evaluation completed; Phase 2 engineering
acceptance completed.

---

## 1. Research Source

The only authorized research repository is:

https://github.com/rabiul-ai/Agentic-AI-in-Biomedical-and-Healthcare

Authorized research materials:

- Repository README.md
- Repository study-extraction workbook

The project roadmap defines the phase scope and implementation
workflow.

The repository README contains a publication and author-permission
notice. This document does not reproduce manuscript text, figures,
tables, or granular study-extraction content.

---

## 2. Phase 2 Objective

**Project:** Clinical Text & EHR Agent

**Primary objective:**

Develop a faithful clinical text summarization agent prototype
using local Ollama inference.

**Implementation outcome:**

An independent engineering prototype has been implemented
and evaluated using four synthetic clinical text cases.

The implemented workflow includes:

- Source fact extraction.
- Two-stage clinical text summarization.
- Deterministic clinical faithfulness screening.
- Synthetic evaluation execution.
- Structured JSON evaluation reporting.

The project is a research-inspired engineering prototype.

It is not a reproduction of an original research implementation
and is not a clinically validated system.

---

## 3. Research Landscape

The authorized repository identifies 11 studies in the
Clinical Text modality.

Their research tasks cover:

- Clinical text summarization.
- Clinical question answering.
- Evidence retrieval and biomedical reasoning.
- Clinical calculation.
- Virtual EHR task execution.
- Clinical diagnosis and prediction.
- Clinical document drafting.
- Longitudinal clinical-note analysis.
- Biomedical knowledge discovery.

This research landscape supports comparative analysis.

It does not make every listed research task a mandatory
feature of this project.

Detailed study-level extraction is not reproduced in this
public-facing project document.

---

## 4. Primary Research Alignment

The research audit identified a primary match for faithful
clinical text summarization.

The corresponding research reports a multi-agent approach
and emphasizes summarization faithfulness and hallucination
handling.

The original five-role research structure, backbone models,
dataset identities, metrics and AURA-related extraction
details are retained in the private research audit rather
than reproduced here.

Important distinction:

A reported research architecture is not an executable
implementation specification.

No exact agent execution sequence, input/output contract,
or complete grounding implementation is assumed.

The current project uses an independent two-stage local
summarization workflow:

1. Source fact extraction using local Ollama inference.
2. Clinical summary generation using local Ollama inference.

A separate deterministic evaluation component screens
generated summaries against structured synthetic cases.

This implementation does not claim to reproduce the
original five-role research architecture.

---

## 5. Original Implementation Availability

The authorized repository's current root contains:

- README.md
- Study-extraction workbook

An original implementation of the primary summarization
research system has not been verified.

The available research records do not provide a usable
direct source-code URL for that system.

Therefore:

- Original code reproduction is not claimed.
- Original implementation access remains unresolved.
- Independent project implementation remains clearly
  distinguished from original research reproduction.

---

## 6. Dataset and Data-Use Status

The research audit identified candidate datasets.

However, identifying a dataset does not establish:

- Download accessibility.
- License compatibility.
- Permission to use.
- Local availability.
- An approved data-use procedure.

No research dataset has been approved for project use.

The recorded project evaluation used four synthetic clinical
text cases maintained in the project's evaluation fixture.

These synthetic cases do not establish permission to use
any research dataset.

No research dataset should be downloaded or integrated until
access and permission have been verified.

No real patient data was used in the recorded evaluation.

---

## 7. Local Inference Policy

All LLM inference must use local Ollama.

Prohibited:

- Paid LLM APIs.
- Cloud LLM inference.
- Required paid hosting.
- Mandatory paid datasets or subscriptions.

The local Ollama runtime was used for the recorded
four-case evaluation.

**Model used in the recorded evaluation:** `qwen2.5:3b`

The clinical summarization workflow uses explicit generation
options for the second-stage summary generation:

- temperature: 0.0
- seed: 42

The recorded execution establishes that the selected local
model completed the four synthetic evaluation cases.

It does not establish universal model suitability,
research-level performance, or clinical correctness.

All model inference remains local.

---

## 8. Non-LLM Processing Boundary

Ollama is responsible for local LLM inference.

It must not be assumed to implement every text-processing,
grounding, evaluation, or data-handling operation.

The current engineering prototype includes separate
processing components:

**Source fact extraction**

- Extracts documented information from the supplied
  clinical text.
- Uses local Ollama inference.
- Does not establish independent clinical interpretation.

**Clinical summarization**

- Generates a summary from extracted source facts.
- Uses local Ollama inference.
- Preserves documented uncertainty and missing information
  through its summarization instructions.

**Faithfulness evaluation**

- Uses deterministic Python text and cue screening.
- Evaluates required facts, critical negations, explicit
  absences and uncertainty preservation.
- Includes selected temporal measurement association checks.
- Records prohibited inferences for manual review.
- Does not establish semantic equivalence or clinical
  correctness.

**Evaluation execution**

- Loads structured synthetic evaluation cases.
- Runs the local summarization workflow.
- Passes generated summaries to the separate evaluator.
- Persists structured execution and evaluation results
  as JSON reports.

The evaluation runner is separate from the production
summarization agent.

The authorized research material does not establish
a complete executable specification for every component.

The current implementation is an independent engineering
design and is not claimed to reproduce an original
research implementation.

---

## 9. Evaluation Requirements

Phase 2 evaluation addresses:

- Summary faithfulness.
- Source attribution.
- Unsupported content.
- Uncertainty.
- Failure cases.

Evaluation results must come from actual project
execution and recorded evidence.

Research-reported performance must not be represented
as project performance.

### 9.1 Automated Evaluation

A deterministic clinical faithfulness evaluator has been
implemented and tested.

Its screening dimensions include:

- Required fact preservation.
- Critical negation preservation.
- Explicit absence preservation.
- Uncertainty preservation.
- Selected temporal measurement associations.
- Prohibited inference review.

The evaluator uses textual matching and scoped cue detection.

Its statuses remain review statuses.

They must not be interpreted as clinical PASS results.

### 9.2 Synthetic Evaluation Execution

Four synthetic cases were executed using local Ollama.

Recorded execution:

| Field | Result |
|---|---|
| Suite ID | clinical-summary-faithfulness-synthetic-v1 |
| Model | qwen2.5:3b |
| Total cases | 4 |
| Generated and evaluated | 4 |
| Execution errors | 0 |
| Execution status | COMPLETED |
| Evaluation type | deterministic_textual_screening |
| Data scope | synthetic_only |

The generated summaries and corresponding evaluator
results were persisted.

### 9.3 Case-Level Review

The four generated summaries were manually inspected
against their corresponding synthetic source notes.

| Case | Review findings |
|---|---|
| SYN-001 | Visit date, cough duration, temperature, oxygen saturation, influenza result, negations, medication-history absence and follow-up were represented. |
| SYN-002 | Yesterday and today temperature measurements remained associated with their respective timepoints. Blood pressure, pulse, medication-list absence and follow-up were represented. |
| SYN-003 | Possible rash, uncertain timing, medication information, allergy-history absence, negations and documented plan were represented. |
| SYN-004 | Glucose value, measurement time, unknown fasting status, negations and missing clinical information were represented. |

This review records source-to-summary inspection of
the four synthetic examples.

It is not independent clinical adjudication.

### 9.4 Evaluation Limitations

The recorded automated evaluation retains the following
review requirements:

- Source attribution:
  `MANUAL_REVIEW_REQUIRED`
- Unsupported clinical content:
  `MANUAL_REVIEW_REQUIRED`
- Prohibited inferences:
  `MANUAL_REVIEW_REQUIRED`

The evaluator does not automatically establish that
every generated claim is semantically supported.

The SYN-004 measurement-time fact F02 received a partial
textual-cue status even though the generated summary
contained the correct time, 08:15.

This is a documented textual matching limitation.

No aggregate score is calculated because an approved
scoring protocol is not defined.

No clinical validation or clinical-grade claim is made.

### 9.5 Automated Test Evidence

The final recorded project verification reported:

| Verification | Result |
|---|---:|
| Full project pytest suite | 55 passed |
| Evaluation runner tests | 3 passed |
| Ruff lint | Passed |
| Ruff formatting | 11 files already formatted |

No automated test failure was reported in the
recorded final verification.

### 9.6 Evaluation Evidence Files

Live synthetic evaluation report:

`reports/evaluation/faithfulness_evaluation_20261227T204347433191Z.json`

Final engineering assessment:

`reports/evaluation/PHASE_2_FINAL_ASSESSMENT.md`

These files preserve the recorded evaluation results
and Phase 2 engineering acceptance assessment.

---

## 10. Scope Exclusions

The following research areas are comparative context,
not automatic implementation requirements:

- Clinical QA.
- RAG-based tasks.
- Clinical calculation.
- EHR execution.
- Clinical document drafting.
- Longitudinal-note prediction.
- Biomedical knowledge discovery.

Real EHR integration is not assumed.

The implemented project scope remains focused on
clinical text summarization and synthetic faithfulness
evaluation.

---

## 11. Current Evidence and Blockers

| Item | Status |
|---|---|
| Authorized research source | Verified |
| Clinical Text study mapping | Audited |
| Primary summarization research match | Identified |
| Original implementation access | Unresolved |
| Dataset accessibility | Not verified |
| Dataset permissions | Not verified |
| Real patient data use | Not used |
| Local Ollama runtime | Verified |
| Model used in recorded evaluation | qwen2.5:3b |
| General model suitability | Not established |
| Source fact extraction | Implemented |
| Two-stage summarization | Implemented |
| Deterministic faithfulness screening | Implemented |
| Synthetic evaluation runner | Implemented |
| JSON evaluation reporting | Implemented |
| Automated regression tests | 55 passed |
| Live synthetic evaluation | 4/4 completed |
| Source attribution | Manual review required |
| Unsupported-content review | Manual review required |
| Semantic equivalence | Not established |
| Independent clinical expert validation | Not performed |
| Original research reproduction | Not claimed |
| Phase 2 engineering acceptance | Accepted |

The unresolved research implementation and dataset-access
items do not invalidate the recorded engineering prototype
acceptance.

They remain explicit research and data-use limitations.

---

## 12. Implementation Approval Gate

The pre-implementation research and engineering audit
was used to establish the independent project scope.

The current Phase 2 implementation has completed its
engineering verification and synthetic evaluation.

Recorded implementation components include:

1. Local Ollama inference client.
2. Source fact extraction.
3. Two-stage clinical text summarization.
4. Deterministic faithfulness evaluation.
5. Synthetic evaluation runner.
6. JSON evaluation reporting.
7. Automated regression tests.

The evaluation material used in the recorded run was
synthetic.

Research dataset access and permission were not assumed.

The project does not claim that the unavailable original
research implementation has been reproduced.

The final engineering acceptance is recorded in:

`reports/evaluation/PHASE_2_FINAL_ASSESSMENT.md`

Implementation approval and acceptance do not establish
clinical validation or research reproduction.

---

## 13. Project Integrity

This project is an independent engineering prototype.

It must not claim:

- Reproduction of the original research system.
- Clinical validation without supporting evidence.
- Dataset permission without verification.
- Research-level performance based on local model output.
- Real EHR integration without an approved and verified
  implementation.
- Semantic correctness based solely on deterministic
  textual evaluation.
- Clinical deployment readiness based solely on
  engineering test results.

Research fidelity, reproducibility, data permission,
evaluation quality and engineering reliability remain
mandatory.

The Phase 2 engineering prototype has been accepted
within its documented scope.

Its unresolved research, data-use and clinical validation
limitations remain explicitly recorded.