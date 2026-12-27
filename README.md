# Biomedical Agentic AI

A seven-phase, project-first specialization track for building and evaluating biomedical and healthcare agentic AI engineering prototypes.

Each phase is maintained as a separate project directory. The phases are completed and pushed sequentially; later phases must not be mixed into an earlier phase project.

> **Current progress:** Phase 1 — Biomedical Time-Series Agent is complete within its documented local-prototype scope. Phase 2 — Clinical Text & EHR Agent is accepted as an engineering prototype within its documented synthetic-evaluation scope. Phases 3–7 have not started.
>
> These projects are engineering demonstrations, not clinical products. No phase should be described as clinical-grade, clinically validated, production-ready, or as improving patient outcomes without the corresponding evidence.

## Roadmap and progress

| Phase | Project | Primary task defined by the roadmap | Status |
|---|---|---|---|
| 01 — Time Series | [`01-biomedical-time-series-agent/`](./01-biomedical-time-series-agent/) | ECG signal-classification agent prototype | **Complete — local prototype scope** |
| 02 — Clinical Text & EHR | [`02-clinical-text-ehr-agent/`](./02-clinical-text-ehr-agent/) | Faithful clinical-text summarization agent prototype | **Complete — engineering prototype scope** |
| 03 — Medical Imaging | `03-medical-imaging-agent/` | Radiology-focused medical-image analysis agent prototype | Not started |
| 04 — Clinical Video | `04-clinical-video-agent/` | A bounded surgical-video reasoning or operating-room workflow task | Not started |
| 05 — Multimodal | `05-multimodal-biomedical-agent/` | One uncertainty-aware multimodal biomedical task | Not started |
| 06 — Bioinformatics | `06-bioinformatics-agent/` | Single-cell data-analysis agent prototype | Not started |
| 07 — Evaluation, Safety & Reliability | `07-biomedical-agent-evaluation-safety/` | Cross-project evaluation and safety review of the six preceding projects | Not started |

The sequence is fixed. Phase 7 is a portfolio-level evaluation project, not a new clinical product.

## Phase deliverables

Each phase is expected to contain its own:

- Bounded biomedical task definition, modality, input/output example, and project scope.
- Study-to-project mapping and source-code/data availability and permission audit.
- Architecture note separating the LLM responsibility from modality-specific non-LLM processing.
- Runnable local prototype or an explicit feasibility-blocker report.
- Task-appropriate evaluation evidence, failure analysis, and limitations.
- Reproducible demo instructions and evidence.
- GitHub project documentation and an evidence-based LinkedIn technical-post draft.

A phase is not considered complete merely because code exists. Its completion gate must be checked against the roadmap and supported by actual verification evidence.

## Operating rules

### Research-source boundary

- Use only the research source explicitly authorized for this specialization and its README and study-extraction file.
- Do not add claims, studies, datasets, technologies, frameworks, models, architectures, or features from outside the authorized source.
- Do not reproduce or distribute manuscript text, figures, full tables, or study-extraction content.
- When information is absent from the authorized source, state exactly: **“অনুমোদিত উৎসে উল্লেখ নেই।”** Do not fill gaps with assumptions.

### Local LLM and zero-purchase policy

- All LLM inference must run locally through the user's Ollama installation.
- Do not use paid APIs, cloud LLM inference, paid datasets, subscriptions, or purchase-dependent services.
- Ollama is the LLM runtime; it must not be assumed to perform ECG, image, video, or bioinformatics processing by itself.
- Audit modality-specific non-LLM processing requirements and local feasibility separately. Report a blocker when feasibility or permission cannot be verified; do not invent a replacement stack.

### Project isolation and implementation discipline

- Keep every phase in its own project directory and preserve the roadmap's order.
- Before any implementation, command, installation, package change, folder creation, or file modification, provide: **Audit → Analysis → Scope → Workflow → Verification**.
- Work on one task and one file at a time, after auditing the actual root cause and existing project state.
- Do not claim tests, benchmarks, execution, or completion without the user's actual terminal output or other verifiable evidence.
- Do not begin the next phase until the current phase's completion gate is verified.

## Repository layout

```text
Biomedical-Agentic-AI/
├── README.md
├── 01-biomedical-time-series-agent/       # Phase 1 — complete (local prototype scope)
├── 02-clinical-text-ehr-agent/             # Phase 2 — complete (engineering prototype scope)
│   ├── docs/
│   │   └── RESEARCH_MAPPING.md
│   ├── reports/
│   │   └── evaluation/
│   │       ├── PHASE_2_FINAL_ASSESSMENT.md
│   │       └── faithfulness_evaluation_20261227T204347433191Z.json
│   ├── src/
│   │   └── clinical_text_ehr_agent/
│   │       ├── clinical_summarization_agent.py
│   │       ├── evaluation_runner.py
│   │       ├── faithfulness_evaluator.py
│   │       ├── ollama_client.py
│   │       └── source_fact_extractor.py
│   ├── tests/
│   │   ├── fixtures/
│   │   │   └── faithfulness_cases.json
│   │   ├── test_clinical_summarization_agent.py
│   │   ├── test_evaluation_runner.py
│   │   ├── test_faithfulness_evaluator.py
│   │   ├── test_ollama_client.py
│   │   └── test_source_fact_extractor.py
│   └── pyproject.toml
├── 03-medical-imaging-agent/                # Phase 3 — create when started
├── 04-clinical-video-agent/                 # Phase 4 — create when started
├── 05-multimodal-biomedical-agent/          # Phase 5 — create when started
├── 06-bioinformatics-agent/                 # Phase 6 — create when started
└── 07-biomedical-agent-evaluation-safety/   # Phase 7 — create when started
```

Only the root README and the active/completed phase directories should be committed. Do not create empty future-phase projects before their own research, task, code/data, and local-feasibility audits.

## Phase 1 notes

Phase 1 implements an ECG time-series engineering prototype with signal reading, measurement, supervised five-superclass classification, local Ollama-based operation selection, and agent-routing evaluation.

The measured agent-routing result was **4/4 across four predefined scenarios**. This is not evidence of general agent reliability.

The classifier smoke test had **0.0000 Exact Match Accuracy** on its 16-record test split. Full-scale training, quantified hallucination rate, and external clinical validation have not been completed. The original study's source-code availability records were inconsistent in the authorized materials; original implementation-code access remains unverified and is documented in the Phase 1 README.

See [`Phase 1 README`](./01-biomedical-time-series-agent/README.md), [`Architecture`](./01-biomedical-time-series-agent/ARCHITECTURE.md), [`Demo`](./01-biomedical-time-series-agent/DEMO.md), and [`LinkedIn post draft`](./01-biomedical-time-series-agent/LINKEDIN_POST.md) for the Phase 1 project documentation.

## Phase 2 notes

Phase 2 implements an independent clinical text summarization
engineering prototype using local Ollama inference.

The workflow includes:

- Source fact extraction from synthetic clinical text.
- Two-stage clinical summarization.
- A separate deterministic clinical faithfulness evaluator.
- Synthetic evaluation execution and structured JSON reporting.

### Recorded evaluation

The synthetic evaluation used the local Ollama model
`qwen2.5:3b`.

| Evaluation item | Recorded result |
|---|---|
| Evaluation cases | 4 |
| Cases evaluated | 4 |
| Execution errors | 0 |
| Execution status | COMPLETED |
| Automated project tests | 55 passed |
| Ruff lint | Passed |
| Ruff formatting | Passed |

### Evaluation limitations

- The evaluation uses synthetic clinical text only.
- No real patient data or external research dataset was used.
- Deterministic textual screening does not establish semantic equivalence or clinical correctness.
- Source attribution and unsupported-content findings remain subject to manual review.
- Independent clinical expert validation has not been performed.
- Original research implementation reproduction is not claimed.
- Clinical deployment readiness is not established.

Phase 2 is accepted as an engineering prototype within its documented scope. This acceptance must not be interpreted as clinical validation or clinical-grade performance.

### Phase 2 evidence

- [Research Mapping](./02-clinical-text-ehr-agent/docs/RESEARCH_MAPPING.md)
- [Phase 2 Final Assessment](./02-clinical-text-ehr-agent/reports/evaluation/PHASE_2_FINAL_ASSESSMENT.md)
- [Synthetic Faithfulness Evaluation Report](./02-clinical-text-ehr-agent/reports/evaluation/faithfulness_evaluation_20261227T204347433191Z.json)

## Progress policy

Update this README only after a phase's work and evidence have been verified. Keep the status explicit: `Not started`, `In progress`, `Blocked`, or `Complete — [scope]`. A documented blocker is preferable to an unsupported completion claim.
