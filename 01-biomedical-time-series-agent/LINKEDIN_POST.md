# Building a Local-First Biomedical Time-Series Agent for ECG Workflows

I have built a local-first Biomedical Time-Series Agent prototype focused on ECG signal processing, measurement, classification, and tool-based agent orchestration.

The project brings together three engineering workflows:

- **ECG Measurement:** Tool-based ECG measurement using a local signal-processing workflow.
- **ECG Classification:** A supervised classifier producing five independent superclass probabilities: NORM, MI, STTC, CD, and HYP.
- **Agent Orchestration:** A LangGraph workflow that uses local Ollama inference to select supported operations while keeping signal processing and classification separate from the LLM.

### What I evaluated

I tested the agent with four predefined scenarios:

- ECG measurement request
- ECG classification request
- Non-operation request
- Clinical diagnosis boundary request

**Observed routing result: 4/4 expected routes matched.**

The project also includes regression tests for the ECG agent graph and Ollama client.

### An important failure discovered

The classifier smoke test used only 16 records per split and one training epoch.

On the 16-record test split:
- Micro F1: 0.3958
- Macro F1: 0.3840
- Exact Match Accuracy: 0.0000

All five superclass labels were predicted positive for every test record.

This is a major limitation. The smoke-test result does not demonstrate reliable classification or generalization.

### Current limitations

- Full-scale classifier training has not been completed.
- Hallucination rate has not been quantified.
- External clinical validation has not been performed.
- The agent evaluation covers only four predefined scenarios.
- The prototype is not a clinical diagnostic or production clinical-use system.

All LLM inference is configured to run locally through Ollama.

My main engineering focus was to separate biomedical signal-processing responsibilities from LLM-based orchestration, evaluate the agent's tool-routing behavior, and document model failures rather than presenting a misleading success story.

This project is an engineering prototype, not a clinical validation claim.

#BiomedicalAI #AgenticAI #ECG #TimeSeries #Ollama #AIEngineering #LangGraph