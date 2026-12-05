# ADR-00010: Human-Guided Agent-Assisted EDA in Jupyter

- **ADR ID**: ADR-00010
- **Filename**: `ADR-00010-human-guided-agentic-eda-in-jupyter-----.md`
- **Date**: 2026-11-29
- **Status**: ACCEPTED
- **Accepted**: 2026-12-03 UTC
- **Target Subsystem**: Level 1 agent-assisted exploratory data analysis, deterministic profiling, evidence handoff, and human review (`notebooks/`, `src/bayes_demand_fcst/eda/`, `tests/`, `reports/eda/`)
- **Linked Commits**: [`13c4cc8`](../../src/bayes_demand_fcst/eda/contracts.py), [`002d4b5`](../../src/bayes_demand_fcst/eda/profiling.py), [`f7faf61`](../../src/bayes_demand_fcst/eda/checks.py), [`c14f344`](../../src/bayes_demand_fcst/eda/records.py), [`66d7a62`](../../src/bayes_demand_fcst/eda/handoff.py), [`85c6eb6`](../../notebooks/01_agentic_eda.ipynb), [`b29b7ab`](../../src/bayes_demand_fcst/eda/notebook.py)

---

## 1. Context & Problem Statement
The repository has an [agentic EDA workflow plan](../planning/EDA_AGENT_PLAN.md) and a completed Level 1 notebook at [`notebooks/01_agentic_eda.ipynb`](../../notebooks/01_agentic_eda.ipynb). The project goal is to demonstrate agentic tooling in a data-science workflow without making a model or network service a prerequisite for analysis, while remaining usable before the final processed panel is available.

The weather pipeline and canonical panel are now accepted under ADR-00003 through ADR-00009, but unrestricted EDA agents still create scientific or operational risks: opaque data mutation, unsupported causal claims, future-data use, unbounded compute, and conclusions that cannot be traced to deterministic evidence.

A bounded first level is needed before LangGraph, MCP, persistent agent memory, or autonomous analysis. This decision specifies only that first level: an agent-assisted notebook in which Python computes evidence and the human explicitly controls model use and any follow-up work.

## 2. Decision Drivers & Constraints
- **Demonstrable Agentic Practice**: The workflow must show an agent prioritizing questions, interpreting structured evidence, and proposing bounded follow-up analyses rather than merely rewriting notebook prose.
- **Deterministic Authority**: Schema checks, statistics, plots, sampling rules, timestamps, missingness, and artifact identity must be computed by ordinary Python, not inferred by a model.
- **Offline First**: The notebook must complete its deterministic EDA path without LangGraph, Qwen, another model endpoint, network access, or a local MCP server.
- **Human Control**: A human must trigger every agent review and approve every follow-up. Level 1 does not execute agent-proposed analyses automatically.
- **Read-Only Analysis**: EDA must not modify raw, interim, processed, calibration, model, or feature artifacts.
- **Traceability**: Every agent claim must cite stable finding IDs produced by the deterministic layer.
- **Artifact Independence**: The first workflow must support a small test fixture and available interim artifacts; it must not wait for `data/processed/ercot_hourly_panel/` to exist.
- **Bounded Context**: Agents receive compact summaries and references, not unrestricted Parquet files, entire notebooks, arbitrary shell access, or unbounded dataframe dumps.
- **Scientific Guardrails**: No agent action may choose a forecast target, impute values, remove outliers, change timestamp/unit semantics, create features, or declare causality without an explicit human-approved decision.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Fully autonomous LangGraph/Qwen EDA loop**. Rejected for Level 1 because tool selection, stopping behavior, model availability, persistence, and review semantics introduce several independent variables before the deterministic evidence path is proven.
- **Alternative B: Send a dataframe directly to an LLM for analysis**. Rejected because it loses repeatability, can exceed context limits, hides how observations were summarized, and allows the model to manufacture unsupported statistics.
- **Alternative C: Deterministic notebook only, with no agent**. Rejected because it does not provide the requested practice with evidence-grounded agent planning and interpretation.
- **Alternative D: Wait for the final processed panel**. Rejected because load-only, load-plus-fuel-mix, and selected station-weather EDA can be useful now and can validate the workflow independently of Gate 5.

## 4. Decision Outcome
Adopt a **Level 1 human-guided, agent-assisted EDA workflow** in Jupyter.

### A. Deterministic Evidence Layer
Reusable read-only profiling logic MUST live under `src/bayes_demand_fcst/eda/` rather than being defined exclusively inside notebook cells. The initial deterministic surface MUST support, as applicable to the selected input:

- file inventory and artifact identity;
- schema, row count, and dtype summary;
- UTC timestamp parseability, monotonicity, duplicates, gaps, and range;
- missingness by column and selected time grouping;
- numeric distributions and extreme-value diagnostics;
- seasonal, diurnal, and time-period summaries;
- correlation summaries with an explicit non-causal warning;
- provenance and coverage summaries for station-level weather inputs.

Each result MUST be serializable and receive a stable finding ID. The notebook MUST be able to execute this layer and save an evidence bundle without a model or network connection.

### B. Registered Follow-Up Checks
Level 1 may expose a small fixed registry of read-only follow-up analyses. Registry entries MUST have:

- a stable check ID and human-readable purpose;
- a typed parameter contract;
- explicit allowed input artifacts;
- deterministic output schema;
- resource limits and a finite sampling policy;
- a statement of the scientific interpretation the check can and cannot support.

Initial examples may include timestamp-gap inspection, numeric distribution stratification, hour-of-week/load summaries, fuel-mix comparison, temperature-band summaries, and provenance-method summaries. The agent MUST NOT request arbitrary file paths, Python code, SQL, shell commands, DVC actions, or unrestricted dataframe operations.

### C. Agent Handoff
The agent receives a compact evidence bundle containing:

- artifact reference and version/hash when available;
- deterministic finding IDs and measured values;
- plot references;
- sampling and coverage metadata;
- unresolved data-contract notes;
- the allowed follow-up check registry.

Every agent response MUST separate:

- **facts**, each citing one or more finding IDs;
- **hypotheses**, stated as propositions to test;
- **risks**, including data quality or interpretation concerns;
- **proposed follow-ups**, restricted to registered check IDs;
- **stop rationale**, stating why further automated investigation is or is not useful.

Agent output MUST be schema-validated. A model response is not evidence and cannot replace the deterministic findings that support it.

### D. Human-Gated Execution
Level 1 is deliberately not autonomous. The notebook user explicitly initiates each agent review and explicitly decides whether to execute a proposed follow-up.

The Level 1 implementation MUST NOT:

- loop until the agent decides that analysis is complete;
- mutate or overwrite project data;
- run `dvc repro`, downloads, model fitting, or feature generation;
- change source contracts, units, temporal interpretation, or imputation rules;
- remove outliers or fill missing values;
- select a forecasting target or horizon;
- declare causal effects;
- persist a model proposal as an accepted project decision.

### E. Reproducible Review Records
Each Level 1 run MUST save compact artifacts under `reports/eda/<run_id>/`. A deterministic-only run writes:

```text
evidence.json
figures/
```

A run with agent interpretation and human review additionally writes:

```text
agent_response.json
human_review.json
```

The run record MUST capture the input reference, relevant code/version information, sampling rule, finding IDs, allowed-check catalog, and any agent response or human decision. Large outputs and generated figures MUST remain outside the notebook body where practical.

### F. Progressive Agent Integration
The notebook MUST support a deterministic-only path. A local Qwen/LangGraph adapter may be added behind an explicit configuration after the deterministic path and schema tests pass, but neither technology is required by this ADR. MCP, multi-agent review, autonomous check execution, persistent memory, and automatic decision promotion are outside Level 1 and require later decisions.

### G. Incremental Delivery Plan
An initial ADR defines the architectural outcome and acceptance conditions; it does not need to predict implementation staging before prerequisite outcomes and repository constraints are known. This plan is a pre-implementation refinement added after the underlying data pipeline and ADR-00003 through ADR-00009 were settled. It may be reordered or subdivided as evidence emerges without changing the decision, provided the acceptance criteria and invariants remain unchanged. Any change to those criteria requires explicit ADR review.

The following stages define dependency and evidence boundaries, not calendar commitments. Multiple stages may be completed in one focused delivery session, and a stage need not become a separate commit when its evidence is clearer as part of an adjacent slice.

| Stage | Implementation Slice | Exit Evidence and Commit Boundary |
|---|---|---|
| 1. Evidence contracts and fixture | Add typed artifact, sampling, finding, agent-response, and human-review contracts under `src/bayes_demand_fcst/eda/`; add one compact deterministic fixture. | Contracts serialize deterministically; fixture coverage and stable finding IDs are tested. |
| 2. Deterministic profiling | Extract inventory, schema, timestamp, gap, duplicate, missingness, numeric, seasonal, diurnal, correlation, and weather-coverage profiling from the notebook into reusable read-only functions. | Focused tests pass and evidence generation works without a model, network, DVC reproduction, or processed panel. |
| 3. Registered follow-up checks | Add the initial allowlisted check registry with typed parameters, allowed-artifact declarations, finite sampling, resource bounds, deterministic output schemas, and interpretation limits. | Unknown checks, invalid parameters, and unallowed artifacts fail closed. |
| 4. Reproducible run records | Persist `evidence.json`, `agent_response.json`, `human_review.json`, and figures under `reports/eda/<run_id>/`; record approve, reject, and defer dispositions. | Tests verify stable run identity, finding references, sampling metadata, and human decisions outside notebook state. |
| 5. Agent handoff validation | Add schema validation for facts, hypotheses, risks, proposed registered checks, and stop rationale; provide a deterministic or manual handoff path for offline acceptance. | Invalid or unsupported model output is rejected, and every accepted fact resolves to a deterministic finding ID. |
| 6. Notebook integration | Refactor `notebooks/01_agentic_eda.ipynb` to orchestrate package code, standard plots, validated handoff, and human review for both the fixture and a real repository artifact. | Notebook completes the full fixture path and one real-artifact path without mutating authoritative data. |
| 7. Acceptance closeout | Run focused and full validation, confirm Pylance remains clean, verify no mutating operations are reachable, update implementation evidence, and mark the ADR accepted. | All acceptance criteria in Section 5 are demonstrated and linked from the ADR index. |

A Qwen/LangGraph adapter may follow Stage 5 behind explicit configuration, but it is an optional, separately committed enhancement and MUST NOT gate Stages 6–7 or ADR-00010 acceptance. The adapter MUST call only the registered read-only checks and preserve the human-approval boundary.

### H. Acceptance Record

ADR-00010 was accepted on 2026-12-03 after all seven delivery stages completed. Evidence includes typed, serializable contracts and a deterministic fixture; seven profiler findings with stable IDs; three registered bounded checks; restart-safe evidence, response, review, and figure persistence; provider-independent handoff validation; a human-readable `summary.md`, agent-ready `handoff_request.md`, file-based `agent_payload.json`, and readable `agent_review.md`; fixture and real-panel notebook workflow tests; no model or network dependency; and no authoritative-data mutation. The focused EDA suite passes, Pylance reports no errors on the EDA package/notebook/test slice, and notebook outputs remain uncommitted. The final full repository suite passed 233 tests with 10 existing multiprocessing deprecation warnings.

## 5. Acceptance Criteria
This ADR may be accepted when all of the following are demonstrated:

1. A small deterministic fixture permits the notebook to run with no model, network, processed panel, or DVC reproduction.
2. Deterministic profiling functions live under `src/bayes_demand_fcst/eda/` and have focused tests for schema summaries, timestamp behavior, missingness, and sampling metadata.
3. The notebook loads the input, profiles it, renders standard plots, and writes a JSON-serializable evidence bundle.
4. Every evidence item has a stable finding ID and cites the relevant deterministic analysis.
5. The registered follow-up checks reject unknown check IDs and invalid or unallowed parameters.
6. Agent responses use a validated schema separating facts, hypotheses, risks, follow-ups, and stop rationale.
7. A human can approve, reject, or defer each proposal, and the decision is persisted outside transient notebook/chat state.
8. Tests prove the EDA path does not call mutating pipeline operations and does not require a model endpoint.
9. The notebook supports at least one real repository artifact, such as `data/interim/load_hourly/`, after fixture validation.
10. Pylance and the repository test suite remain clean.

## 6. Invariants & Guardrails
- **Evidence Before Interpretation**: no agent claim is accepted without a deterministic finding ID or an explicit explanation that evidence is unavailable.
- **Read-Only by Construction**: Level 1 tools receive allowlisted input/artifact identifiers and cannot invoke arbitrary commands or mutate data.
- **No Silent Sampling**: every sample records its row/file selection, count, ordering, seed, and reason.
- **No Hidden Final Panel Dependency**: interim-artifact or fixture EDA remains valid while the processed panel is unavailable.
- **No Notebook-Only Authority**: reusable EDA logic lives in the package; the notebook is the narrative and interaction surface.
- **No Causal Claims by Default**: model output must label proposed causal explanations as hypotheses requiring further design and evidence.
- **Human Approval Is a Boundary, Not a Prompt Hint**: consequential actions remain outside the Level 1 tool registry rather than relying only on natural-language instructions.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: provides a small, demonstrable agentic-data-science workflow; keeps deterministic and model-generated claims separable; gives the project reusable EDA tests and report contracts; supports both the small fixture and accepted canonical panel without requiring the panel as a prerequisite.
- **Negative / Trade-offs**: the first level requires explicit human clicks between proposal and execution, so it will be slower than a fully autonomous loop; compact evidence may omit detail that a model could request from unrestricted data; the fixed check registry must expand deliberately as new EDA questions become common.
- **Deferred**: LangGraph orchestration, local Qwen integration, MCP exposure, multi-agent critique, automatic plot selection, and autonomous stopping criteria are intentionally left to subsequent decisions after Level 1 is demonstrated.
