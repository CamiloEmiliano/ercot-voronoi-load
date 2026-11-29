# ADR-00011: Bounded Agentic EDA Investigation Sessions

- **ADR ID**: ADR-00011
- **Filename**: `ADR-00011-bounded-agentic-eda-investigation-------.md`
- **Date**: 2026-11-29
- **Status**: PROPOSED
- **Target Subsystem**: Level 2 read-only agentic investigation sessions, bounded tool selection, stopping criteria, evidence accumulation, and human approval (`src/bayes_demand_fcst/eda/`, `notebooks/`, `reports/eda/`)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md)
- **Linked Commits**: Pending implementation

---

## 1. Context & Problem Statement
[`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) defines a Level 1, human-guided notebook workflow: deterministic Python produces evidence, a model interprets that evidence, and the user explicitly approves every proposed follow-up check.

Level 2 extends that pattern by allowing one human-authorized investigation session to perform a bounded sequence of registered read-only analyses without asking for approval after every check. The model must maintain investigation state, select tools from intermediate evidence, revise hypotheses, and stop under explicit criteria.

Without a bounded session contract, an agentic loop can repeat inconclusive checks, expand queries beyond the dataset or question, consume excessive compute/context, or turn an exploratory hypothesis into an unsupported conclusion. Conversely, requiring human approval after every deterministic check limits the demonstration of agentic investigation.

This decision separates session-level autonomy from scientific or data-product authority. The agent may choose which approved checks to run inside a bounded session, but it remains unable to mutate data, change project contracts, train models, execute pipeline stages, or accept conclusions as project decisions.

## 2. Decision Drivers & Constraints
- **Useful Autonomy**: The agent must be able to react to intermediate evidence and select a next permitted check without restarting the notebook or requesting human approval after every call.
- **Read-Only Safety**: Session tools may inspect and summarize allowlisted artifacts but must not mutate raw, interim, processed, calibration, feature, model, or report inputs.
- **Explicit Human Authorization**: The user starts a session with a question, artifact selection, and policy/budget profile. The initial authorization covers only the registered checks and limits in that session.
- **Deterministic Evidence Authority**: Statistical values, plots, timestamps, sampling, and artifact identity must be produced by deterministic Python and not generated or estimated by the agent.
- **Bounded Execution**: Every session must have finite limits on rounds, tool calls, runtime, sampled rows, output size, and repeated checks.
- **Typed Tool Registry**: The agent may call only registered read-only checks with validated parameters. Arbitrary Python, SQL, shell, file-path, notebook, network, or DVC operations are prohibited.
- **Traceable State**: Every session records the question, check sequence, inputs, finding IDs, model interpretation, stopping reason, limits reached, and human disposition.
- **Scientific Restraint**: The agent may propose hypotheses, risks, and follow-up checks but must not claim causality, choose forecast targets, change units, impute values, remove outliers, or approve a modeling decision.
- **Offline Determinism**: A fallback deterministic-only investigation path must remain available; Level 2 does not require a network model, hosted service, LangGraph, or MCP.
- **Implementation Dependency**: Level 2 must not be implemented before the Level 1 acceptance criteria in [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) are demonstrated.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Continue requiring human approval after every check**. Rejected for Level 2 because it prevents the agent from demonstrating adaptive investigation across intermediate results.
- **Alternative B: Fully autonomous open-ended agent with arbitrary tools**. Rejected because it cannot provide reliable compute, file-system, or scientific boundaries and would allow unsupported execution paths.
- **Alternative C: Agent generates Python and executes it directly**. Rejected because dynamically generated code bypasses the typed tool registry, weakens reproducibility, and creates uncontrolled data or compute access.
- **Alternative D: Require MCP or LangGraph for all sessions**. Rejected because the control-flow contract is independent of transport and orchestration technology. MCP and LangGraph may be implementations, not prerequisites.
- **Alternative E: Treat a model-authored final report as accepted analysis**. Rejected because model output remains an interpretation layer; human review and deterministic evidence remain authoritative.

## 4. Decision Outcome
Adopt a **bounded, human-authorized, read-only agentic EDA investigation session** after Level 1 is accepted.

### A. Session Authorization
A session MUST begin with an explicit authorization object supplied by the human or notebook UI. The authorization MUST identify:

- the investigation question;
- the allowlisted artifact(s);
- the subset of registered checks available to the session;
- round, tool-call, runtime, sample-row, and output-size budgets;
- required stopping conditions;
- whether plots, follow-up reports, or only summaries may be generated;
- any data-contract risks or unresolved scientific decisions already known for the input.

The session may not expand these permissions during execution. Any action outside the authorization must return a typed `approval_required`, `blocked`, or `unavailable` state.

### B. Bounded Investigation Loop
The Level 2 loop MUST follow this state model:

```text
initialize_session
      |
      v
collect_evidence
      |
      v
select_registered_check
      |
      v
execute_deterministic_check
      |
      v
evaluate_evidence
     /       \
 continue   stop/request_approval
      |
      +------> collect_evidence
```

At each round the agent MUST cite the existing finding IDs that motivated the proposed check. The check executes only if its ID, artifact ID, parameters, and predicted resource usage satisfy the active session authorization.

### C. Stopping Policy
A session MUST stop when any of the following occurs:

- a configured round, tool-call, runtime, sample-row, or output budget is exhausted;
- a check repeats without producing new evidence;
- no remaining registered check can disconfirm the active hypothesis;
- the requested question is answered to the configured evidence standard;
- the agent detects a blocked contract, missing artifact, invalid parameter, or unavailable dependency;
- the next action could mutate data, train a model, change a contract, create features, or declare causality;
- the agent requests human interpretation or approval.

The stop state MUST include a short rationale, the strongest supporting and contradicting finding IDs, unresolved risks, and suggested human actions.

### D. Tool and Result Contracts
Level 2 tools MUST be a subset of the deterministic registry established by Level 1. Each tool call MUST use a typed schema and return a bounded result with:

- tool/check ID;
- artifact ID and evidence/run reference;
- parameters actually used;
- status (`ok`, `warning`, `blocked`, `unavailable`, `approval_required`, or `error`);
- finding IDs and compact measured values;
- sampling and coverage metadata;
- warnings and unresolved data-contract notes;
- resource usage where available.

A failed or unavailable tool MUST NOT be replaced with arbitrary fallback code. The session records the failure and either selects another registered check or stops.

### E. Evidence Accumulation
Session state MUST preserve:

- the original investigation question;
- all check invocations and results in execution order;
- all finding IDs and plot/report references;
- hypotheses created, revised, or rejected;
- evidence that supports or contradicts each hypothesis;
- duplicate or low-information checks skipped;
- budget consumption and stopping reason;
- final agent summary and human disposition.

The model receives compact state slices and evidence IDs, not unrestricted prior tool outputs. Large Parquet rows, full notebooks, raw archives, secrets, credentials, or environment contents MUST NOT enter model context.

### F. Human Review Boundary
Level 2 autonomy ends at interpretation. The final response remains a proposal until a human records disposition under `reports/eda/<run_id>/human_review.json`.

The session MUST NOT autonomously:

- accept an ADR or scientific decision;
- promote a hypothesis to a project conclusion;
- create or modify forecasting features;
- train, select, or tune models;
- alter source data or DVC artifacts;
- run downloads, `dvc repro`, or other pipeline stages;
- change units, timestamps, timezone semantics, imputation policy, or target definitions;
- invoke network, MCP, shell, database, or arbitrary code execution tools unless separately authorized by a later ADR.

### G. Implementation Flexibility
LangGraph is permitted as a state-machine implementation, but this ADR does not require a specific orchestration library or model provider. An implementation may use a notebook adapter, a local Python state machine, or another bounded controller provided it preserves the authorization, tool, evidence, budget, and stopping contracts above.

MCP is deferred. If an MCP transport is introduced later, it must wrap the same allowlisted read-only checks and must not broaden Level 2 permissions.

## 5. Acceptance Criteria
ADR-00011 may be accepted after all of the following are demonstrated:

1. [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) is accepted and its Level 1 deterministic evidence/human-review path passes its acceptance tests.
2. A typed session authorization schema is implemented and rejects missing or invalid budgets, artifact IDs, and check sets.
3. At least one bounded investigation can execute multiple registered read-only checks without human interaction after session start.
4. Every check call and result is traceable to the active session authorization and a deterministic finding ID.
5. The session stops correctly on maximum rounds, maximum calls, timeout, repeated-check detection, missing evidence, blocked action, and successful completion.
6. Tests prove that the agent cannot request unknown checks, arbitrary paths, dynamic code, mutating operations, or unapproved artifacts.
7. Model responses use a validated schema and cannot overwrite deterministic evidence fields.
8. A malicious or over-ambitious model response cannot extend its own session budget or tool allowlist.
9. A human review record can approve, reject, or defer the final hypotheses and proposed follow-ups.
10. The repository test suite and Pylance remain clean, and the full session can be demonstrated using a small fixture without network access or full-corpus loading.

## 6. Invariants & Guardrails
- **Authorization Is Immutable During a Session**: the model cannot add tools, artifacts, or budget.
- **Evidence Is Append-Only**: later interpretations may contradict or supersede hypotheses, but deterministic results are never edited by the model.
- **Finite Work**: every loop has explicit limits and cannot depend on a model's promise to stop.
- **Typed Actions Only**: the agent selects a registered check ID; it never supplies executable code or a command string.
- **Read-Only Enforcement**: non-mutation is enforced in tool implementation and input allowlists, not only by prompts.
- **Human Decision Authority**: session completion is not decision acceptance.
- **No Cross-Session Privilege Inheritance**: a new session must receive fresh authorization and budgets.
- **Separation from Pipeline Delivery**: Level 2 EDA cannot implement Gate 4 or any other pipeline decision merely by interpreting data.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: demonstrates genuine agentic investigation rather than one-shot interpretation; allows a model to respond to intermediate evidence; produces a complete audit trail of the investigation; keeps project data and pipeline state immutable during analysis.
- **Negative / Trade-offs**: requires state management, budget enforcement, tool-result schemas, and model-response validation; bounded autonomy is less flexible than unrestricted agents; repeated checks and model calls can consume more time than Level 1.
- **Deferred**: multi-agent critique, MCP integration, persistent cross-run memory, autonomous experiment generation, automatic feature engineering, and model-training orchestration require later decisions.
