# ADR-00011: Bounded Agentic EDA Investigation Sessions

- **ADR ID**: ADR-00011
- **Filename**: `ADR-00011-bounded-agentic-eda-investigation-------.md`
- **Date**: 2026-11-29
- **Status**: ACCEPTED
- **Accepted**: 2026-12-19 UTC
- **Target Subsystem**: Level 2 read-only agentic investigation sessions, bounded tool selection, stopping criteria, evidence accumulation, and human approval (`src/bayes_demand_fcst/eda/`, `notebooks/`, `reports/eda/`)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md)
- **Linked Commits**: [`fc3a294`](../../src/bayes_demand_fcst/eda/session_contracts.py), [`6c460c4`](../../src/bayes_demand_fcst/eda/state_engine.py), [`196ffd1`](../../src/bayes_demand_fcst/eda/session_executor.py), [`9d1cf1b`](../../src/bayes_demand_fcst/eda/progress_policy.py), [`ede3282`](../../src/bayes_demand_fcst/eda/investigation_adapter.py), [`772542c`](../../src/bayes_demand_fcst/eda/langgraph_adapter.py), [`eed7c7f`](../../src/bayes_demand_fcst/eda/session_service.py), [`ee2bb22`](../../src/bayes_demand_fcst/eda/session_service.py), [`79557a2`](../../notebooks/02_bounded_agent_session.py)

---

## 1. Context & Problem Statement
[`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) defines a Level 1, human-guided notebook workflow: deterministic Python produces evidence, a model interprets that evidence, and the user explicitly approves every proposed follow-up check.

Level 2 extends that pattern by allowing one human-authorized investigation session to perform a bounded sequence of registered read-only analyses without asking for approval after every check. The model must maintain investigation state, select tools from intermediate evidence, revise hypotheses, and stop under explicit criteria.

Without a bounded session contract, an agentic loop can repeat inconclusive checks, expand queries beyond the dataset or question, consume excessive compute/context, or turn an exploratory hypothesis into an unsupported conclusion. Conversely, requiring human approval after every deterministic check limits the demonstration of agentic investigation.

This decision separates session-level autonomy from scientific or data-product authority. The agent may choose which approved checks to run inside a bounded session, but it remains unable to mutate data, change project contracts, train models, execute pipeline stages, or accept conclusions as project decisions.

## 2. Decision Drivers & Constraints
- **Useful Autonomy**: The agent must be able to react to intermediate evidence and select a next permitted check without restarting the human-facing interface or requesting human approval after every call.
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
A session MUST begin with an explicit authorization object supplied by a human through a human-facing client. The authorization MUST identify:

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
LangGraph is permitted as a state-machine implementation, but this ADR does not require a specific orchestration library or model provider. A typed in-process Python session service is the authoritative integration surface for Level 2 sessions. Marimo is the reference human-facing client, and the deterministic manual planner remains the offline execution path. The service contracts, state transitions, persistence, and approval records MUST remain transport- and frontend-independent so another bounded client can consume them without changing the authorization, tool, evidence, budget, or stopping semantics above.

A CLI, Unix socket, stdio protocol, or other local process adapter MAY be added later as a thin consumer of the Python service when process isolation or external-agent access is required. Such an adapter MUST NOT become the source of session semantics, duplicate policy, or expose arbitrary Python, shell, path, or network operations. MCP is deferred. If an MCP transport is introduced later, it must wrap the same allowlisted read-only checks and must not broaden Level 2 permissions.

### H. Incremental Delivery Plan
An initial ADR defines architecture and acceptance conditions; its implementation stages may be added or refined after prerequisite outcomes are demonstrated. This plan is a pre-implementation refinement made after [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) established deterministic evidence, registered checks, handoff validation, and human review persistence. It does not amend the Level 2 decision, and it may be reordered or subdivided as constraints become clearer provided the acceptance criteria and invariants remain unchanged.

The stages below define dependency and evidence boundaries, not calendar commitments. Each stage should remain independently reviewable and produce a reasonably sized commit.

| Stage | Implementation Slice | Exit Evidence and Commit Boundary |
|---|---|---|
| 1. Session contracts and authorization | Add typed session authorization, budgets, tool-call request/result, investigation state, hypothesis, stop reason, and final review contracts under `src/bayes_demand_fcst/eda/`; reject invalid tools, artifacts, or budgets. | Fixture session authorization validates, serializes deterministically, and prevents privilege or budget expansion. |
| 2. Bounded state engine | Implement immutable or append-only session initialization and transition rules for collect evidence, select check, execute check, evaluate, continue, stop, blocked, unavailable, and approval-required states. | State-transition and invariant tests pass; deterministic evidence cannot be overwritten and invalid transitions fail closed. |
| 3. Registered-check executor | Adapt the Level 1 check registry into session-scoped execution with preflight authorization, resource prediction, bounded sampling, result status, and call accounting. | Multiple registered checks execute from one immutable authorization; unknown, unapproved, mutating, or over-budget actions are rejected. |
| 4. Stopping and progress policy | Add round/tool/runtime/sample/output budgets, repeated-check detection, no-progress detection, blocked/unavailable handling, and disconfirming-evidence criteria. | Focused tests prove every required stop condition and expose the exact stopping rationale, limits consumed, and strongest supporting/contradicting IDs. |
| 5. Provider-independent investigation adapter | Add validated model selection output and compact state-slice context; the adapter proposes registered checks and interpretations without executing arbitrary code or changing session state directly. | Model/agent output validates into typed next actions, cannot extend permissions, and a deterministic/manual planner completes the fixture investigation without network access. |
| 6. LangGraph reference adapter | Implement the same validated Level 2 graph with LangGraph nodes and conditional edges for evidence collection, registered-check execution, evaluation, continuation, stopping, and approval-required states. | The LangGraph adapter completes the same fixture investigation as the provider-independent planner, preserves authorization and budgets, and exposes traceable checkpoints without broadening tool access. |
| 7. Session persistence and integration service | Persist session authorization, transitions, tool results, budget use, hypotheses, stop state, and final proposal under one run ID; expose typed Python service operations that start, observe, resume, run, and review only human-authorized sessions; integrate Marimo as the reference human client. | A fixture and one real-artifact investigation produce complete traceable records through the Python service; concurrent or conflicting updates fail safely, restart recovery preserves authorization, and Marimo remains a consumer rather than the owner of session state. |
| 8. Acceptance closeout | Run focused and full validation, confirm Pylance remains clean, verify every acceptance criterion and mutation guard, update linked evidence, and mark ADR-00011 accepted. | All Level 2 acceptance criteria are demonstrated, documentation is current, and the registry records the accepted lifecycle state. |

The Stage 5 adapter is the transport-independent correctness baseline. Stage 6 demonstrates that LangGraph can orchestrate the same bounded state machine while preserving authorization, evidence, budget, and stopping contracts. Stage 7 demonstrates that persistence and integration are provided by a typed Python service, with Marimo as a human-facing consumer and no required text-based or network transport. CLI, Unix-socket, stdio, and MCP adapters remain optional future consumers of that service. Unrestricted network tools, arbitrary code execution, and persistent cross-session memory remain deferred by this ADR.

### I. Acceptance Record
ADR-00011 was accepted on 2026-12-19 after all eight delivery stages completed. Acceptance evidence includes immutable typed session authorization and budgets; append-only deterministic evidence and legal-transition enforcement; a registered-check executor with bounded resource accounting; all required stopping/progress conditions; strict provider output validation; parity between the deterministic planner and fixed-topology LangGraph adapter; restart-safe session persistence with optimistic revisions and immutable human review; and a Marimo reference client backed by the typed Python service.

The focused Stage 1-7 suite passed 91 tests. The full repository suite passed 328 tests with 10 existing multiprocessing deprecation warnings. Pylance reports no errors in the touched EDA, test, and Marimo slice, and `marimo check` reports no notebook issues. The manual Marimo deterministic fixture run reached `stopped` with 2 rounds, 2 tool calls, 9 findings, and 1 hypothesis; its human `approve` review persisted at revision 5 and remained `stopped` at revision 5 after a kernel restart. A session-selector refresh defect found during the manual run was fixed in `79557a2` and revalidated before acceptance.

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
9. A human review record can approve, reject, or defer the final hypotheses and proposed follow-ups through the Marimo reference client.
10. The repository test suite and Pylance remain clean, and the full session can be demonstrated through the typed Python integration service and Marimo using a small fixture without network access or full-corpus loading.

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
