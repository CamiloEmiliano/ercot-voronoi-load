# ADR-00012: Read-Only Local MCP Access to Project and EDA Evidence

- **ADR ID**: ADR-00012
- **Filename**: `ADR-00012-read-only-local-mcp-for-eda-evidence----.md`
- **Date**: 2026-11-29
- **Status**: ACCEPTED
- **Accepted**: 2026-12-20 UTC
- **Target Subsystem**: Level 3 local read-only MCP service for deterministic project status, contracts, validation results, and accepted EDA evidence (`src/`, `tests/`, notebook-facing adapters, local client configuration)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md), [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md)
- **Linked Commits**: [`6dd06e3`](../../src/bayes_demand_fcst/mcp_core/contracts.py), [`bec9762`](../../src/bayes_demand_fcst/mcp_core/paths.py), [`fbe4416`](../../src/bayes_demand_fcst/mcp_server/server.py), [`d01f4e1`](../../src/bayes_demand_fcst/mcp_core/project_inspection.py), [`6c9bf92`](../../src/bayes_demand_fcst/mcp_core/eda_resources.py), [`f511fd2`](../../src/bayes_demand_fcst/mcp_core/session_checks.py), [`4eeac03`](../../src/bayes_demand_fcst/mcp_server/audit.py)

---

## 1. Context & Problem Statement
[`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) defines deterministic, human-guided EDA in Jupyter. [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) defines a bounded Level 2 investigation loop over registered read-only checks. The repository also has a detailed [MCP integration plan](../planning/MCP_PLAN.md) for exposing project state consistently to local AI clients.

A client that can browse arbitrary repository files, run arbitrary commands, or query unrestricted artifacts could bypass the typed evidence contracts established in Levels 1 and 2. A stable service boundary is needed so VS Code and other approved local clients can inspect allowlisted project evidence without re-implementing file traversal, DVC inspection, contract lookup, or report parsing.

The service must not become the ETL engine, the EDA engine, or the scientific authority. It wraps existing deterministic Python services and immutable report artifacts. This ADR therefore specifies the Level 3 access and deployment boundary, not a new kind of analysis or model behavior.

## 2. Decision Drivers & Constraints
- **Stable Client Contract**: Supported clients must discover and invoke the same named tools, resources, prompts, and typed result schemas rather than relying on repository-layout guesses.
- **Read-Only Authority**: The service must not mutate raw, interim, processed, calibration, feature, model, DVC, or canonical project artifacts.
- **Deterministic Backing Services**: Tool results must come from tested Python functions and allowlisted read-only project commands, not from model-generated values.
- **No Privilege Expansion**: MCP access must not grant capabilities beyond the Level 1 evidence registry and Level 2 session authorization.
- **Local-Only Pilot**: Initial deployment must use a local stdio process launched by an approved client. No network listener, remote multi-user service, or hosted inference endpoint is required.
- **Compact Context**: Responses must return bounded summaries, hashes, schema metadata, finding IDs, and report references rather than raw dataframes or unrestricted large artifacts.
- **Client Independence**: The project must remain usable from direct Python, tests, DVC, and the notebook when no MCP server or client is connected.
- **Security by Enforcement**: Artifact, contract, check, report, and session IDs must be allowlisted and path resolution must reject traversal or symlink escape. Prompt wording alone is insufficient.
- **Implementation Dependency**: Level 3 must not be implemented before Level 1 evidence schemas and Level 2 authorization/tool contracts are demonstrated. Reusing an existing service is preferred to duplicating it inside the MCP layer.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Give clients unrestricted repository and shell access**. Rejected because it bypasses typed EDA controls, weakens reproducibility, exposes secrets, and permits accidental mutation or arbitrary compute.
- **Alternative B: Embed project access directly into each client or notebook**. Rejected because clients would duplicate DVC/status/contract logic and drift away from the tested Python services.
- **Alternative C: Build an HTTP service first**. Rejected because a local single-user research workflow does not yet require remote transport, authentication, authorization, network binding, or deployment infrastructure.
- **Alternative D: Implement MCP as a second EDA engine**. Rejected because the server is an interface and authorization boundary, not the authority for statistics, validation, scientific decisions, or session behavior.
- **Alternative E: Expose generic file, Python, SQL, network, or DVC execution tools**. Rejected because those tools can bypass the registered check boundary and turn inspection into consequential execution.

## 4. Decision Outcome
Adopt a **local, stdio-based, read-only MCP service** that exposes allowlisted deterministic project and EDA capabilities through stable IDs and typed schemas.

### A. Service Architecture
The MCP service MUST be a thin adapter over reusable Python services. Its responsibilities are:

- validate MCP tool inputs and authorization state;
- resolve allowlisted artifact, contract, check, report, and session identifiers;
- call existing deterministic Python services;
- bound and serialize outputs;
- map failures to stable result codes;
- expose client-discoverable tools, resources, and optional prompts;
- audit tool invocations without logging secrets or raw sensitive data.

The service MUST NOT own statistical definitions, scientific policies, DVC stage logic, EDA check implementations, or human decisions.

### B. Initial Transport
The first implementation MUST use MCP stdio transport from a local client process. The project environment and server entry point are fixed in client configuration.

HTTP, Streamable HTTP, WebSocket transport, remote clients, containerized deployment, authentication services, and multi-tenant authorization are outside this ADR. Any such deployment requires a later decision and threat-model review.

### C. Initial Read-Only Surface
The initial tool/resource set MUST remain deliberately small. Candidate tools include:

```text
get_pipeline_status()
inspect_artifact(artifact_id)
get_data_contract(contract_id)
run_registered_readonly_check(check_id, artifact_id, parameters, session_id)
get_eda_evidence(run_id)
get_eda_review(run_id)
plan_affected_stages(stage_or_artifact_id)
```

`run_registered_readonly_check` may invoke only a check already approved by the Level 1 registry and, when used inside Level 2, authorized by the active session. It MUST NOT accept code, command strings, arbitrary paths, or unrestricted query expressions.

Candidate resources include:

```text
project://overview
project://pipeline/status
project://pipeline/dvc-graph
project://contracts/{contract_id}
project://eda/runs/{run_id}/evidence
project://eda/runs/{run_id}/review
```

Resources MUST return compact, versioned representations or references. They MUST NOT embed raw archives, full Parquet corpora, full notebooks, secrets, credentials, or unbounded logs.

### D. Result and Evidence Contract
Every tool response MUST be a validated, bounded result with, as applicable:

- stable result ID;
- tool/check/inspection ID;
- artifact, contract, report, or session reference;
- status (`ok`, `warning`, `blocked`, `unavailable`, `approval_required`, or `error`);
- compact measured values and evidence/finding IDs;
- warnings and unresolved contract decisions;
- approval-required flag;
- sampling and resource metadata;
- stable error code without a sensitive traceback.

A client-side model may interpret the response, but it must not rewrite deterministic fields or treat model-authored prose as evidence.

### E. Path, Command, and Artifact Boundaries
The server MUST resolve paths from a fixed project root and a maintained ID registry. It MUST reject unknown IDs, path traversal, symlink escapes, unsupported file types, and inputs that could select data outside an approved artifact set.

Subprocesses, when necessary for read-only DVC inspection, MUST use fixed executable paths, argument arrays, bounded output, and timeouts. The server MUST NOT expose a generic shell, Python, SQL, DVC, notebook, database, or network executor.

In particular, `dvc repro`, downloads, deletions, file writes to raw/interim/processed data, model training, and feature generation are prohibited. Any future consequential operation requires a separate ADR and explicit human-controlled workflow.

### F. Level 2 Integration
The MCP layer MAY expose approved Level 2 session capabilities after [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) is implemented and accepted. A client request cannot independently create permissions. It may present a human-authored session authorization, but the service MUST enforce the authorization, budgets, stopping policy, and check registry established by Level 2.

Cross-session privilege inheritance, automatic budget extension, and model-selected tool registration are prohibited.

### G. Compatibility and Optionality
The project MUST remain fully usable when the MCP server or client is unavailable. Direct Python services and notebook paths remain authoritative implementation surfaces.

The MCP server is a compatibility and discovery layer. It MUST match direct invocation of the underlying deterministic services on fixed fixtures, and changes to those services MUST be testable without MCP transport.

### H. Incremental Delivery Plan
An initial ADR defines architecture and acceptance conditions; implementation stages may be added after the dependencies and repository constraints are known. This plan is a pre-implementation refinement made after [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) and [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) established deterministic evidence, registered checks, session authorization, and restart-safe records. It refines the delivery sequence without changing the decision, acceptance criteria, or read-only guarantees above.

The stages below define dependency and evidence boundaries, not calendar commitments. Each stage should remain independently reviewable and produce a reasonably sized commit.

| Stage | Implementation Slice | Exit Evidence and Commit Boundary |
|---|---|---|
| 1. Direct service and ID contracts | Define typed MCP result/error schemas and stable artifact, contract, check, report, and session IDs; expose narrow Python-callable inspection services for the first supported resources without MCP transport. | Fixed fixtures produce deterministic direct-service results; unknown IDs and unsupported inputs fail closed; the existing project remains fully usable without MCP. |
| 2. Path and execution boundary | Add fixed project-root resolution, path-traversal and symlink-escape rejection, allowlisted artifact/report lookup, bounded DVC subprocess wrappers, timeouts, and output caps. | Adversarial path and timeout tests pass; no generic file, shell, Python, SQL, DVC reproduction, or network execution is reachable. |
| 3. Stdio server and discovery | Add the pinned MCP SDK dependency, local stdio entry point, server metadata, typed tool/resource registration, and one supported local client configuration. | A test client discovers the server and invokes a minimal non-session inspection over stdio; no network listener is opened. |
| 4. Project inspection tools | Implement `get_pipeline_status`, `get_data_contract`, `inspect_artifact`, and affected-stage planning over the Stage 1-2 services. | MCP responses match direct Python/DVC inspection on fixed fixtures, include stable status/error codes, and remain bounded and read-only. |
| 5. Level 1 EDA resources | Expose compact evidence/review resources and registered read-only check metadata from accepted Level 1/2 records without embedding raw data or notebooks. | Finding IDs, evidence references, review records, sampling metadata, and interpretation limits agree with direct Level 1 and Level 2 service results. |
| 6. Level 2 authorized check integration | Add `run_registered_readonly_check` only through the accepted Level 2 authorization, registry, executor, budget, and stopping contracts; reject requests that lack or exceed a valid session. | Fixture sessions prove MCP cannot expand tools, artifacts, budgets, or privileges; successful MCP checks match direct `SessionService` execution. |
| 7. Security, audit, and client parity | Add invocation audit records, bounded response/error serialization, malformed-input and symlink/path tests, oversized-output checks, subprocess-timeout tests, direct-vs-MCP parity tests, and optional bounded prompt templates. | Security tests pass, invocations are traceable without secrets/raw data, and absence of the MCP server does not affect direct Python or Marimo paths. |
| 8. Acceptance closeout | Run focused and full validation, exercise one supported client over stdio, confirm Pylance remains clean and every acceptance criterion/guardrail has evidence, update linked commits, and mark ADR-00012 accepted. | All acceptance criteria are demonstrated, no write-capable tool exists, the project remains optional-MCP, and the registry records the accepted lifecycle state. |

### I. Acceptance Record
ADR-00012 was accepted on 2026-12-20 after all eight delivery stages completed. Acceptance evidence includes transport-independent typed result and stable ID contracts; a fixed project-root and symlink boundary; bounded read-only DVC inspection; one pinned local stdio server and VS Code client configuration; semantic pipeline, contract, artifact, and affected-stage inspection; compact Level 1 evidence/review/check resources; Level 2 execution through persisted session authorization, exact revision checks, immutable budgets, and append-only records; and bounded sanitized invocation audit with exact per-tool input validation.

The focused direct/core/server MCP suite passed 104 tests. The supported stdio client discovered the complete tool/resource surface and completed project-inspection, EDA evidence/review, authorized Level 2, audit, and adversarial round trips. The complete 435-test repository inventory passed in disjoint validation partitions totaling 95, 141, 94, and 105 tests with no failures. Pylance reports no workspace errors, `pip check` reports no broken requirements, and the accepted Marimo Level 2 client passes `marimo check`. Direct Python services also completed with MCP imports blocked, demonstrating that the SDK and client remain optional. Mutation and privilege-escalation tests cover raw/interim/processed artifacts, DVC state, malformed IDs, traversal, symlink escape, output and subprocess limits, unknown tools, stale sessions, unauthorized checks, budget expansion, and local-path/secret redaction.

## 5. Acceptance Criteria
ADR-00012 may be accepted only when all of the following are demonstrated:

1. The Level 1 evidence and human-review contracts from [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) are implemented and accepted.
2. The Level 2 bounded session/tool contracts from [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) are implemented and accepted, or the initial MCP release explicitly exposes only non-session project-inspection services permitted by that ADR.
3. A local MCP server starts over stdio and is discovered by at least one supported client.
4. Initial tools and resources use stable allowlisted IDs and validated typed schemas.
5. Pipeline status, contract lookup, artifact metadata, and selected validation results agree with direct Python/DVC inspection on fixed fixtures.
6. Tests prove the server does not mutate raw, interim, processed, calibration, feature, model, or DVC artifacts.
7. Unknown IDs, malformed inputs, path traversal, symlink escape, oversized output, subprocess timeout, and unavailable dependency cases return stable bounded errors.
8. No test path exposes arbitrary shell, Python, SQL, DVC reproduction, network fetch, or unrestricted filesystem access.
9. Tool responses preserve finding/evidence IDs and distinguish deterministic facts from model interpretation.
10. The project remains usable without the MCP server, client, or model, and all repository tests and Pylance checks remain clean.

## 6. Invariants & Guardrails
- **Adapter, Not Authority**: MCP exposes deterministic project services; it does not redefine their semantics.
- **Allowlisted Access Only**: clients address stable artifact/check/report/session IDs, not paths or commands.
- **Read-Only Project State**: no Level 3 operation mutates authoritative project data or DVC state.
- **Local First**: the pilot has no network listener and requires no remote authentication infrastructure.
- **Bounded Responses**: raw corpora and full notebooks are not serialized into model context.
- **Parity With Direct Services**: MCP results must agree with direct Python service invocation.
- **Optionality**: absence of MCP does not block notebook EDA, direct checks, or project development.
- **No Privilege Escalation**: MCP cannot override Level 2 authorization or invent new tools.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: gives local clients a stable inspectable interface; reduces repeated file-layout and DVC parsing in clients; preserves the Level 1/2 evidence and authorization boundaries across notebooks and editors; makes project status, contracts, and EDA reports independently testable without unrestricted access.
- **Negative / Trade-offs**: adds another typed service layer, protocol tests, client configuration, and maintenance; duplicate wrappers are possible if direct Python APIs and MCP handlers drift; local stdio transport does not support remote multi-client use.
- **Deferred**: HTTP/remote MCP deployment, authentication and multi-user authorization, multiple-agent orchestration, persistent cross-session memory, write-capable tools, and model-training or feature-generation services require later ADRs.
