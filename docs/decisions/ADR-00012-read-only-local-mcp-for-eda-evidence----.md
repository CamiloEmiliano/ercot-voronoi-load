# ADR-00012: Read-Only Local MCP Access to Project and EDA Evidence

- **ADR ID**: ADR-00012
- **Filename**: `ADR-00012-read-only-local-mcp-for-eda-evidence----.md`
- **Date**: 2026-11-29
- **Status**: PROPOSED
- **Target Subsystem**: Level 3 local read-only MCP service for deterministic project status, contracts, validation results, and accepted EDA evidence (`src/`, `tests/`, notebook-facing adapters, local client configuration)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md), [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md)
- **Linked Commits**: Pending implementation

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
