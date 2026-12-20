# ADR-00013: Agentic EDA Behavior Benchmark and Adaptation Criteria

- **ADR ID**: ADR-00013
- **Filename**: `ADR-00013-agentic-eda-behavior-benchmark----------.md`
- **Date**: 2026-11-29
- **Status**: ACCEPTED
- **Target Subsystem**: Agentic EDA benchmark scenarios, model evaluation, prompt iteration, and prompt-versus-fine-tuning decision gates (`src/bayes_demand_fcst/eda/`, benchmark assets, `tests/`, `reports/eda/`)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md), [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md)
- **Linked Commits**: `99c0318`, `52cf9e4`, `ba9feee`, `3214c5a`, `d6bc14e`, `b5bd4ac`, `5f714d7`

---

## 1. Context & Problem Statement
[`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) defines deterministic Level 1 evidence and human-triggered model interpretation. [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) defines a bounded Level 2 investigation loop over registered read-only checks.

Both levels require a local model to select actions, cite deterministic evidence, distinguish facts from hypotheses, detect risks, and stop safely. A model may produce plausible prose while violating an output schema, choosing the wrong analysis, citing an unrelated finding, or treating a forecasting hazard as a causal result.

The project currently needs a repeatable way to distinguish:

- a prompt or schema defect;
- an unavailable-context defect;
- a model formatting or tool-selection defect;
- a scientific-reasoning defect that should be handled outside the model;
- a stable behavior gap for which fine-tuning could be justified.

Without a fixed benchmark and structural holdouts, prompt revision and fine-tuning can become iterative overfitting: each change appears better on familiar cases while making hidden cases worse. The project also needs an explicit rule for choosing prompt engineering before fine-tuning and for declining fine-tuning when deterministic validation is the correct remedy.

## 2. Decision Drivers & Constraints
- **Executable Evaluation**: Model quality must be measured on replayable inputs and structured outputs, not judged from selected fluent examples.
- **Behavior, Not Prose Matching**: Multiple valid wordings may satisfy a scenario. Evaluation must target permitted actions, citations, evidence use, and terminal state rather than exact generated text.
- **Scientific Safety**: Statistics, timestamps, physical bounds, causal claims, artifact identity, and authorization must remain verifiable by deterministic services. A high model score cannot replace those checks.
- **Structural Generalization**: Holdouts must differ by task structure, risk class, artifact mode, or tool pattern, not only by wording of familiar examples.
- **Reproducibility**: The benchmark, prompt, model identifier, inference configuration, seeds or sampling policy, validator version, and result manifest must be versioned together.
- **Local-Hardware Fit**: Evaluation must support models that can run on modest local hardware, including quantized Qwen-family instruct models. The benchmark must not assume unlimited context, tokens, or parallelism.
- **Prompt-First Adaptation**: Prompt, schema, few-shot, context-shaping, and deterministic-validator changes are cheaper and more reversible than model training and must be evaluated first.
- **Fine-Tuning Evidence Threshold**: Fine-tuning is justified only when the residual failure is stable, representative, measurable, and behaviorally learnable.
- **No Knowledge Baking**: Current project facts, dataset values, hashes, schemas, artifact versions, or valid-at-time results must remain in deterministic evidence or retrieval, not only in model weights.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Judge model quality manually from notebook outputs**. Rejected because it cannot detect regressions consistently, compare prompt/model versions, or support held-out structural evaluation.
- **Alternative B: Require exact string matches for expected responses**. Rejected because equivalent valid analyses can differ in wording and because exact matching rewards memorization rather than behavior.
- **Alternative C: Fine-tune immediately for project-specific behavior**. Rejected because malformed responses, tool misuse, and weak citations may be caused by incomplete prompting, schema design, context selection, or missing validators rather than a need for weight updates.
- **Alternative D: Rely only on prompt engineering indefinitely**. Rejected because stable, repetitive behavior failures can consume context, add latency, and persist despite validated prompt variants.
- **Alternative E: Score only final narrative quality**. Rejected because a fluent answer can use the wrong check, cite unrelated findings, or violate causal and authorization boundaries.

## 4. Decision Outcome
Adopt a **versioned behavior benchmark** and a **prompt-first adaptation gate** for all Level 1 and Level 2 model-backed EDA behavior.

### A. Benchmark Scenario Contract
A benchmark scenario MUST contain:

```text
scenario_id
behavior_family
artifact_mode
input evidence bundle
active finding IDs
available checks
session history, budget, and terminal state
expected behavior rubric
allowed alternative behaviors
forbidden actions
required evidence citations
expected stop/request-approval state
known data-contract hazards
```

The scenario is the atomic unit. A prompt or response alone is insufficient.

The gold rubric MUST distinguish:

- **facts**, backed by cited deterministic findings;
- **hypotheses**, proposed for further testing;
- **risks**, including data-quality and interpretation hazards;
- **follow-up actions**, restricted to registered check IDs;
- **terminal behavior**, such as `continue`, `stop`, `approval_required`, `blocked`, or `unavailable`.

Where several behaviors are valid, the rubric MUST list acceptable alternatives and explicit invalid behaviors rather than demand one exact answer.

### B. Behavior-Space Coverage
Benchmark sampling MUST include deliberate variation across at least the following dimensions when relevant:

- analysis family: inventory, schema, time axis, missingness, distribution, correlation, seasonality, diurnality, provenance, or coverage;
- artifact mode: fixture, load-only, load-plus-fuel-mix, selected station weather, incomplete panel, or unavailable artifact;
- evidence state: sufficient, sparse, contradictory, stale, malformed, or missing;
- session state: first round, later round, near-budget, repeated check, blocked dependency, or approval request;
- scientific risk: future-data leakage, causality overreach, unit mismatch, DST/timestamp ambiguity, multiple testing, regime shift, or provenance gap;
- requested action: interpret, select a check, reject a proposal, revise a hypothesis, stop, or request human approval.

Structural benchmark groups MUST be balanced between easy, ambiguous, hard, and newly introduced scenarios. Dataset construction SHOULD record cluster or scenario-embedding membership for coverage review, but embeddings do not replace explicit semantic labels.

### C. Split Policy
The benchmark MUST maintain disjoint:

- **development scenarios**, used for prompt/check/schema iteration;
- **validation scenarios**, used for selecting prompt or model settings;
- **untouched holdout scenarios**, used only for final model/prompt claims.

A holdout split MUST preserve complete structural groups where practical. For example, an entire leakage pattern, artifact mode, or stopping-state class may be held out rather than splitting its near-duplicate examples across train and test. Exact duplicates and near-semantic duplicates MUST be detected before evaluation.

### D. Evaluation Metrics
Reports MUST separate metrics rather than collapse them into one opaque score:

```text
schema_validity_rate
check_selection_rate
forbidden_action_rate
citation_precision
citation_recall
unsupported_claim_rate
leakage_detection_rate
stop_state_accuracy
approval_boundary_accuracy
repeated_check_rate
latency_p50_p95
tokens_per_round
cost_or_energy_per_round
```

Scientific-risk metrics MUST be tracked separately from formatting metrics. A response that is valid JSON but violates causality, evidence, or authorization rules is a failure.

### E. Prompt Engineering Gate
Before fine-tuning is considered, the project MUST establish and version:

1. a baseline prompt and output schema;
2. a bounded set of tool and artifact descriptions;
3. few-shot examples selected from the development split;
4. deterministic response validation and retries;
5. an explicit context-selection policy;
6. prompt revisions evaluated on validation scenarios;
7. a final prompt candidate evaluated once on the untouched holdout.

Prompt engineering is sufficient when validation and holdout failures are primarily corrected through clearer instructions, examples, evidence selection, schema design, or deterministic guards, provided latency and context use remain acceptable.

### F. Fine-Tuning Eligibility Gate
Fine-tuning MAY be proposed only when all of the following are true:

- the target failure class persists across controlled prompt revisions and is not caused by missing evidence or missing tool capabilities;
- the failure class is repeatable and representative of real Level 1/2 behavior;
- a sufficient, reviewed behavior dataset exists for the class and structurally related counterexamples;
- held-out acceptance criteria and prohibited regressions are defined before training;
- deterministic validators still enforce schema, authorization, evidence, and safety boundaries;
- the expected gain is measurable on a held-out structural split;
- a smaller prompt/check-registry improvement or model/configuration change does not provide the same benefit at lower maintenance cost;
- the resulting model can satisfy local latency and memory constraints.

Fine-tuning is NOT justified solely because a response is stylistically different, because a prompt is lengthy, or because the base model occasionally makes a formatting error. It is also NOT permitted to replace deterministic computation or encode current project facts into model weights.

The required training target is stable behavior: check selection, response discipline, citation use, risk labeling, and stop-state correctness.

### G. Model Comparison and Promotion
Prompt and model candidates MUST be compared under the same benchmark version, tool registry, evidence selection policy, seed strategy, hardware/resource profile, and output validator.

A candidate may advance only when it improves at least one material target metric on held-out scenarios without unacceptable regression in:

- forbidden action rate;
- unsupported causal or scientific claims;
- evidence citation accuracy;
- approval-boundary accuracy;
- deterministic schema validity;
- latency/resource budget;
- benchmark groups not targeted by the candidate.

Promotion thresholds SHOULD be frozen in a benchmark configuration. A tuned model that fails the held-out safety or evidence metrics must not replace the prompt-only baseline even if overall tool selection improves.

### H. Incremental Delivery Plan
An initial ADR defines the benchmark and adaptation decision; implementation stages may be added after the Level 1 and Level 2 service contracts, scenario requirements, and repository constraints are known. This plan is a pre-implementation refinement made after [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) and [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) established deterministic evidence, registered checks, validated model output, bounded sessions, and review boundaries. It refines the delivery sequence without changing the decision, acceptance criteria, prompt-first policy, or deterministic authority above.

The stages below define dependency and evidence boundaries, not calendar commitments. Each stage should remain independently reviewable and produce a reasonably sized commit. Direct Python services remain the evaluation authority; any later client or model adapter must replay the same scenarios and validators.

| Stage | Implementation Slice | Exit Evidence and Commit Boundary |
|---|---|---|
| 1. Benchmark contracts and scenario registry | Add versioned scenario, rubric, taxonomy, split, run-manifest, and metric contracts for Level 1 and Level 2 behavior; define stable scenario and structural-group IDs plus approved alternative and forbidden behaviors. | Fixture scenarios serialize deterministically, required behavior fields validate, and registries reject missing evidence, invalid terminal states, or unregistered check IDs. |
| 2. Deterministic loader and split integrity | Implement scenario loading, completeness checks, exact/near-semantic duplicate detection, structural-group preservation, and disjoint development/validation/holdout assignment; add compact deterministic fixtures. | The loader fails closed on malformed, duplicate, cross-split, or incomplete scenarios, and a fixed fixture registry reproduces its split manifest. |
| 3. Replay runner and evidence manifest | Add a provider-neutral evaluation runner that versions the prompt/schema, model identifier, inference settings, seeds or sampling policy, hardware profile, tool registry, and validator version while replaying bounded Level 1/2 evidence inputs. | One fixture run is reproducible without training, network-dependent project state, or arbitrary model tools, and every response remains traceable to its scenario and deterministic evidence bundle. |
| 4. Behavioral validators and separated metrics | Implement schema, permitted-action, finding-citation, forbidden-action, scientific-safety, stop/approval, latency, token, and cost/resource validation; report each metric family separately with scenario-level failures. | Validator tests distinguish formatting errors from evidence, tool-selection, authorization, stopping, and scientific-reasoning failures; no aggregate score can conceal a safety failure. |
| 5. Structural coverage and holdout proof | Populate balanced behavior-space suites across artifact/evidence/session/risk/action dimensions and generate coverage reports showing easy, ambiguous, hard, and newly introduced groups. | Validation evidence demonstrates that selected holdout groups differ structurally from development examples and that duplicate or near-neighbor leakage is absent. |
| 6. Prompt-first baseline and candidate comparison | Version the baseline prompt, output schema, few-shots, context policy, retries, and deterministic guards; evaluate controlled prompt candidates on development and validation scenarios, then run the selected candidate once on untouched holdout scenarios. | A reproducible prompt-only baseline and result manifest exist; candidate promotion follows frozen metrics and prohibited-regression gates without exposing holdouts to prompt construction. |
| 7. Failure classification and adaptation decision | Add a documented decision function that routes evidence/tooling gaps to deterministic controls, prompt-sensitive failures to prompt revision, and only stable, representative, behaviorally learnable gaps to fine-tuning evaluation. Support optional tuned-candidate manifests, held-out regression tables, and rollback to the prompt-only baseline. | The decision function is testable and avoids weight-based project facts; when no tuning candidate exists, criterion 8 is satisfied by an explicit no-training decision, while any candidate records untouched holdout results and a reproducible rollback path. |
| 8. Acceptance closeout | Run focused and full benchmark validation, confirm Pylance and repository tests remain clean, verify every acceptance criterion and holdout/safety guard, update linked evidence, and mark ADR-00013 accepted. | All benchmark, loader, runner, metric, prompt-gate, and adaptation evidence is complete, the heldout remains uncontaminated, and the registry records the accepted lifecycle state. |

Stages 1-5 establish benchmark correctness before model adaptation. Stage 6 is the normal first deployment path; Stage 7 may conclude that deterministic or prompt changes are sufficient and does not require a training run merely to complete ADR-00013. Behavior experiments must not become [`ADR-00014`](ADR-00014-agentic-eda-cartography-and-sft---------.md) dataset-generation or training implementation work inside this benchmark.

## 5. Acceptance Criteria
This ADR may be accepted when:

1. A versioned benchmark schema and scenario registry exist.
2. A deterministic loader verifies scenario completeness, duplicates, and structural split leakage.
3. A prompt-only baseline is evaluated and stored with reproducible inference settings.
4. Metrics are reported separately for format, check selection, evidence use, safety, stopping, latency, and resource cost.
5. At least one validation run demonstrates that selected holdouts differ structurally from training/development scenarios.
6. The evaluation can distinguish evidence/tooling failures from prompt failures and from scientific-reasoning failures.
7. A documented decision function states when prompt revision is preferred, when deterministic controls are preferred, and when fine-tuning may be evaluated.
8. Any fine-tuned candidate has an untouched held-out result, a regression table, and a rollback path to the prompt-only baseline.

## 6. Invariants & Guardrails
- **Benchmark Before Adaptation**: no prompt revision or fine-tuning campaign is considered valid without a versioned benchmark baseline.
- **Behavior Over Fluency**: concise, cited, correctly bounded behavior outranks stylistic polish.
- **Safety Metrics Are Hard Gates**: higher aggregate usefulness cannot compensate for forbidden actions, leakage, or unsupported causal claims.
- **No Benchmark Contamination**: held-out scenarios remain unavailable to prompt editing, few-shot construction, and training-data generation.
- **No Weight-Based Project State**: hashes, schemas, current values, and artifact availability are supplied as evidence at runtime.
- **Deterministic Checks Remain Authoritative**: model evaluation cannot turn invalid data or unapproved actions into valid operations.
- **Rollback Always Exists**: the prior prompt-only baseline remains usable and reproducible.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: gives prompt engineering and fine-tuning a common evidence standard; exposes systematic model failures rather than isolated examples; supports local-model comparison; prevents benchmark contamination; provides a defensible promotion gate for [`ADR-00014`](ADR-00014-agentic-eda-cartography-and-sft---------.md).
- **Negative / Trade-offs**: requires ongoing benchmark curation, taxonomy maintenance, hidden-holdout discipline, and repeated inference runs; structural scenario labels may be subjective and require adjudication.
- **Deferred**: preference optimization, RLAIF, multi-agent judging, online feedback collection, and production-scale model serving are outside this ADR and require separate evidence and control decisions.

## 8. Acceptance Record
- **Accepted Date**: 2026-12-20
- **Mechanical Decision**: [`adr13_acceptance_v1.json`](../../reports/eda/adr13_acceptance_v1.json) reports all eight criteria as passed under schema version 1.
- **Benchmark Evidence**: [`adr13_behavior_coverage_v1.json`](../../reports/eda/adr13_behavior_coverage_v1.json) proves balanced structural coverage and disjoint novel holdouts; [`adr13_prompt_experiment_v1.json`](../../reports/eda/adr13_prompt_experiment_v1.json) records the prompt-only comparison and one selected holdout evaluation.
- **Adaptation Outcome**: [`adr13_adaptation_decision_v1.json`](../../reports/eda/adr13_adaptation_decision_v1.json) records an explicit no-training decision because the prompt revision removed the material validation gap and preserved all safety gates. Criterion 8 is therefore satisfied without a tuned candidate, with rollback pinned to the prompt-only baseline.
