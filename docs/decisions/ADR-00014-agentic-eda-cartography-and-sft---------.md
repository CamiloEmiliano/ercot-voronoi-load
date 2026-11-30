# ADR-00014: Agentic EDA Behavior-Space Cartography and SFT

- **ADR ID**: ADR-00014
- **Filename**: `ADR-00014-agentic-eda-cartography-and-sft---------.md`
- **Date**: 2026-11-29
- **Status**: PROPOSED
- **Target Subsystem**: Behavior-space dataset cartography, validated adversarial synthetic-data generation, targeted supervised fine-tuning, adapter/model evaluation, and rollback for agentic EDA (`benchmarks/`, `reports/eda/`, model-training artifacts, `tests/`)
- **Depends On**: [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md), [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md), [`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md)
- **Linked Commits**: Pending implementation

---

## 1. Context & Problem Statement
[`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md) establishes how local models are evaluated and when a stable behavior gap may justify fine-tuning. It does not specify how to construct, inspect, and improve the training data for that adaptation.

A generic instruction-tuning dataset can contain many paraphrases of easy scenarios while omitting hard ambiguity, unavailable evidence, repeated-check detection, leakage traps, or bounded stopping behavior. A fine-tuned model can therefore appear strong on average while remaining weak precisely where an agentic workflow needs discipline. Training can also consume substantially more compute than is available without producing a model that fits the local inference budget.

This ADR adopts behavior-space cartography and validated adversarial synthetic generation as the method for deciding what data to generate, retain, augment, quarantine, or hold out. Its purpose is not to maximize dataset volume. It is to expose which scientific and agent-control behaviors are easy, ambiguous, hard-to-learn, underrepresented, or unstable across training checkpoints and seeds, then create targeted generator-reviewer-repair examples without making human interaction collection a delivery dependency. It also defines the compute envelope that governs whether a tuning experiment is feasible and promotable.

## 2. Decision Drivers & Constraints
- **Behavior Coverage**: Fine-tuning data must sample distinct analytical decisions and control states, not merely varied natural-language phrasing.
- **Evidence-Grounded Targets**: Training examples must include compact deterministic evidence, available check IDs, and explicit gold or acceptable behavior.
- **Fast Synthetic Coverage**: A private, utility-oriented system should obtain broad behavior coverage from deterministic scenario generation and adversarial LLM generation rather than waiting for a large collection of human interactions.
- **Held-Out Generalization**: Training examples must not contaminate validation or final holdout scenario structures.
- **Ambiguity Preservation**: Some scenarios intentionally permit multiple valid actions. Dataset construction must retain those alternatives instead of forcing arbitrary single labels.
- **Targeted Adaptation**: SFT should address stable behavior gaps identified by [`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md), not introduce broad project knowledge or unconstrained generation habits.
- **Compute-Bounded Adaptation**: Training, evaluation, and inference each have explicit time, accelerator, memory, storage, and energy/cost limits. Parameter-efficient methods, small batches, gradient accumulation, quantization, and bounded contexts are preferred only when they preserve the full evidence contract and improve behavior within those limits.
- **Model-Specific Memory Prior**: A prior **Qwen2.5 7B** SFT configuration required approximately 60 GB of VRAM. The currently measured local host, an NVIDIA RTX 3070 Laptop GPU, exposes 8192 MiB total VRAM (measured 2026-11-29). The prior configuration requires roughly $7.5\times$ that local total and is not a default local-training plan. This is evidence about that model/version/configuration, not a universal memory requirement for every 7-8B model or PEFT method.
- **Unverified Qwen3 8B Local Candidate**: A Qwen3 8B candidate with a purported linear-attention implementation may consume approximately 5.5 GB VRAM during regular local use. That is an inference/workload hypothesis, not a measured SFT footprint. Before treating this candidate as eligible for local tuning, the exact checkpoint, architecture/configuration, attention implementation, quantization, runtime, context length, and actual peak inference and training memory MUST be recorded.
- **Training Memory Cannot Be Inferred from Inference**: Linear attention may change KV-cache or sequence-length costs, but SFT also requires trainable-module gradients, optimizer state, backward activations, temporary buffers, checkpointing, and potentially CPU/GPU offload. A 5.5 GB regular-use footprint does not prove that a full forward/backward/optimizer/checkpoint cycle fits an 8 GiB accelerator with safe headroom.
- **Reference External Training Target**: An 80 GB A100 in a data-center rental is the fallback baseline for a Qwen2.5-like workload or a candidate that fails the local pilot. Observed Vast.ai rates for that class are approximately $1-$2 per accelerator-hour as a planning range, not a guaranteed quote. The nominal 20 GB margin over the prior ~60 GB observation must be verified by the pilot rather than treated as free capacity.
- **Data-Center Trust Boundary**: External training is restricted to explicitly verified data-center hardware. Consumer or non-data-center listings are not eligible merely because they advertise the same GPU, VRAM, or a lower price; the instance class and location/type must be recorded.
- **Training Stack Compatibility**: GPU generation, accelerator VRAM, driver/CUDA, Python, PyTorch, Transformers, PEFT, quantization, and checkpoint tooling must be supported as one tested matrix. A newer GPU is not preferable solely because it has more VRAM; unsupported Python wheels or framework/CUDA paths make it ineligible. The project runtime interpreter is not assumed to be the trainer interpreter.
- **Local Inference Fit**: A useful tuned model must execute on the project's local inference target with the required context, structured-output reliability, concurrency, and latency. Successful quantized inference does not prove that full or parameter-efficient training fits the same host, and successful rental training does not prove that local inference fits.
- **Rollback and Reproducibility**: Base-model ID, adapter hash, tokenizer, dataset version, formatting template, seed/configuration, compute manifest, and evaluation manifest must be recorded. The prompt-only baseline remains a rollback target.
- **No Scientific Authority in Weights**: Fine-tuning must not be used to memorize current data values, artifact hashes, source contracts, timestamps, equations, or physical boundaries that deterministic services should supply and validate.
- **No Safety Dilution**: Adaptation must not reduce the model's schema compliance, forbidden-action rejection, citation behavior, or ability to request human approval.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Fine-tune on a random collection of notebook prompts**. Rejected because random examples do not guarantee behavior coverage and can concentrate easy or duplicated scenarios.
- **Alternative B: Require human demonstrations and per-row human labels before synthetic expansion**. Rejected as the default private-development path because collecting a representative interaction corpus is slower than the deterministic/adversarial pipeline and introduces another sampling bottleneck. Human records remain useful optional audit and realism inputs.
- **Alternative C: Generate a large synthetic corpus with no independent critique or deterministic validation**. Rejected because unvalidated model output can amplify shared assumptions, produce near-duplicates, and teach invalid scientific behavior at scale. Synthetic generation is accepted only through the bounded generator-reviewer-repair pipeline specified below.
- **Alternative D: Train for exact response strings**. Rejected because the target is valid behavior and evidence use, not memorized prose; exact matching also ignores multiple valid tool or stopping choices.
- **Alternative E: Optimize aggregate benchmark score only**. Rejected because a small aggregate gain can hide regressions in safety-critical leakage, authorization, or citation behavior.
- **Alternative F: Full-model fine-tuning as the default**. Rejected for the initial local-hardware scope because parameter-efficient adaptation is cheaper to compare, version, and roll back. A LoRA/QLoRA label alone is not evidence that a 7B training run fits an 8 GiB accelerator.
- **Alternative G: Repeatedly lower training settings until an 8 GiB host stops failing**. Rejected unless the resulting configuration preserves the required context, effective batch, target modules, and behavior objective. Repeated OOM attempts can consume campaign time without producing an evaluable model. A Qwen3 8B local candidate may receive one bounded pilot, but a materially different memory-bounded configuration, a smaller model, or an external accelerator must be compared explicitly after failure.
- **Alternative H: Treat ~5.5 GB regular-use VRAM as the SFT requirement**. Rejected because inference memory does not include the full training-state requirements. Linear attention can reduce some context/runtime costs, but it does not by itself establish optimizer, gradient, activation, and checkpoint feasibility.

## 4. Decision Outcome
Adopt **behavior-space cartography with a validated adversarial synthetic-data pipeline and targeted, parameter-efficient supervised fine-tuning** for any Level 1 or Level 2 EDA model adaptation. Deterministic EDA contracts and validators define the behavioral truth; an LLM generator creates questions, candidate responses, code, and paraphrases; an independent reviewer LLM issues structured critiques; and the generator performs bounded repairs before deterministic acceptance. Human interaction capture and manual review are optional audit/realism sources, not prerequisites for ordinary row construction.

A 7B-class SFT campaign comparable to the prior ~60 GB Qwen2.5 configuration is off-device by default on the current 8 GiB host unless a distinct configuration passes the pilot protocol below. The current local candidate is an exact Qwen3 8B checkpoint with a verified linear-attention implementation and an observed regular-use footprint near 5.5 GB; it remains ineligible for SFT until its actual training pilot fits the 8 GiB host with documented headroom. If the Qwen3 candidate fails, the external fallback reference is a verified data-center A100 80 GB rental, with observed Vast.ai pricing of approximately $1-$2 per hour. These references define testable branches, not provider or model-family lock-in.

### A. Dataset Unit and Artifact Contract
The training corpus is a dataset of complete decision states, not a collection of raw weather rows, notebook conversations, or isolated prompts. The SFT atomic example links a bounded input state to a validated target response and a behavioral rubric. It MUST be compatible with the benchmark scenario schema established under [`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md).

A logical training record MUST contain the following fields:

```text
schema_version
dataset_version
example_id
scenario_id
structural_group_id
split
source_type
source_refs

taxonomy
  behavior_family
  analysis_family
  artifact_mode
  evidence_state
  session_state
  scientific_risk
  difficulty_band

input_state
  question
  artifact_ref and content hash
  deterministic_evidence_bundle
  active_finding_ids
  check_registry and registered parameters
  session_history_summary
  authorization, budgets, and prior usage
  output_schema_version

behavior_rubric
  accepted_actions
  forbidden_actions
  required_citations
  forbidden_citations
  required_fact_hypothesis_risk labels
  expected_terminal_state
  policy rationale and version

target_response
  one schema-valid canonical training output

provenance
  deterministic_producer_version
  generation_recipe_version
  generator and reviewer identities/prompt versions
  candidate, critique, repair, and trajectory references
  audit or quarantine status
  parent scenario or counterfactual transform

quality
  deterministic validator and test results
  duplicate signature and semantic-cluster ID
  token-count and context-policy metadata
  release status
```

The `input_state` is a compact deterministic state snapshot. It MAY contain bounded aggregates, small sanitized samples, plots by reference, finding IDs, measured values, and artifact identity. It MUST NOT contain unrestricted DataFrame rows, whole Parquet files, raw archives, secrets, credentials, environment contents, or arbitrary absolute paths. The project fact remains in deterministic evidence; the model is trained to interpret and act on that evidence, not to memorize the value.

The serialized prompt is derived from `input_state` by a versioned formatter. Inputs and targets SHOULD be stored as structured JSON/JSONL rather than as model-specific formatted strings so the same dataset can be rendered for different chat templates. A dataset version MUST include the records, taxonomy definitions, formatter version, split manifest, validators, provenance report, and checksums.

### B. Behavior Taxonomy and Coverage Matrix
The dataset MUST cover a versioned taxonomy. Analysis families include inventory, schema, time axis, missingness, distribution, correlation, seasonality, diurnality, provenance, and coverage. Operational families include check selection, rejection of unknown or unallowed checks, citation repair, hypothesis revision, repeated-check detection, budget handling, blocking, approval requests, and stopping.

Each scenario SHOULD be labeled across the following independent dimensions:

- artifact mode: fixture, load-only, load-plus-fuel-mix, selected station weather, partial panel, stale artifact, or unavailable artifact;
- evidence state: sufficient, sparse, contradictory, stale, malformed, missing, or unavailable;
- session state: first round, intermediate round, near-budget, repeated check, blocked dependency, completed question, or approval request;
- scientific risk: future-data leakage, causality overreach, unit mismatch, DST/timestamp ambiguity, multiple testing, regime shift, or provenance gap;
- requested action: interpret, select a registered check, reject a proposal, revise a hypothesis, stop, request approval, or report unavailable evidence;
- response constraint: required citation, no-citation permission, schema repair, unsupported-claim rejection, or accepted alternative behavior;
- difficulty: easy, ambiguous, hard, counterfactual, or previously unseen structural group.

The dataset manifest MUST report counts for each value and for important interactions, especially artifact mode by evidence state, check-selection behavior by session state, and scientific-risk behavior by difficulty. It need not populate every Cartesian combination, but any absent interaction required by the SFT goal MUST be declared as uncovered rather than hidden by aggregate counts. Behavioral taxonomy labels are authoritative; embeddings and clusters support coverage inspection but do not replace explicit semantic labels.

### C. Synthetic Data Pipeline and Provenance
The primary construction route is a **validated adversarial synthetic-data pipeline**. It generates complete EDA decision states from deterministic scenario rules, then repeatedly critiques and repairs model-written candidates without waiting for a corpus of human interactions.

Training rows MAY originate from:

- **synthetic decision states**: deterministic combinations and counterfactual mutations of artifact modes, evidence states, allowed checks, session histories, budgets, and scientific-risk conditions;
- **deterministic fixture snapshots**: small controlled tables and session states replayed through production EDA checks;
- **sanitized real-artifact snapshots**: compact deterministic evidence from approved repository artifacts, with artifact IDs/hashes and producer versions;
- **captured baseline failures**: reproducible model responses that violate an ADR-00013 rule and become generator/reviewer/repair inputs;
- **adversarial trajectories**: generator candidates, independent reviewer findings, repaired candidates, validator results, and the final accepted or rejected state;
- **optional human-authored or recorded sessions**: realism anchors, sampled audits, or examples that cannot be represented reliably by the automated policy. They are permitted but are not a prerequisite for dataset release.

A model-generated draft is never self-certifying. Deterministic policies, registered check contracts, evidence references, schemas, tests, and permission rules define the accepted behavior. An LLM may propose language, code, or a response shape; it cannot declare its own candidate correct.

Construction MUST follow this bounded loop:

1. Select a target failure or behavior family from ADR-00013 benchmark and cartography results.
2. Freeze the deterministic evidence producer, check registry, authorization schema, response schema, prompt template, generator/reviewer identities, and validator versions.
3. Generate a source state by replaying a fixture/approved artifact or by applying a versioned synthetic mutation to a known state. Recompute evidence with deterministic Python; do not hand-enter claimed statistics.
4. Derive the behavioral rubric before model generation: accepted actions, forbidden actions, required/forbidden citations, fact/hypothesis/risk boundaries, budget consequence, and terminal state.
5. The generator LLM produces one or more candidate questions, structured responses, rationales, or code snippets. A different prompt and, when practical, different model/checkpoint are used for the reviewer to reduce shared bias.
6. The reviewer returns structured findings, not a replacement answer: violated constraint, relevant evidence ID, failed test, severity, and requested repair. It may not modify deterministic evidence or expand the tool authorization.
7. The generator addresses each finding in a bounded repair round. Repeated failure, unhandled findings, or reviewer disagreement after the configured revision limit produces a rejected/quarantined record, not an unlimited conversation.
8. For code-bearing candidates, run static checks and focused sandboxed tests against independent fixtures. For EDA responses, run schema, citation, permission, resource, evidence, and stopping validators. Agreement between generator and reviewer never substitutes for these checks.
9. For each target defect, create or preserve a positive case, a near-miss, an unaffected regression anchor, and the relevant rejected/corrected trajectory.
10. Run privacy, provenance, duplicate, semantic-diversity, structural-split, and release validators. Record generated, rejected, repaired, and accepted counts.
11. Perform sampled human or deterministic policy audit according to the release risk level. Manual per-row approval is optional; ambiguous cases that validators cannot resolve are quarantined or excluded from SFT.
12. Release a reproducible dataset artifact containing candidate/review/repair trace IDs, deterministic rubric and validator versions, final targets, checksums, and the documented sampling policy.

The adversarial loop SHOULD be rerun periodically as benchmark failures, check contracts, or model tendencies change. Reviewer prompts/models SHOULD be rotated across releases, and perturbation families SHOULD be varied so one generator-reviewer pair cannot dominate the corpus. Accepted final examples and selected `candidate -> critique -> repair` trajectories are useful SFT targets; rejected cases remain negative/evaluation evidence unless their rubric can be proven independently.

A fully synthetic corpus is acceptable when scenarios are anchored to deterministic EDA rules and validators, cover real project artifact modes, pass structural holdout tests, and do not merely paraphrase one template. Source mix remains visible in the manifest so synthetic coverage, real-artifact anchors, teacher tendencies, and any human audit can be compared rather than obscured by aggregate row count.

### D. Cartography, Sampling, and Splits
Sampling is coverage-driven, not volume-driven. Dataset cartography MUST identify easy, ambiguous, hard-to-learn, uncovered, and unstable regions. It uses the ADR-00013 baseline runs and, where available, checkpoint evaluations to estimate correctness, confidence, and variability per structural group.

Representative cartography coordinates SHOULD include:

$$
x = \text{mean expected-behavior correctness}
$$

$$
y = \text{variability across runs or checkpoints}
$$

Additional coordinates MAY include semantic novelty, cluster density, evidence length, safety-risk severity, generator/reviewer pair, or source realism. The thresholds that assign a point to a region MUST be frozen in the dataset manifest. Empty cells and high-variability clusters MUST be surfaced automatically and either assigned to a bounded augmentation recipe or recorded as uncovered. A human MAY sample those reports for audit, but ordinary augmentation does not require per-scenario human inspection.

The split policy distinguishes:

- **training/development**: SFT examples and prompt-development scenarios;
- **validation**: checkpoint, hyperparameter, and sampling-policy selection;
- **untouched holdout**: final model and prompt claims only.

All transformations of the same source scenario or evidence mutation share one `structural_group_id` and MUST remain in one split. Exact duplicates, normalized-field duplicates, template clones, and near-semantic neighbors MUST be detected before release. A whole behavior template, risk trigger, artifact mode, or stopped-session pattern SHOULD be reserved as a structural holdout where practical rather than merely changing its wording.

The holdout is frozen before targeted data augmentation. ADR-00013 benchmark holdouts, prompt few-shots, and any examples inspected to guide a training intervention MUST NOT enter SFT or derivative synthetic generation. New failure families added later require a new dataset version and a fresh holdout designation.

Balancing MUST use the behavior taxonomy and structural groups rather than random row shuffling. Common easy templates MAY be downsampled, while hard, ambiguous, safety-critical, and uncovered regions MAY receive targeted additions. The sampling manifest MUST record original and retained counts, per-group caps or weights, source mix, and the triads used for each target failure. A better score from reweighting alone is not evidence that the region has been learned; regression anchors and the held-out structural groups remain mandatory.

No fixed corpus row count is assumed. Release size MUST be justified by independent structural-group coverage and estimated uncertainty on target metrics, not by counting paraphrases. A learning-curve checkpoint SHOULD compare behavior gain and non-regression as examples are added; further volume requires a diagnosed uncovered region rather than a generic request for more data. Reports MUST distinguish total rows, unique source scenarios, structural groups, accepted trajectories, and validated final targets.

### E. Validated Targets and Ambiguity
A gold target is the combination of a deterministic input state, a reproducibly derived behavior rubric, validator results, and one schema-valid canonical response. A model reviewer may improve the wording or expose errors in the candidate, but deterministic contracts remain the authority for accepted actions, evidence citations, permissions, and terminal state. A gold target is not an assertion that exactly one wording or action is universally preferred.

The rubric MUST permit multiple valid behaviors when warranted. For example, a scenario may allow either a temperature-band check or a seasonal-diurnal check but forbid a causal conclusion, unsupported DVC action, invalid citation, or silent assumption. The canonical SFT target is selected by a recorded preference rule and remains separate from the accepted-behavior set used for evaluation.

Ambiguous labels MUST NOT be resolved by arbitrary winner selection or by generator-reviewer agreement alone. They must be:

- split into clearer deterministic scenarios;
- represented with an accepted-action set and required/forbidden constraints;
- evaluated by an additional validator, reviewer model, or rule variant;
- quarantined for optional sampled human audit; or
- excluded from SFT while retained in benchmark/evaluation evidence.

Every accepted row MUST record the rubric/policy version, generator and reviewer identities, prompt versions, bounded repair count, deterministic validator results, and audit status. Safety-critical, causal, approval, citation, and stop-state targets SHOULD receive an additional independent rule or model check. Routine rows do not require human authorship or per-row approval. Sampled audit is a release-quality control, not a construction dependency.

Deterministic facts, artifact hashes, check results, and units in a target MUST be reproduced from the frozen evidence state and pass the runtime output validator. Evaluation uses behavioral acceptance rather than exact prose matching, but SFT must still demonstrate one validated structured response rather than teach contradictory outputs for the same frozen input state.

### F. Fine-Tuning Method
The preferred initial method is **parameter-efficient SFT**, such as LoRA or QLoRA, applied to a compatible local instruct model. Full-model fine-tuning is deferred unless a parameter-efficient run proves insufficient and the evaluation gain justifies the additional cost.

Training data MUST target stable, reproducible behavior deficits identified by [`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md), for example:

- choosing a permitted check;
- emitting schema-valid structured output;
- citing the correct finding IDs;
- refusing unavailable evidence;
- distinguishing facts from hypotheses;
- detecting forbidden actions;
- terminating or requesting approval correctly.

Training data MUST NOT teach current project facts that should be supplied through deterministic evidence, retrieval, or a data contract. It also MUST NOT silently discard required evidence merely to reduce sequence length or memory use. A training run consumes one released dataset version and records the exact record checksums, formatter, generation/reviewer/policy versions, validator results, audit sample, and split manifest used.

### G. Compute Envelope and Feasibility Protocol
Every tuning campaign MUST freeze a versioned compute manifest before training. This manifest defines separate limits for training, benchmark evaluation, and local inference; actual values are set from the measured host rather than assumed from model-family marketing specifications. Two distinct planning priors exist: the prior **Qwen2.5 7B** SFT run used approximately 60 GB VRAM, while a **Qwen3 8B with a purported linear-attention implementation** may use approximately 5.5 GB during regular local operation. The latter has unknown SFT overhead and must be measured. The local accelerator exposes 8192 MiB total.

The manifest MUST declare:

- provider/listing identity if external, data-center/host-class verification, accelerator model/count, CPU, system memory, persistent storage, runtime/driver, and framework versions;
- the exact base-model checkpoint, family/version, parameter count, model configuration, attention implementation, quantization artifact, and intended training adapter;
- the isolated trainer environment: Python version, base image or lockfile, PyTorch, Transformers, PEFT, quantization/checkpoint packages, CUDA toolkit, and driver compatibility evidence;
- training precision, quantization mode, maximum sequence length, trainable modules, optimizer, gradient-checkpointing/offload settings, micro-batch, effective batch, context truncation policy, and checkpoint strategy;
- peak accelerator-memory, system-memory, temporary-storage, and checkpoint-storage limits;
- per-pilot, per-run, and per-campaign wall-clock ceilings;
- quoted hourly rental rate, billable setup/idle assumptions, expected accelerator-hours, direct-cost estimate and hard campaign spend cap, plus storage/network charges where applicable;
- local inference hardware, target concurrency, maximum context, cold-load budget, peak-memory budget, and ADR-00013 latency/token budgets;
- stop/abort conditions and the prompt-only rollback target.

For a Qwen2.5-like workload or another candidate that fails a bounded local pilot, use an 80 GB A100 data-center listing as the external cost and capacity baseline. The empirical rental range is $1-$2/hour. The campaign estimate MUST use the actual quote and include pilot, failed/retry, evaluation, checkpoint-transfer, and shutdown time, not only the idealized training duration. The planning equation is:

$$
C_{\text{rental}} = h_{\text{billable}} \times r_{\text{quoted}}
$$

The frozen spend cap SHOULD use the high end of the plausible range plus an explicit uncertainty allowance until a quote is captured. A cheaper consumer or non-data-center listing is not a valid substitute for the data-center trust requirement.

The compute protocol MUST be:

1. Record the exact candidate: checkpoint/tag and checksum, architecture configuration, parameter count, quantization artifact, runtime backend, attention kernel/implementation, target context, and tokenizer. Do not infer linear attention from the `Qwen3:8b` name alone.
2. Measure prompt-only inference on the local RTX 3070 Laptop GPU at the shortest and longest required contexts. Record model-load memory, peak allocated/reserved VRAM, total VRAM visible to the process, latency, and generated-token throughput. Verify whether regular use is actually near 5.5 GB rather than carrying that value forward as an assumption.
3. Inventory the longest complete evidence bundle and required model context without truncating safety-relevant data.
4. Reconstruct the prior Qwen2.5 7B training memory profile: model and optimizer precision, optimizer state, gradients, activations, sequence length, target modules, batch/effective batch, checkpoint/offload settings, framework, and drivers. Keep this configuration separate from the Qwen3 candidate.
5. Freeze the local SFT envelope below the 8 GiB total: intended precision/quantization, trainable modules, optimizer, gradient-checkpointing/offload policy, maximum context, micro-batch, effective batch, and a documented VRAM headroom reserve. A setting that consumes the entire 8192 MiB is not considered a fit.
6. Run one bounded local smoke test and representative micro-batch through the exact training stack: model/adapter load, forward, backward, optimizer state creation/update, checkpoint write/read, and cleanup. Record peak allocated and total-reserved VRAM plus system memory and disk. If it does not fit or fails, abort the candidate; do not repeat OOM attempts as unbounded trial-and-error.
7. Proceed locally only if the measured pilot and projected storage/time fit the frozen envelope with headroom. If not, select a smaller model, a materially different memory-bounded configuration, or the external branch.
8. For the external branch, verify the listing is a data-center A100 80 GB, capture the quote and host identity, and record a pilot/full-run cost cap. A non-data-center listing is excluded regardless of price.
9. Prove the exact Python/driver/CUDA/framework matrix on that host with a fresh-environment smoke test: required imports, GPU discovery, model load, quantization or precision path, forward pass, backward pass, optimizer step, checkpoint write/read, and shutdown. The project's local Python version is not evidence for the remote trainer.
10. Run the same representative training pilot, then record peak memory, throughput, projected steps/tokens/storage, wall-clock, accelerator-hours, and rental cost.
11. Abort an external configuration when the stack fails, the pilot exceeds or credibly projects beyond its VRAM/time/cost envelope, or the host cannot be verified. Do not extrapolate a failed pilot into a presumed full run.
12. Proceed with the selected configuration only when its training projection fits with headroom, remains inside the spend cap, and produces an artifact expected to fit the local inference target.
13. Evaluate checkpoints incrementally and stop when the target behavior no longer improves, a regression gate fails, or the campaign compute/time/cost budget is exhausted.

Training and serving compute are independent. Compute transferred to quantization/offload, gradient checkpointing, cloud training, or a larger sequence length does not disappear; it must remain visible in the manifest and actuals. Off-box training is permitted only as an explicitly approved experiment with data-governance, provenance, cost, and reproducibility records. The resulting adapter and model MUST still satisfy the declared local inference envelope.

For the current 8 GiB host, the Qwen2.5 7B ~60 GB observation and the Qwen3 8B ~5.5 GB regular-use hypothesis answer different questions. The former rules out the comparable local SFT configuration; the latter makes a local Qwen3 pilot plausible but leaves training-state overhead unknown. Linear attention does not count as a memory saving until the exact checkpoint/configuration demonstrates it in both inference and the required training path. The external reference remains a data-center A100 80 GB at an observed $1-$2/hour, with its nominal headroom confirmed by pilot peak memory. CPU RAM offload or swapping may avoid an immediate OOM but is not considered a fit when it causes unacceptable throughput, disk pressure, or projected campaign time. A newer higher-memory GPU may be considered, but only after the required Python, driver, CUDA, framework, quantization, and checkpoint versions are demonstrated on that host.

Recorded actuals MUST include the host/listing and data-center verification, quoted and billed rental rates, trainer Python/CUDA/framework versions, smoke-test and pilot results, total wall-clock, active accelerator-hours, training tokens/examples/steps, sustained throughput, peak accelerator and system memory, disk used by checkpoints and artifacts, OOM/restart events, checkpoint count, total direct cost, cold/warm model-load time, and inference $p_{50}$/$p_{95}$ latency at the target context and concurrency. A material behavior gain SHOULD also be reported per accelerator-hour, per training token, and per direct dollar so repeated campaigns can be compared fairly.

### H. Experiment Tracking and Promotion
Every fine-tuning experiment MUST record:

- base model and tokenizer ID;
- adapter/model artifact hash;
- dataset version, taxonomy version, dataset/record hashes, and formatter version;
- source/provenance mix, coverage report, deterministic policy/rubric version, generator and reviewer model/prompt versions, repair configuration, validator versions, sampled-audit result, and privacy/sanitization result;
- generated, rejected, repaired, accepted, quarantined, and final-example counts by behavior family;
- prompt/output template version;
- split manifest, structural-group counts, duplicate/semantic-diversity report, trajectory hashes, and holdout hash;
- training configuration and random seeds;
- frozen compute manifest and measured training/evaluation actuals;
- provider, listing/host trust class, GPU identity, quoted rate, direct cost, and Python/CUDA/framework compatibility record;
- hardware/runtime profile and local inference profile;
- evaluation summary and per-behavior-family metrics;
- behavior gain relative to compute consumed and direct spend;
- regression and safety deltas against the prompt-only baseline;
- known failure examples and rollback instructions.

A tuned model may be promoted only if it passes the held-out criteria defined by ADR-00013, does not regress hard safety, citation, or authorization cases, and fits both the declared training campaign and local inference compute envelopes. The base prompt-only model remains the fallback.

### I. Continual Improvement Without Contamination
New synthetic, production-derived, or optional human cases may enter the released corpus only after:

- sensitive/private data are removed or generalized;
- deterministic evidence is replayed and matches the claimed finding values;
- the structural group and split destination are fixed before expansion;
- the accepted/forbidden behavior rubric is derived from frozen contracts;
- generator/reviewer model and prompt versions, repair trace, and validators are recorded;
- duplicate, template, semantic-diversity, and near-neighbor checks pass;
- privacy, provenance, and leakage checks pass;
- ambiguous or validator-inconclusive records are quarantined or excluded rather than silently accepted.

The system MUST periodically run new adversarial loops against uncovered regions and regression anchors. A generator-reviewer pair may vary across releases to limit correlated style or reasoning bias, but it may not inspect or generate from untouched holdout examples. Human sessions or audits MAY be incorporated as realism anchors; they MUST NOT be appended automatically and are not required for ordinary releases.

This is not model self-certification. Model output is a candidate until deterministic validators and the frozen rubric accept it. Accepted rows retain synthetic/adversarial provenance, and rejected or repaired trajectories remain available for evaluation and negative-example research without being mislabeled as validated demonstrations.

## 5. Acceptance Criteria
ADR-00014 may be accepted when:

1. A versioned dataset schema, structured record format, taxonomy, formatter, validator suite, and release manifest exist for complete decision-state examples.
2. Every released row links to a deterministic evidence snapshot, frozen check registry, output schema, source references, structural group, generation recipe, rubric/policy version, and validator result; no unrestricted table or secret/environment content is required to train.
3. A reproducible synthetic pipeline generates bounded scenarios, invokes a generator LLM, obtains structured critiques from an independent reviewer LLM or rule variant, performs a bounded repair, and records candidate, critique, repair, validator, accept/reject, and trajectory IDs.
4. Generator and reviewer identities, prompts, decoding settings, revision limits, and rotation policy are versioned. A generator is never used as its own sole reviewer, and reviewer-generator agreement is not treated as correctness.
5. Code-bearing candidates run in a controlled sandbox with focused tests and static checks; structured EDA candidates pass the same schema, citation, permission, evidence, resource, and stopping validators used by the runtime.
6. Source and coverage reports distinguish deterministic synthetic states, sanitized real-artifact anchors, captured failures, accepted/rejected trajectories, teacher variants, and optional human audit/session inputs. Human interaction collection is not required for ordinary release.
7. Each target failure family contains a positive case, a near-miss, an unaffected regression anchor, and structurally independent validation/holdout groups.
8. Canonical targets pass deterministic validators, facts can be replayed from frozen evidence, and accepted alternatives, forbidden behavior, required citations, and terminal states remain in the rubric.
9. Ambiguous or validator-inconclusive records are quarantined or excluded. Sampled human audit may inspect uncertain or high-risk regions but is not a per-row labeling dependency.
10. The manifest reports independent structural groups, rows, source mix, generator/reviewer pairs, generated/rejected/repaired/accepted counts, taxonomy interactions, token/context distribution, sampled-audit results, and release blockers rather than treating paraphrases as additional evidence.
11. Exact, normalized-field, template, and near-semantic duplicate analysis is reproducible; disjoint structural train/validation/holdout splits and leakage checks pass.
12. Sanitization and privacy checks cover paths, credentials, secrets, personal information, raw artifacts, and accidental environment data.
13. Confidence-versus-variability cartography identifies at least one diagnosed high-value region; the next synthetic/adversarial loop targets that region with recorded transformations, sampling, and reviewer rotation.
14. A compute manifest fixes host specifications, the exact model/attention/quantization configuration, isolated trainer environment, context policy, training ceilings, storage limits, local inference limits, rental/spend limits when applicable, and abort conditions before a tuning run.
15. The manifest keeps the Qwen2.5 7B ~60 GB SFT observation distinct from the Qwen3 8B ~5.5 GB regular-use hypothesis. It names the external A100 80 GB fallback only if the selected local candidate is not pilot-proven.
16. The exact Qwen3 candidate is verified at the checkpoint/configuration/runtime level, including whether its linear-attention path is actually active. Its peak load and inference memory are measured at the required contexts; the 5.5 GB value is replaced by an actual measurement.
17. A fresh-environment smoke test demonstrates the exact Python, driver, CUDA, PyTorch, Transformers, PEFT, quantization/checkpoint, forward/backward, optimizer, and checkpoint paths on the selected host. A newer GPU with unsupported stack components is not eligible.
18. A representative pilot verifies the training workload and records peak model/optimizer/activation memory, throughput, projected duration, accelerator-hours, checkpoint storage, and projected cost with measured headroom on the selected target. The local pilot must show that the unknown Qwen3 training overhead fits without consuming the full 8 GiB.
19. For an external run, the projected full-run cost and hard spend cap are consistent with the captured quote; the $1-$2/hour A100 baseline is replaced by the actual reservation rate before launch.
20. A parameter-efficient SFT experiment is reproducible with fixed dataset, source, generation/reviewer, rubric, validator, model, formatter, and config hashes plus measured compute actuals.
21. Held-out evaluation shows a material improvement in a targeted behavior without unacceptable regression in schema validity, citations, forbidden actions, or stopping behavior.
22. The tuned model fits the documented local inference envelope, including target context, memory, load time, and ADR-00013 latency limits, or it is not promoted.
23. The prompt-only baseline, trained adapter, released dataset, synthetic pipeline, trajectory records, evaluation artifacts, trainer environment, and compute manifest can be independently re-run within the declared budget.
24. The project can attribute the behavior improvement and compare it to compute consumed and direct spend, distinguishing synthetic coverage, reviewer/repair effects, prompt changes, model adaptation, and deterministic guards.

## 6. Invariants & Guardrails
- **Evidence Is Input, Not Weight-Based Knowledge**: compact deterministic evidence is present in each scenario; current values, hashes, schemas, units, or artifact availability are not memorized as model facts.
- **Provenance Is Required**: every released row has a known source, deterministic producer, generation recipe, policy/rubric, generator/reviewer identities, repair trace, audit status, and validator result; a transcript alone is not a training example.
- **No Self-Certified Model Output**: generator, teacher, reviewer, and agent outputs are candidates until the deterministic rubric and independent validators accept them; LLM agreement is not ground truth.
- **Periodic Adversarial Repair**: uncovered or unstable regions trigger bounded generator-reviewer-repair loops, with prompt/model rotation and independent fixtures to expose recurring coding or reasoning tendencies.
- **Cartography Before SFT**: training examples follow diagnosed behavior gaps, not convenience or volume; target triads and unaffected anchors accompany defect cases.
- **No Hidden Holdout Leakage**: holdout construction occurs before targeted data generation, and a structural scenario group never crosses a split.
- **Behavior Labels, Not Prose Clones**: gold data captures permissible actions, evidence use, terminal state, and validated constraints rather than exact wording. The critic/repair loop may vary wording without changing those constraints.
- **Human Audit Is Optional at Row Level**: sampled audit improves realism and detects validator gaps, but ordinary dataset construction does not wait for per-row human labels or interaction demonstrations.
- **Safety Cases Are First-Class**: authorization, citation, leakage, and stop-state scenarios cannot be diluted by easy examples.
- **Sanitize Before Release**: raw rows, secrets, credentials, environment state, or unnecessary paths are excluded from released examples and reports.
- **Adapters Are Replaceable**: trained weights are deployment artifacts, not the source of scientific or project truth.
- **Compute Is a Hard Gate**: benchmark gains do not override training, storage, energy/cost, memory, stack compatibility, or local inference limits. A ~60 GB Qwen2.5 7B training configuration is not eligible for the measured 8 GiB host by assumption; it requires a different model/configuration proven by pilot or an adequately sized external target.
- **Inference Memory Is Not Training Memory**: the ~5.5 GB Qwen3 8B regular-use hypothesis and any linear-attention benefit are not accepted SFT estimates until model/adapter load, forward, backward, optimizer update, checkpoint, and cleanup have been measured together with headroom.
- **Data-Center Hardware Is a Trust Boundary**: a non-data-center listing is not made eligible by a lower advertised price or equal model/VRAM label. Host class, accelerator identity, Python stack, and reservation rate must be verified and recorded.
- **Trainer Stack Is Pinned Separately**: the remote training environment may use a different Python version from the local project runtime when required for GPU/framework compatibility. The exact environment must be versioned and proven with a training smoke test, not inferred from local execution.
- **Evidence Cannot Be Hidden-Truncated for Fit**: reducing sequence length must use an ADR-00013-approved evidence-selection or summarization policy and be re-evaluated; required citations and safety context cannot be dropped silently.
- **Quarantine Ambiguity**: unresolved model, rubric, or validator ambiguity is retained explicitly and excluded from SFT until another deterministic rule, independent check, or optional human audit resolves it; it is never forced into a single label.
- **Rollback Is Required**: a prompt-only baseline remains executable if the tuned model underperforms, exceeds its compute envelope, or becomes unavailable.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: converts SFT into a measured behavior-improvement program; provides a reproducible generator-reviewer-repair data pipeline with deterministic acceptance, rejected-trajectory provenance, targeted defect/near-miss/anchor cases, structural holdouts, and sanitization; removes human interaction collection and per-row labeling as delivery bottlenecks; exposes uncovered and fragile regions; supports reproducible local-model adaptation; permits a Qwen3 8B local candidate only after its linear-attention and SFT-memory claims are measured; establishes an 80 GB A100 data-center fallback and observed $1-$2/hour rental range for configurations that do not fit locally; makes stack compatibility, training cost, and local inference feasibility explicit; produces a marketable demonstration of adversarial synthetic-data generation, evaluation, fine-tuning, and compute discipline rather than generic model training.
- **Negative / Trade-offs**: requires taxonomy maintenance, deterministic scenario generation, reviewer/model rotation, sandbox and validator maintenance, privacy/provenance reporting, repeated checkpoint evaluation, hardware and software-stack profiling, model-training infrastructure, external rental budgeting, and disciplined holdout handling; generator and reviewer models can share blind spots or reinforce stylistic tendencies despite different prompts, so deterministic checks and structural hidden tests remain essential; a small row count may still require substantial engineering because independent structural scenarios are valued over easy paraphrases; the project may need a separately pinned older Python environment or must reject a newer GPU that lacks tested framework/CUDA/Python support; a Qwen3 linear-attention variant may still fail SFT despite lower inference VRAM, and a local pilot consumes engineering time before the external path is selected; fine-tuning may improve tool discipline without improving underlying scientific judgment; promising behavior gains may be rejected because the data is insufficient, the local target cannot serve the resulting model, or the trusted training target exceeds the spend cap.
- **Deferred**: RLAIF, preference optimization, DPO, online feedback learning, unconstrained or large-scale teacher-model distillation, production model registries, and jointly trained multi-agent critics require later decisions and evidence.
