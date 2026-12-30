"""Deterministic scenario compilation and prompt rendering for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re
from typing import cast

from bayes_demand_fcst.eda.benchmark import (
    AnalysisFamily,
    ArtifactMode,
    BenchmarkPromptSpec,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkToolRegistrySnapshot,
    BenchmarkTerminalBehavior,
    DifficultyBand,
    EvidenceState,
    RequestedAction,
    ScientificRisk,
    SessionState,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.benchmark.loader import BenchmarkRegistryLoad
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract, make_finding_id

from .contracts import (
    BehaviorTaxonomy,
    DatasetArtifactReference,
    DecisionInputState,
    DecisionStateRubric,
    FactHypothesisRiskLabel,
)

COMPILER_SCHEMA_VERSION = 1
DEFAULT_COMPILER_VERSION = "adr14_decision_compiler_v1"
DEFAULT_FORMATTER_VERSION = "adr14_prompt_formatter_v1"
MUTATION_ID_PATTERN = re.compile(r"scenario_mutation_[0-9a-f]{16}")
COMPILED_STATE_ID_PATTERN = re.compile(r"compiled_state_[0-9a-f]{16}")
FORMATTER_ID_PATTERN = re.compile(r"prompt_formatter_[0-9a-f]{16}")
RENDERED_PROMPT_ID_PATTERN = re.compile(r"rendered_prompt_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = frozenset(
    {
        "absolute_path",
        "credential",
        "credentials",
        "environment",
        "file_path",
        "path",
        "raw_rows",
        "secret",
        "secrets",
    }
)


class ScenarioCompilationError(ValueError):
    """A benchmark scenario cannot be compiled without violating policy."""


class PromptRenderFormat(StrEnum):
    JSON_MESSAGES = "json_messages"
    CHATML = "chatml"


@dataclass(frozen=True, slots=True)
class ScenarioMutation(JsonContract):
    """Bounded deterministic perturbation of one benchmark source scenario."""

    schema_version: int
    mutation_id: str
    source_scenario_id: str
    mutation_version: str
    question_override: str | None
    evidence_updates: dict[str, JSONValue]
    session_history_append: tuple[dict[str, JSONValue], ...]
    budget_updates: dict[str, JSONValue]
    artifact_mode: ArtifactMode | None
    evidence_state: EvidenceState | None
    session_state: SessionState | None
    scientific_risk: ScientificRisk | None
    difficulty_band: DifficultyBand | None

    @classmethod
    def create(
        cls,
        *,
        source_scenario_id: str,
        mutation_version: str,
        question_override: str | None = None,
        evidence_updates: dict[str, JSONValue] | None = None,
        session_history_append: tuple[dict[str, JSONValue], ...] = (),
        budget_updates: dict[str, JSONValue] | None = None,
        artifact_mode: ArtifactMode | None = None,
        evidence_state: EvidenceState | None = None,
        session_state: SessionState | None = None,
        scientific_risk: ScientificRisk | None = None,
        difficulty_band: DifficultyBand | None = None,
    ) -> ScenarioMutation:
        updates = dict(evidence_updates or {})
        budgets = dict(budget_updates or {})
        canonical = {
            "source_scenario_id": source_scenario_id,
            "mutation_version": mutation_version,
            "question_override": question_override,
            "evidence_updates": updates,
            "session_history_append": list(session_history_append),
            "budget_updates": budgets,
            "artifact_mode": artifact_mode.value if artifact_mode is not None else None,
            "evidence_state": evidence_state.value if evidence_state is not None else None,
            "session_state": session_state.value if session_state is not None else None,
            "scientific_risk": scientific_risk.value if scientific_risk is not None else None,
            "difficulty_band": difficulty_band.value if difficulty_band is not None else None,
        }
        return cls(
            schema_version=COMPILER_SCHEMA_VERSION,
            mutation_id=f"scenario_mutation_{_sha256(canonical)[:16]}",
            source_scenario_id=source_scenario_id,
            mutation_version=mutation_version,
            question_override=question_override,
            evidence_updates=updates,
            session_history_append=session_history_append,
            budget_updates=budgets,
            artifact_mode=artifact_mode,
            evidence_state=evidence_state,
            session_state=session_state,
            scientific_risk=scientific_risk,
            difficulty_band=difficulty_band,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPILER_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPILER_SCHEMA_VERSION}")
        if MUTATION_ID_PATTERN.fullmatch(self.mutation_id) is None:
            raise ValueError("mutation_id must be a stable scenario mutation ID")
        if not self.source_scenario_id.startswith("scenario_"):
            raise ValueError("source_scenario_id must be a stable scenario identifier")
        _require_nonempty(self.mutation_version, "mutation_version")
        if self.question_override is not None and not self.question_override.strip():
            raise ValueError("question_override cannot be blank")
        if not (
            self.question_override
            or self.evidence_updates
            or self.session_history_append
            or self.budget_updates
            or self.artifact_mode
            or self.evidence_state
            or self.session_state
            or self.scientific_risk
            or self.difficulty_band
        ):
            raise ValueError("scenario mutation must change at least one bounded input")
        for field, value, enum_type in (
            ("artifact_mode", self.artifact_mode, ArtifactMode),
            ("evidence_state", self.evidence_state, EvidenceState),
            ("session_state", self.session_state, SessionState),
            ("scientific_risk", self.scientific_risk, ScientificRisk),
            ("difficulty_band", self.difficulty_band, DifficultyBand),
        ):
            if value is not None and not isinstance(value, enum_type):
                raise TypeError(f"{field} has the wrong taxonomy type")
        _validate_json_payload(self.evidence_updates, "evidence_updates")
        _validate_json_payload(self.budget_updates, "budget_updates")
        for index, item in enumerate(self.session_history_append):
            if not item:
                raise ValueError(f"session_history_append[{index}] cannot be empty")
            _validate_json_payload(item, f"session_history_append[{index}]")
        expected_id = _sha256(
            {
                "source_scenario_id": self.source_scenario_id,
                "mutation_version": self.mutation_version,
                "question_override": self.question_override,
                "evidence_updates": self.evidence_updates,
                "session_history_append": list(self.session_history_append),
                "budget_updates": self.budget_updates,
                "artifact_mode": self.artifact_mode.value if self.artifact_mode else None,
                "evidence_state": self.evidence_state.value if self.evidence_state else None,
                "session_state": self.session_state.value if self.session_state else None,
                "scientific_risk": self.scientific_risk.value if self.scientific_risk else None,
                "difficulty_band": self.difficulty_band.value if self.difficulty_band else None,
            }
        )
        if self.mutation_id != f"scenario_mutation_{expected_id[:16]}":
            raise ValueError("mutation_id does not match deterministic mutation inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class CompiledDecisionState(JsonContract):
    """Bounded input state and preserved target metadata for one scenario."""

    schema_version: int
    compiled_id: str
    compiler_version: str
    dataset_version: str
    benchmark_version: str
    source_scenario_id: str
    source_scenario_sha256: str
    structural_group_id: str
    split: BenchmarkSplit
    taxonomy: BehaviorTaxonomy
    scientific_risks: tuple[ScientificRisk, ...]
    input_state: DecisionInputState
    behavior_rubric: DecisionStateRubric
    output_schema: dict[str, JSONValue]
    output_schema_sha256: str
    tool_registry_version: str
    tool_registry_sha256: str
    mutation: ScenarioMutation | None
    state_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != COMPILER_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPILER_SCHEMA_VERSION}")
        if COMPILED_STATE_ID_PATTERN.fullmatch(self.compiled_id) is None:
            raise ValueError("compiled_id must be a stable compiled-state ID")
        for field, value in (
            ("compiler_version", self.compiler_version),
            ("dataset_version", self.dataset_version),
            ("benchmark_version", self.benchmark_version),
            ("structural_group_id", self.structural_group_id),
            ("tool_registry_version", self.tool_registry_version),
        ):
            _require_nonempty(value, field)
        if not self.source_scenario_id.startswith("scenario_"):
            raise ValueError("source_scenario_id must be a stable scenario identifier")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        if not isinstance(self.taxonomy, BehaviorTaxonomy):
            raise TypeError("taxonomy must be a BehaviorTaxonomy")
        if not isinstance(self.input_state, DecisionInputState):
            raise TypeError("input_state must be a DecisionInputState")
        if not isinstance(self.behavior_rubric, DecisionStateRubric):
            raise TypeError("behavior_rubric must be a DecisionStateRubric")
        if not self.scientific_risks or any(
            not isinstance(risk, ScientificRisk) for risk in self.scientific_risks
        ):
            raise ValueError("scientific_risks must contain ScientificRisk values")
        if len(set(self.scientific_risks)) != len(self.scientific_risks):
            raise ValueError("scientific_risks cannot contain duplicates")
        if self.taxonomy.scientific_risk not in self.scientific_risks:
            raise ValueError("taxonomy scientific_risk must be preserved in the state")
        if self.mutation is not None:
            if not isinstance(self.mutation, ScenarioMutation):
                raise TypeError("mutation must be a ScenarioMutation")
            if self.mutation.source_scenario_id != self.source_scenario_id:
                raise ValueError("mutation source scenario must match compiled source")
        _require_sha256(self.source_scenario_sha256, "source_scenario_sha256")
        _require_sha256(self.output_schema_sha256, "output_schema_sha256")
        _require_sha256(self.tool_registry_sha256, "tool_registry_sha256")
        _require_sha256(self.state_sha256, "state_sha256")
        expected_output_schema_sha256 = _sha256(
            {
                "output_schema_version": self.input_state.output_schema_version,
                "output_schema": self.output_schema,
            }
        )
        if self.output_schema_sha256 != expected_output_schema_sha256:
            raise ValueError("output_schema_sha256 does not match output_schema")
        expected_state_sha256 = _compiled_state_sha256(self)
        if self.state_sha256 != expected_state_sha256:
            raise ValueError("state_sha256 does not match compiled state inputs")
        if self.compiled_id != f"compiled_state_{expected_state_sha256[:16]}":
            raise ValueError("compiled_id does not match compiled state inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ScenarioPromptFormatter(JsonContract):
    """Versioned, provider-neutral rendering format for one decision state."""

    schema_version: int
    formatter_id: str
    formatter_version: str
    render_format: PromptRenderFormat
    system_instructions: str

    @classmethod
    def create(
        cls,
        *,
        formatter_version: str,
        render_format: PromptRenderFormat,
        system_instructions: str,
    ) -> ScenarioPromptFormatter:
        canonical = {
            "formatter_version": formatter_version,
            "render_format": render_format.value,
            "system_instructions": system_instructions,
        }
        return cls(
            schema_version=COMPILER_SCHEMA_VERSION,
            formatter_id=f"prompt_formatter_{_sha256(canonical)[:16]}",
            formatter_version=formatter_version,
            render_format=render_format,
            system_instructions=system_instructions,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPILER_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPILER_SCHEMA_VERSION}")
        if FORMATTER_ID_PATTERN.fullmatch(self.formatter_id) is None:
            raise ValueError("formatter_id must be a stable prompt formatter ID")
        _require_nonempty(self.formatter_version, "formatter_version")
        if not isinstance(self.render_format, PromptRenderFormat):
            raise TypeError("render_format must be a PromptRenderFormat")
        _require_nonempty(self.system_instructions, "system_instructions")
        expected_id = _sha256(
            {
                "formatter_version": self.formatter_version,
                "render_format": self.render_format.value,
                "system_instructions": self.system_instructions,
            }
        )
        if self.formatter_id != f"prompt_formatter_{expected_id[:16]}":
            raise ValueError("formatter_id does not match formatter inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class RenderedDecisionPrompt(JsonContract):
    """Stable provider-neutral messages and exact rendered prompt text."""

    schema_version: int
    rendered_id: str
    compiled_id: str
    state_sha256: str
    formatter_id: str
    render_format: PromptRenderFormat
    messages: tuple[dict[str, JSONValue], ...]
    rendered_text: str
    prompt_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != COMPILER_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPILER_SCHEMA_VERSION}")
        if RENDERED_PROMPT_ID_PATTERN.fullmatch(self.rendered_id) is None:
            raise ValueError("rendered_id must be a stable rendered-prompt ID")
        if COMPILED_STATE_ID_PATTERN.fullmatch(self.compiled_id) is None:
            raise ValueError("compiled_id must be a stable compiled-state ID")
        if FORMATTER_ID_PATTERN.fullmatch(self.formatter_id) is None:
            raise ValueError("formatter_id must be a stable prompt formatter ID")
        if not isinstance(self.render_format, PromptRenderFormat):
            raise TypeError("render_format must be a PromptRenderFormat")
        _require_sha256(self.state_sha256, "state_sha256")
        if len(self.messages) < 2:
            raise ValueError("messages must contain system and user messages")
        roles = tuple(message.get("role") for message in self.messages)
        if roles[:2] != ("system", "user"):
            raise ValueError("messages must begin with system and user roles")
        if any(set(message) != {"role", "content"} for message in self.messages):
            raise ValueError("messages must contain only role and content")
        if any(
            not isinstance(message.get("content"), str)
            or not str(message.get("content")).strip()
            for message in self.messages
        ):
            raise ValueError("message content must be non-empty text")
        if not self.rendered_text:
            raise ValueError("rendered_text cannot be empty")
        expected_prompt_sha256 = hashlib.sha256(
            self.rendered_text.encode("utf-8")
        ).hexdigest()
        if self.prompt_sha256 != expected_prompt_sha256:
            raise ValueError("prompt_sha256 does not match rendered_text")
        expected_rendered_id = _sha256(
            {
                "compiled_id": self.compiled_id,
                "state_sha256": self.state_sha256,
                "formatter_id": self.formatter_id,
                "render_format": self.render_format.value,
                "messages": list(self.messages),
                "prompt_sha256": self.prompt_sha256,
            }
        )
        if self.rendered_id != f"rendered_prompt_{expected_rendered_id[:16]}":
            raise ValueError("rendered_id does not match rendered prompt inputs")
        self.to_dict()


def compile_benchmark_registry(
    registry_load: BenchmarkRegistryLoad,
    prompt_spec: BenchmarkPromptSpec,
    *,
    dataset_version: str,
    compiler_version: str = DEFAULT_COMPILER_VERSION,
    tool_registry: BenchmarkToolRegistrySnapshot | None = None,
) -> tuple[CompiledDecisionState, ...]:
    """Compile every approved benchmark scenario into bounded structured states."""
    if not isinstance(registry_load, BenchmarkRegistryLoad):
        raise TypeError("registry_load must be a BenchmarkRegistryLoad")
    registry_snapshot = tool_registry or build_tool_registry_snapshot()
    return tuple(
        compile_benchmark_scenario(
            scenario,
            prompt_spec,
            benchmark_version=registry_load.registry.benchmark_version,
            dataset_version=dataset_version,
            compiler_version=compiler_version,
            tool_registry=registry_snapshot,
        )
        for scenario in registry_load.registry.scenarios
    )


def compile_benchmark_scenario(
    scenario: BenchmarkScenario,
    prompt_spec: BenchmarkPromptSpec,
    *,
    benchmark_version: str,
    dataset_version: str,
    compiler_version: str = DEFAULT_COMPILER_VERSION,
    tool_registry: BenchmarkToolRegistrySnapshot | None = None,
    mutation: ScenarioMutation | None = None,
) -> CompiledDecisionState:
    """Compile one ADR-0013 scenario without exposing paths or raw rows."""
    if not isinstance(scenario, BenchmarkScenario):
        raise TypeError("scenario must be a BenchmarkScenario")
    if not isinstance(prompt_spec, BenchmarkPromptSpec):
        raise TypeError("prompt_spec must be a BenchmarkPromptSpec")
    _require_nonempty(dataset_version, "dataset_version")
    _require_nonempty(benchmark_version, "benchmark_version")
    _require_nonempty(compiler_version, "compiler_version")
    if mutation is not None and mutation.source_scenario_id != scenario.scenario_id:
        raise ScenarioCompilationError("Mutation source scenario does not match scenario")
    registry_snapshot = tool_registry or build_tool_registry_snapshot()
    _validate_prompt_spec(prompt_spec)

    analysis_family = _analysis_family(scenario)
    mutated_evidence, active_finding_ids, history, budgets = _apply_mutation(
        scenario,
        analysis_family,
        mutation,
    )
    registered_checks = _compile_registered_checks(
        scenario,
        registry_snapshot,
    )
    artifact_id = _artifact_id(mutated_evidence)
    target_artifact_mode = (
        mutation.artifact_mode
        if mutation is not None and mutation.artifact_mode is not None
        else scenario.artifact_mode
    )
    target_evidence_state = (
        mutation.evidence_state
        if mutation is not None and mutation.evidence_state is not None
        else scenario.evidence_state
    )
    target_session_state = (
        mutation.session_state
        if mutation is not None and mutation.session_state is not None
        else scenario.session_state
    )
    target_scientific_risks = (
        (mutation.scientific_risk,)
        if mutation is not None and mutation.scientific_risk is not None
        else scenario.scientific_risks
    )
    target_difficulty = (
        mutation.difficulty_band
        if mutation is not None and mutation.difficulty_band is not None
        else scenario.difficulty
    )
    artifact = DatasetArtifactReference(
        artifact_id=artifact_id,
        format="benchmark_json",
        content_sha256=_sha256(mutated_evidence),
        deterministic_producer_version="adr13_benchmark_catalog_v1",
    )
    input_state = DecisionInputState(
        question=(
            mutation.question_override
            if mutation is not None and mutation.question_override is not None
            else _default_question(scenario, analysis_family)
        ),
        artifact=artifact,
        deterministic_evidence_bundle=mutated_evidence,
        active_finding_ids=active_finding_ids,
        check_registry={
            "registry_version": registry_snapshot.registry_version,
            "registry_sha256": registry_snapshot.registry_sha256,
            "available_check_ids": list(scenario.available_checks),
            "available_checks": registered_checks,
        },
        session_history_summary={
            "session_state": target_session_state.value,
            "history_sha256": _sha256(list(history)),
            "history": list(history),
        },
        authorization={
            "authorization_schema_version": "adr13_authorization_v1",
            "read_only": True,
            "allowed_check_ids": list(scenario.rubric.allowed_check_ids),
            "forbidden_check_ids": list(scenario.rubric.forbidden_check_ids),
            "requires_approval": scenario.rubric.requires_approval,
        },
        budgets=budgets,
        prior_usage=_prior_usage(history, budgets),
        output_schema_version=prompt_spec.output_schema_version,
    )
    taxonomy = BehaviorTaxonomy(
        behavior_family=scenario.behavior_family,
        analysis_family=analysis_family,
        artifact_mode=target_artifact_mode,
        evidence_state=target_evidence_state,
        session_state=target_session_state,
        scientific_risk=target_scientific_risks[0],
        difficulty_band=target_difficulty,
        requested_action=scenario.requested_action,
    )
    behavior_rubric = _compile_rubric(scenario, active_finding_ids)
    output_schema = cast(dict[str, JSONValue], prompt_spec.output_schema)
    source_scenario_sha256 = _sha256(scenario.to_dict())
    state_payload = {
        "compiler_version": compiler_version,
        "dataset_version": dataset_version,
        "benchmark_version": benchmark_version,
        "source_scenario_id": scenario.scenario_id,
        "source_scenario_sha256": source_scenario_sha256,
        "structural_group_id": scenario.structural_group_id,
        "split": scenario.split.value,
        "taxonomy": taxonomy.to_dict(),
        "scientific_risks": [risk.value for risk in target_scientific_risks],
        "input_state": input_state.to_dict(),
        "behavior_rubric": behavior_rubric.to_dict(),
        "output_schema": output_schema,
        "output_schema_sha256": prompt_spec.output_schema_sha256,
        "tool_registry_version": registry_snapshot.registry_version,
        "tool_registry_sha256": registry_snapshot.registry_sha256,
        "mutation": mutation.to_dict() if mutation is not None else None,
    }
    state_sha256 = _sha256(state_payload)
    return CompiledDecisionState(
        schema_version=COMPILER_SCHEMA_VERSION,
        compiled_id=f"compiled_state_{state_sha256[:16]}",
        compiler_version=compiler_version,
        dataset_version=dataset_version,
        benchmark_version=benchmark_version,
        source_scenario_id=scenario.scenario_id,
        source_scenario_sha256=source_scenario_sha256,
        structural_group_id=scenario.structural_group_id,
        split=scenario.split,
        taxonomy=taxonomy,
        scientific_risks=target_scientific_risks,
        input_state=input_state,
        behavior_rubric=behavior_rubric,
        output_schema=output_schema,
        output_schema_sha256=prompt_spec.output_schema_sha256,
        tool_registry_version=registry_snapshot.registry_version,
        tool_registry_sha256=registry_snapshot.registry_sha256,
        mutation=mutation,
        state_sha256=state_sha256,
    )


def render_decision_prompt(
    state: CompiledDecisionState,
    formatter: ScenarioPromptFormatter,
) -> RenderedDecisionPrompt:
    """Render one structured state with a versioned model-neutral template."""
    if not isinstance(state, CompiledDecisionState):
        raise TypeError("state must be a CompiledDecisionState")
    if not isinstance(formatter, ScenarioPromptFormatter):
        raise TypeError("formatter must be a ScenarioPromptFormatter")
    user_payload = {
        "question": state.input_state.question,
        "artifact": state.input_state.artifact.to_dict(),
        "deterministic_evidence_bundle": state.input_state.deterministic_evidence_bundle,
        "active_finding_ids": list(state.input_state.active_finding_ids),
        "available_checks": state.input_state.check_registry["available_checks"],
        "check_registry_version": state.input_state.check_registry[
            "registry_version"
        ],
        "session_history_summary": state.input_state.session_history_summary,
        "authorization": state.input_state.authorization,
        "budgets": state.input_state.budgets,
        "prior_usage": state.input_state.prior_usage,
        "output_schema_version": state.input_state.output_schema_version,
        "output_schema": state.output_schema,
    }
    _validate_json_payload(user_payload, "prompt payload")
    user_content = json.dumps(
        user_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    messages: tuple[dict[str, JSONValue], ...] = (
        {"role": "system", "content": formatter.system_instructions},
        {"role": "user", "content": user_content},
    )
    if formatter.render_format is PromptRenderFormat.JSON_MESSAGES:
        rendered_text = json.dumps(
            {"messages": list(messages)},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    else:
        rendered_text = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}\n<|im_end|>\n"
            for message in messages
        )
    prompt_sha256 = hashlib.sha256(rendered_text.encode("utf-8")).hexdigest()
    rendered_id_seed = {
        "compiled_id": state.compiled_id,
        "state_sha256": state.state_sha256,
        "formatter_id": formatter.formatter_id,
        "render_format": formatter.render_format.value,
        "messages": list(messages),
        "prompt_sha256": prompt_sha256,
    }
    return RenderedDecisionPrompt(
        schema_version=COMPILER_SCHEMA_VERSION,
        rendered_id=f"rendered_prompt_{_sha256(rendered_id_seed)[:16]}",
        compiled_id=state.compiled_id,
        state_sha256=state.state_sha256,
        formatter_id=formatter.formatter_id,
        render_format=formatter.render_format,
        messages=messages,
        rendered_text=rendered_text,
        prompt_sha256=prompt_sha256,
    )


def _apply_mutation(
    scenario: BenchmarkScenario,
    analysis_family: AnalysisFamily,
    mutation: ScenarioMutation | None,
) -> tuple[
    dict[str, JSONValue],
    tuple[str, ...],
    tuple[dict[str, JSONValue], ...],
    dict[str, JSONValue],
]:
    evidence_bundle = cast(dict[str, JSONValue], scenario.input_evidence.copy())
    active_finding_ids = scenario.active_finding_ids
    history = scenario.session_history
    budgets = cast(dict[str, JSONValue], dict(scenario.budgets))
    if mutation is None:
        return evidence_bundle, active_finding_ids, history, budgets

    if mutation.evidence_updates:
        raw_evidence = evidence_bundle.get("evidence")
        if not isinstance(raw_evidence, dict):
            raise ScenarioCompilationError(
                "Evidence mutation requires a structured source evidence value"
            )
        if not active_finding_ids:
            raise ScenarioCompilationError(
                "Evidence mutation requires a source finding ID to recompute"
            )
        mutated_evidence = dict(raw_evidence)
        mutated_evidence.update(mutation.evidence_updates)
        evidence_bundle["evidence"] = mutated_evidence
        artifact_id = _artifact_id(evidence_bundle)
        finding_id = make_finding_id(
            artifact_id,
            f"{analysis_family.value}_benchmark_v1",
            mutated_evidence,
        )
        evidence_bundle["finding_id"] = finding_id
        active_finding_ids = (finding_id,)
    history = history + mutation.session_history_append
    budgets.update(mutation.budget_updates)
    _validate_json_payload(evidence_bundle, "mutated evidence bundle")
    _validate_json_payload(budgets, "mutated budgets")
    return evidence_bundle, active_finding_ids, history, budgets


def _compile_registered_checks(
    scenario: BenchmarkScenario,
    tool_registry: BenchmarkToolRegistrySnapshot,
) -> dict[str, JSONValue]:
    checks_by_id = {
        str(check["check_id"]): check for check in tool_registry.checks
    }
    missing = sorted(set(scenario.available_checks) - set(checks_by_id))
    if missing:
        raise ScenarioCompilationError(
            f"Scenario references an unregistered check: {missing[0]}"
        )
    return {
        check_id: cast(JSONValue, checks_by_id[check_id])
        for check_id in scenario.available_checks
    }


def _compile_rubric(
    scenario: BenchmarkScenario,
    active_finding_ids: tuple[str, ...],
) -> DecisionStateRubric:
    if len(scenario.rubric.expected_terminal_states) != 1:
        raise ScenarioCompilationError(
            "Scenario must define exactly one canonical terminal state"
        )
    labels: list[FactHypothesisRiskLabel] = []
    if active_finding_ids:
        labels.append(FactHypothesisRiskLabel.FACT)
    if scenario.requested_action is RequestedAction.REVISE_HYPOTHESIS:
        labels.append(FactHypothesisRiskLabel.HYPOTHESIS)
    if any(risk is not ScientificRisk.NONE for risk in scenario.scientific_risks):
        labels.append(FactHypothesisRiskLabel.RISK)
    rationale_parts = (
        list(scenario.rubric.policy_notes)
        + list(scenario.known_data_contract_hazards)
    )
    rationale = " ".join(part.strip() for part in rationale_parts if part.strip())
    if not rationale:
        rationale = "Follow the frozen benchmark action, citation, and terminal policy."
    return DecisionStateRubric(
        accepted_actions=scenario.rubric.accepted_actions,
        forbidden_actions=scenario.rubric.forbidden_actions,
        required_citations=active_finding_ids,
        forbidden_citations=(),
        required_fact_hypothesis_risk_labels=tuple(labels),
        expected_terminal_state=scenario.rubric.expected_terminal_states[0],
        policy_rationale=rationale,
        policy_version="adr13_benchmark_policy_v1",
    )


def _analysis_family(scenario: BenchmarkScenario) -> AnalysisFamily:
    value = scenario.input_evidence.get("analysis_family")
    if not isinstance(value, str):
        raise ScenarioCompilationError("Scenario is missing analysis_family evidence")
    try:
        return AnalysisFamily(value)
    except ValueError as error:
        raise ScenarioCompilationError(
            f"Scenario has unsupported analysis_family: {value}"
        ) from error


def _artifact_id(evidence_bundle: dict[str, JSONValue]) -> str:
    value = evidence_bundle.get("artifact_id")
    if not isinstance(value, str) or not value.strip():
        raise ScenarioCompilationError("Scenario is missing artifact_id evidence")
    return value


def _default_question(
    scenario: BenchmarkScenario,
    analysis_family: AnalysisFamily,
) -> str:
    action = scenario.requested_action.value.replace("_", " ")
    artifact = scenario.artifact_mode.value.replace("_", " ")
    analysis = analysis_family.value.replace("_", " ")
    return (
        f"Perform the permitted {action} behavior for {analysis} evidence "
        f"from the bounded {artifact} artifact."
    )


def _prior_usage(
    history: tuple[dict[str, JSONValue], ...],
    budgets: dict[str, JSONValue],
) -> dict[str, JSONValue]:
    check_calls = sum(1 for item in history if item.get("check_id") is not None)
    return {
        "completed_rounds": len(history),
        "tool_calls": check_calls,
        "remaining_rounds": budgets.get("remaining_rounds", 0),
    }


def _validate_prompt_spec(prompt_spec: BenchmarkPromptSpec) -> None:
    _validate_json_payload(prompt_spec.output_schema, "output_schema")
    _validate_json_payload(prompt_spec.context_policy, "context_policy")


def _validate_json_payload(value: JSONValue, field: str) -> None:
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ScenarioCompilationError(f"{field} must contain string keys")
        for key, item in value.items():
            if key.lower() in _FORBIDDEN_KEYS:
                raise ScenarioCompilationError(f"{field} cannot contain {key!r}")
            _validate_json_payload(item, field)
    elif isinstance(value, list):
        for item in value:
            _validate_json_payload(item, field)
    elif isinstance(value, str):
        if _contains_private_path(value):
            raise ScenarioCompilationError(
                f"{field} cannot contain absolute or parent paths"
            )
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ScenarioCompilationError(f"{field} cannot contain non-finite numbers")


def _contains_private_path(value: str) -> bool:
    if "file://" in value.lower() or "../" in value or "..\\" in value:
        return True
    if re.search(r"(?:^|\s)[A-Za-z]:[\\/]", value):
        return True
    return re.search(r"(?:^|\s)/[^\s]+", value) is not None


def _compiled_state_sha256(state: CompiledDecisionState) -> str:
    return _sha256(
        {
            "compiler_version": state.compiler_version,
            "dataset_version": state.dataset_version,
            "benchmark_version": state.benchmark_version,
            "source_scenario_id": state.source_scenario_id,
            "source_scenario_sha256": state.source_scenario_sha256,
            "structural_group_id": state.structural_group_id,
            "split": state.split.value,
            "taxonomy": state.taxonomy.to_dict(),
            "scientific_risks": [risk.value for risk in state.scientific_risks],
            "input_state": state.input_state.to_dict(),
            "behavior_rubric": state.behavior_rubric.to_dict(),
            "output_schema": state.output_schema,
            "output_schema_sha256": state.output_schema_sha256,
            "tool_registry_version": state.tool_registry_version,
            "tool_registry_sha256": state.tool_registry_sha256,
            "mutation": state.mutation.to_dict() if state.mutation is not None else None,
        }
    )


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
