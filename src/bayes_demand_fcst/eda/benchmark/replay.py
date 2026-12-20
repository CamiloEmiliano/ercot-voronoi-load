"""Provider-neutral replay and evidence manifests for agentic EDA benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Protocol, cast

from bayes_demand_fcst.eda.checks import list_registered_checks
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .contracts import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkRunManifest,
    BenchmarkScenario,
    BenchmarkSplit,
    CandidateKind,
    make_benchmark_run_id,
)
from .loader import BenchmarkRegistryLoad

REPLAY_SCHEMA_VERSION = 1
SHA256_HEX_LENGTH = 64


class BenchmarkReplayError(ValueError):
    """A replay configuration or provider response violates run integrity."""


class BenchmarkProvider(Protocol):
    """Transport-neutral interface for one benchmark inference provider."""

    provider_id: str
    model_id: str

    def replay(self, request: BenchmarkReplayRequest) -> BenchmarkProviderOutput:
        """Return one structured response for a replay request."""


@dataclass(frozen=True, slots=True)
class BenchmarkPromptSpec(JsonContract):
    """Versioned prompt instructions and structured output schema."""

    schema_version: int
    prompt_id: str
    prompt_version: str
    instructions: str
    output_schema_version: str
    output_schema: dict[str, JSONValue]
    context_policy: dict[str, JSONValue]
    few_shot_scenario_ids: tuple[str, ...]
    retry_limit: int

    def __post_init__(self) -> None:
        if self.schema_version != REPLAY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REPLAY_SCHEMA_VERSION}")
        for field, value in (
            ("prompt_id", self.prompt_id),
            ("prompt_version", self.prompt_version),
            ("instructions", self.instructions),
            ("output_schema_version", self.output_schema_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} cannot be empty")
        if self.retry_limit < 0:
            raise ValueError("retry_limit cannot be negative")
        if len(set(self.few_shot_scenario_ids)) != len(self.few_shot_scenario_ids):
            raise ValueError("few_shot_scenario_ids cannot contain duplicates")
        self.to_dict()

    @property
    def prompt_sha256(self) -> str:
        return _sha256_payload(
            {
                "instructions": self.instructions,
                "context_policy": self.context_policy,
                "few_shot_scenario_ids": list(self.few_shot_scenario_ids),
                "retry_limit": self.retry_limit,
            }
        )

    @property
    def output_schema_sha256(self) -> str:
        return _sha256_payload(
            {
                "output_schema_version": self.output_schema_version,
                "output_schema": self.output_schema,
            }
        )


@dataclass(frozen=True, slots=True)
class BenchmarkToolRegistrySnapshot(JsonContract):
    """Canonical registered-check catalog used for one replay run."""

    schema_version: int
    registry_version: str
    registry_sha256: str
    checks: tuple[dict[str, JSONValue], ...]

    def __post_init__(self) -> None:
        if self.schema_version != REPLAY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REPLAY_SCHEMA_VERSION}")
        if not self.registry_version.strip():
            raise ValueError("registry_version cannot be empty")
        if not _is_sha256(self.registry_sha256):
            raise ValueError("registry_sha256 must be a lowercase SHA-256 digest")
        if not self.checks:
            raise ValueError("checks cannot be empty")
        check_ids = tuple(str(check.get("check_id")) for check in self.checks)
        if len(set(check_ids)) != len(check_ids) or any(not value for value in check_ids):
            raise ValueError("checks must contain unique non-empty check_id values")
        expected_sha256 = _sha256_payload({"checks": list(self.checks)})
        if self.registry_sha256 != expected_sha256:
            raise ValueError("registry_sha256 does not match the check catalog")
        expected_version = f"eda_tool_registry_{expected_sha256[:16]}"
        if self.registry_version != expected_version:
            raise ValueError("registry_version does not match the check catalog")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkReplayRequest(JsonContract):
    """One structured provider request tied to a scenario and run."""

    schema_version: int
    run_id: str
    scenario: BenchmarkScenario
    prompt: BenchmarkPromptSpec
    tool_registry: BenchmarkToolRegistrySnapshot
    inference_config: dict[str, JSONValue]
    seed_policy: str

    def __post_init__(self) -> None:
        if self.schema_version != REPLAY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REPLAY_SCHEMA_VERSION}")
        if not self.run_id.startswith("benchmark_run_"):
            raise ValueError("run_id must be a benchmark run identifier")
        if not self.seed_policy.strip():
            raise ValueError("seed_policy cannot be empty")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkProviderOutput(JsonContract):
    """Structured provider output plus explicit resource measurements."""

    model_id: str
    response: dict[str, JSONValue]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_or_energy: float
    resource_unit: str

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id cannot be empty")
        for field, value in (
            ("latency_ms", self.latency_ms),
            ("cost_or_energy", self.cost_or_energy),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts cannot be negative")
        if not self.resource_unit.strip():
            raise ValueError("resource_unit cannot be empty")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkScenarioEvidence(JsonContract):
    """Hash-only evidence linkage for one replayed benchmark scenario."""

    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    scenario_sha256: str
    evidence_sha256: str
    rubric_sha256: str
    session_sha256: str

    def __post_init__(self) -> None:
        for field, value in (
            ("scenario_sha256", self.scenario_sha256),
            ("evidence_sha256", self.evidence_sha256),
            ("rubric_sha256", self.rubric_sha256),
            ("session_sha256", self.session_sha256),
        ):
            if not _is_sha256(value):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        if not self.scenario_id.startswith("scenario_"):
            raise ValueError("scenario_id must be a stable scenario identifier")
        if not self.structural_group_id.startswith("group_"):
            raise ValueError("structural_group_id must be a stable group identifier")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")


@dataclass(frozen=True, slots=True)
class BenchmarkEvidenceManifest(JsonContract):
    """Reproducible evidence links and versions for one benchmark run."""

    schema_version: int
    manifest_id: str
    run_id: str
    registry_id: str
    registry_source_sha256: str
    split_manifest_id: str
    prompt_sha256: str
    output_schema_sha256: str
    tool_registry_sha256: str
    provider_id: str
    validator_version: str
    scenario_evidence: tuple[BenchmarkScenarioEvidence, ...]

    def __post_init__(self) -> None:
        if self.schema_version != REPLAY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REPLAY_SCHEMA_VERSION}")
        for field, value in (
            ("registry_source_sha256", self.registry_source_sha256),
            ("prompt_sha256", self.prompt_sha256),
            ("output_schema_sha256", self.output_schema_sha256),
            ("tool_registry_sha256", self.tool_registry_sha256),
        ):
            if not _is_sha256(value):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        for field, value in (
            ("run_id", self.run_id),
            ("registry_id", self.registry_id),
            ("split_manifest_id", self.split_manifest_id),
            ("provider_id", self.provider_id),
            ("validator_version", self.validator_version),
        ):
            if not value.strip():
                raise ValueError(f"{field} cannot be empty")
        if not self.scenario_evidence:
            raise ValueError("scenario_evidence cannot be empty")
        scenario_ids = tuple(item.scenario_id for item in self.scenario_evidence)
        if len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("scenario_evidence cannot contain duplicate scenario IDs")
        expected_id = _make_evidence_manifest_id(
            run_id=self.run_id,
            registry_id=self.registry_id,
            registry_source_sha256=self.registry_source_sha256,
            split_manifest_id=self.split_manifest_id,
            prompt_sha256=self.prompt_sha256,
            output_schema_sha256=self.output_schema_sha256,
            tool_registry_sha256=self.tool_registry_sha256,
            provider_id=self.provider_id,
            validator_version=self.validator_version,
            scenario_evidence=tuple(
                item.to_dict() for item in self.scenario_evidence
            ),
        )
        if self.manifest_id != expected_id:
            raise ValueError("manifest_id does not match deterministic replay evidence")


@dataclass(frozen=True, slots=True)
class BenchmarkReplayRecord(JsonContract):
    """One traceable provider response for a benchmark scenario."""

    scenario_id: str
    evidence_sha256: str
    response_sha256: str
    provider_output: BenchmarkProviderOutput

    def __post_init__(self) -> None:
        if not self.scenario_id.startswith("scenario_"):
            raise ValueError("scenario_id must be a stable scenario identifier")
        if not _is_sha256(self.evidence_sha256) or not _is_sha256(
            self.response_sha256
        ):
            raise ValueError("evidence and response hashes must be SHA-256 digests")
        if self.response_sha256 != _sha256_payload(self.provider_output.response):
            raise ValueError("response_sha256 does not match provider output")


@dataclass(frozen=True, slots=True)
class BenchmarkReplayRun(JsonContract):
    """One provider run with configuration and evidence traceability."""

    run_manifest: BenchmarkRunManifest
    prompt: BenchmarkPromptSpec
    tool_registry: BenchmarkToolRegistrySnapshot
    evidence_manifest: BenchmarkEvidenceManifest
    records: tuple[BenchmarkReplayRecord, ...]

    def __post_init__(self) -> None:
        record_ids = tuple(record.scenario_id for record in self.records)
        evidence_ids = tuple(
            item.scenario_id for item in self.evidence_manifest.scenario_evidence
        )
        if record_ids != self.run_manifest.scenario_ids:
            raise ValueError("record scenario IDs must match run-manifest order")
        if evidence_ids != self.run_manifest.scenario_ids:
            raise ValueError("evidence scenario IDs must match run-manifest order")
        if self.evidence_manifest.run_id != self.run_manifest.run_id:
            raise ValueError("evidence manifest run_id must match the run manifest")
        self.to_dict()


def build_tool_registry_snapshot() -> BenchmarkToolRegistrySnapshot:
    """Capture the authoritative registered-check catalog deterministically."""
    checks = tuple(
        cast(dict[str, JSONValue], check.to_dict())
        for check in sorted(list_registered_checks(), key=lambda item: item.check_id)
    )
    registry_sha256 = _sha256_payload({"checks": list(checks)})
    return BenchmarkToolRegistrySnapshot(
        schema_version=REPLAY_SCHEMA_VERSION,
        registry_version=f"eda_tool_registry_{registry_sha256[:16]}",
        registry_sha256=registry_sha256,
        checks=checks,
    )


def build_benchmark_run_manifest(
    registry_load: BenchmarkRegistryLoad,
    prompt: BenchmarkPromptSpec,
    *,
    model_id: str,
    candidate_kind: CandidateKind,
    inference_config: dict[str, JSONValue],
    seed_policy: str,
    validator_version: str,
    hardware_profile: dict[str, JSONValue],
    split: BenchmarkSplit | None = None,
) -> BenchmarkRunManifest:
    """Build a run manifest whose scenario set is explicit and replayable."""
    if split is not None and not isinstance(split, BenchmarkSplit):
        raise TypeError("split must be a BenchmarkSplit")
    selected = tuple(
        scenario
        for scenario in registry_load.registry.scenarios
        if split is None or scenario.split is split
    )
    if not selected:
        raise BenchmarkReplayError("No scenarios match the requested split")
    tool_registry = build_tool_registry_snapshot()
    run_id = make_benchmark_run_id(
        benchmark_version=registry_load.registry.benchmark_version,
        scenario_registry_version=registry_load.registry.registry_id,
        prompt_id=prompt.prompt_id,
        prompt_version=prompt.prompt_version,
        model_id=model_id,
        candidate_kind=candidate_kind,
        inference_config=inference_config,
        seed_policy=seed_policy,
        tool_registry_version=tool_registry.registry_version,
        validator_version=validator_version,
        hardware_profile=hardware_profile,
        scenario_ids=tuple(scenario.scenario_id for scenario in selected),
    )
    return BenchmarkRunManifest(
        schema_version=BENCHMARK_SCHEMA_VERSION,
        run_id=run_id,
        benchmark_version=registry_load.registry.benchmark_version,
        scenario_registry_version=registry_load.registry.registry_id,
        prompt_id=prompt.prompt_id,
        prompt_version=prompt.prompt_version,
        model_id=model_id,
        candidate_kind=candidate_kind,
        inference_config=inference_config,
        seed_policy=seed_policy,
        tool_registry_version=tool_registry.registry_version,
        validator_version=validator_version,
        hardware_profile=hardware_profile,
        scenario_ids=tuple(scenario.scenario_id for scenario in selected),
    )


def run_benchmark_replay(
    registry_load: BenchmarkRegistryLoad,
    prompt: BenchmarkPromptSpec,
    run_manifest: BenchmarkRunManifest,
    provider: BenchmarkProvider,
) -> BenchmarkReplayRun:
    """Replay one explicit scenario set through an injected provider."""
    tool_registry = build_tool_registry_snapshot()
    _validate_replay_configuration(
        registry_load=registry_load,
        prompt=prompt,
        run_manifest=run_manifest,
        provider=provider,
        tool_registry=tool_registry,
    )
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in registry_load.registry.scenarios
    }
    scenarios = tuple(
        scenario_by_id[scenario_id] for scenario_id in run_manifest.scenario_ids
    )
    scenario_evidence = tuple(_build_scenario_evidence(item) for item in scenarios)
    evidence_manifest = BenchmarkEvidenceManifest(
        schema_version=REPLAY_SCHEMA_VERSION,
        manifest_id=_make_evidence_manifest_id(
            run_id=run_manifest.run_id,
            registry_id=registry_load.registry.registry_id,
            registry_source_sha256=registry_load.split_manifest.source_sha256,
            split_manifest_id=registry_load.split_manifest.manifest_id,
            prompt_sha256=prompt.prompt_sha256,
            output_schema_sha256=prompt.output_schema_sha256,
            tool_registry_sha256=tool_registry.registry_sha256,
            provider_id=provider.provider_id,
            validator_version=run_manifest.validator_version,
            scenario_evidence=tuple(item.to_dict() for item in scenario_evidence),
        ),
        run_id=run_manifest.run_id,
        registry_id=registry_load.registry.registry_id,
        registry_source_sha256=registry_load.split_manifest.source_sha256,
        split_manifest_id=registry_load.split_manifest.manifest_id,
        prompt_sha256=prompt.prompt_sha256,
        output_schema_sha256=prompt.output_schema_sha256,
        tool_registry_sha256=tool_registry.registry_sha256,
        provider_id=provider.provider_id,
        validator_version=run_manifest.validator_version,
        scenario_evidence=scenario_evidence,
    )
    records: list[BenchmarkReplayRecord] = []
    for scenario, evidence in zip(scenarios, scenario_evidence, strict=True):
        request = BenchmarkReplayRequest(
            schema_version=REPLAY_SCHEMA_VERSION,
            run_id=run_manifest.run_id,
            scenario=scenario,
            prompt=prompt,
            tool_registry=tool_registry,
            inference_config=run_manifest.inference_config,
            seed_policy=run_manifest.seed_policy,
        )
        try:
            output = provider.replay(request)
        except Exception as error:
            raise BenchmarkReplayError(
                f"Provider failed for scenario {scenario.scenario_id}"
            ) from error
        if not isinstance(output, BenchmarkProviderOutput):
            raise BenchmarkReplayError(
                "Provider replay must return BenchmarkProviderOutput"
            )
        if output.model_id != run_manifest.model_id:
            raise BenchmarkReplayError(
                f"Provider model mismatch for scenario {scenario.scenario_id}"
            )
        response_sha256 = _sha256_payload(output.response)
        records.append(
            BenchmarkReplayRecord(
                scenario_id=scenario.scenario_id,
                evidence_sha256=evidence.scenario_sha256,
                response_sha256=response_sha256,
                provider_output=output,
            )
        )
    return BenchmarkReplayRun(
        run_manifest=run_manifest,
        prompt=prompt,
        tool_registry=tool_registry,
        evidence_manifest=evidence_manifest,
        records=tuple(records),
    )


def _validate_replay_configuration(
    *,
    registry_load: BenchmarkRegistryLoad,
    prompt: BenchmarkPromptSpec,
    run_manifest: BenchmarkRunManifest,
    provider: BenchmarkProvider,
    tool_registry: BenchmarkToolRegistrySnapshot,
) -> None:
    if run_manifest.benchmark_version != registry_load.registry.benchmark_version:
        raise BenchmarkReplayError("Run benchmark version does not match loaded registry")
    if run_manifest.scenario_registry_version != registry_load.registry.registry_id:
        raise BenchmarkReplayError("Run scenario registry version does not match registry")
    if run_manifest.prompt_id != prompt.prompt_id or run_manifest.prompt_version != prompt.prompt_version:
        raise BenchmarkReplayError("Run prompt identity does not match prompt specification")
    if run_manifest.tool_registry_version != tool_registry.registry_version:
        raise BenchmarkReplayError("Run tool registry version does not match registered checks")
    if run_manifest.model_id != provider.model_id:
        raise BenchmarkReplayError("Run model identifier does not match provider")
    if not provider.provider_id.strip():
        raise BenchmarkReplayError("Provider ID cannot be empty")
    known_ids = set(registry_load.registry.scenario_ids())
    missing = set(run_manifest.scenario_ids) - known_ids
    if missing:
        raise BenchmarkReplayError("Run manifest references a scenario outside the registry")


def _build_scenario_evidence(scenario: BenchmarkScenario) -> BenchmarkScenarioEvidence:
    return BenchmarkScenarioEvidence(
        scenario_id=scenario.scenario_id,
        structural_group_id=scenario.structural_group_id,
        split=scenario.split,
        scenario_sha256=_sha256_payload(scenario.to_dict()),
        evidence_sha256=_sha256_payload(scenario.input_evidence),
        rubric_sha256=_sha256_payload(scenario.rubric.to_dict()),
        session_sha256=_sha256_payload(
            {
                "session_history": list(scenario.session_history),
                "budgets": scenario.budgets,
                "session_state": scenario.session_state.value,
            }
        ),
    )


def _make_evidence_manifest_id(**payload: object) -> str:
    return f"evidence_manifest_{_hash_payload(payload)}"


def _hash_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _sha256_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == SHA256_HEX_LENGTH and all(
        character in "0123456789abcdef" for character in value
    )
