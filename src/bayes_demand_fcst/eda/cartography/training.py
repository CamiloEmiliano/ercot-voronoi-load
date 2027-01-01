"""Compute-gated parameter-efficient SFT and adapter packaging for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re
from typing import Protocol

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .compute import (
    ComputeBranch,
    ComputePilotReport,
    ComputePilotStatus,
    TrainingCandidateSpec,
)
from .prefixes import NestedTrainingPrefix

TRAINING_SCHEMA_VERSION = 1
ADAPTER_ID_PATTERN = re.compile(r"adapter_[0-9a-f]{16}")
PACKAGE_ID_PATTERN = re.compile(r"adapter_package_[0-9a-f]{16}")
RUN_ID_PATTERN = re.compile(r"sft_run_[0-9a-f]{16}")
SPEC_ID_PATTERN = re.compile(r"sft_spec_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"sft_campaign_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class TrainingCampaignStatus(StrEnum):
    PASSED = "passed"
    ABORTED = "aborted"


@dataclass(frozen=True, slots=True)
class AdapterConfig(JsonContract):
    """Exact parameter-efficient adapter shape and target modules."""

    schema_version: int
    config_id: str
    adapter_type: str
    rank: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]

    @classmethod
    def create(
        cls,
        *,
        adapter_type: str,
        rank: int,
        alpha: int,
        dropout: float,
        target_modules: tuple[str, ...],
    ) -> AdapterConfig:
        payload = {
            "adapter_type": adapter_type,
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "target_modules": list(target_modules),
        }
        return cls(
            schema_version=TRAINING_SCHEMA_VERSION,
            config_id=f"adapter_{_sha256(payload)[:16]}",
            adapter_type=adapter_type,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_modules=target_modules,
        )

    def __post_init__(self) -> None:
        if self.schema_version != TRAINING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {TRAINING_SCHEMA_VERSION}")
        if ADAPTER_ID_PATTERN.fullmatch(self.config_id) is None:
            raise ValueError("config_id must be a stable adapter-config ID")
        if self.adapter_type not in {"lora", "qlora"}:
            raise ValueError("adapter_type must be lora or qlora")
        for field, value in (("rank", self.rank), ("alpha", self.alpha)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be positive")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not self.target_modules or len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must be non-empty and unique")
        if any(not module.strip() for module in self.target_modules):
            raise ValueError("target_modules cannot contain empty values")
        expected_id = _sha256(
            {
                "adapter_type": self.adapter_type,
                "rank": self.rank,
                "alpha": self.alpha,
                "dropout": self.dropout,
                "target_modules": list(self.target_modules),
            }
        )
        if self.config_id != f"adapter_{expected_id[:16]}":
            raise ValueError("config_id does not match adapter configuration")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SftRunSpec(JsonContract):
    """Frozen model, dataset-prefix, tokenizer/formatter, and trainer inputs."""

    schema_version: int
    spec_id: str
    campaign_id: str
    candidate: TrainingCandidateSpec
    prefix: NestedTrainingPrefix
    formatter_version: str
    tokenizer_formatter_hash: str
    validation_scenario_ids: tuple[str, ...]
    validation_sha256: str
    holdout_exposure_count: int
    adapter: AdapterConfig
    max_steps: int
    checkpoint_every_steps: int
    random_seed: int
    trainer_version: str
    evaluation_hook_version: str
    spec_sha256: str

    @classmethod
    def create(
        cls,
        *,
        campaign_id: str,
        candidate: TrainingCandidateSpec,
        prefix: NestedTrainingPrefix,
        formatter_version: str,
        tokenizer_formatter_hash: str,
        validation_scenario_ids: tuple[str, ...],
        validation_sha256: str,
        holdout_exposure_count: int,
        adapter: AdapterConfig,
        max_steps: int,
        checkpoint_every_steps: int,
        random_seed: int,
        trainer_version: str,
        evaluation_hook_version: str,
    ) -> SftRunSpec:
        payload = {
            "campaign_id": campaign_id,
            "candidate": candidate.to_dict(),
            "prefix": prefix.to_dict(),
            "formatter_version": formatter_version,
            "tokenizer_formatter_hash": tokenizer_formatter_hash,
            "validation_scenario_ids": list(validation_scenario_ids),
            "validation_sha256": validation_sha256,
            "holdout_exposure_count": holdout_exposure_count,
            "adapter": adapter.to_dict(),
            "max_steps": max_steps,
            "checkpoint_every_steps": checkpoint_every_steps,
            "random_seed": random_seed,
            "trainer_version": trainer_version,
            "evaluation_hook_version": evaluation_hook_version,
        }
        spec_sha256 = _sha256(payload)
        return cls(
            schema_version=TRAINING_SCHEMA_VERSION,
            spec_id=f"sft_spec_{spec_sha256[:16]}",
            campaign_id=campaign_id,
            candidate=candidate,
            prefix=prefix,
            formatter_version=formatter_version,
            tokenizer_formatter_hash=tokenizer_formatter_hash,
            validation_scenario_ids=validation_scenario_ids,
            validation_sha256=validation_sha256,
            holdout_exposure_count=holdout_exposure_count,
            adapter=adapter,
            max_steps=max_steps,
            checkpoint_every_steps=checkpoint_every_steps,
            random_seed=random_seed,
            trainer_version=trainer_version,
            evaluation_hook_version=evaluation_hook_version,
            spec_sha256=spec_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != TRAINING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {TRAINING_SCHEMA_VERSION}")
        if SPEC_ID_PATTERN.fullmatch(self.spec_id) is None:
            raise ValueError("spec_id must be a stable SFT specification ID")
        for field, value in (
            ("campaign_id", self.campaign_id),
            ("formatter_version", self.formatter_version),
            ("trainer_version", self.trainer_version),
            ("evaluation_hook_version", self.evaluation_hook_version),
        ):
            _require_nonempty(value, field)
        if not isinstance(self.candidate, TrainingCandidateSpec):
            raise TypeError("candidate must be a TrainingCandidateSpec")
        if not isinstance(self.prefix, NestedTrainingPrefix):
            raise TypeError("prefix must be a NestedTrainingPrefix")
        if not isinstance(self.adapter, AdapterConfig):
            raise TypeError("adapter must be an AdapterConfig")
        if set(self.adapter.target_modules) != set(self.candidate.trainable_modules):
            raise ValueError("adapter target_modules must match candidate trainable modules")
        _require_sha256(self.tokenizer_formatter_hash, "tokenizer_formatter_hash")
        _require_sha256(self.validation_sha256, "validation_sha256")
        if not self.validation_scenario_ids:
            raise ValueError("validation_scenario_ids cannot be empty")
        if len(set(self.validation_scenario_ids)) != len(self.validation_scenario_ids):
            raise ValueError("validation_scenario_ids cannot contain duplicates")
        if any(not value.startswith("scenario_") for value in self.validation_scenario_ids):
            raise ValueError("validation_scenario_ids must contain scenario IDs")
        if self.holdout_exposure_count != 0:
            raise ValueError("SFT specification requires zero holdout exposure")
        for field, value in (
            ("max_steps", self.max_steps),
            ("checkpoint_every_steps", self.checkpoint_every_steps),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be positive")
        if self.checkpoint_every_steps > self.max_steps:
            raise ValueError("checkpoint_every_steps cannot exceed max_steps")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        _require_sha256(self.spec_sha256, "spec_sha256")
        expected_sha256 = _sha256(_spec_payload(self))
        if self.spec_sha256 != expected_sha256:
            raise ValueError("spec_sha256 does not match SFT specification")
        if self.spec_id != f"sft_spec_{expected_sha256[:16]}":
            raise ValueError("spec_id does not match SFT specification")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SftTrainingActuals(JsonContract):
    """Measured or fixture-derived training steps, loss, throughput, and memory."""

    steps_completed: int
    training_tokens: int
    wall_clock_seconds: float
    peak_vram_mib: int
    peak_system_ram_mib: int
    checkpoint_ids: tuple[str, ...]
    final_training_loss: float
    reload_succeeded: bool

    def __post_init__(self) -> None:
        if type(self.steps_completed) is not int or self.steps_completed < 0:
            raise ValueError("steps_completed must be non-negative")
        if type(self.training_tokens) is not int or self.training_tokens < 0:
            raise ValueError("training_tokens must be non-negative")
        if not math.isfinite(self.wall_clock_seconds) or self.wall_clock_seconds < 0:
            raise ValueError("wall_clock_seconds must be finite and non-negative")
        if type(self.peak_vram_mib) is not int or self.peak_vram_mib < 0:
            raise ValueError("peak_vram_mib must be non-negative")
        if type(self.peak_system_ram_mib) is not int or self.peak_system_ram_mib < 0:
            raise ValueError("peak_system_ram_mib must be non-negative")
        if len(set(self.checkpoint_ids)) != len(self.checkpoint_ids):
            raise ValueError("checkpoint_ids cannot contain duplicates")
        if not math.isfinite(self.final_training_loss) or self.final_training_loss < 0:
            raise ValueError("final_training_loss must be finite and non-negative")
        if type(self.reload_succeeded) is not bool:
            raise TypeError("reload_succeeded must be bool")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SftBackendResult(JsonContract):
    """Untrusted backend result requiring reload and hash verification."""

    backend_id: str
    adapter_weights_sha256: str
    actuals: SftTrainingActuals

    def __post_init__(self) -> None:
        _require_nonempty(self.backend_id, "backend_id")
        _require_sha256(self.adapter_weights_sha256, "adapter_weights_sha256")
        if not isinstance(self.actuals, SftTrainingActuals):
            raise TypeError("actuals must be SftTrainingActuals")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class AdapterArtifact(JsonContract):
    """Reloadable parameter-efficient adapter identity."""

    adapter_id: str
    base_candidate_id: str
    prefix_id: str
    spec_id: str
    backend_id: str
    adapter_weights_sha256: str
    tokenizer_revision: str
    formatter_version: str
    reload_succeeded: bool
    artifact_sha256: str

    @classmethod
    def create(
        cls,
        *,
        spec: SftRunSpec,
        backend_result: SftBackendResult,
    ) -> AdapterArtifact:
        payload = {
            "base_candidate_id": spec.candidate.candidate_id,
            "prefix_id": spec.prefix.prefix_id,
            "spec_id": spec.spec_id,
            "backend_id": backend_result.backend_id,
            "adapter_weights_sha256": backend_result.adapter_weights_sha256,
            "tokenizer_revision": spec.candidate.tokenizer_revision,
            "formatter_version": spec.formatter_version,
            "reload_succeeded": backend_result.actuals.reload_succeeded,
        }
        artifact_sha256 = _sha256(payload)
        return cls(
            adapter_id=f"adapter_{artifact_sha256[:16]}",
            base_candidate_id=spec.candidate.candidate_id,
            prefix_id=spec.prefix.prefix_id,
            spec_id=spec.spec_id,
            backend_id=backend_result.backend_id,
            adapter_weights_sha256=backend_result.adapter_weights_sha256,
            tokenizer_revision=spec.candidate.tokenizer_revision,
            formatter_version=spec.formatter_version,
            reload_succeeded=backend_result.actuals.reload_succeeded,
            artifact_sha256=artifact_sha256,
        )

    def __post_init__(self) -> None:
        if ADAPTER_ID_PATTERN.fullmatch(self.adapter_id) is None:
            raise ValueError("adapter_id must be a stable adapter ID")
        _require_sha256(self.adapter_weights_sha256, "adapter_weights_sha256")
        _require_sha256(self.artifact_sha256, "artifact_sha256")
        expected_sha256 = _sha256(_adapter_payload(self))
        if self.artifact_sha256 != expected_sha256:
            raise ValueError("artifact_sha256 does not match adapter inputs")
        if self.adapter_id != f"adapter_{expected_sha256[:16]}":
            raise ValueError("adapter_id does not match adapter inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SftArtifactPackage(JsonContract):
    """Research package manifest; never marks an adapter as production-approved."""

    package_id: str
    adapter_id: str
    base_model_id: str
    tokenizer_revision: str
    formatter_version: str
    dataset_prefix_id: str
    compute_report_id: str
    validation_sha256: str
    intended_status: str
    production_promoted: bool
    model_card_sha256: str

    @classmethod
    def create(
        cls,
        *,
        spec: SftRunSpec,
        adapter: AdapterArtifact,
        compute_report: ComputePilotReport,
    ) -> SftArtifactPackage:
        model_card = {
            "base_model_id": spec.candidate.model_id,
            "adapter_id": adapter.adapter_id,
            "dataset_prefix_id": spec.prefix.prefix_id,
            "validation_sha256": spec.validation_sha256,
            "limitations": (
                "Experimental Agentic EDA behavior adapter; "
                "publication is not production promotion."
            ),
            "production_promoted": False,
        }
        model_card_sha256 = _sha256(model_card)
        payload = {
            "adapter_id": adapter.adapter_id,
            "base_model_id": spec.candidate.model_id,
            "tokenizer_revision": spec.candidate.tokenizer_revision,
            "formatter_version": spec.formatter_version,
            "dataset_prefix_id": spec.prefix.prefix_id,
            "compute_report_id": compute_report.report_id,
            "validation_sha256": spec.validation_sha256,
            "intended_status": "experimental_research",
            "production_promoted": False,
            "model_card_sha256": model_card_sha256,
        }
        return cls(
            package_id=f"adapter_package_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if PACKAGE_ID_PATTERN.fullmatch(self.package_id) is None:
            raise ValueError("package_id must be a stable adapter package ID")
        if self.intended_status != "experimental_research":
            raise ValueError("intended_status must remain experimental_research")
        if self.production_promoted is not False:
            raise ValueError("Stage 11 cannot mark an adapter production-promoted")
        _require_sha256(self.validation_sha256, "validation_sha256")
        _require_sha256(self.model_card_sha256, "model_card_sha256")
        expected_id = _sha256(
            {
                "adapter_id": self.adapter_id,
                "base_model_id": self.base_model_id,
                "tokenizer_revision": self.tokenizer_revision,
                "formatter_version": self.formatter_version,
                "dataset_prefix_id": self.dataset_prefix_id,
                "compute_report_id": self.compute_report_id,
                "validation_sha256": self.validation_sha256,
                "intended_status": self.intended_status,
                "production_promoted": self.production_promoted,
                "model_card_sha256": self.model_card_sha256,
            }
        )
        if self.package_id != f"adapter_package_{expected_id[:16]}":
            raise ValueError("package_id does not match package manifest")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SftCampaignReport(JsonContract):
    """Compute-gated SFT result with adapter/package evidence or abort state."""

    schema_version: int
    run_id: str
    spec_id: str
    campaign_id: str
    compute_report_id: str
    status: TrainingCampaignStatus
    termination_reason: str
    actuals: SftTrainingActuals | None
    adapter_artifact: AdapterArtifact | None
    package_manifest: SftArtifactPackage | None
    report_sha256: str

    @classmethod
    def create(
        cls,
        *,
        spec: SftRunSpec,
        compute_report: ComputePilotReport,
        status: TrainingCampaignStatus,
        termination_reason: str,
        actuals: SftTrainingActuals | None,
        adapter_artifact: AdapterArtifact | None,
        package_manifest: SftArtifactPackage | None,
    ) -> SftCampaignReport:
        payload = _campaign_payload(
            spec=spec,
            compute_report=compute_report,
            status=status,
            termination_reason=termination_reason,
            actuals=actuals,
            adapter_artifact=adapter_artifact,
            package_manifest=package_manifest,
        )
        report_sha256 = _sha256(payload)
        return cls(
            schema_version=TRAINING_SCHEMA_VERSION,
            run_id=f"sft_run_{report_sha256[:16]}",
            spec_id=spec.spec_id,
            campaign_id=spec.campaign_id,
            compute_report_id=compute_report.report_id,
            status=status,
            termination_reason=termination_reason,
            actuals=actuals,
            adapter_artifact=adapter_artifact,
            package_manifest=package_manifest,
            report_sha256=report_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != TRAINING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {TRAINING_SCHEMA_VERSION}")
        if RUN_ID_PATTERN.fullmatch(self.run_id) is None:
            raise ValueError("run_id must be a stable SFT run ID")
        if not isinstance(self.status, TrainingCampaignStatus):
            raise TypeError("status must be a TrainingCampaignStatus")
        _require_nonempty(self.termination_reason, "termination_reason")
        if self.status is TrainingCampaignStatus.PASSED:
            if self.actuals is None or self.adapter_artifact is None or self.package_manifest is None:
                raise ValueError("passed SFT run requires actuals, adapter, and package")
            if not self.adapter_artifact.reload_succeeded:
                raise ValueError("passed SFT run requires successful adapter reload")
        if self.package_manifest is not None and self.adapter_artifact is None:
            raise ValueError("package manifest requires an adapter artifact")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(_campaign_instance_payload(self))
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match SFT campaign evidence")
        if self.run_id != f"sft_run_{expected_sha256[:16]}":
            raise ValueError("run_id does not match SFT campaign evidence")
        self.to_dict()


class SftBackend(Protocol):
    """Injected PEFT trainer boundary; the orchestrator owns all gating."""

    backend_id: str

    def train(self, spec: SftRunSpec) -> SftBackendResult:
        """Run the frozen PEFT training spec and return measured actuals."""


class DeterministicMockSftBackend:
    """Network-free fixture backend that exercises Stage 11 orchestration."""

    def __init__(self, *, backend_id: str, reload_succeeds: bool = True) -> None:
        _require_nonempty(backend_id, "backend_id")
        self.backend_id = backend_id
        self.reload_succeeds = reload_succeeds

    def train(self, spec: SftRunSpec) -> SftBackendResult:
        checkpoint_count = (
            spec.max_steps + spec.checkpoint_every_steps - 1
        ) // spec.checkpoint_every_steps
        checkpoint_ids = tuple(
            f"checkpoint_{index}_{_sha256({'spec_id': spec.spec_id, 'step': index})[:12]}"
            for index in range(1, checkpoint_count + 1)
        )
        actuals = SftTrainingActuals(
            steps_completed=spec.max_steps,
            training_tokens=spec.prefix.member_count * spec.candidate.context_tokens * 2,
            wall_clock_seconds=0.25 * spec.max_steps,
            peak_vram_mib=48_000,
            peak_system_ram_mib=12_000,
            checkpoint_ids=checkpoint_ids,
            final_training_loss=max(0.05, 1.0 / (spec.max_steps + 1)),
            reload_succeeded=self.reload_succeeds,
        )
        weights_sha256 = _sha256(
            {
                "backend_id": self.backend_id,
                "spec": spec.to_dict(),
                "actuals": actuals.to_dict(),
            }
        )
        return SftBackendResult(
            backend_id=self.backend_id,
            adapter_weights_sha256=weights_sha256,
            actuals=actuals,
        )


def run_parameter_efficient_sft(
    spec: SftRunSpec,
    *,
    compute_report: ComputePilotReport,
    backend: SftBackend,
) -> SftCampaignReport:
    """Run one PEFT campaign only after compute and reload gates pass."""
    if not isinstance(spec, SftRunSpec):
        raise TypeError("spec must be a SftRunSpec")
    if not isinstance(compute_report, ComputePilotReport):
        raise TypeError("compute_report must be a ComputePilotReport")
    backend_id = getattr(backend, "backend_id", None)
    if not isinstance(backend_id, str) or not backend_id.strip():
        raise ValueError("backend must expose a non-empty backend_id")
    if compute_report.candidate.candidate_id != spec.candidate.candidate_id:
        raise ValueError("compute candidate does not match SFT candidate")
    if compute_report.status is not ComputePilotStatus.PASSED:
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason="compute gate did not pass",
            actuals=None,
            adapter_artifact=None,
            package_manifest=None,
        )
    if compute_report.selected_branch not in (
        ComputeBranch.LOCAL_GPU,
        ComputeBranch.EXTERNAL_DATA_CENTER,
    ):
        raise ValueError("passed compute report must select an executable branch")
    if compute_report.smoke_metrics is None:
        raise ValueError("passed compute report requires smoke metrics")

    try:
        backend_result = backend.train(spec)
    except Exception as error:
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason=f"trainer backend failed: {type(error).__name__}",
            actuals=None,
            adapter_artifact=None,
            package_manifest=None,
        )
    if not isinstance(backend_result, SftBackendResult):
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason="trainer backend returned invalid result",
            actuals=None,
            adapter_artifact=None,
            package_manifest=None,
        )
    if backend_result.actuals.steps_completed != spec.max_steps:
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason="trainer stopped before the frozen step count",
            actuals=backend_result.actuals,
            adapter_artifact=None,
            package_manifest=None,
        )
    expected_checkpoints = (
        spec.max_steps + spec.checkpoint_every_steps - 1
    ) // spec.checkpoint_every_steps
    if len(backend_result.actuals.checkpoint_ids) != expected_checkpoints:
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason="trainer checkpoint cadence differs from the frozen cadence",
            actuals=backend_result.actuals,
            adapter_artifact=None,
            package_manifest=None,
        )

    adapter = AdapterArtifact.create(spec=spec, backend_result=backend_result)
    if not adapter.reload_succeeded:
        return SftCampaignReport.create(
            spec=spec,
            compute_report=compute_report,
            status=TrainingCampaignStatus.ABORTED,
            termination_reason="adapter reload smoke failed",
            actuals=backend_result.actuals,
            adapter_artifact=adapter,
            package_manifest=None,
        )
    package = SftArtifactPackage.create(
        spec=spec,
        adapter=adapter,
        compute_report=compute_report,
    )
    return SftCampaignReport.create(
        spec=spec,
        compute_report=compute_report,
        status=TrainingCampaignStatus.PASSED,
        termination_reason="PEFT run and adapter reload completed",
        actuals=backend_result.actuals,
        adapter_artifact=adapter,
        package_manifest=package,
    )


def _spec_payload(spec: SftRunSpec) -> dict[str, JSONValue]:
    return {
        "campaign_id": spec.campaign_id,
        "candidate": spec.candidate.to_dict(),
        "prefix": spec.prefix.to_dict(),
        "formatter_version": spec.formatter_version,
        "tokenizer_formatter_hash": spec.tokenizer_formatter_hash,
        "validation_scenario_ids": list(spec.validation_scenario_ids),
        "validation_sha256": spec.validation_sha256,
        "holdout_exposure_count": spec.holdout_exposure_count,
        "adapter": spec.adapter.to_dict(),
        "max_steps": spec.max_steps,
        "checkpoint_every_steps": spec.checkpoint_every_steps,
        "random_seed": spec.random_seed,
        "trainer_version": spec.trainer_version,
        "evaluation_hook_version": spec.evaluation_hook_version,
    }


def _adapter_payload(adapter: AdapterArtifact) -> dict[str, JSONValue]:
    return {
        "base_candidate_id": adapter.base_candidate_id,
        "prefix_id": adapter.prefix_id,
        "spec_id": adapter.spec_id,
        "backend_id": adapter.backend_id,
        "adapter_weights_sha256": adapter.adapter_weights_sha256,
        "tokenizer_revision": adapter.tokenizer_revision,
        "formatter_version": adapter.formatter_version,
        "reload_succeeded": adapter.reload_succeeded,
    }


def _campaign_payload(
    *,
    spec: SftRunSpec,
    compute_report: ComputePilotReport,
    status: TrainingCampaignStatus,
    termination_reason: str,
    actuals: SftTrainingActuals | None,
    adapter_artifact: AdapterArtifact | None,
    package_manifest: SftArtifactPackage | None,
) -> dict[str, JSONValue]:
    return {
        "spec_id": spec.spec_id,
        "campaign_id": spec.campaign_id,
        "compute_report_id": compute_report.report_id,
        "status": status.value,
        "termination_reason": termination_reason,
        "actuals": actuals.to_dict() if actuals is not None else None,
        "adapter_artifact": (
            adapter_artifact.to_dict() if adapter_artifact is not None else None
        ),
        "package_manifest": (
            package_manifest.to_dict() if package_manifest is not None else None
        ),
    }


def _campaign_instance_payload(report: SftCampaignReport) -> dict[str, JSONValue]:
    return {
        "spec_id": report.spec_id,
        "campaign_id": report.campaign_id,
        "compute_report_id": report.compute_report_id,
        "status": report.status.value,
        "termination_reason": report.termination_reason,
        "actuals": report.actuals.to_dict() if report.actuals is not None else None,
        "adapter_artifact": (
            report.adapter_artifact.to_dict()
            if report.adapter_artifact is not None
            else None
        ),
        "package_manifest": (
            report.package_manifest.to_dict()
            if report.package_manifest is not None
            else None
        ),
    }


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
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
