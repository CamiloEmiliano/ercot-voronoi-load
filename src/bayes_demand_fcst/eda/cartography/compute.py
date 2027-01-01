"""Compute manifests and bounded trainer feasibility pilots for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Callable

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

COMPUTE_SCHEMA_VERSION = 1
POLICY_ID_PATTERN = re.compile(r"compute_policy_[0-9a-f]{16}")
CANDIDATE_ID_PATTERN = re.compile(r"training_candidate_[0-9a-f]{16}")
HOST_ID_PATTERN = re.compile(r"compute_host_[0-9a-f]{16}")
OFFER_ID_PATTERN = re.compile(r"compute_offer_[0-9a-f]{16}")
SMOKE_ID_PATTERN = re.compile(r"compute_smoke_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"compute_pilot_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
)
_EXTERNAL_ESTIMATED_FULL_RUN_HOURS = 10.0 / 3.0


class ComputePilotError(ValueError):
    """A compute manifest or pilot violates the frozen feasibility policy."""


class ComputePilotStatus(StrEnum):
    PASSED = "passed"
    ABORTED = "aborted"


class ComputeBranch(StrEnum):
    LOCAL_GPU = "local_gpu"
    EXTERNAL_DATA_CENTER = "external_data_center"
    SMALLER_MODEL = "smaller_model"
    NO_ELIGIBLE_TARGET = "no_eligible_target"


@dataclass(frozen=True, slots=True)
class GpuProfile(JsonContract):
    """One GPU identity and measured capacity reported by the host."""

    name: str
    total_memory_mib: int
    driver_version: str
    cuda_runtime_version: str | None
    cuda_available: bool

    def __post_init__(self) -> None:
        _require_nonempty(self.name, "name")
        if type(self.total_memory_mib) is not int or self.total_memory_mib < 1:
            raise ValueError("total_memory_mib must be positive")
        _require_nonempty(self.driver_version, "driver_version")
        if self.cuda_runtime_version is not None:
            _require_nonempty(self.cuda_runtime_version, "cuda_runtime_version")
        if type(self.cuda_available) is not bool:
            raise TypeError("cuda_available must be bool")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class HostComputeSnapshot(JsonContract):
    """Measured local host, package, GPU, memory, and disk identity."""

    schema_version: int
    host_id: str
    host_label: str
    platform: str
    python_executable: str
    python_version: str
    package_versions: dict[str, str | None]
    total_system_ram_mib: int
    free_disk_bytes: int
    gpus: tuple[GpuProfile, ...]

    @classmethod
    def create(
        cls,
        *,
        host_id: str,
        platform: str,
        python_executable: str,
        python_version: str,
        package_versions: dict[str, str | None],
        total_system_ram_mib: int,
        free_disk_bytes: int,
        gpus: tuple[GpuProfile, ...],
    ) -> HostComputeSnapshot:
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            host_id=f"compute_host_{_sha256({
                'host_label': host_id,
                'platform': platform,
                'python_executable': python_executable,
                'python_version': python_version,
                'package_versions': package_versions,
                'total_system_ram_mib': total_system_ram_mib,
                'free_disk_bytes': free_disk_bytes,
                'gpus': [gpu.to_dict() for gpu in gpus],
            })[:16]}",
            host_label=host_id,
            platform=platform,
            python_executable=python_executable,
            python_version=python_version,
            package_versions=package_versions,
            total_system_ram_mib=total_system_ram_mib,
            free_disk_bytes=free_disk_bytes,
            gpus=gpus,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if HOST_ID_PATTERN.fullmatch(self.host_id) is None:
            raise ValueError("host_id must be a stable compute-host ID")
        for field, value in (
            ("host_label", self.host_label),
            ("platform", self.platform),
            ("python_executable", self.python_executable),
            ("python_version", self.python_version),
        ):
            _require_nonempty(value, field)
        if set(self.package_versions) != set(REQUIRED_PACKAGES):
            raise ValueError("package_versions must cover the complete trainer stack")
        if type(self.total_system_ram_mib) is not int or self.total_system_ram_mib < 1:
            raise ValueError("total_system_ram_mib must be positive")
        if type(self.free_disk_bytes) is not int or self.free_disk_bytes < 0:
            raise ValueError("free_disk_bytes must be non-negative")
        if any(not isinstance(gpu, GpuProfile) for gpu in self.gpus):
            raise TypeError("gpus must contain GpuProfile values")
        expected_id = _sha256(
            {
                "host_label": self.host_label,
                "platform": self.platform,
                "python_executable": self.python_executable,
                "python_version": self.python_version,
                "package_versions": self.package_versions,
                "total_system_ram_mib": self.total_system_ram_mib,
                "free_disk_bytes": self.free_disk_bytes,
                "gpus": [gpu.to_dict() for gpu in self.gpus],
            }
        )
        if self.host_id != f"compute_host_{expected_id[:16]}":
            raise ValueError("host_id does not match compute snapshot inputs")
        self.to_dict()

    @property
    def missing_packages(self) -> tuple[str, ...]:
        return tuple(name for name in REQUIRED_PACKAGES if self.package_versions[name] is None)


@dataclass(frozen=True, slots=True)
class TrainingCandidateSpec(JsonContract):
    """Exact model, tokenizer, attention, quantization, and optimizer identity."""

    schema_version: int
    candidate_id: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    parameter_count: int
    quantization: str
    attention_implementation: str
    attention_verified: bool
    context_tokens: int
    trainable_modules: tuple[str, ...]
    optimizer: str
    micro_batch_size: int
    effective_batch_size: int
    gradient_checkpointing: bool
    runtime_backend: str

    @classmethod
    def create(
        cls,
        *,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str,
        parameter_count: int,
        quantization: str,
        attention_implementation: str,
        attention_verified: bool,
        context_tokens: int,
        trainable_modules: tuple[str, ...],
        optimizer: str,
        micro_batch_size: int,
        effective_batch_size: int,
        gradient_checkpointing: bool,
        runtime_backend: str,
    ) -> TrainingCandidateSpec:
        payload = {
            "model_id": model_id,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
            "parameter_count": parameter_count,
            "quantization": quantization,
            "attention_implementation": attention_implementation,
            "attention_verified": attention_verified,
            "context_tokens": context_tokens,
            "trainable_modules": list(trainable_modules),
            "optimizer": optimizer,
            "micro_batch_size": micro_batch_size,
            "effective_batch_size": effective_batch_size,
            "gradient_checkpointing": gradient_checkpointing,
            "runtime_backend": runtime_backend,
        }
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            candidate_id=f"training_candidate_{_sha256(payload)[:16]}",
            model_id=model_id,
            model_revision=model_revision,
            tokenizer_revision=tokenizer_revision,
            parameter_count=parameter_count,
            quantization=quantization,
            attention_implementation=attention_implementation,
            attention_verified=attention_verified,
            context_tokens=context_tokens,
            trainable_modules=trainable_modules,
            optimizer=optimizer,
            micro_batch_size=micro_batch_size,
            effective_batch_size=effective_batch_size,
            gradient_checkpointing=gradient_checkpointing,
            runtime_backend=runtime_backend,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if CANDIDATE_ID_PATTERN.fullmatch(self.candidate_id) is None:
            raise ValueError("candidate_id must be a stable training candidate ID")
        for field, value in (
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("tokenizer_revision", self.tokenizer_revision),
            ("quantization", self.quantization),
            ("attention_implementation", self.attention_implementation),
            ("optimizer", self.optimizer),
            ("runtime_backend", self.runtime_backend),
        ):
            _require_nonempty(value, field)
        for field, value in (
            ("parameter_count", self.parameter_count),
            ("context_tokens", self.context_tokens),
            ("micro_batch_size", self.micro_batch_size),
            ("effective_batch_size", self.effective_batch_size),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.effective_batch_size < self.micro_batch_size:
            raise ValueError("effective_batch_size cannot be below micro_batch_size")
        if not self.trainable_modules:
            raise ValueError("trainable_modules cannot be empty")
        if len(set(self.trainable_modules)) != len(self.trainable_modules):
            raise ValueError("trainable_modules cannot contain duplicates")
        if type(self.attention_verified) is not bool or type(self.gradient_checkpointing) is not bool:
            raise TypeError("attention_verified and gradient_checkpointing must be bool")
        expected_id = _sha256(
            {
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "tokenizer_revision": self.tokenizer_revision,
                "parameter_count": self.parameter_count,
                "quantization": self.quantization,
                "attention_implementation": self.attention_implementation,
                "attention_verified": self.attention_verified,
                "context_tokens": self.context_tokens,
                "trainable_modules": list(self.trainable_modules),
                "optimizer": self.optimizer,
                "micro_batch_size": self.micro_batch_size,
                "effective_batch_size": self.effective_batch_size,
                "gradient_checkpointing": self.gradient_checkpointing,
                "runtime_backend": self.runtime_backend,
            }
        )
        if self.candidate_id != f"training_candidate_{expected_id[:16]}":
            raise ValueError("candidate_id does not match training candidate inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ComputePilotPolicy(JsonContract):
    """Frozen local memory, duration, checkpoint, and external-spend ceilings."""

    schema_version: int
    policy_id: str
    policy_version: str
    local_total_vram_mib: int
    required_local_headroom_mib: int
    local_max_wall_clock_seconds: float
    local_max_checkpoint_bytes: int
    external_max_direct_cost: float

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        local_total_vram_mib: int,
        required_local_headroom_mib: int,
        local_max_wall_clock_seconds: float,
        local_max_checkpoint_bytes: int,
        external_max_direct_cost: float,
    ) -> ComputePilotPolicy:
        payload = {
            "policy_version": policy_version,
            "local_total_vram_mib": local_total_vram_mib,
            "required_local_headroom_mib": required_local_headroom_mib,
            "local_max_wall_clock_seconds": local_max_wall_clock_seconds,
            "local_max_checkpoint_bytes": local_max_checkpoint_bytes,
            "external_max_direct_cost": external_max_direct_cost,
        }
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            policy_id=f"compute_policy_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if POLICY_ID_PATTERN.fullmatch(self.policy_id) is None:
            raise ValueError("policy_id must be a stable compute policy ID")
        _require_nonempty(self.policy_version, "policy_version")
        if type(self.local_total_vram_mib) is not int or self.local_total_vram_mib < 1:
            raise ValueError("local_total_vram_mib must be positive")
        if type(self.required_local_headroom_mib) is not int or self.required_local_headroom_mib < 1:
            raise ValueError("required_local_headroom_mib must be positive")
        if self.required_local_headroom_mib >= self.local_total_vram_mib:
            raise ValueError("required headroom must be below total VRAM")
        if not math.isfinite(self.local_max_wall_clock_seconds) or self.local_max_wall_clock_seconds <= 0:
            raise ValueError("local_max_wall_clock_seconds must be finite and positive")
        if type(self.local_max_checkpoint_bytes) is not int or self.local_max_checkpoint_bytes < 1:
            raise ValueError("local_max_checkpoint_bytes must be positive")
        if not math.isfinite(self.external_max_direct_cost) or self.external_max_direct_cost < 0:
            raise ValueError("external_max_direct_cost must be finite and non-negative")
        expected_id = _sha256(
            {
                "policy_version": self.policy_version,
                "local_total_vram_mib": self.local_total_vram_mib,
                "required_local_headroom_mib": self.required_local_headroom_mib,
                "local_max_wall_clock_seconds": self.local_max_wall_clock_seconds,
                "local_max_checkpoint_bytes": self.local_max_checkpoint_bytes,
                "external_max_direct_cost": self.external_max_direct_cost,
            }
        )
        if self.policy_id != f"compute_policy_{expected_id[:16]}":
            raise ValueError("policy_id does not match compute policy inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ExternalComputeOffer(JsonContract):
    """Quoted external host with explicit data-center trust verification."""

    schema_version: int
    offer_id: str
    provider: str
    listing_id: str
    host_identity: str
    data_center_verified: bool
    gpu_name: str
    gpu_memory_mib: int
    quoted_rate_per_hour: float

    @classmethod
    def create(
        cls,
        *,
        provider: str,
        listing_id: str,
        host_identity: str,
        data_center_verified: bool,
        gpu_name: str,
        gpu_memory_mib: int,
        quoted_rate_per_hour: float,
    ) -> ExternalComputeOffer:
        payload = {
            "provider": provider,
            "listing_id": listing_id,
            "host_identity": host_identity,
            "data_center_verified": data_center_verified,
            "gpu_name": gpu_name,
            "gpu_memory_mib": gpu_memory_mib,
            "quoted_rate_per_hour": quoted_rate_per_hour,
        }
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            offer_id=f"compute_offer_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if OFFER_ID_PATTERN.fullmatch(self.offer_id) is None:
            raise ValueError("offer_id must be a stable compute-offer ID")
        for field, value in (
            ("provider", self.provider),
            ("listing_id", self.listing_id),
            ("host_identity", self.host_identity),
            ("gpu_name", self.gpu_name),
        ):
            _require_nonempty(value, field)
        if type(self.data_center_verified) is not bool:
            raise TypeError("data_center_verified must be bool")
        if type(self.gpu_memory_mib) is not int or self.gpu_memory_mib < 1:
            raise ValueError("gpu_memory_mib must be positive")
        if not math.isfinite(self.quoted_rate_per_hour) or self.quoted_rate_per_hour <= 0:
            raise ValueError("quoted_rate_per_hour must be finite and positive")
        expected_id = _sha256(
            {
                "provider": self.provider,
                "listing_id": self.listing_id,
                "host_identity": self.host_identity,
                "data_center_verified": self.data_center_verified,
                "gpu_name": self.gpu_name,
                "gpu_memory_mib": self.gpu_memory_mib,
                "quoted_rate_per_hour": self.quoted_rate_per_hour,
            }
        )
        if self.offer_id != f"compute_offer_{expected_id[:16]}":
            raise ValueError("offer_id does not match compute offer inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ComputeSmokeMetrics(JsonContract):
    """Measured bounded forward/backward/optimizer/checkpoint smoke evidence."""

    schema_version: int
    smoke_id: str
    model_load_completed: bool
    forward_completed: bool
    backward_completed: bool
    optimizer_step_completed: bool
    checkpoint_write_read_completed: bool
    peak_allocated_vram_mib: int
    peak_reserved_vram_mib: int
    peak_system_ram_mib: int
    checkpoint_bytes: int
    wall_clock_seconds: float
    training_tokens: int
    smoke_sha256: str

    @classmethod
    def create(
        cls,
        *,
        model_load_completed: bool,
        forward_completed: bool,
        backward_completed: bool,
        optimizer_step_completed: bool,
        checkpoint_write_read_completed: bool,
        peak_allocated_vram_mib: int,
        peak_reserved_vram_mib: int,
        peak_system_ram_mib: int,
        checkpoint_bytes: int,
        wall_clock_seconds: float,
        training_tokens: int,
    ) -> ComputeSmokeMetrics:
        payload = {
            "model_load_completed": model_load_completed,
            "forward_completed": forward_completed,
            "backward_completed": backward_completed,
            "optimizer_step_completed": optimizer_step_completed,
            "checkpoint_write_read_completed": checkpoint_write_read_completed,
            "peak_allocated_vram_mib": peak_allocated_vram_mib,
            "peak_reserved_vram_mib": peak_reserved_vram_mib,
            "peak_system_ram_mib": peak_system_ram_mib,
            "checkpoint_bytes": checkpoint_bytes,
            "wall_clock_seconds": wall_clock_seconds,
            "training_tokens": training_tokens,
        }
        smoke_sha256 = _sha256(payload)
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            smoke_id=f"compute_smoke_{smoke_sha256[:16]}",
            **payload,
            smoke_sha256=smoke_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if SMOKE_ID_PATTERN.fullmatch(self.smoke_id) is None:
            raise ValueError("smoke_id must be a stable compute smoke ID")
        for field, value in (
            ("model_load_completed", self.model_load_completed),
            ("forward_completed", self.forward_completed),
            ("backward_completed", self.backward_completed),
            ("optimizer_step_completed", self.optimizer_step_completed),
            ("checkpoint_write_read_completed", self.checkpoint_write_read_completed),
        ):
            if type(value) is not bool:
                raise TypeError(f"{field} must be bool")
        for field, value in (
            ("peak_allocated_vram_mib", self.peak_allocated_vram_mib),
            ("peak_reserved_vram_mib", self.peak_reserved_vram_mib),
            ("peak_system_ram_mib", self.peak_system_ram_mib),
            ("checkpoint_bytes", self.checkpoint_bytes),
            ("training_tokens", self.training_tokens),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if self.peak_allocated_vram_mib > self.peak_reserved_vram_mib:
            raise ValueError("reserved VRAM cannot be below allocated VRAM")
        if not math.isfinite(self.wall_clock_seconds) or self.wall_clock_seconds < 0:
            raise ValueError("wall_clock_seconds must be finite and non-negative")
        _require_sha256(self.smoke_sha256, "smoke_sha256")
        expected_sha256 = _sha256(_smoke_payload(self))
        if self.smoke_sha256 != expected_sha256:
            raise ValueError("smoke_sha256 does not match smoke metrics")
        if self.smoke_id != f"compute_smoke_{expected_sha256[:16]}":
            raise ValueError("smoke_id does not match smoke metrics")
        self.to_dict()

    @property
    def tokens_per_second(self) -> float:
        if self.wall_clock_seconds == 0:
            return 0.0
        return self.training_tokens / self.wall_clock_seconds


@dataclass(frozen=True, slots=True)
class ComputePilotReport(JsonContract):
    """Terminal local pilot result and selected compute branch."""

    schema_version: int
    report_id: str
    candidate: TrainingCandidateSpec
    host: HostComputeSnapshot
    policy: ComputePilotPolicy
    status: ComputePilotStatus
    selected_branch: ComputeBranch
    termination_reason: str
    smoke_metrics: ComputeSmokeMetrics | None
    measured_headroom_mib: int | None
    external_offer: ExternalComputeOffer | None
    projected_external_cost: float | None
    report_sha256: str

    @classmethod
    def create(
        cls,
        *,
        candidate: TrainingCandidateSpec,
        host: HostComputeSnapshot,
        policy: ComputePilotPolicy,
        status: ComputePilotStatus,
        selected_branch: ComputeBranch,
        termination_reason: str,
        smoke_metrics: ComputeSmokeMetrics | None,
        measured_headroom_mib: int | None,
        external_offer: ExternalComputeOffer | None,
        projected_external_cost: float | None,
    ) -> ComputePilotReport:
        payload = _pilot_report_payload(
            candidate=candidate,
            host=host,
            policy=policy,
            status=status,
            selected_branch=selected_branch,
            termination_reason=termination_reason,
            smoke_metrics=smoke_metrics,
            measured_headroom_mib=measured_headroom_mib,
            external_offer=external_offer,
            projected_external_cost=projected_external_cost,
        )
        report_sha256 = _sha256(payload)
        return cls(
            schema_version=COMPUTE_SCHEMA_VERSION,
            report_id=f"compute_pilot_{report_sha256[:16]}",
            candidate=candidate,
            host=host,
            policy=policy,
            status=status,
            selected_branch=selected_branch,
            termination_reason=termination_reason,
            smoke_metrics=smoke_metrics,
            measured_headroom_mib=measured_headroom_mib,
            external_offer=external_offer,
            projected_external_cost=projected_external_cost,
            report_sha256=report_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != COMPUTE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COMPUTE_SCHEMA_VERSION}")
        if REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable compute pilot ID")
        if not isinstance(self.status, ComputePilotStatus):
            raise TypeError("status must be a ComputePilotStatus")
        if not isinstance(self.selected_branch, ComputeBranch):
            raise TypeError("selected_branch must be a ComputeBranch")
        _require_nonempty(self.termination_reason, "termination_reason")
        if self.measured_headroom_mib is not None and self.measured_headroom_mib < 0:
            raise ValueError("measured_headroom_mib cannot be negative")
        if self.projected_external_cost is not None and (
            not math.isfinite(self.projected_external_cost)
            or self.projected_external_cost < 0
        ):
            raise ValueError("projected_external_cost must be finite and non-negative")
        if self.status is ComputePilotStatus.PASSED and self.selected_branch is not ComputeBranch.LOCAL_GPU:
            raise ValueError("passed local pilot must select local_gpu")
        if self.status is ComputePilotStatus.PASSED and self.smoke_metrics is None:
            raise ValueError("passed pilot requires measured smoke metrics")
        if self.selected_branch is ComputeBranch.EXTERNAL_DATA_CENTER and self.external_offer is None:
            raise ValueError("external branch requires a compute offer")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(
            _pilot_report_payload(
                candidate=self.candidate,
                host=self.host,
                policy=self.policy,
                status=self.status,
                selected_branch=self.selected_branch,
                termination_reason=self.termination_reason,
                smoke_metrics=self.smoke_metrics,
                measured_headroom_mib=self.measured_headroom_mib,
                external_offer=self.external_offer,
                projected_external_cost=self.projected_external_cost,
            )
        )
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match compute pilot evidence")
        if self.report_id != f"compute_pilot_{expected_sha256[:16]}":
            raise ValueError("report_id does not match compute pilot evidence")
        self.to_dict()


ComputeSmokeRunner = Callable[[TrainingCandidateSpec, HostComputeSnapshot], ComputeSmokeMetrics]


def probe_local_compute_environment() -> HostComputeSnapshot:
    """Probe the selected interpreter, installed trainer stack, and visible GPU."""
    package_versions = {
        name: _distribution_version(name) for name in REQUIRED_PACKAGES
    }
    cuda_version: str | None = None
    cuda_available = False
    try:
        import torch

        cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass
    gpus = _probe_nvidia_gpus(cuda_runtime_version=cuda_version, cuda_available=cuda_available)
    return HostComputeSnapshot.create(
        host_id=platform.node() or "local-host",
        platform=platform.platform(),
        python_executable=sys.executable,
        python_version=platform.python_version(),
        package_versions=package_versions,
        total_system_ram_mib=_total_system_ram_mib(),
        free_disk_bytes=shutil.disk_usage(Path.cwd()).free,
        gpus=gpus,
    )


def run_compute_feasibility_pilot(
    *,
    candidate: TrainingCandidateSpec,
    host: HostComputeSnapshot,
    policy: ComputePilotPolicy,
    smoke_runner: ComputeSmokeRunner,
    external_offer: ExternalComputeOffer | None = None,
) -> ComputePilotReport:
    """Run one bounded local pilot or select a verified fallback branch."""
    projected_cost = (
        external_offer.quoted_rate_per_hour * _EXTERNAL_ESTIMATED_FULL_RUN_HOURS
        if external_offer is not None
        else None
    )
    abort_reasons: list[str] = []
    if not candidate.attention_verified:
        abort_reasons.append("attention implementation is not verified")
    if host.missing_packages:
        abort_reasons.append(
            "missing trainer packages: " + ", ".join(host.missing_packages)
        )
    if not any(gpu.cuda_available for gpu in host.gpus):
        abort_reasons.append("no CUDA-visible local GPU")
    if abort_reasons:
        return _aborted_report(
            candidate,
            host,
            policy,
            external_offer,
            projected_cost,
            "; ".join(abort_reasons),
        )

    try:
        smoke = smoke_runner(candidate, host)
    except Exception as error:
        return _aborted_report(
            candidate,
            host,
            policy,
            external_offer,
            projected_cost,
            f"bounded smoke runner failed: {type(error).__name__}",
        )
    if not isinstance(smoke, ComputeSmokeMetrics):
        raise ComputePilotError("smoke_runner must return ComputeSmokeMetrics")
    local_gpu = max(host.gpus, key=lambda gpu: gpu.total_memory_mib)
    failures: list[str] = []
    required_steps = (
        smoke.model_load_completed,
        smoke.forward_completed,
        smoke.backward_completed,
        smoke.optimizer_step_completed,
        smoke.checkpoint_write_read_completed,
    )
    if not all(required_steps):
        failures.append("smoke path did not complete every required training step")
    allowed_peak = policy.local_total_vram_mib - policy.required_local_headroom_mib
    if smoke.peak_reserved_vram_mib > allowed_peak:
        failures.append("peak reserved VRAM exceeds the local envelope")
    if smoke.wall_clock_seconds > policy.local_max_wall_clock_seconds:
        failures.append("pilot wall-clock exceeds the frozen local limit")
    if smoke.checkpoint_bytes > policy.local_max_checkpoint_bytes:
        failures.append("checkpoint bytes exceed the frozen local limit")
    if local_gpu.total_memory_mib < policy.local_total_vram_mib:
        failures.append("visible GPU memory is below the configured local total")
    measured_headroom = local_gpu.total_memory_mib - smoke.peak_reserved_vram_mib
    if failures:
        return _aborted_report(
            candidate,
            host,
            policy,
            external_offer,
            projected_cost,
            "; ".join(failures),
            smoke_metrics=smoke,
            measured_headroom_mib=measured_headroom,
        )
    return ComputePilotReport.create(
        candidate=candidate,
        host=host,
        policy=policy,
        status=ComputePilotStatus.PASSED,
        selected_branch=ComputeBranch.LOCAL_GPU,
        termination_reason="local pilot fits frozen envelope",
        smoke_metrics=smoke,
        measured_headroom_mib=measured_headroom,
        external_offer=external_offer,
        projected_external_cost=projected_cost,
    )


def _aborted_report(
    candidate: TrainingCandidateSpec,
    host: HostComputeSnapshot,
    policy: ComputePilotPolicy,
    external_offer: ExternalComputeOffer | None,
    projected_cost: float | None,
    reason: str,
    *,
    smoke_metrics: ComputeSmokeMetrics | None = None,
    measured_headroom_mib: int | None = None,
) -> ComputePilotReport:
    branch = ComputeBranch.NO_ELIGIBLE_TARGET
    if external_offer is not None:
        external_errors = _external_offer_errors(external_offer, projected_cost, policy)
        if not external_errors:
            branch = ComputeBranch.EXTERNAL_DATA_CENTER
        else:
            reason = f"{reason}; external branch rejected: {'; '.join(external_errors)}"
    return ComputePilotReport.create(
        candidate=candidate,
        host=host,
        policy=policy,
        status=ComputePilotStatus.ABORTED,
        selected_branch=branch,
        termination_reason=reason,
        smoke_metrics=smoke_metrics,
        measured_headroom_mib=measured_headroom_mib,
        external_offer=external_offer,
        projected_external_cost=projected_cost,
    )


def _external_offer_errors(
    offer: ExternalComputeOffer,
    projected_cost: float | None,
    policy: ComputePilotPolicy,
) -> tuple[str, ...]:
    errors: list[str] = []
    if not offer.data_center_verified:
        errors.append("data-center trust verification is required")
    if "a100" not in offer.gpu_name.lower():
        errors.append("external baseline must be A100 80GB")
    if offer.gpu_memory_mib < 80 * 1024:
        errors.append("external A100 memory is below 80 GiB")
    if projected_cost is None:
        errors.append("external projected cost is missing")
    elif projected_cost > policy.external_max_direct_cost:
        errors.append("projected external cost exceeds the spend cap")
    return tuple(errors)


def _probe_nvidia_gpus(
    *,
    cuda_runtime_version: str | None,
    cuda_available: bool,
) -> tuple[GpuProfile, ...]:
    try:
        completed = subprocess.run(
            (
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ),
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ()
    profiles: list[GpuProfile] = []
    for line in completed.stdout.splitlines():
        parts = tuple(part.strip() for part in line.split(","))
        if len(parts) != 3:
            continue
        try:
            memory_mib = int(float(parts[1]))
        except ValueError:
            continue
        profiles.append(
            GpuProfile(
                name=parts[0],
                total_memory_mib=memory_mib,
                driver_version=parts[2],
                cuda_runtime_version=cuda_runtime_version,
                cuda_available=cuda_available,
            )
        )
    return tuple(profiles)


def _distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _total_system_ram_mib() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 1


def _smoke_payload(metrics: ComputeSmokeMetrics) -> dict[str, JSONValue]:
    return {
        "model_load_completed": metrics.model_load_completed,
        "forward_completed": metrics.forward_completed,
        "backward_completed": metrics.backward_completed,
        "optimizer_step_completed": metrics.optimizer_step_completed,
        "checkpoint_write_read_completed": metrics.checkpoint_write_read_completed,
        "peak_allocated_vram_mib": metrics.peak_allocated_vram_mib,
        "peak_reserved_vram_mib": metrics.peak_reserved_vram_mib,
        "peak_system_ram_mib": metrics.peak_system_ram_mib,
        "checkpoint_bytes": metrics.checkpoint_bytes,
        "wall_clock_seconds": metrics.wall_clock_seconds,
        "training_tokens": metrics.training_tokens,
    }


def _pilot_report_payload(
    *,
    candidate: TrainingCandidateSpec,
    host: HostComputeSnapshot,
    policy: ComputePilotPolicy,
    status: ComputePilotStatus,
    selected_branch: ComputeBranch,
    termination_reason: str,
    smoke_metrics: ComputeSmokeMetrics | None,
    measured_headroom_mib: int | None,
    external_offer: ExternalComputeOffer | None,
    projected_external_cost: float | None,
) -> dict[str, JSONValue]:
    return {
        "candidate": candidate.to_dict(),
        "host": host.to_dict(),
        "policy": policy.to_dict(),
        "status": status.value,
        "selected_branch": selected_branch.value,
        "termination_reason": termination_reason,
        "smoke_metrics": smoke_metrics.to_dict() if smoke_metrics is not None else None,
        "measured_headroom_mib": measured_headroom_mib,
        "external_offer": external_offer.to_dict() if external_offer is not None else None,
        "projected_external_cost": projected_external_cost,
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
