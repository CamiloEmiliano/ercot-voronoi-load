import pytest

from bayes_demand_fcst.eda.cartography import (
    ComputeBranch,
    ComputePilotPolicy,
    ComputePilotStatus,
    ComputeSmokeMetrics,
    ExternalComputeOffer,
    GpuProfile,
    HostComputeSnapshot,
    TrainingCandidateSpec,
    probe_local_compute_environment,
    run_compute_feasibility_pilot,
)


def _candidate(*, attention_verified: bool = True) -> TrainingCandidateSpec:
    return TrainingCandidateSpec.create(
        model_id="fixture-model-8b",
        model_revision="revision-v1",
        tokenizer_revision="tokenizer-v1",
        parameter_count=8_000_000_000,
        quantization="4bit-nf4",
        attention_implementation="linear_attention_fixture",
        attention_verified=attention_verified,
        context_tokens=4096,
        trainable_modules=("q_proj", "v_proj"),
        optimizer="paged_adamw_8bit",
        micro_batch_size=1,
        effective_batch_size=8,
        gradient_checkpointing=True,
        runtime_backend="pytorch",
    )


def _policy() -> ComputePilotPolicy:
    return ComputePilotPolicy.create(
        policy_version="adr14_compute_policy_v1",
        local_total_vram_mib=8192,
        required_local_headroom_mib=512,
        local_max_wall_clock_seconds=120.0,
        local_max_checkpoint_bytes=2_000_000_000,
        external_max_direct_cost=20.0,
    )


def _host(*, packages_complete: bool) -> HostComputeSnapshot:
    packages = {
        "torch": "2.8.0" if packages_complete else None,
        "transformers": "4.55.0" if packages_complete else None,
        "peft": "0.17.0" if packages_complete else None,
        "bitsandbytes": "0.47.0" if packages_complete else None,
        "accelerate": "1.10.0" if packages_complete else None,
    }
    return HostComputeSnapshot.create(
        host_id="fixture-local-host",
        platform="Linux-fixture",
        python_executable="/fixture/.venv/bin/python",
        python_version="3.12.0",
        package_versions=packages,
        total_system_ram_mib=32768,
        free_disk_bytes=100_000_000_000,
        gpus=(
            GpuProfile(
                name="NVIDIA GeForce RTX 3070 Laptop GPU",
                total_memory_mib=8192,
                driver_version="577.00",
                cuda_runtime_version="12.8" if packages_complete else None,
                cuda_available=packages_complete,
            ),
        ),
    )


def _offer(*, verified: bool = True) -> ExternalComputeOffer:
    return ExternalComputeOffer.create(
        provider="fixture-rental",
        listing_id="listing-a100-v1",
        host_identity="data-center-host-v1",
        data_center_verified=verified,
        gpu_name="A100 80GB",
        gpu_memory_mib=81920,
        quoted_rate_per_hour=1.5,
    )


def _passing_smoke(spec: TrainingCandidateSpec, host: HostComputeSnapshot) -> ComputeSmokeMetrics:
    return ComputeSmokeMetrics.create(
        model_load_completed=True,
        forward_completed=True,
        backward_completed=True,
        optimizer_step_completed=True,
        checkpoint_write_read_completed=True,
        peak_allocated_vram_mib=6100,
        peak_reserved_vram_mib=6650,
        peak_system_ram_mib=5200,
        checkpoint_bytes=1_200_000_000,
        wall_clock_seconds=75.0,
        training_tokens=4096,
    )


def test_actual_local_environment_probe_is_deterministic_shape() -> None:
    first = probe_local_compute_environment()
    second = probe_local_compute_environment()

    assert first.platform
    assert first.python_version
    assert first.python_executable
    assert set(first.package_versions) == {
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
    }
    assert first.package_versions == second.package_versions


def test_incomplete_local_stack_aborts_without_trial_and_selects_verified_external_branch() -> None:
    report = run_compute_feasibility_pilot(
        candidate=_candidate(),
        host=_host(packages_complete=False),
        policy=_policy(),
        smoke_runner=_passing_smoke,
        external_offer=_offer(),
    )

    assert report.status is ComputePilotStatus.ABORTED
    assert report.selected_branch is ComputeBranch.EXTERNAL_DATA_CENTER
    assert report.smoke_metrics is None
    assert "missing trainer packages" in report.termination_reason
    assert report.external_offer == _offer()
    assert report.projected_external_cost == 5.0


def test_complete_exact_stack_passes_only_with_measured_headroom_and_checkpoint() -> None:
    report = run_compute_feasibility_pilot(
        candidate=_candidate(),
        host=_host(packages_complete=True),
        policy=_policy(),
        smoke_runner=_passing_smoke,
    )

    assert report.status is ComputePilotStatus.PASSED
    assert report.selected_branch is ComputeBranch.LOCAL_GPU
    assert report.smoke_metrics is not None
    assert report.smoke_metrics.forward_completed
    assert report.smoke_metrics.backward_completed
    assert report.smoke_metrics.optimizer_step_completed
    assert report.smoke_metrics.checkpoint_write_read_completed
    assert report.measured_headroom_mib == 1542
    assert report.termination_reason == "local pilot fits frozen envelope"


def test_unverified_candidate_or_non_data_center_offer_cannot_pass() -> None:
    aborted = run_compute_feasibility_pilot(
        candidate=_candidate(attention_verified=False),
        host=_host(packages_complete=True),
        policy=_policy(),
        smoke_runner=_passing_smoke,
        external_offer=_offer(verified=True),
    )
    assert aborted.status is ComputePilotStatus.ABORTED
    assert aborted.selected_branch is ComputeBranch.EXTERNAL_DATA_CENTER
    assert "attention implementation" in aborted.termination_reason

    rejected_external = run_compute_feasibility_pilot(
        candidate=_candidate(),
        host=_host(packages_complete=False),
        policy=_policy(),
        smoke_runner=_passing_smoke,
        external_offer=_offer(verified=False),
    )
    assert rejected_external.status is ComputePilotStatus.ABORTED
    assert rejected_external.selected_branch is ComputeBranch.NO_ELIGIBLE_TARGET
    assert "data-center" in rejected_external.termination_reason


def test_external_cost_cap_and_gpu_identity_are_hard_gates() -> None:
    expensive = ExternalComputeOffer.create(
        provider="fixture-rental",
        listing_id="expensive-a100",
        host_identity="data-center-host-v2",
        data_center_verified=True,
        gpu_name="A100 80GB",
        gpu_memory_mib=81920,
        quoted_rate_per_hour=100.0,
    )
    report = run_compute_feasibility_pilot(
        candidate=_candidate(),
        host=_host(packages_complete=False),
        policy=_policy(),
        smoke_runner=_passing_smoke,
        external_offer=expensive,
    )

    assert report.status is ComputePilotStatus.ABORTED
    assert report.selected_branch is ComputeBranch.NO_ELIGIBLE_TARGET
    assert "spend cap" in report.termination_reason
