import pytest

from bayes_demand_fcst.eda.benchmark import BenchmarkSplit
from bayes_demand_fcst.eda.cartography import (
    AdapterConfig,
    ComputeBranch,
    ComputePilotPolicy,
    ComputePilotReport,
    ComputePilotStatus,
    ComputeSmokeMetrics,
    DeterministicMockSftBackend,
    GpuProfile,
    HostComputeSnapshot,
    SftRunSpec,
    TrainingCampaignStatus,
    TrainingCandidateSpec,
    TrainingPrefixMember,
    build_nested_training_prefixes,
    run_parameter_efficient_sft,
)


def _candidate() -> TrainingCandidateSpec:
    return TrainingCandidateSpec.create(
        model_id="fixture-model-8b",
        model_revision="revision-v1",
        tokenizer_revision="tokenizer-v1",
        parameter_count=8_000_000_000,
        quantization="4bit-nf4",
        attention_implementation="linear_attention_fixture",
        attention_verified=True,
        context_tokens=4096,
        trainable_modules=("q_proj", "v_proj"),
        optimizer="paged_adamw_8bit",
        micro_batch_size=1,
        effective_batch_size=8,
        gradient_checkpointing=True,
        runtime_backend="pytorch",
    )


def _prefix():
    member = TrainingPrefixMember.create(
        example_id="decision_example_00000000000000f1",
        scenario_id="scenario_00000000000000f2",
        structural_group_id="group_training_fixture",
        split=BenchmarkSplit.DEVELOPMENT,
        record_sha256="f" * 64,
        source_type="synthetic_decision_state",
    )
    return build_nested_training_prefixes(
        dataset_version="adr14_training_fixture_v1",
        additions=(("prefix_fixture", (member,)),),
        seed=31,
    )[0]


def _host() -> HostComputeSnapshot:
    return HostComputeSnapshot.create(
        host_id="fixture-training-host",
        platform="Linux-fixture",
        python_executable="/fixture/.venv/bin/python",
        python_version="3.12.0",
        package_versions={
            "torch": "2.8.0",
            "transformers": "4.55.0",
            "peft": "0.17.0",
            "bitsandbytes": "0.47.0",
            "accelerate": "1.10.0",
        },
        total_system_ram_mib=32768,
        free_disk_bytes=100_000_000_000,
        gpus=(
            GpuProfile(
                name="A100 80GB",
                total_memory_mib=81920,
                driver_version="999.0",
                cuda_runtime_version="12.8",
                cuda_available=True,
            ),
        ),
    )


def _policy() -> ComputePilotPolicy:
    return ComputePilotPolicy.create(
        policy_version="adr14_training_compute_v1",
        local_total_vram_mib=81920,
        required_local_headroom_mib=4096,
        local_max_wall_clock_seconds=300.0,
        local_max_checkpoint_bytes=5_000_000_000,
        external_max_direct_cost=20.0,
    )


def _compute_report(*, passed: bool = True) -> ComputePilotReport:
    candidate = _candidate()
    host = _host()
    policy = _policy()
    smoke = ComputeSmokeMetrics.create(
        model_load_completed=True,
        forward_completed=True,
        backward_completed=True,
        optimizer_step_completed=True,
        checkpoint_write_read_completed=True,
        peak_allocated_vram_mib=60000,
        peak_reserved_vram_mib=64000,
        peak_system_ram_mib=12000,
        checkpoint_bytes=1_500_000_000,
        wall_clock_seconds=90.0,
        training_tokens=4096,
    ) if passed else None
    return ComputePilotReport.create(
        candidate=candidate,
        host=host,
        policy=policy,
        status=ComputePilotStatus.PASSED if passed else ComputePilotStatus.ABORTED,
        selected_branch=ComputeBranch.LOCAL_GPU if passed else ComputeBranch.NO_ELIGIBLE_TARGET,
        termination_reason="local pilot fits frozen envelope" if passed else "trainer stack unavailable",
        smoke_metrics=smoke,
        measured_headroom_mib=17920 if passed else None,
        external_offer=None,
        projected_external_cost=None,
    )


def _spec() -> SftRunSpec:
    prefix = _prefix()
    return SftRunSpec.create(
        campaign_id="adr14_fixture_campaign_v1",
        candidate=_candidate(),
        prefix=prefix,
        formatter_version="adr14_prompt_formatter_v1",
        tokenizer_formatter_hash="a" * 64,
        validation_scenario_ids=(
            "scenario_0000000000000100",
            "scenario_0000000000000101",
        ),
        validation_sha256="b" * 64,
        holdout_exposure_count=0,
        adapter=AdapterConfig.create(
            adapter_type="lora",
            rank=16,
            alpha=32,
            dropout=0.05,
            target_modules=("q_proj", "v_proj"),
        ),
        max_steps=20,
        checkpoint_every_steps=5,
        random_seed=31,
        trainer_version="deterministic-mock-trainer-v1",
        evaluation_hook_version="adr14_validation_hook_v1",
    )


def test_sft_run_produces_reloadable_adapter_and_package_manifest() -> None:
    spec = _spec()
    compute = _compute_report(passed=True)
    backend = DeterministicMockSftBackend(backend_id="mock-peft-v1")

    first = run_parameter_efficient_sft(
        spec,
        compute_report=compute,
        backend=backend,
    )
    second = run_parameter_efficient_sft(
        spec,
        compute_report=compute,
        backend=backend,
    )

    assert first == second
    assert first.status is TrainingCampaignStatus.PASSED
    assert first.adapter_artifact is not None
    assert first.package_manifest is not None
    assert first.actuals is not None
    assert first.adapter_artifact.reload_succeeded
    assert first.adapter_artifact.base_candidate_id == spec.candidate.candidate_id
    assert first.adapter_artifact.prefix_id == spec.prefix.prefix_id
    assert first.package_manifest.adapter_id == first.adapter_artifact.adapter_id
    assert first.package_manifest.tokenizer_revision == spec.candidate.tokenizer_revision
    assert first.actuals.steps_completed == spec.max_steps
    assert len(first.actuals.checkpoint_ids) == 4
    assert first.actuals.final_training_loss < 1.0


def test_sft_refuses_aborted_compute_gate_without_invoking_backend() -> None:
    class MustNotRun:
        backend_id = "must-not-run"

        def train(self, spec):
            raise AssertionError("backend must not run after compute abort")

    report = run_parameter_efficient_sft(
        _spec(),
        compute_report=_compute_report(passed=False),
        backend=MustNotRun(),
    )

    assert report.status is TrainingCampaignStatus.ABORTED
    assert report.adapter_artifact is None
    assert report.package_manifest is None
    assert report.actuals is None
    assert report.termination_reason == "compute gate did not pass"


def test_sft_run_rejects_compute_candidate_drift_and_failed_reload() -> None:
    spec = _spec()
    compute = _compute_report(passed=True)
    drifted = TrainingCandidateSpec.create(
        model_id="different-model",
        model_revision=spec.candidate.model_revision,
        tokenizer_revision=spec.candidate.tokenizer_revision,
        parameter_count=spec.candidate.parameter_count,
        quantization=spec.candidate.quantization,
        attention_implementation=spec.candidate.attention_implementation,
        attention_verified=spec.candidate.attention_verified,
        context_tokens=spec.candidate.context_tokens,
        trainable_modules=spec.candidate.trainable_modules,
        optimizer=spec.candidate.optimizer,
        micro_batch_size=spec.candidate.micro_batch_size,
        effective_batch_size=spec.candidate.effective_batch_size,
        gradient_checkpointing=spec.candidate.gradient_checkpointing,
        runtime_backend=spec.candidate.runtime_backend,
    )
    drifted_compute = ComputePilotReport.create(
        candidate=drifted,
        host=compute.host,
        policy=compute.policy,
        status=compute.status,
        selected_branch=compute.selected_branch,
        termination_reason=compute.termination_reason,
        smoke_metrics=compute.smoke_metrics,
        measured_headroom_mib=compute.measured_headroom_mib,
        external_offer=compute.external_offer,
        projected_external_cost=compute.projected_external_cost,
    )
    with pytest.raises(ValueError, match="candidate"):
        run_parameter_efficient_sft(
            spec,
            compute_report=drifted_compute,
            backend=DeterministicMockSftBackend(backend_id="mock-peft-v1"),
        )

    failed_reload = run_parameter_efficient_sft(
        spec,
        compute_report=compute,
        backend=DeterministicMockSftBackend(
            backend_id="mock-peft-reload-failure-v1",
            reload_succeeds=False,
        ),
    )
    assert failed_reload.status is TrainingCampaignStatus.ABORTED
    assert failed_reload.adapter_artifact is not None
    assert not failed_reload.adapter_artifact.reload_succeeded
    assert failed_reload.package_manifest is None
    assert "reload" in failed_reload.termination_reason
