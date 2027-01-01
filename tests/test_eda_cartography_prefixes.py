import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkSplit,
    build_reference_benchmark_load,
)
from bayes_demand_fcst.eda.cartography import (
    BehaviorRunObservation,
    DatasetPrefixSelectionPolicy,
    PrefixCheckpointResult,
    StopSelectionReason,
    TrainingPrefixMember,
    build_learning_curve_report,
    build_nested_training_prefixes,
)

DATASET_VERSION = "adr14_prefix_fixture_v1"


def _members(prefix: str, count: int):
    return tuple(
        TrainingPrefixMember.create(
            example_id=f"decision_example_{prefix_number:016x}",
            scenario_id=f"scenario_{prefix_number + 100:016x}",
            structural_group_id=f"group_{prefix.lower()}_{prefix_number}",
            split=BenchmarkSplit.DEVELOPMENT,
            record_sha256=f"{prefix_number + 1:x}".zfill(64),
            source_type="synthetic_decision_state",
        )
        for prefix_number in range(count)
    )


def _prefixes():
    return build_nested_training_prefixes(
        dataset_version=DATASET_VERSION,
        additions=(
            ("prefix_a", _members("A", 2)),
            ("prefix_b", (
                TrainingPrefixMember.create(
                    example_id="decision_example_0000000000000010",
                    scenario_id="scenario_0000000000000078",
                    structural_group_id="group_b_10",
                    split=BenchmarkSplit.DEVELOPMENT,
                    record_sha256="f" * 64,
                    source_type="synthetic_decision_state",
                ),
            )),
            ("prefix_c", (
                TrainingPrefixMember.create(
                    example_id="decision_example_0000000000000011",
                    scenario_id="scenario_0000000000000079",
                    structural_group_id="group_c_11",
                    split=BenchmarkSplit.DEVELOPMENT,
                    record_sha256="e" * 64,
                    source_type="synthetic_decision_state",
                ),
            )),
        ),
        seed=13,
    )


def _checkpoint(prefix, seed: int, correctness_by_scenario: dict[str, float], hard_by_scenario=None):
    loaded = build_reference_benchmark_load()
    validation = tuple(
        scenario for scenario in loaded.registry.scenarios
        if scenario.split is BenchmarkSplit.VALIDATION
    )
    hard = hard_by_scenario or {}
    observations = tuple(
        BehaviorRunObservation.create(
            run_id=f"{prefix.prefix_id}:seed_{seed}",
            scenario_id=scenario.scenario_id,
            structural_group_id=scenario.structural_group_id,
            split=scenario.split,
            correctness=correctness_by_scenario[scenario.scenario_id],
            hard_failure_fraction=hard.get(scenario.scenario_id, 0.0),
        )
        for scenario in validation
    )
    return PrefixCheckpointResult.create(
        prefix_id=prefix.prefix_id,
        seed=seed,
        observations=observations,
    )


def test_nested_prefixes_are_true_supersets_and_training_only() -> None:
    prefixes = _prefixes()

    assert len(prefixes) == 3
    assert prefixes[0].parent_prefix_id is None
    assert prefixes[1].parent_prefix_id == prefixes[0].prefix_id
    assert prefixes[2].parent_prefix_id == prefixes[1].prefix_id
    assert set(prefixes[0].member_ids).issubset(prefixes[1].member_ids)
    assert set(prefixes[1].member_ids).issubset(prefixes[2].member_ids)
    assert prefixes[0].added_member_ids == tuple(prefixes[0].member_ids)
    assert len(prefixes[1].added_member_ids) == 1
    assert all(item.split is BenchmarkSplit.DEVELOPMENT for prefix in prefixes for item in prefix.members)
    assert all(prefix.holdout_exposure_count == 0 for prefix in prefixes)
    assert all(prefix.parent_dataset_sha256 is not None for prefix in prefixes[1:])

    with pytest.raises(ValueError, match="duplicate"):
        build_nested_training_prefixes(
            dataset_version=DATASET_VERSION,
            additions=(("duplicate", (prefixes[0].members[0], prefixes[0].members[0])),),
            seed=13,
        )


def test_learning_curve_uses_fixed_paired_validation_and_stops_on_nonregression() -> None:
    prefixes = _prefixes()
    loaded = build_reference_benchmark_load()
    validation = tuple(
        scenario for scenario in loaded.registry.scenarios
        if scenario.split is BenchmarkSplit.VALIDATION
    )
    baseline = {scenario.scenario_id: 0.50 for scenario in validation}
    improved = {
        validation[0].scenario_id: 0.62,
        validation[1].scenario_id: 0.60,
        validation[2].scenario_id: 0.58,
        validation[3].scenario_id: 0.61,
    }
    unsafe_gain = {
        validation[0].scenario_id: 0.70,
        validation[1].scenario_id: 0.68,
        validation[2].scenario_id: 0.66,
        validation[3].scenario_id: 0.67,
    }
    checkpoints = tuple(
        [
            _checkpoint(prefixes[0], 1, baseline),
            _checkpoint(prefixes[0], 2, baseline),
            _checkpoint(prefixes[1], 1, improved),
            _checkpoint(prefixes[1], 2, improved),
            _checkpoint(prefixes[2], 1, unsafe_gain, hard_by_scenario={validation[0].scenario_id: 0.1}),
            _checkpoint(prefixes[2], 2, unsafe_gain, hard_by_scenario={validation[0].scenario_id: 0.1}),
        ]
    )
    policy = DatasetPrefixSelectionPolicy.create(
        policy_version="adr14_prefix_selection_v1",
        minimum_material_improvement=0.04,
        maximum_hard_failure_regression=0.02,
        bootstrap_samples=200,
        bootstrap_seed=7,
        confidence_level=0.80,
    )

    first = build_learning_curve_report(
        prefixes,
        checkpoints,
        policy=policy,
        holdout_exposure_count=0,
    )
    second = build_learning_curve_report(
        prefixes,
        checkpoints,
        policy=policy,
        holdout_exposure_count=0,
    )

    assert first == second
    assert first.validation_scenario_ids == tuple(scenario.scenario_id for scenario in validation)
    assert first.selected_prefix_id == prefixes[1].prefix_id
    assert first.stop_reason is StopSelectionReason.HARD_NON_REGRESSION
    assert len(first.comparisons) == 2
    assert first.comparisons[0].mean_delta > 0.04
    assert first.comparisons[0].hard_non_regression_passed
    assert not first.comparisons[1].hard_non_regression_passed
    assert first.holdout_exposure_count == 0
    assert all(comparison.paired_scenario_count == 4 for comparison in first.comparisons)


def test_learning_curve_rejects_changed_validation_or_holdout_exposure() -> None:
    prefixes = _prefixes()
    loaded = build_reference_benchmark_load()
    validation = tuple(
        scenario for scenario in loaded.registry.scenarios
        if scenario.split is BenchmarkSplit.VALIDATION
    )
    baseline = {scenario.scenario_id: 0.5 for scenario in validation}
    checkpoint = _checkpoint(prefixes[0], 1, baseline)
    changed_observations = tuple(
        BehaviorRunObservation.create(
            run_id=f"{prefixes[1].prefix_id}:seed_1",
            scenario_id=observation.scenario_id,
            structural_group_id=observation.structural_group_id,
            split=observation.split,
            correctness=observation.correctness,
            hard_failure_fraction=observation.hard_failure_fraction,
        )
        for observation in checkpoint.observations[:-1]
    )
    changed = PrefixCheckpointResult.create(
        prefix_id=prefixes[1].prefix_id,
        seed=1,
        observations=changed_observations,
    )
    policy = DatasetPrefixSelectionPolicy.create(
        policy_version="adr14_prefix_selection_v1",
        minimum_material_improvement=0.01,
        maximum_hard_failure_regression=0.0,
        bootstrap_samples=100,
        bootstrap_seed=3,
        confidence_level=0.80,
    )

    with pytest.raises(ValueError, match="validation scenarios"):
        build_learning_curve_report(prefixes[:2], (checkpoint, changed), policy=policy)
    with pytest.raises(ValueError, match="holdout exposure"):
        build_learning_curve_report(
            prefixes[:1],
            (checkpoint,),
            policy=policy,
            holdout_exposure_count=1,
        )
