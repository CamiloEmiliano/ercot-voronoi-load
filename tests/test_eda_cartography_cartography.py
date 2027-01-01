import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkSplit,
    build_reference_benchmark_load,
    build_reference_prompt_experiment,
)
from bayes_demand_fcst.eda.cartography import (
    BehaviorRegionKind,
    BehaviorRunObservation,
    build_behavior_cartography,
    observations_from_evaluation_report,
)


def _observation(run_id, scenario, correctness: float, hard_failure_fraction: float = 0.0):
    return BehaviorRunObservation.create(
        run_id=run_id,
        scenario_id=scenario.scenario_id,
        structural_group_id=scenario.structural_group_id,
        split=scenario.split,
        correctness=correctness,
        hard_failure_fraction=hard_failure_fraction,
    )


def test_cartography_maps_regions_reproducibly_and_selects_development_target() -> None:
    loaded = build_reference_benchmark_load()
    development = tuple(
        scenario for scenario in loaded.registry.scenarios
        if scenario.split is BenchmarkSplit.DEVELOPMENT
    )
    nondevelopment = tuple(
        scenario for scenario in loaded.registry.scenarios
        if scenario.split is not BenchmarkSplit.DEVELOPMENT
    )
    observations = tuple(
        [
            _observation("run_a", development[0], 0.98),
            _observation("run_b", development[0], 0.96),
            _observation("run_a", development[1], 0.42, 0.5),
            _observation("run_b", development[1], 0.34, 0.5),
            _observation("run_a", development[2], 0.88),
            _observation("run_b", development[2], 0.46, 0.25),
            *(
                _observation("run_a", scenario, 0.95)
                for scenario in nondevelopment
            ),
            *(
                _observation("run_b", scenario, 0.91)
                for scenario in nondevelopment
            ),
        ]
    )

    first = build_behavior_cartography(loaded, observations)
    second = build_behavior_cartography(loaded, observations)

    assert first == second
    by_group = {region.structural_group_id: region for region in first.regions}
    assert by_group[development[0].structural_group_id].region_kind is BehaviorRegionKind.EASY
    assert by_group[development[1].structural_group_id].region_kind is BehaviorRegionKind.HARD_TO_LEARN
    assert by_group[development[2].structural_group_id].region_kind is BehaviorRegionKind.UNSTABLE
    assert by_group[development[3].structural_group_id].region_kind is BehaviorRegionKind.UNCOVERED
    assert first.augmentation_target.split is BenchmarkSplit.DEVELOPMENT
    assert first.augmentation_target.structural_group_id == development[3].structural_group_id
    assert first.augmentation_target.priority_score > 0
    assert "uncovered" in first.augmentation_target.rationale.lower()
    assert first.uncovered_group_ids == (development[3].structural_group_id,)


def test_adr13_evaluation_reports_convert_to_cartography_observations() -> None:
    experiment = build_reference_prompt_experiment()

    observations = observations_from_evaluation_report(
        experiment.baseline_development.evaluation
    )

    assert len(observations) == 4
    assert {item.split for item in observations} == {BenchmarkSplit.DEVELOPMENT}
    assert all(0.0 <= item.correctness <= 1.0 for item in observations)
    assert all(item.run_id == experiment.baseline_development.run_manifest.run_id for item in observations)


def test_cartography_rejects_unknown_or_duplicate_run_scenario_observations() -> None:
    loaded = build_reference_benchmark_load()
    scenario = loaded.registry.scenarios[0]
    observation = _observation("run_a", scenario, 0.9)

    with pytest.raises(ValueError, match="duplicate"):
        build_behavior_cartography(loaded, (observation, observation))

    unknown = _observation("run_a", scenario, 0.9)
    with pytest.raises(ValueError, match="scenario"):
        build_behavior_cartography(
            loaded,
            (unknown.__class__.create(
                run_id=unknown.run_id,
                scenario_id="scenario_ffffffffffffffff",
                structural_group_id=unknown.structural_group_id,
                split=unknown.split,
                correctness=unknown.correctness,
                hard_failure_fraction=unknown.hard_failure_fraction,
            ),),
        )
