from __future__ import annotations

from dataclasses import replace
import json

import pytest

from bayes_demand_fcst.eda.benchmark import (
    AnalysisFamily,
    BenchmarkCoverageError,
    BenchmarkRegistryLoad,
    BenchmarkScenarioRegistry,
    BenchmarkSplit,
    DifficultyBand,
    build_reference_benchmark_load,
    build_reference_benchmark_registry,
    build_split_manifest,
    build_structural_coverage_report,
    load_benchmark_registry,
    make_scenario_id,
)

from pathlib import Path

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adr13_benchmark_registry_v1.json"
REPORT_PATH = Path(__file__).parents[1] / "reports" / "eda" / "adr13_behavior_coverage_v1.json"


def test_reference_catalog_is_balanced_and_reproducible() -> None:
    first = build_reference_benchmark_registry()
    second = build_reference_benchmark_registry()
    load = build_reference_benchmark_load()

    assert first == second
    assert len(first.scenarios) == 12
    assert load.registry == first
    assert {
        split: len(load.registry.list_scenarios(split=split))
        for split in BenchmarkSplit
    } == {
        BenchmarkSplit.DEVELOPMENT: 4,
        BenchmarkSplit.VALIDATION: 4,
        BenchmarkSplit.HOLDOUT: 4,
    }


def test_coverage_report_proves_difficulty_balance_and_structural_holdout() -> None:
    load = build_reference_benchmark_load()
    report = build_structural_coverage_report(load)

    assert report.scenario_count == 12
    assert report.structural_group_count == 12
    for split in BenchmarkSplit:
        assert report.split_difficulty_counts[split.value] == {
            difficulty.value: 1 for difficulty in DifficultyBand
        }
    assert set(report.dimension_counts["analysis_family"]) == {
        family.value for family in AnalysisFamily
    }
    holdout = report.holdout_proof
    assert holdout.group_sets_disjoint
    assert holdout.holdout_signatures_novel
    assert holdout.holdout_group_count == 4
    assert report == build_structural_coverage_report(load)
    assert json.loads(REPORT_PATH.read_text(encoding="utf-8")) == report.to_dict()


def test_compact_loader_fixture_is_rejected_by_structural_coverage_policy() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)

    with pytest.raises(BenchmarkCoverageError, match="analysis_family"):
        build_structural_coverage_report(loaded)


def test_reference_catalog_rejects_unknown_analysis_taxonomy() -> None:
    load = build_reference_benchmark_load()
    scenario = load.registry.scenarios[0]
    input_evidence = {**scenario.input_evidence, "analysis_family": "unknown_family"}
    scenario_id = make_scenario_id(
        structural_group_id=scenario.structural_group_id,
        behavior_family=scenario.behavior_family,
        artifact_mode=scenario.artifact_mode,
        evidence_state=scenario.evidence_state,
        session_state=scenario.session_state,
        requested_action=scenario.requested_action,
        input_evidence=input_evidence,
        active_finding_ids=scenario.active_finding_ids,
        available_checks=scenario.available_checks,
        session_history=scenario.session_history,
        budgets=scenario.budgets,
        rubric=scenario.rubric,
        known_data_contract_hazards=scenario.known_data_contract_hazards,
    )
    invalid = replace(
        scenario, scenario_id=scenario_id, input_evidence=input_evidence
    )
    registry = BenchmarkScenarioRegistry.create(
        (invalid, *load.registry.scenarios[1:]),
        benchmark_version="adr13_invalid_taxonomy",
    )
    invalid_load = BenchmarkRegistryLoad(
        registry=registry,
        split_manifest=build_split_manifest(registry, source_sha256="0" * 64),
    )

    with pytest.raises(BenchmarkCoverageError, match="unsupported analysis_family"):
        build_structural_coverage_report(invalid_load)
