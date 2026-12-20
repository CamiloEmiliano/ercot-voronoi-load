from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkScenario,
    BenchmarkScenarioRegistry,
    BenchmarkSplit,
    make_scenario_id,
)
from bayes_demand_fcst.eda.benchmark.loader import (
    BenchmarkLoadError,
    BenchmarkSplitIntegrityError,
    load_benchmark_registry,
    validate_split_integrity,
)
from bayes_demand_fcst.eda.benchmark.registry import make_benchmark_registry_id

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adr13_benchmark_registry_v1.json"


def _copy_scenario(
    source: BenchmarkScenario,
    *,
    structural_group_id: str,
    split: BenchmarkSplit,
    input_evidence: dict,
) -> BenchmarkScenario:
    scenario_id = make_scenario_id(
        structural_group_id=structural_group_id,
        behavior_family=source.behavior_family,
        artifact_mode=source.artifact_mode,
        evidence_state=source.evidence_state,
        session_state=source.session_state,
        requested_action=source.requested_action,
        input_evidence=input_evidence,
        active_finding_ids=source.active_finding_ids,
        available_checks=source.available_checks,
        session_history=source.session_history,
        budgets=source.budgets,
        rubric=source.rubric,
        known_data_contract_hazards=source.known_data_contract_hazards,
    )
    return replace(
        source,
        scenario_id=scenario_id,
        structural_group_id=structural_group_id,
        split=split,
        input_evidence=input_evidence,
    )


def test_fixture_loader_reproduces_split_manifest() -> None:
    first = load_benchmark_registry(FIXTURE_PATH)
    second = load_benchmark_registry(FIXTURE_PATH)

    assert first == second
    assert first.registry.registry_id == "benchmark_registry_976c8d96e11bc4e0"
    assert first.split_manifest.scenario_counts == {
        "development": 1,
        "validation": 1,
        "holdout": 1,
    }
    assert set(first.split_manifest.structural_groups) == {
        "development",
        "validation",
        "holdout",
    }
    assert len(first.split_manifest.semantic_fingerprints) == 3
    assert first.to_dict()["split_manifest"]["near_duplicate_policy"] == "reject_cross_split"


def test_loader_rejects_malformed_json_and_unknown_fields(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"schema_version": 1', encoding="utf-8")
    with pytest.raises(BenchmarkLoadError, match="invalid JSON"):
        load_benchmark_registry(malformed)

    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchmarkLoadError, match="unknown field"):
        load_benchmark_registry(unknown)

    duplicate = tmp_path / "duplicate-key.json"
    duplicate.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(BenchmarkLoadError, match="duplicate key"):
        load_benchmark_registry(duplicate)


def test_loader_rejects_missing_split(tmp_path: Path) -> None:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["scenarios"] = payload["scenarios"][:2]
    payload["registry_id"] = make_benchmark_registry_id(
        benchmark_version=payload["benchmark_version"],
        scenario_ids=tuple(item["scenario_id"] for item in payload["scenarios"]),
    )
    path = tmp_path / "missing-split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BenchmarkSplitIntegrityError, match="missing splits: holdout"):
        load_benchmark_registry(path)


def test_split_integrity_rejects_structural_group_crossover() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    source = loaded.registry.scenarios[0]
    crossed = _copy_scenario(
        source,
        structural_group_id=source.structural_group_id,
        split=BenchmarkSplit.HOLDOUT,
        input_evidence={"artifact_id": "eda_panel_fixture", "variant": 2},
    )
    registry = BenchmarkScenarioRegistry.create(
        (*loaded.registry.scenarios, crossed),
        benchmark_version=loaded.registry.benchmark_version,
    )

    with pytest.raises(BenchmarkSplitIntegrityError, match="crosses benchmark splits"):
        validate_split_integrity(registry)


def test_split_integrity_rejects_exact_and_cross_split_near_duplicates() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    source = loaded.registry.scenarios[0]
    exact = _copy_scenario(
        source,
        structural_group_id="group_exact_duplicate_holder",
        split=BenchmarkSplit.HOLDOUT,
        input_evidence=source.input_evidence,
    )
    exact_registry = BenchmarkScenarioRegistry.create(
        (*loaded.registry.scenarios, exact),
        benchmark_version="exact_duplicate_test",
    )
    with pytest.raises(BenchmarkSplitIntegrityError, match="exact semantic duplicates"):
        validate_split_integrity(exact_registry)

    near = _copy_scenario(
        source,
        structural_group_id="group_near_duplicate_holder",
        split=BenchmarkSplit.HOLDOUT,
        input_evidence={
            "artifact_id": "eda_panel_fixture",
            "evidence": [
                {
                    "finding_id": source.active_finding_ids[0],
                    "gap_count": 1,
                    "kind": "timestamp",
                }
            ],
        },
    )
    near_registry = BenchmarkScenarioRegistry.create(
        (*loaded.registry.scenarios, near),
        benchmark_version="near_duplicate_test",
    )
    with pytest.raises(BenchmarkSplitIntegrityError, match="near-semantic duplicates"):
        validate_split_integrity(near_registry)
