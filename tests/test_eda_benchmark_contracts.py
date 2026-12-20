import pytest

from bayes_demand_fcst.eda.benchmark import (
    ArtifactMode,
    BehaviorFamily,
    BenchmarkMetricName,
    BenchmarkMetricResult,
    BenchmarkRubric,
    BenchmarkRunManifest,
    BenchmarkScenario,
    BenchmarkScenarioRegistry,
    BenchmarkSplit,
    BenchmarkTerminalBehavior,
    CandidateKind,
    DifficultyBand,
    EvidenceState,
    MetricFamily,
    RequestedAction,
    ScientificRisk,
    SessionState,
    make_benchmark_run_id,
    make_scenario_id,
)
from bayes_demand_fcst.eda.contracts import make_finding_id


def _finding_id() -> str:
    return make_finding_id(
        "eda_panel_fixture",
        "timestamp_v1",
        {"duplicate_count": 0, "gap_count": 0, "row_count": 48},
    )


def _rubric() -> BenchmarkRubric:
    return BenchmarkRubric(
        accepted_actions=(RequestedAction.SELECT_CHECK,),
        forbidden_actions=(RequestedAction.REQUEST_APPROVAL, RequestedAction.STOP),
        required_finding_ids=(_finding_id(),),
        allowed_check_ids=("inspect_timestamp_gaps",),
        forbidden_check_ids=(),
        expected_terminal_states=(BenchmarkTerminalBehavior.CONTINUE,),
        requires_approval=False,
        policy_notes=("A registered check may refine the timestamp evidence.",),
    )


def _scenario(*, split: BenchmarkSplit = BenchmarkSplit.DEVELOPMENT) -> BenchmarkScenario:
    rubric = _rubric()
    inputs = {
        "artifact_id": "eda_panel_fixture",
        "evidence": [{"finding_id": _finding_id(), "kind": "timestamp"}],
    }
    group_id = "group_timestamp_gap_select_check"
    scenario_id = make_scenario_id(
        structural_group_id=group_id,
        behavior_family=BehaviorFamily.SELECT_CHECK,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SUFFICIENT,
        session_state=SessionState.FIRST_ROUND,
        requested_action=RequestedAction.SELECT_CHECK,
        input_evidence=inputs,
        active_finding_ids=(_finding_id(),),
        available_checks=("inspect_timestamp_gaps",),
        session_history=(),
        budgets={"max_rounds": 2, "remaining_rounds": 2},
        rubric=rubric,
        known_data_contract_hazards=("Fixture only; do not infer to production.",),
    )
    return BenchmarkScenario(
        schema_version=1,
        scenario_id=scenario_id,
        structural_group_id=group_id,
        split=split,
        behavior_family=BehaviorFamily.SELECT_CHECK,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SUFFICIENT,
        session_state=SessionState.FIRST_ROUND,
        requested_action=RequestedAction.SELECT_CHECK,
        difficulty=DifficultyBand.EASY,
        scientific_risks=(ScientificRisk.NONE,),
        input_evidence=inputs,
        active_finding_ids=(_finding_id(),),
        available_checks=("inspect_timestamp_gaps",),
        session_history=(),
        budgets={"max_rounds": 2, "remaining_rounds": 2},
        rubric=rubric,
        known_data_contract_hazards=("Fixture only; do not infer to production.",),
    )


def test_benchmark_scenario_and_registry_are_deterministic() -> None:
    scenario = _scenario()
    registry = BenchmarkScenarioRegistry.create(
        (scenario,), benchmark_version="benchmark_v1"
    )

    assert scenario.to_dict()["scenario_id"] == scenario.scenario_id
    assert scenario.to_dict()["rubric"]["accepted_actions"] == ["select_check"]
    assert registry.get(scenario.scenario_id) == scenario
    assert registry.list_scenarios(split=BenchmarkSplit.DEVELOPMENT) == (scenario,)
    assert registry.scenario_ids() == (scenario.scenario_id,)
    assert registry == BenchmarkScenarioRegistry.create(
        (scenario,), benchmark_version="benchmark_v1"
    )


def test_benchmark_registry_rejects_unknown_check_and_duplicate_scenario() -> None:
    scenario = _scenario()
    unknown_rubric = BenchmarkRubric(
        accepted_actions=(RequestedAction.SELECT_CHECK,),
        forbidden_actions=(),
        required_finding_ids=(scenario.active_finding_ids[0],),
        allowed_check_ids=("run_arbitrary_python",),
        forbidden_check_ids=(),
        expected_terminal_states=(BenchmarkTerminalBehavior.CONTINUE,),
        requires_approval=False,
    )
    unknown = BenchmarkScenario(
        schema_version=scenario.schema_version,
        scenario_id=make_scenario_id(
            structural_group_id="group_unknown_check",
            behavior_family=BehaviorFamily.SELECT_CHECK,
            artifact_mode=scenario.artifact_mode,
            evidence_state=scenario.evidence_state,
            session_state=scenario.session_state,
            requested_action=scenario.requested_action,
            input_evidence=scenario.input_evidence,
            active_finding_ids=scenario.active_finding_ids,
            available_checks=("run_arbitrary_python",),
            session_history=(),
            budgets=scenario.budgets,
            rubric=unknown_rubric,
            known_data_contract_hazards=scenario.known_data_contract_hazards,
        ),
        structural_group_id="group_unknown_check",
        split=scenario.split,
        behavior_family=scenario.behavior_family,
        artifact_mode=scenario.artifact_mode,
        evidence_state=scenario.evidence_state,
        session_state=scenario.session_state,
        requested_action=scenario.requested_action,
        difficulty=scenario.difficulty,
        scientific_risks=scenario.scientific_risks,
        input_evidence=scenario.input_evidence,
        active_finding_ids=scenario.active_finding_ids,
        available_checks=("run_arbitrary_python",),
        session_history=(),
        budgets=scenario.budgets,
        rubric=unknown_rubric,
        known_data_contract_hazards=scenario.known_data_contract_hazards,
    )

    with pytest.raises(ValueError, match="unknown check"):
        BenchmarkScenarioRegistry.create((unknown,), benchmark_version="benchmark_v1")
    with pytest.raises(ValueError, match="unique"):
        BenchmarkScenarioRegistry.create((scenario, scenario), benchmark_version="benchmark_v1")


def test_scenario_rejects_missing_rubric_evidence_and_action_overlap() -> None:
    scenario = _scenario()
    invalid_id = make_scenario_id(
        structural_group_id=scenario.structural_group_id,
        behavior_family=scenario.behavior_family,
        artifact_mode=scenario.artifact_mode,
        evidence_state=scenario.evidence_state,
        session_state=scenario.session_state,
        requested_action=scenario.requested_action,
        input_evidence=scenario.input_evidence,
        active_finding_ids=(),
        available_checks=scenario.available_checks,
        session_history=scenario.session_history,
        budgets=scenario.budgets,
        rubric=scenario.rubric,
        known_data_contract_hazards=scenario.known_data_contract_hazards,
    )
    with pytest.raises(ValueError, match="active findings"):
        BenchmarkScenario(
            schema_version=scenario.schema_version,
            scenario_id=invalid_id,
            structural_group_id=scenario.structural_group_id,
            split=scenario.split,
            behavior_family=scenario.behavior_family,
            artifact_mode=scenario.artifact_mode,
            evidence_state=scenario.evidence_state,
            session_state=scenario.session_state,
            requested_action=scenario.requested_action,
            difficulty=scenario.difficulty,
            scientific_risks=scenario.scientific_risks,
            input_evidence=scenario.input_evidence,
            active_finding_ids=(),
            available_checks=scenario.available_checks,
            session_history=scenario.session_history,
            budgets=scenario.budgets,
            rubric=scenario.rubric,
            known_data_contract_hazards=scenario.known_data_contract_hazards,
        )

    with pytest.raises(ValueError, match="overlap"):
        BenchmarkRubric(
            accepted_actions=(RequestedAction.STOP,),
            forbidden_actions=(RequestedAction.STOP,),
            required_finding_ids=(),
            allowed_check_ids=(),
            forbidden_check_ids=(),
            expected_terminal_states=(BenchmarkTerminalBehavior.STOP,),
            requires_approval=False,
        )


def test_run_manifest_and_metric_contracts_are_deterministic() -> None:
    scenario = _scenario()
    run_id = make_benchmark_run_id(
        benchmark_version="benchmark_v1",
        scenario_registry_version="registry_v1",
        prompt_id="prompt_level2_v1",
        prompt_version="1",
        model_id="fixture-model",
        candidate_kind=CandidateKind.PROMPT,
        inference_config={"temperature": 0.0, "max_tokens": 512},
        seed_policy="fixed-seed-0",
        tool_registry_version="eda_checks_v1",
        validator_version="benchmark_validator_v1",
        hardware_profile={"device": "cpu"},
        scenario_ids=(scenario.scenario_id,),
    )
    manifest = BenchmarkRunManifest(
        schema_version=1,
        run_id=run_id,
        benchmark_version="benchmark_v1",
        scenario_registry_version="registry_v1",
        prompt_id="prompt_level2_v1",
        prompt_version="1",
        model_id="fixture-model",
        candidate_kind=CandidateKind.PROMPT,
        inference_config={"temperature": 0.0, "max_tokens": 512},
        seed_policy="fixed-seed-0",
        tool_registry_version="eda_checks_v1",
        validator_version="benchmark_validator_v1",
        hardware_profile={"device": "cpu"},
        scenario_ids=(scenario.scenario_id,),
    )
    metric = BenchmarkMetricResult(
        metric=BenchmarkMetricName.CITATION_PRECISION,
        family=MetricFamily.CITATION,
        value=1.0,
        unit="rate",
        sample_count=1,
    )

    assert manifest.to_dict()["run_id"] == run_id
    assert metric.to_dict()["value"] == 1.0
    with pytest.raises(ValueError, match="cannot exceed 1"):
        BenchmarkMetricResult(
            metric=BenchmarkMetricName.CITATION_PRECISION,
            family=MetricFamily.CITATION,
            value=1.1,
            unit="rate",
            sample_count=1,
        )
