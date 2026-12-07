from __future__ import annotations

from pathlib import Path

import pytest

from bayes_demand_fcst.eda import (
    DeterministicInvestigationPlanner,
    InvestigationAction,
    InvestigationActionKind,
    InvestigationAdapterError,
    InvestigationPhase,
    InvestigationStateSlice,
    SessionToolRequest,
    StopReason,
    build_langgraph_investigation_graph,
    invoke_langgraph_fixture_investigation,
    run_deterministic_fixture_investigation,
    run_langgraph_fixture_investigation,
)
from bayes_demand_fcst.eda.langgraph_adapter import (
    EVALUATE_NODE,
    EXECUTE_NODE,
    HUMAN_NODE,
    PLAN_NODE,
    PLANNED_STOP_NODE,
    POLICY_STOP_NODE,
    SELECT_NODE,
)


PROJECT_ROOT = Path(__file__).parents[1]


def test_langgraph_topology_is_fixed_and_bounded() -> None:
    graph = build_langgraph_investigation_graph(project_root=PROJECT_ROOT).get_graph()

    assert set(graph.nodes) == {
        "__start__",
        PLAN_NODE,
        SELECT_NODE,
        EXECUTE_NODE,
        EVALUATE_NODE,
        POLICY_STOP_NODE,
        PLANNED_STOP_NODE,
        HUMAN_NODE,
        "__end__",
    }
    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("__start__", PLAN_NODE) in edges
    assert (PLAN_NODE, SELECT_NODE) in edges
    assert (SELECT_NODE, EXECUTE_NODE) in edges
    assert (EXECUTE_NODE, EVALUATE_NODE) in edges
    assert (EVALUATE_NODE, PLAN_NODE) in edges
    assert (EVALUATE_NODE, POLICY_STOP_NODE) in edges
    assert (EVALUATE_NODE, HUMAN_NODE) in edges
    assert (PLAN_NODE, PLANNED_STOP_NODE) in edges
    assert (PLAN_NODE, HUMAN_NODE) in edges
    assert (POLICY_STOP_NODE, "__end__") in edges
    assert (PLANNED_STOP_NODE, "__end__") in edges
    assert (HUMAN_NODE, "__end__") in edges


def test_langgraph_matches_deterministic_adapter_state() -> None:
    manual = run_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    orchestrated = run_langgraph_fixture_investigation(project_root=PROJECT_ROOT)

    assert orchestrated == manual


def test_langgraph_exposes_ordered_traceable_checkpoints() -> None:
    run = invoke_langgraph_fixture_investigation(project_root=PROJECT_ROOT)

    assert run.investigation.phase is InvestigationPhase.STOPPED
    assert run.node_trace == (
        PLAN_NODE,
        SELECT_NODE,
        EXECUTE_NODE,
        EVALUATE_NODE,
        PLAN_NODE,
        SELECT_NODE,
        EXECUTE_NODE,
        EVALUATE_NODE,
        PLAN_NODE,
        PLANNED_STOP_NODE,
    )
    assert run.human_review_required is False
    assert run.action is not None
    assert run.action.action is InvestigationActionKind.STOP
    assert run.policy_decision is not None
    assert run.policy_decision.reason is StopReason.EVIDENCE_STANDARD_MET


def test_langgraph_preserves_human_review_boundary() -> None:
    class ApprovalPlanner:
        def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
            assert context.session_id
            return InvestigationAction(
                action=InvestigationActionKind.APPROVAL_REQUIRED,
                rationale="The next interpretation requires explicit human authorization.",
            )

    run = invoke_langgraph_fixture_investigation(
        project_root=PROJECT_ROOT,
        planner=ApprovalPlanner(),
    )

    assert run.node_trace == (PLAN_NODE, HUMAN_NODE)
    assert run.investigation.phase is InvestigationPhase.APPROVAL_REQUIRED
    assert run.investigation.tool_requests == ()
    assert run.investigation.tool_results == ()
    assert run.human_review_required is True
    assert run.action is not None
    assert run.action.action is InvestigationActionKind.APPROVAL_REQUIRED


def test_langgraph_rejects_planner_privilege_expansion() -> None:
    class UnsafePlanner:
        def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
            request = SessionToolRequest(
                request_id="unsafe_request_v1",
                session_id=context.session_id,
                check_id="run_arbitrary_python",
                artifact_id=context.artifact_ids[0],
                parameters={},
                finding_ids=context.latest_finding_ids,
                predicted_runtime_seconds=1,
                predicted_sample_rows=1,
                predicted_output_bytes=1,
            )
            return InvestigationAction(
                action=InvestigationActionKind.SELECT_CHECK,
                rationale="Attempt to broaden tool access.",
                request=request,
            )

    with pytest.raises(InvestigationAdapterError, match="not authorized"):
        invoke_langgraph_fixture_investigation(
            project_root=PROJECT_ROOT,
            planner=UnsafePlanner(),
        )


def test_langgraph_injection_keeps_deterministic_planner_interface() -> None:
    planner = DeterministicInvestigationPlanner()

    run = invoke_langgraph_fixture_investigation(
        project_root=PROJECT_ROOT,
        planner=planner,
    )

    assert run.investigation == run_deterministic_fixture_investigation(
        project_root=PROJECT_ROOT,
        planner=planner,
    )
