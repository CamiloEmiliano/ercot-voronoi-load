"""Fixed-topology LangGraph adapter for bounded EDA investigations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import operator
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .investigation_adapter import (
    DeterministicInvestigationPlanner,
    InvestigationAction,
    InvestigationActionKind,
    InvestigationAdapterError,
    InvestigationPlanner,
    build_state_slice,
    initialize_deterministic_fixture_investigation,
    validate_investigation_action,
)
from .progress_policy import (
    SessionPolicyAction,
    SessionProgressDecision,
    evaluate_session_progress,
    make_session_stop,
)
from .session_contracts import InvestigationPhase, InvestigationState
from .session_executor import execute_session_check
from .state_engine import (
    begin_evidence_collection,
    complete_evidence_collection,
    continue_session,
    record_hypothesis,
    record_tool_result,
    select_registered_check,
    stop_session,
)


PLAN_NODE = "plan_next_action"
SELECT_NODE = "select_check"
EXECUTE_NODE = "execute_check"
EVALUATE_NODE = "evaluate_progress"
POLICY_STOP_NODE = "policy_stop"
PLANNED_STOP_NODE = "planned_stop"
HUMAN_NODE = "human_review_required"


class LangGraphInvestigationState(TypedDict):
    """Runtime state carried by the fixed LangGraph topology."""

    investigation: InvestigationState
    node_trace: Annotated[list[str], operator.add]
    action: NotRequired[InvestigationAction]
    policy_decision: NotRequired[SessionProgressDecision]
    human_review_required: NotRequired[bool]


@dataclass(frozen=True, slots=True)
class LangGraphInvestigationRun:
    """Completed LangGraph invocation and its immutable checkpoint trace."""

    investigation: InvestigationState
    node_trace: tuple[str, ...]
    action: InvestigationAction | None
    policy_decision: SessionProgressDecision | None
    human_review_required: bool


def _trace(node_name: str) -> dict[str, list[str]]:
    return {"node_trace": [node_name]}


def build_langgraph_investigation_graph(
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
    checkpoint: Callable[[InvestigationState, str], None] | None = None,
) -> CompiledStateGraph:
    """Compile the fixed bounded graph with injected planner dependencies."""
    selected_planner = planner or DeterministicInvestigationPlanner()
    graph = StateGraph(LangGraphInvestigationState)

    def plan_next_action(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        investigation = state["investigation"]
        context = build_state_slice(investigation)
        action = selected_planner.propose(context)
        validate_investigation_action(action, context)
        update: LangGraphInvestigationState = {
            "investigation": investigation,
            "node_trace": [PLAN_NODE],
            "action": action,
        }
        return update

    def select_check(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        action = state.get("action")
        if action is None or action.request is None:
            raise InvestigationAdapterError("select_check route requires an action request")
        investigation = state["investigation"]
        if investigation.phase is InvestigationPhase.EVALUATE_EVIDENCE:
            investigation = continue_session(investigation)
            investigation = begin_evidence_collection(investigation)
            investigation = complete_evidence_collection(investigation, ())
        investigation = select_registered_check(investigation, action.request)
        return {
            "investigation": investigation,
            "node_trace": [SELECT_NODE],
        }

    def execute_check(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        investigation = state["investigation"]
        result = execute_session_check(investigation, project_root=project_root)
        investigation = record_tool_result(investigation, result)
        action = state.get("action")
        if action is not None and action.hypothesis is not None:
            investigation = record_hypothesis(investigation, action.hypothesis)
        if checkpoint is not None:
            checkpoint(investigation, f"result:{result.request_id}")
        return {
            "investigation": investigation,
            "node_trace": [EXECUTE_NODE],
        }

    def evaluate_progress(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        decision = evaluate_session_progress(state["investigation"])
        return {
            "investigation": state["investigation"],
            "node_trace": [EVALUATE_NODE],
            "policy_decision": decision,
        }

    def policy_stop(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        decision = state.get("policy_decision")
        if decision is None or decision.action is not SessionPolicyAction.STOP:
            raise InvestigationAdapterError("policy_stop route requires a stop decision")
        investigation = stop_session(
            state["investigation"],
            make_session_stop(decision),
            decision.rationale,
        )
        if checkpoint is not None:
            checkpoint(investigation, f"stop:{decision.reason.value if decision.reason else 'unknown'}")
        return {
            "investigation": investigation,
            "node_trace": [POLICY_STOP_NODE],
        }

    def planned_stop(state: LangGraphInvestigationState) -> LangGraphInvestigationState:
        action = state.get("action")
        if action is None or action.action is not InvestigationActionKind.STOP:
            raise InvestigationAdapterError("planned_stop route requires a stop action")
        decision = evaluate_session_progress(
            state["investigation"],
            evidence_standard_met=True,
        )
        if decision.action is not SessionPolicyAction.STOP:
            raise InvestigationAdapterError("planned stop did not pass the progress policy")
        investigation = state["investigation"]
        if action.hypothesis is not None:
            investigation = record_hypothesis(investigation, action.hypothesis)
        investigation = stop_session(
            investigation,
            make_session_stop(decision),
            action.final_summary or decision.rationale,
        )
        if checkpoint is not None:
            checkpoint(investigation, "stop:planned")
        return {
            "investigation": investigation,
            "node_trace": [PLANNED_STOP_NODE],
            "policy_decision": decision,
        }

    def human_review_required(
        state: LangGraphInvestigationState,
    ) -> LangGraphInvestigationState:
        investigation = state["investigation"]
        action = state.get("action")
        if action is not None and action.hypothesis is not None:
            investigation = record_hypothesis(investigation, action.hypothesis)
        investigation = replace(
            investigation,
            phase=InvestigationPhase.APPROVAL_REQUIRED,
        )
        if checkpoint is not None:
            checkpoint(investigation, "approval_required")
        return {
            "investigation": investigation,
            "node_trace": [HUMAN_NODE],
            "human_review_required": True,
        }

    def route_plan(state: LangGraphInvestigationState) -> Literal["select", "stop", "human"]:
        action = state.get("action")
        if action is None:
            raise InvestigationAdapterError("planner route has no action")
        if action.action is InvestigationActionKind.SELECT_CHECK:
            return "select"
        if action.action is InvestigationActionKind.STOP:
            return "stop"
        return "human"

    def route_progress(
        state: LangGraphInvestigationState,
    ) -> Literal["continue", "stop", "human"]:
        decision = state.get("policy_decision")
        if decision is None:
            raise InvestigationAdapterError("progress route has no policy decision")
        if decision.action is SessionPolicyAction.CONTINUE:
            return "continue"
        if decision.action is SessionPolicyAction.STOP:
            return "stop"
        return "human"

    graph.add_node(PLAN_NODE, plan_next_action)
    graph.add_node(SELECT_NODE, select_check)
    graph.add_node(EXECUTE_NODE, execute_check)
    graph.add_node(EVALUATE_NODE, evaluate_progress)
    graph.add_node(POLICY_STOP_NODE, policy_stop)
    graph.add_node(PLANNED_STOP_NODE, planned_stop)
    graph.add_node(HUMAN_NODE, human_review_required)
    graph.add_edge(START, PLAN_NODE)
    graph.add_conditional_edges(
        PLAN_NODE,
        route_plan,
        {
            "select": SELECT_NODE,
            "stop": PLANNED_STOP_NODE,
            "human": HUMAN_NODE,
        },
    )
    graph.add_edge(SELECT_NODE, EXECUTE_NODE)
    graph.add_edge(EXECUTE_NODE, EVALUATE_NODE)
    graph.add_conditional_edges(
        EVALUATE_NODE,
        route_progress,
        {
            "continue": PLAN_NODE,
            "stop": POLICY_STOP_NODE,
            "human": HUMAN_NODE,
        },
    )
    graph.add_edge(POLICY_STOP_NODE, END)
    graph.add_edge(PLANNED_STOP_NODE, END)
    graph.add_edge(HUMAN_NODE, END)
    return graph.compile()


def invoke_langgraph_investigation(
    initial: InvestigationState,
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
    checkpoint: Callable[[InvestigationState, str], None] | None = None,
) -> LangGraphInvestigationRun:
    """Resume one investigation through the fixed LangGraph topology."""
    graph = build_langgraph_investigation_graph(
        project_root=project_root,
        planner=planner,
        checkpoint=checkpoint,
    )
    result = cast(
        LangGraphInvestigationState,
        graph.invoke(
            {
                "investigation": initial,
                "node_trace": [],
            }
        ),
    )
    return LangGraphInvestigationRun(
        investigation=result["investigation"],
        node_trace=tuple(result["node_trace"]),
        action=result.get("action"),
        policy_decision=result.get("policy_decision"),
        human_review_required=result.get("human_review_required", False),
    )


def invoke_langgraph_fixture_investigation(
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
) -> LangGraphInvestigationRun:
    """Run the same fixture investigation through the fixed LangGraph topology."""
    initial = initialize_deterministic_fixture_investigation(project_root=project_root)
    return invoke_langgraph_investigation(
        initial,
        project_root=project_root,
        planner=planner,
    )


def run_langgraph_fixture_investigation(
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
) -> InvestigationState:
    """Return only the final state for parity-oriented callers."""
    return invoke_langgraph_fixture_investigation(
        project_root=project_root,
        planner=planner,
    ).investigation
