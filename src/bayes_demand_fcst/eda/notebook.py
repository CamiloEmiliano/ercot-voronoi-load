"""Thin notebook-facing orchestration for the Level 1 EDA workflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
from typing import Any, cast

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from .checks import ALLOWED_ARTIFACT_PATHS
from .contracts import (
    AgentResponse,
    FigureReference,
    FindingKind,
    HandoffContext,
    HumanDecision,
    HumanDisposition,
    HumanReview,
    ProfileBundle,
)
from .handoff import build_handoff_context, validate_agent_handoff
from .profiling import profile_parquet_artifact
from .records import (
    make_run_id,
    register_figure,
    save_agent_response,
    save_evidence_record,
    save_human_review,
)


@dataclass(frozen=True, slots=True)
class NotebookRunResult:
    """Persisted outputs from one notebook-orchestrated Level 1 run."""

    run_id: str
    run_dir: Path
    bundle: ProfileBundle
    context: HandoffContext
    figures: tuple[FigureReference, ...]
    summary_path: Path
    handoff_request_path: Path
    agent_review_path: Path | None
    agent_response: AgentResponse | None
    agent_response_saved: bool
    human_review_saved: bool


def _load_selected_frame(bundle: ProfileBundle) -> pd.DataFrame:
    files = tuple(Path(path) for path in bundle.sampling.selected_files)
    if not files:
        raise ValueError("Notebook workflow sample contains no selected files")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def _render_standard_figures(frame: pd.DataFrame, destination: Path) -> tuple[Path, ...]:
    destination.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    numeric = frame.select_dtypes(include="number").iloc[:, :20]
    if len(numeric.columns) >= 2:
        correlations = numeric.corr(numeric_only=True)
        figure, axis = plt.subplots(figsize=(10, 7))
        image = axis.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        axis.set_xticks(range(len(correlations.columns)))
        axis.set_xticklabels(correlations.columns, rotation=45, ha="right")
        axis.set_yticks(range(len(correlations.index)))
        axis.set_yticklabels(correlations.index)
        axis.set_title("Observed numeric correlations")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        figure.tight_layout()
        path = destination / "correlation_matrix.png"
        figure.savefig(path, dpi=120)
        plt.close(figure)
        outputs.append(path)

    if {"timestamp_utc", "load_mw"}.issubset(frame.columns):
        work = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    frame["timestamp_utc"], utc=True, errors="coerce"
                ),
                "load_mw": pd.to_numeric(frame["load_mw"], errors="coerce"),
            }
        ).dropna().sort_values("timestamp_utc").head(24 * 14)
        if not work.empty:
            figure, axis = plt.subplots(figsize=(12, 4))
            axis.plot(work["timestamp_utc"], work["load_mw"], color="#27647b", linewidth=1.5)
            axis.set_title("Observed load: bounded sample")
            axis.set_xlabel("UTC timestamp")
            axis.set_ylabel("Load (MW)")
            figure.autofmt_xdate()
            figure.tight_layout()
            path = destination / "load_profile.png"
            figure.savefig(path, dpi=120)
            plt.close(figure)
            outputs.append(path)
    return tuple(outputs)


def _finding_value(bundle: ProfileBundle, kind: FindingKind) -> dict[str, Any]:
    for finding in bundle.findings:
        if finding.kind is kind:
            return cast(dict[str, Any], finding.value)
    return {}


def render_evidence_summary(bundle: ProfileBundle) -> str:
    """Render notebook evidence as a compact human-readable report."""
    schema = _finding_value(bundle, FindingKind.SCHEMA)
    timestamps = _finding_value(bundle, FindingKind.TIMESTAMP)
    missingness = cast(dict[str, Any], _finding_value(bundle, FindingKind.MISSINGNESS))
    distributions = cast(dict[str, Any], _finding_value(bundle, FindingKind.DISTRIBUTION))
    correlations = cast(dict[str, Any], _finding_value(bundle, FindingKind.CORRELATION))

    missing_columns = [
        (str(column), int(missingness.get("counts", {}).get(column, 0)))
        for column in missingness.get("counts", {})
        if int(missingness.get("counts", {}).get(column, 0)) > 0
    ]
    numeric_columns = cast(dict[str, Any], distributions.get("columns", {}))
    load_summary = cast(dict[str, Any], numeric_columns.get("load_mw", {}))
    load_correlations = cast(dict[str, Any], correlations.get("load_correlations", {}))
    strongest = sorted(load_correlations.items(), key=lambda item: abs(float(item[1])), reverse=True)[:5]

    lines = [
        "# Level 1 EDA Summary",
        "",
        f"- Artifact: `{bundle.artifact.artifact_id}`",
        f"- Selected sample: {bundle.sampling.selected_rows:,} of {bundle.sampling.available_rows:,} rows",
        f"- Schema: {schema.get('row_count', bundle.artifact.row_count):,} rows, {schema.get('column_count', 0)} columns",
        f"- Timestamp range: {timestamps.get('min', 'unknown')} to {timestamps.get('max', 'unknown')}",
        f"- Timestamp quality: {timestamps.get('parse_failures', 0)} parse failures, {timestamps.get('duplicate_count', 0)} duplicates, {timestamps.get('gap_count', 0)} gaps",
    ]
    if missing_columns:
        lines.append(
            "- Missing values: "
            + ", ".join(f"`{column}` ({count})" for column, count in missing_columns)
        )
    else:
        lines.append("- Missing values: none")
    if load_summary:
        lines.append(
            "- Load distribution: "
            f"min {float(load_summary['min']):,.2f}, median {float(load_summary['median']):,.2f}, "
            f"mean {float(load_summary['mean']):,.2f}, max {float(load_summary['max']):,.2f}"
        )
    if strongest:
        lines.append(
            "- Strongest load correlations: "
            + ", ".join(f"`{column}` ({float(value):.3f})" for column, value in strongest)
        )
        lines.append("- Correlation warning: these are descriptive associations, not causal effects.")
    return "\n".join(lines) + "\n"


def render_handoff_request(context: HandoffContext) -> str:
    """Render a model-ready Markdown request without exposing internal file paths."""
    lines = [
        "# EDA Agent Review Request",
        "",
        "Review the deterministic evidence below. Return only JSON matching the required response fields.",
        "Do not execute tools, write code, mutate data, or make causal claims in facts.",
        "",
        f"- Run ID: `{context.run_id}`",
        f"- Artifact ID: `{context.artifact_id}`",
        "",
        "## Evidence",
    ]
    for finding in context.findings:
        lines.extend(
            [
                f"- **{finding.kind.value}** — `{finding.finding_id}`",
                f"  - {finding.summary}",
                f"  - Measured values: `{json.dumps(finding.value, sort_keys=True)}`",
            ]
        )
    lines.extend(["", "## Allowed follow-up checks"])
    for check in context.allowed_checks:
        lines.append(f"- `{check['check_id']}`: {check['purpose']}")
        lines.append(f"  - Parameters: `{json.dumps(check['parameters'], sort_keys=True)}`")
    lines.extend(
        [
            "",
            "## Required JSON fields",
            "- `run_id`: use the run ID above",
            f"- `artifact_id`: `{context.artifact_id}`",
            "- `facts`: statements with at least one cited `finding_ids` value",
            "- `hypotheses`: proposed explanations, each with evidence IDs",
            "- `risks`: data-quality or interpretation concerns with evidence IDs",
            "- `proposed_followups`: registered check IDs, valid parameters, rationale, and evidence IDs",
            "- `stop_rationale`: why the proposed investigation should stop or continue",
            "",
            "Save the response as `agent_payload.json` beside this file, then rerun the notebook handoff cell.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_agent_review(response: AgentResponse) -> str:
    """Render a validated agent response for notebook review without JSON-first presentation."""
    lines = [
        "# Agent Review",
        "",
        "## Facts",
        *[f"- {item.statement} [{', '.join(item.finding_ids)}]" for item in response.facts],
        "",
        "## Hypotheses",
        *[f"- {item.proposition} [{', '.join(item.finding_ids)}]" for item in response.hypotheses],
        "",
        "## Risks",
        *[f"- {item.description} [{', '.join(item.finding_ids)}]" for item in response.risks],
        "",
        "## Proposed follow-ups",
    ]
    if not response.proposed_followups:
        lines.append("- None")
    for proposal in response.proposed_followups:
        lines.extend(
            [
                f"- `{proposal.proposal_id}` → `{proposal.check_id}`",
                f"  - Parameters: `{json.dumps(proposal.parameters, sort_keys=True)}`",
                f"  - Rationale: {proposal.rationale}",
                f"  - Evidence: {', '.join(proposal.finding_ids)}",
            ]
        )
    lines.extend(["", f"## Stop rationale\n{response.stop_rationale}"])
    return "\n".join(lines) + "\n"


def _write_run_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return path
    path.write_text(content, encoding="utf-8")
    return path


def resolve_notebook_artifact(project_root: Path, artifact_id: str) -> Path:
    """Resolve only artifact IDs registered for the Level 1 EDA workflow."""
    relative = ALLOWED_ARTIFACT_PATHS.get(artifact_id)
    if relative is None:
        raise ValueError(f"artifact_id {artifact_id!r} is not registered for notebook EDA")
    root = project_root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("Registered notebook artifact path escapes project root") from error
    return path


def run_notebook_workflow(
    *,
    project_root: Path,
    artifact_id: str,
    reports_root: Path,
    code_revision: str,
    max_files: int = 12,
    agent_payload: str | Mapping[str, Any] | None = None,
    agent_payload_path: Path | None = None,
    human_review: HumanReview | None = None,
    human_decisions: Mapping[str, Mapping[str, str]] | None = None,
    reviewer: str = "notebook-user",
) -> NotebookRunResult:
    """Run the deterministic notebook path and optional validated human-gated handoff."""
    if agent_payload is not None and agent_payload_path is not None:
        raise ValueError("Provide agent_payload or agent_payload_path, not both")
    if human_review is not None and human_decisions is not None:
        raise ValueError("Provide human_review or human_decisions, not both")
    if (human_review is not None or human_decisions) and agent_payload is None and agent_payload_path is None:
        raise ValueError("human review requires an agent response")
    artifact_path = resolve_notebook_artifact(project_root, artifact_id)
    bundle = profile_parquet_artifact(
        artifact_path,
        artifact_id=artifact_id,
        max_files=max_files,
    )
    run_id = make_run_id(bundle, code_revision=code_revision)
    context = build_handoff_context(bundle, run_id=run_id)
    run_dir = reports_root / run_id
    if agent_payload_path is not None:
        payload_path = agent_payload_path.resolve()
        try:
            payload_path.relative_to(run_dir.resolve())
        except ValueError as error:
            raise ValueError("agent_payload_path must be inside the run directory") from error
        if not payload_path.is_file():
            raise FileNotFoundError(f"Agent response file not found: {payload_path}")
        agent_payload = payload_path.read_text(encoding="utf-8")

    response = None
    if agent_payload is not None:
        response = validate_agent_handoff(agent_payload, bundle=bundle, run_id=run_id)

    run_dir = save_evidence_record(
        reports_root,
        bundle,
        code_revision=code_revision,
        run_id=run_id,
    )
    summary_path = _write_run_text(
        run_dir / "summary.md",
        render_evidence_summary(bundle),
    )
    handoff_request_path = _write_run_text(
        run_dir / "handoff_request.md",
        render_handoff_request(context),
    )
    frame = _load_selected_frame(bundle)
    registered: list[FigureReference] = []
    with tempfile.TemporaryDirectory(prefix="eda-figures-") as temporary:
        for index, source in enumerate(_render_standard_figures(frame, Path(temporary))):
            caption = (
                "Correlation matrix for sampled numeric columns"
                if index == 0 and len(source.name) > 0 and source.name.startswith("correlation")
                else "Bounded UTC load profile"
            )
            registered.append(register_figure(run_dir, source, caption=caption))

    agent_review_path: Path | None = None
    if response is not None:
        save_agent_response(run_dir, response)
        agent_review_path = _write_run_text(
            run_dir / "agent_review.md",
            render_agent_review(response),
        )
    if human_decisions is not None:
        if response is None:
            raise ValueError("human_decisions requires an agent response")
        decisions = []
        proposal_ids = {proposal.proposal_id for proposal in response.proposed_followups}
        unknown = set(human_decisions) - proposal_ids
        if unknown:
            raise ValueError(f"Unknown human decision proposal_id: {sorted(unknown)[0]}")
        for proposal_id, decision in human_decisions.items():
            disposition = decision.get("disposition", "")
            rationale = decision.get("rationale", "")
            if not rationale.strip():
                raise ValueError(f"Human decision for {proposal_id!r} requires a rationale")
            decisions.append(
                HumanDecision(
                    proposal_id=proposal_id,
                    disposition=HumanDisposition(disposition),
                    rationale=rationale,
                )
            )
        reviewed_at_utc = datetime.now(UTC)
        human_review_path = run_dir / "human_review.json"
        if human_review_path.exists():
            existing_review = json.loads(human_review_path.read_text(encoding="utf-8"))
            existing_decisions = existing_review.get("decisions")
            expected_decisions = [decision.to_dict() for decision in decisions]
            if (
                existing_review.get("reviewer") == reviewer
                and existing_decisions == expected_decisions
            ):
                reviewed_at_utc = datetime.fromisoformat(existing_review["reviewed_at_utc"])
        human_review = HumanReview(
            run_id=run_id,
            reviewer=reviewer,
            reviewed_at_utc=reviewed_at_utc,
            decisions=tuple(decisions),
        )
    if human_review is not None:
        if human_review.run_id != run_id:
            raise ValueError("human_review run_id does not match notebook run")
        save_human_review(run_dir, human_review)

    return NotebookRunResult(
        run_id=run_id,
        run_dir=run_dir,
        bundle=bundle,
        context=context,
        figures=tuple(registered),
        summary_path=summary_path,
        handoff_request_path=handoff_request_path,
        agent_review_path=agent_review_path,
        agent_response=response,
        agent_response_saved=response is not None,
        human_review_saved=human_review is not None,
    )
