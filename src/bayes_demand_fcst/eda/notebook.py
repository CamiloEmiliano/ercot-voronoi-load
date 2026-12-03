"""Thin notebook-facing orchestration for the Level 1 EDA workflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from .checks import ALLOWED_ARTIFACT_PATHS
from .contracts import FigureReference, HandoffContext, HumanReview, ProfileBundle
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
    human_review: HumanReview | None = None,
) -> NotebookRunResult:
    """Run the deterministic notebook path and optional validated human-gated handoff."""
    if human_review is not None and agent_payload is None:
        raise ValueError("human_review requires an agent response")
    artifact_path = resolve_notebook_artifact(project_root, artifact_id)
    bundle = profile_parquet_artifact(
        artifact_path,
        artifact_id=artifact_id,
        max_files=max_files,
    )
    run_id = make_run_id(bundle, code_revision=code_revision)
    context = build_handoff_context(bundle, run_id=run_id)
    response = None
    if agent_payload is not None:
        response = validate_agent_handoff(agent_payload, bundle=bundle, run_id=run_id)

    run_dir = save_evidence_record(
        reports_root,
        bundle,
        code_revision=code_revision,
        run_id=run_id,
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

    if response is not None:
        save_agent_response(run_dir, response)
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
        agent_response_saved=response is not None,
        human_review_saved=human_review is not None,
    )
