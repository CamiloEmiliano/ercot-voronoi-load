import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import UTC, datetime
    from pathlib import Path

    import marimo as mo

    from bayes_demand_fcst.eda import (
        HumanDisposition,
        SessionAdapter,
        SessionFinalReview,
        SessionService,
    )

    project_root = Path(__file__).resolve().parents[1]
    service = SessionService(
        project_root=project_root,
        sessions_root=project_root / "reports" / "eda_sessions",
    )
    return (
        HumanDisposition,
        SessionAdapter,
        SessionFinalReview,
        UTC,
        datetime,
        mo,
        service,
    )


@app.cell
def _(mo):
    mo.md("""
    # Bounded EDA Investigation
    """)


@app.cell
def _(mo):
    start_button = mo.ui.run_button(label="Start fixture session")
    start_button
    return (start_button,)


@app.cell
def _(mo, service, start_button):
    if start_button.value:
        start_snapshot = service.start_fixture_session()
        start_message = mo.md(
            f"Session `{start_snapshot.state.authorization.session_id}` is ready at revision "
            f"{start_snapshot.revision}."
        )
    else:
        start_snapshot = None
        start_message = mo.md("No session started in this interaction.")
    start_message
    return (start_snapshot,)


@app.cell
def _(SessionAdapter, mo, service, start_snapshot):
    _ = start_snapshot
    sessions = service.list_sessions()
    session_selector = mo.ui.dropdown(
        options=sessions,
        value=sessions[-1] if sessions else None,
        label="Session",
    )
    adapter_selector = mo.ui.dropdown(
        options={adapter.value: adapter for adapter in SessionAdapter},
        value=SessionAdapter.LANGGRAPH.value,
        label="Adapter",
    )
    run_button = mo.ui.run_button(label="Run or resume")
    mo.hstack([session_selector, adapter_selector, run_button], justify="start")
    return adapter_selector, run_button, session_selector


@app.cell
def _(adapter_selector, mo, run_button, service, session_selector):
    if run_button.value and session_selector.value and adapter_selector.value:
        run_snapshot = service.run(
            session_selector.value,
            adapter=adapter_selector.value,
            expected_revision=service.observe(session_selector.value).revision,
        )
        run_message = mo.md(
            f"Session `{session_selector.value}` is `{run_snapshot.state.phase.value}` at "
            f"revision {run_snapshot.revision}."
        )
    else:
        run_snapshot = None
        run_message = mo.md("No execution requested in this interaction.")
    run_message
    return (run_snapshot,)


@app.cell
def _(mo, run_snapshot, service, session_selector):
    if session_selector.value:
        snapshot = run_snapshot or service.observe(session_selector.value)
        session_view = mo.vstack(
            [
                mo.md(
                    f"## {snapshot.state.authorization.question}\n\n"
                    f"- Phase: `{snapshot.state.phase.value}`\n"
                    f"- Revision: {snapshot.revision}\n"
                    f"- Rounds: {snapshot.state.budget_usage.rounds}\n"
                    f"- Tool calls: {snapshot.state.budget_usage.tool_calls}\n"
                    f"- Findings: {len(snapshot.state.finding_ids)}\n"
                    f"- Hypotheses: {len(snapshot.state.hypotheses)}"
                ),
                mo.ui.table(
                    [
                        {
                            "request": result.request_id,
                            "check": result.check_id,
                            "status": result.status.value,
                            "finding_count": len(result.finding_ids),
                            "rows": result.resource_usage.sample_rows,
                        }
                        for result in snapshot.state.tool_results
                    ]
                ),
            ]
        )
    else:
        snapshot = None
        session_view = mo.md("Select a session to inspect it.")
    session_view
    return (snapshot,)


@app.cell
def _(HumanDisposition, mo, snapshot):
    disposition = mo.ui.dropdown(
        options={item.value: item for item in HumanDisposition},
        value=HumanDisposition.APPROVE.value,
        label="Disposition",
    )
    reviewer = mo.ui.text(value="marimo-user", label="Reviewer")
    rationale = mo.ui.text_area(label="Rationale")
    review_button = mo.ui.run_button(
        label="Record review",
        disabled=snapshot is None or snapshot.state.phase.value != "stopped",
    )
    mo.vstack([disposition, reviewer, rationale, review_button])
    return disposition, rationale, review_button, reviewer


@app.cell
def _(
    SessionFinalReview,
    UTC,
    datetime,
    disposition,
    mo,
    rationale,
    review_button,
    reviewer,
    service,
    snapshot,
):
    if review_button.value and snapshot is not None and disposition.value:
        review = SessionFinalReview(
            session_id=snapshot.state.authorization.session_id,
            reviewer=reviewer.value,
            reviewed_at_utc=datetime.now(UTC),
            disposition=disposition.value,
            rationale=rationale.value,
            finding_ids=snapshot.state.finding_ids,
        )
        reviewed_snapshot = service.review(
            review,
            expected_revision=snapshot.revision,
        )
        review_message = mo.md(
            f"Review persisted at revision {reviewed_snapshot.revision}: "
            f"`{review.disposition.value}`."
        )
    else:
        review_message = mo.md("No review recorded in this interaction.")
    review_message


if __name__ == "__main__":
    app.run()
