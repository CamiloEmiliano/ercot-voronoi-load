"""Bounded project metadata inspection over registered artifacts and DVC YAML."""

from __future__ import annotations
import json

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from bayes_demand_fcst.eda.contracts import JSONValue

MAX_PIPELINE_STAGES = 500
MAX_PIPELINE_FILE_BYTES = 1_048_576
MAX_STAGE_PATHS = 1_000


class ProjectInspectionError(ValueError):
    """Raised when a project inspection authority is malformed."""


@dataclass(frozen=True, slots=True)
class PipelineStage:
    """One normalized stage from the project DVC definition."""

    stage_id: str
    dependencies: tuple[str, ...]
    outputs: tuple[str, ...]

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible stage definition."""
        return {
            "stage_id": self.stage_id,
            "dependencies": list(self.dependencies),
            "outputs": list(self.outputs),
        }


@dataclass(frozen=True, slots=True)
class PipelineDefinition:
    """Normalized, bounded stage graph from one DVC YAML authority."""

    stages: tuple[PipelineStage, ...]
    downstream: dict[str, tuple[str, ...]]
    output_stages: dict[str, str]

    def stage(self, stage_id: str) -> PipelineStage | None:
        """Return one stage by exact ID."""
        return next((stage for stage in self.stages if stage.stage_id == stage_id), None)

    def affected_stages(self, *, stage_id: str) -> tuple[str, ...]:
        """Return all downstream stages in deterministic topological breadth order."""
        if self.stage(stage_id) is None:
            raise ProjectInspectionError("The requested stage is not registered.")
        seen: set[str] = {stage_id}
        queue = list(self.downstream.get(stage_id, ()))
        affected: list[str] = []
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            affected.append(current)
            queue.extend(self.downstream.get(current, ()))
        return tuple(affected)

    def stage_for_path(self, relative_path: str) -> str | None:
        """Return the exact producing stage for a registered relative path."""
        return self.output_stages.get(relative_path)


def load_pipeline_definition(path: Path) -> PipelineDefinition:
    """Load and normalize a bounded DVC pipeline definition."""
    try:
        if path.stat().st_size > MAX_PIPELINE_FILE_BYTES:
            raise ProjectInspectionError("The DVC pipeline exceeds the file size limit.")
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ProjectInspectionError("The DVC pipeline definition is unavailable or invalid.") from error
    if not isinstance(payload, dict):
        raise ProjectInspectionError("The DVC pipeline definition must be an object.")
    raw_stages = payload.get("stages")
    if not isinstance(raw_stages, dict) or not raw_stages:
        raise ProjectInspectionError("The DVC pipeline must define stages.")
    if len(raw_stages) > MAX_PIPELINE_STAGES:
        raise ProjectInspectionError("The DVC pipeline exceeds the stage limit.")

    stages: list[PipelineStage] = []
    output_stages: dict[str, str] = {}
    for raw_id, raw_stage in sorted(raw_stages.items()):
        if not isinstance(raw_id, str) or not raw_id:
            raise ProjectInspectionError("DVC stage IDs must be non-empty strings.")
        if not isinstance(raw_stage, dict):
            raise ProjectInspectionError("Each DVC stage must be an object.")
        dependencies = _path_list(raw_stage.get("deps", []), field="deps")
        outputs = _path_list(raw_stage.get("outs", []), field="outs")
        for output in outputs:
            previous = output_stages.get(output)
            if previous is not None and previous != raw_id:
                raise ProjectInspectionError("DVC outputs must have one producing stage.")
            output_stages[output] = raw_id
        stages.append(
            PipelineStage(
                stage_id=raw_id,
                dependencies=dependencies,
                outputs=outputs,
            )
        )

    immutable_stages = tuple(stages)
    downstream: dict[str, list[str]] = {stage.stage_id: [] for stage in immutable_stages}
    for consumer in immutable_stages:
        consumers: set[str] = set()
        for dependency in consumer.dependencies:
            producer = output_stages.get(dependency)
            if producer is not None:
                consumers.add(producer)
        for producer in consumers:
            downstream[producer].append(consumer.stage_id)
    ordered_downstream = {
        stage_id: tuple(sorted(targets))
        for stage_id, targets in sorted(downstream.items())
    }
    return PipelineDefinition(
        stages=immutable_stages,
        downstream=ordered_downstream,
        output_stages=output_stages,
    )


def _path_list(value: object, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ProjectInspectionError(f"DVC stage {field} must be a list.")
    paths: list[str] = []
    for item in value:
        path = item
        if isinstance(item, dict):
            keys = tuple(item)
            if len(keys) != 1:
                raise ProjectInspectionError(f"DVC stage {field} entries must be paths.")
            path = keys[0]
        if not isinstance(path, str) or not path:
            raise ProjectInspectionError(f"DVC stage {field} entries must be paths.")
        paths.append(path)
    if len(paths) > MAX_STAGE_PATHS:
        raise ProjectInspectionError(f"DVC stage {field} exceeds the path limit.")
    if len(paths) != len(set(paths)):
        raise ProjectInspectionError(f"DVC stage {field} entries must be unique.")
    return tuple(paths)


def summarize_pipeline_status(
    raw_output: str,
    *,
    definition: PipelineDefinition,
) -> dict[str, JSONValue]:
    """Parse bounded DVC JSON status into deterministic changed-stage metadata."""
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError as error:
        raise ProjectInspectionError("DVC status output is not valid JSON.") from error
    if not isinstance(payload, dict):
        raise ProjectInspectionError("DVC status output must be an object.")

    changed_stages: list[JSONValue] = []
    known_stages = {stage.stage_id for stage in definition.stages}
    for raw_stage_id in sorted(payload):
        if not isinstance(raw_stage_id, str) or raw_stage_id not in known_stages:
            raise ProjectInspectionError("DVC status returned an unknown stage.")
        raw_changes = payload[raw_stage_id]
        if not isinstance(raw_changes, list):
            raise ProjectInspectionError("DVC stage status must be a list.")
        changed_dependencies: set[str] = set()
        changed_outputs: set[str] = set()
        for entry in raw_changes:
            if not isinstance(entry, dict):
                raise ProjectInspectionError("DVC status changes must be objects.")
            for category, target in (
                ("changed deps", changed_dependencies),
                ("changed outs", changed_outputs),
            ):
                changes = entry.get(category)
                if changes is None:
                    continue
                if not isinstance(changes, dict):
                    raise ProjectInspectionError("DVC status change details must be objects.")
                if any(not isinstance(path, str) for path in changes):
                    raise ProjectInspectionError("DVC status paths must be strings.")
                target.update(cast(dict[str, object], changes))
        changed_stages.append(
            {
                "stage_id": raw_stage_id,
                "changed_dependency_count": len(changed_dependencies),
                "changed_output_count": len(changed_outputs),
                "changed_dependencies": sorted(changed_dependencies),
                "changed_outputs": sorted(changed_outputs),
            }
        )

    changed_ids = {cast(dict[str, JSONValue], stage)["stage_id"] for stage in changed_stages}
    return {
        "schema_version": 1,
        "total_stage_count": len(definition.stages),
        "changed_stage_count": len(changed_stages),
        "unchanged_stage_count": len(definition.stages) - len(changed_ids),
        "changed_stages": changed_stages,
    }
