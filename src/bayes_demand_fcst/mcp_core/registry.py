"""Stable ID policies and metadata for transport-independent inspection."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import cast

from bayes_demand_fcst.eda.checks import ALLOWED_ARTIFACT_PATHS, list_registered_checks
from bayes_demand_fcst.eda.contracts import JSONValue
from bayes_demand_fcst.eda.records import RUN_ID_PATTERN
from bayes_demand_fcst.eda.session_service import SESSION_ID_PATTERN
from bayes_demand_fcst.schema import DatasetSchema
from bayes_demand_fcst.weather.contracts import (
    WEATHER_CALIBRATION_HARMONIC_SCHEMA,
    WEATHER_IRREGULAR_CLEAN_SCHEMA,
    WEATHER_PRIMARY_HOURLY_SCHEMA,
    WEATHER_STATION_HOURLY_SCHEMA,
)

from .contracts import MAX_RESOURCE_ID_LENGTH, ResourceKind
from .dvc_readonly import DvcInspection

_RESOURCE_ID_PATTERN = re.compile(
    rf"[A-Za-z0-9][A-Za-z0-9_-]{{0,{MAX_RESOURCE_ID_LENGTH - 1}}}"
)

_CONTRACT_SCHEMAS: dict[str, DatasetSchema] = {
    "weather_irregular_clean_v1": WEATHER_IRREGULAR_CLEAN_SCHEMA,
    "weather_station_hourly_v1": WEATHER_STATION_HOURLY_SCHEMA,
    "weather_calibration_harmonic_v1": WEATHER_CALIBRATION_HARMONIC_SCHEMA,
    "weather_primary_hourly_v1": WEATHER_PRIMARY_HOURLY_SCHEMA,
}


@dataclass(frozen=True, slots=True)
class ResourceIdPolicy:
    """One static or dynamically allocated resource ID namespace."""

    resource_kind: ResourceKind
    authority: str
    static_ids: tuple[str, ...] = ()
    pattern: str | None = None

    def __post_init__(self) -> None:
        if bool(self.static_ids) == (self.pattern is not None):
            raise ValueError("exactly one of static_ids or pattern is required")
        if len(set(self.static_ids)) != len(self.static_ids):
            raise ValueError("static resource IDs must be unique")
        if self.pattern is not None:
            re.compile(self.pattern)

    def accepts(self, resource_id: object) -> bool:
        """Return whether an exact static or dynamic resource ID is accepted."""
        if not is_well_formed_resource_id(resource_id):
            return False
        if self.static_ids:
            return resource_id in self.static_ids
        return re.fullmatch(cast(str, self.pattern), cast(str, resource_id)) is not None

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a deterministic description of the ID policy."""
        return {
            "resource_kind": self.resource_kind.value,
            "authority": self.authority,
            "static_ids": list(self.static_ids),
            "pattern": self.pattern,
        }


@dataclass(frozen=True, slots=True)
class RegisteredResource:
    """Compact metadata for a static resource from an existing authority."""

    resource_kind: ResourceKind
    resource_id: str
    authority: str
    value: dict[str, JSONValue]

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a JSON-compatible resource registration."""
        return {
            "resource_kind": self.resource_kind.value,
            "resource_id": self.resource_id,
            "authority": self.authority,
            "value": self.value,
        }


class ResourceRegistry:
    """Read-only access to Stage 1 static IDs and dynamic ID policies."""

    def policy(self, resource_kind: ResourceKind) -> ResourceIdPolicy:
        """Return the authoritative ID policy for a resource category."""
        if resource_kind is ResourceKind.PROJECT:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.mcp_core.service",
                static_ids=("overview",),
            )
        if resource_kind is ResourceKind.ARTIFACT:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
                static_ids=tuple(sorted(ALLOWED_ARTIFACT_PATHS)),
            )
        if resource_kind is ResourceKind.CONTRACT:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.mcp_core.registry",
                static_ids=tuple(sorted(_CONTRACT_SCHEMAS)),
            )
        if resource_kind is ResourceKind.CHECK:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.eda.checks.REGISTERED_CHECKS",
                static_ids=tuple(sorted(check.check_id for check in list_registered_checks())),
            )
        if resource_kind is ResourceKind.REPORT:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.eda.records",
                pattern=RUN_ID_PATTERN.pattern,
            )
        if resource_kind is ResourceKind.SESSION:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.eda.session_service",
                pattern=SESSION_ID_PATTERN.pattern,
            )
        if resource_kind is ResourceKind.PIPELINE:
            return ResourceIdPolicy(
                resource_kind=resource_kind,
                authority="bayes_demand_fcst.mcp_core.dvc_readonly",
                static_ids=tuple(inspection.value for inspection in DvcInspection),
            )
        raise ValueError(f"Unsupported resource kind: {resource_kind!r}")

    def list_ids(self, resource_kind: ResourceKind) -> tuple[str, ...]:
        """List exact static IDs; dynamic report/session IDs are not enumerated."""
        return self.policy(resource_kind).static_ids

    def accepts(self, resource_kind: ResourceKind, resource_id: object) -> bool:
        """Return whether a resource ID belongs to the policy namespace."""
        return self.policy(resource_kind).accepts(resource_id)

    def get(self, resource_kind: ResourceKind, resource_id: str) -> RegisteredResource | None:
        """Return static metadata or ``None`` for unknown/dynamic resources."""
        if not self.accepts(resource_kind, resource_id):
            return None
        if resource_kind is ResourceKind.ARTIFACT:
            return self._get_artifact(resource_id)
        if resource_kind is ResourceKind.CONTRACT:
            return self._get_contract(resource_id)
        if resource_kind is ResourceKind.CHECK:
            return self._get_check(resource_id)
        return None

    @staticmethod
    def _get_artifact(resource_id: str) -> RegisteredResource:
        allowed_checks = tuple(
            sorted(
                check.check_id
                for check in list_registered_checks()
                if resource_id in check.allowed_artifacts
            )
        )
        return RegisteredResource(
            resource_kind=ResourceKind.ARTIFACT,
            resource_id=resource_id,
            authority="bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
            value={
                "relative_path": ALLOWED_ARTIFACT_PATHS[resource_id],
                "allowed_checks": list(allowed_checks),
            },
        )

    @staticmethod
    def _get_contract(resource_id: str) -> RegisteredResource:
        schema = _CONTRACT_SCHEMAS[resource_id]
        fields: list[JSONValue] = [
            {
                "name": field.name,
                "logical_type": field.logical_type,
                "nullable": field.nullable,
            }
            for field in schema.fields
        ]
        return RegisteredResource(
            resource_kind=ResourceKind.CONTRACT,
            resource_id=resource_id,
            authority="bayes_demand_fcst.weather.contracts",
            value={
                "schema_name": schema.name,
                "version": schema.version,
                "fields": fields,
                "primary_key": list(schema.primary_key),
            },
        )

    @staticmethod
    def _get_check(resource_id: str) -> RegisteredResource | None:
        for check in list_registered_checks():
            if check.check_id == resource_id:
                return RegisteredResource(
                    resource_kind=ResourceKind.CHECK,
                    resource_id=resource_id,
                    authority="bayes_demand_fcst.eda.checks.REGISTERED_CHECKS",
                    value=cast(dict[str, JSONValue], check.to_dict()),
                )
        return None


def is_well_formed_resource_id(resource_id: object) -> bool:
    """Return whether an object is a bounded, path-free resource identifier."""
    return isinstance(resource_id, str) and _RESOURCE_ID_PATTERN.fullmatch(resource_id) is not None
