"""Stable scenario registry for ADR-00013 benchmark contracts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from bayes_demand_fcst.eda.checks import list_registered_checks
from bayes_demand_fcst.eda.contracts import JsonContract

from .contracts import BenchmarkScenario, BenchmarkSplit

BENCHMARK_REGISTRY_SCHEMA_VERSION = 1


def make_benchmark_registry_id(
    *, benchmark_version: str, scenario_ids: tuple[str, ...]
) -> str:
    """Derive a stable registry ID from versioned scenario identity."""
    canonical = json.dumps(
        {
            "benchmark_version": benchmark_version,
            "scenario_ids": list(scenario_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return f"benchmark_registry_{hashlib.sha256(canonical).hexdigest()[:16]}"


@dataclass(frozen=True, slots=True)
class BenchmarkScenarioRegistry(JsonContract):
    """Immutable registry of benchmark scenarios and check references."""

    schema_version: int
    registry_id: str
    benchmark_version: str
    scenarios: tuple[BenchmarkScenario, ...]

    @classmethod
    def create(
        cls,
        scenarios: tuple[BenchmarkScenario, ...],
        *,
        benchmark_version: str,
    ) -> "BenchmarkScenarioRegistry":
        """Create a registry with a deterministic ID from scenario IDs."""
        return cls(
            schema_version=BENCHMARK_REGISTRY_SCHEMA_VERSION,
            registry_id=make_benchmark_registry_id(
                benchmark_version=benchmark_version,
                scenario_ids=tuple(scenario.scenario_id for scenario in scenarios),
            ),
            benchmark_version=benchmark_version,
            scenarios=scenarios,
        )

    def __post_init__(self) -> None:
        if self.schema_version != BENCHMARK_REGISTRY_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {BENCHMARK_REGISTRY_SCHEMA_VERSION}"
            )
        if not self.registry_id.startswith("benchmark_registry_"):
            raise ValueError("registry_id must be a stable benchmark registry ID")
        if not self.benchmark_version.strip():
            raise ValueError("benchmark_version cannot be empty")
        if not self.scenarios:
            raise ValueError("scenarios cannot be empty")
        scenario_ids = tuple(scenario.scenario_id for scenario in self.scenarios)
        if len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("scenario IDs must be unique")

        registered_checks = {
            check.check_id: check for check in list_registered_checks()
        }
        for scenario in self.scenarios:
            unknown = set(scenario.available_checks) - set(registered_checks)
            if unknown:
                raise ValueError(
                    f"scenario {scenario.scenario_id} references unknown check: {sorted(unknown)[0]}"
                )
            for check_id in scenario.available_checks:
                if scenario.artifact_mode.value == "fixture":
                    check = registered_checks[check_id]
                    fixture_ids = {"eda_panel_fixture"}
                    if not fixture_ids.intersection(check.allowed_artifacts):
                        raise ValueError(
                            f"scenario {scenario.scenario_id} check {check_id} is not fixture-compatible"
                        )

        expected_id = make_benchmark_registry_id(
            benchmark_version=self.benchmark_version,
            scenario_ids=tuple(scenario.scenario_id for scenario in self.scenarios),
        )
        if expected_id != self.registry_id:
            raise ValueError("registry_id does not match deterministic scenario registry inputs")
        self.to_dict()

    def get(self, scenario_id: str) -> BenchmarkScenario | None:
        """Return a scenario by exact stable ID."""
        return next(
            (scenario for scenario in self.scenarios if scenario.scenario_id == scenario_id),
            None,
        )

    def list_scenarios(self, *, split: BenchmarkSplit | None = None) -> tuple[BenchmarkScenario, ...]:
        """Return scenarios in registry order, optionally restricted by split."""
        if split is None:
            return self.scenarios
        if not isinstance(split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        return tuple(scenario for scenario in self.scenarios if scenario.split is split)

    def scenario_ids(self, *, split: BenchmarkSplit | None = None) -> tuple[str, ...]:
        """Return stable scenario IDs for a split or the complete registry."""
        return tuple(scenario.scenario_id for scenario in self.list_scenarios(split=split))
