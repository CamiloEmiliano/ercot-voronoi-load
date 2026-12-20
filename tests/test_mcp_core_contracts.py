import json
from dataclasses import FrozenInstanceError

import pytest

from bayes_demand_fcst.mcp_core import (
    McpError,
    McpErrorCode,
    McpResultStatus,
    ResourceKind,
    make_mcp_result,
)


def test_mcp_result_is_deterministic_bounded_and_json_safe() -> None:
    first = make_mcp_result(
        status=McpResultStatus.OK,
        resource_kind=ResourceKind.CONTRACT,
        resource_id="weather_station_hourly_v1",
        value={"schema": "weather_station_hourly", "version": 1},
        evidence=(
            {
                "source": "bayes_demand_fcst.weather.contracts",
                "resource_id": "weather_station_hourly_v1",
            },
        ),
        unresolved_decisions=("Timestamp interpretation must remain explicit.",),
    )
    second = make_mcp_result(
        status=McpResultStatus.OK,
        resource_kind=ResourceKind.CONTRACT,
        resource_id="weather_station_hourly_v1",
        value={"schema": "weather_station_hourly", "version": 1},
        evidence=(
            {
                "source": "bayes_demand_fcst.weather.contracts",
                "resource_id": "weather_station_hourly_v1",
            },
        ),
        unresolved_decisions=("Timestamp interpretation must remain explicit.",),
    )

    assert first.result_id == second.result_id
    assert first.to_dict() == second.to_dict()
    assert first.to_dict()["evidence"] == [
        {
            "source": "bayes_demand_fcst.weather.contracts",
            "resource_id": "weather_station_hourly_v1",
        }
    ]
    json.dumps(first.to_dict(), allow_nan=False)

    with pytest.raises(FrozenInstanceError):
        setattr(first, "resource_id", "modified")


def test_mcp_unavailable_result_requires_stable_error() -> None:
    with pytest.raises(ValueError, match="require an error"):
        make_mcp_result(
            status=McpResultStatus.UNAVAILABLE,
            resource_kind=ResourceKind.ARTIFACT,
            resource_id="not_registered",
        )

    result = make_mcp_result(
        status=McpResultStatus.UNAVAILABLE,
        resource_kind=ResourceKind.ARTIFACT,
        resource_id="not_registered",
        error=McpError(
            code=McpErrorCode.UNKNOWN_RESOURCE_ID,
            message="The resource ID is not registered.",
        ),
    )

    assert result.to_dict()["error"] == {
        "code": "unknown_resource_id",
        "message": "The resource ID is not registered.",
    }


def test_mcp_result_rejects_invalid_resource_ids() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.CHECK,
            resource_id="",
        )

    with pytest.raises(ValueError, match="surrounding whitespace"):
        make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.CHECK,
            resource_id=" inspect_timestamp_gaps",
        )
