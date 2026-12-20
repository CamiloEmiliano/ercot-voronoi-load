import json
from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).parents[1]


def test_vscode_mcp_config_uses_fixed_local_stdio_entry_point() -> None:
    payload = json.loads((PROJECT_ROOT / ".vscode" / "mcp.json").read_text(encoding="utf-8"))
    server = payload["servers"]["bayes-demand-fcst-read-only"]

    assert server == {
        "type": "stdio",
        "command": "${workspaceFolder}/.venv/bin/python",
        "args": ["-m", "bayes_demand_fcst.mcp_server"],
        "cwd": "${workspaceFolder}",
    }


def test_mcp_sdk_is_pinned_only_as_an_optional_extra() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()

    assert project["project"]["optional-dependencies"]["mcp"] == ["mcp==2.4.0"]
    assert not any(line.strip().startswith("mcp") for line in requirements)
