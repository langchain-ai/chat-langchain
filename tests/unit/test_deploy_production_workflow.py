import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def deploy_step():
    workflow_path = (
        Path(__file__).resolve().parents[2] / ".github/workflows/deploy-production.yml"
    )
    workflow = yaml.safe_load(workflow_path.read_text())
    return next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy Managed Deep Agent"
    )


def test_deployment_name_is_an_environment_input(deploy_step):
    assert deploy_step["env"]["DEPLOYMENT_NAME"] == "${{ inputs.deployment_name }}"
    assert "${{" not in deploy_step["run"]


@pytest.mark.parametrize(
    ("name", "valid"),
    [
        ("chat-langchain-external", True),
        ("a", True),
        ("-flag", False),
        ("two words", False),
        ("", False),
    ],
)
def test_deployment_name_validation(deploy_step, name, valid):
    result = subprocess.run(
        ["bash", "-c", 'uv() { printf "%s\\n" "$@"; }\n' + deploy_step["run"]],
        env={**deploy_step["env"], "DEPLOYMENT_NAME": name},
        capture_output=True,
        text=True,
        check=False,
    )
    if valid:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "run",
            "mda",
            "deploy",
            ".",
            "--name",
            name,
            "--deployment-type",
            "prod",
        ]
    else:
        assert result.returncode == 1
        assert "Deployment name must" in result.stderr
        assert not result.stdout
