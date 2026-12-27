"""How a release is built. The files that say so are in the repository only, not in the package."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

import whykilled

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

pytestmark = pytest.mark.skipif(not WORKFLOWS.is_dir(), reason="this is no checkout")


def commands(name: str) -> list[str]:
    """What the steps of this workflow run to install the tools and to build the package."""
    text = (WORKFLOWS / name).read_text()
    return re.findall(r"- run: (python -m (?:pip install .*tools|build|twine).*)", text)


def test_a_release_names_what_it_runs_by_commit_or_hash():
    # A tag or a branch of an action can be moved to other code, which would run with the right
    # to publish. A tool can get a new version of something that it needs.
    text = (WORKFLOWS / "publish.yml").read_text()
    actions = re.findall(r"uses: *(.*)", text)
    assert len(actions) == 5
    for action in actions:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}  # v\d+\.\d+\.\d+", action), action
    installs = re.findall(r"pip install (.*)", text)
    assert installs == ["--require-hashes -r .github/build-tools.txt", "dist/*.whl"]
    lines = (WORKFLOWS.parent / "build-tools.txt").read_text().splitlines()
    first, *tools = [line for line in lines if not line.startswith("#")]
    assert first == "--only-binary :all:"  # nothing is built, with other tools
    for tool in tools:
        assert re.fullmatch(r"[\w.-]+==\d+(\.\d+)+ --hash=sha256:[0-9a-f]{64}", tool), tool
    assert {"build", "hatchling", "twine"} < {tool.partition("==")[0] for tool in tools}


def test_the_tests_build_the_package_as_a_release_does():
    assert len(commands("publish.yml")) == 3
    assert commands("publish.yml") == commands("tests.yml")


def test_a_release_finds_the_version_that_the_package_has():
    [finds] = re.findall(r"version=\$\((.*)\)\n", (WORKFLOWS / "publish.yml").read_text())
    top = WORKFLOWS.parent.parent
    done = subprocess.run(["sh", "-c", finds], cwd=top, capture_output=True, text=True)
    assert (done.stdout, done.stderr) == (f"{whykilled.__version__}\n", "")
