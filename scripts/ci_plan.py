# ruff: noqa: T201
"""Decide what CI runs for this event: the fast lane, the full matrix, or nothing.

Run by the `plan` job of `.github/workflows/ci.yml`; prints `lane=` and `matrix=` for `$GITHUB_OUTPUT`.

- **full**: every Python on Ubuntu 26.04 (what production runs), macOS and Windows, and the lowest Python on
  Ubuntu 24.04 (`FULL`). Runs for the merge queue, pull requests into `release/**` and manual runs.
  A manual run can select a single OS.
- **fast**: Ubuntu 26.04 with the lowest supported Python. All pull requests into main use this lane
  because main requires the merge queue. Forks may lack repository variables, so use the target branch.
- **none**: a pull request, or a merge queue group, that changes nothing the tests read (docs, other workflows,
  release scripts). `CI result` passes. A merge queue group is judged by everything it would merge (its base to
  its head), so a group holding one PR that does touch tested files runs the full lane.

Environment: EVENT, PR, BASE (the pull request's target branch), GROUP_BASE / GROUP_HEAD (a merge queue
group's commits), REPO, OS_INPUT (from the workflow), GH_TOKEN for `gh`.
`--files a b c` replaces the PR's changed files (local testing).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

# Linux: every Python on ubuntu-26.04, the Ubuntu production runs, and the lowest on ubuntu-24.04, the older
# Ubuntu still supported. Versions by name, not ubuntu-latest: moving to the next Ubuntu is a change made here,
# not one the runner images make for us (ubuntu-latest became 26.04 in November 2026).
# GitHub's 26.04 image 20261122 shut runners down near the end of a full run in 3 of its 86 test jobs ("The
# runner has received a shutdown signal", exit 143, no test failed; actions/runner-images#15179), and none of
# the 320 on earlier 26.04 images. That is their infrastructure: if it comes back, look at the runner's memory
# and disk, or run fewer workers, rather than leave the OS production runs.
LINUX = "ubuntu-26.04"
OLDER_LINUX = "ubuntu-24.04"
PYTHONS = ["3.11", "3.12", "3.13"]
# The full lane: each OS with the Pythons it runs.
FULL = {LINUX: PYTHONS, OLDER_LINUX: PYTHONS[:1], "macos-latest": PYTHONS, "windows-latest": PYTHONS}
FAST = {"os": LINUX, "python": "3.11"}
COVERAGE = {"os": LINUX, "python": "3.13"}  # one cell of the full matrix measures coverage

# Files the tests (or the CI job itself) depend on. Anything else (docs, other workflows) skips the tests.
TESTED = re.compile(
    r"^(python/|docs/models/|pyproject\.toml$|uv\.lock$|scripts/(audit_models|generate_models|ci_plan|ci_flaky)\.py$"
    r"|\.github/workflows/ci\.yml$)"
)


# GitHub's compare API lists at most this many files; a group that changes more runs the full lane.
COMPARE_FILE_LIMIT = 300


def gh(*args: str) -> str:
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def changed_files(argv: list[str], event: str) -> list[str] | None:
    """The files the change touches: a pull request's, or everything a merge queue group would merge. None:
    not known (a manual run, or more files than the compare API lists), which plans the full lane."""
    if "--files" in argv:
        return argv[argv.index("--files") + 1 :]
    repo = os.environ.get("REPO", "")
    if event == "pull_request":
        out = gh(f"repos/{repo}/pulls/{os.environ['PR']}/files", "--paginate", "--jq", ".[].filename")
        return [line for line in out.splitlines() if line]
    if event == "merge_group":
        base, head = os.environ.get("GROUP_BASE", ""), os.environ.get("GROUP_HEAD", "")
        if not base or not head:
            return None
        files = [
            entry["filename"] for entry in json.loads(gh(f"repos/{repo}/compare/{base}...{head}")).get("files", [])
        ]
        return None if len(files) >= COMPARE_FILE_LIMIT else files
    return None


def plan(event: str, files: list[str] | None, os_input: str, base: str = "") -> tuple[str, list[dict]]:
    if event in ("pull_request", "merge_group") and files is not None and not any(TESTED.match(f) for f in files):
        return "none", []
    lane = "fast" if event == "pull_request" and base == "main" else "full"
    if lane == "fast":
        cells = [FAST]
    else:
        oses = [os_input] if os_input and os_input != "all" else list(FULL)
        cells = [{"os": o, "python": p} for o in oses for p in FULL.get(o, PYTHONS)]
    return lane, [{**c, "coverage": c == COVERAGE} for c in cells]


def main(argv: list[str]) -> None:
    event = os.environ.get("EVENT", "")
    files = changed_files(argv, event)
    lane, matrix = plan(event, files, os.environ.get("OS_INPUT", ""), os.environ.get("BASE", ""))
    print(f"lane={lane}")
    print(f"matrix={json.dumps(matrix)}")
    print(f"{event}: lane {lane}, {len(matrix)} job(s)", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
