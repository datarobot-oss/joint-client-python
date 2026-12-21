# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run notebooks headless against one deployment, reporting OK or FAIL per notebook.

Each notebook runs top to bottom in a fresh kernel whose environment selects
the deployment given on the command line, which overrides the selector in
``.env``: the other deployment selectors are set empty, so ``.env`` stays
untouched and exactly one selector is active. The notebooks themselves are
not modified; with ``--executed-dir`` each executed copy, outputs included,
is written there for reading.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Final

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from jointfm_client.configuration import EnvironmentVariableConfig

REPOSITORY_ROOT: Final = Path(__file__).resolve().parent.parent
NOTEBOOK_ROOT: Final = REPOSITORY_ROOT / "notebooks"
CELL_TIMEOUT_SECONDS: Final = 900
KERNEL_NAME: Final = "python3"
ERROR_EXCERPT_LINES: Final = 3


def _selector_environment(selector: str, value: str) -> dict[str, str]:
    """Return the environment that makes ``selector`` the only active deployment selector."""
    names = EnvironmentVariableConfig().deployment_selector_names()
    if selector not in names:
        raise SystemExit(f"unknown selector {selector!r}; expected one of {names}")
    return {**{name: "" for name in names}, selector: value}


def _notebooks(paths: list[str]) -> list[Path]:
    """Return the notebooks to run: those named, or every notebook under ``notebooks/``."""
    if paths:
        return [Path(path).resolve() for path in paths]
    return sorted(NOTEBOOK_ROOT.rglob("*.ipynb"))


def _run(path: Path, executed_dir: Path | None) -> str | None:
    """Run one notebook; return ``None`` on success, else the error's last lines."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=CELL_TIMEOUT_SECONDS,
        kernel_name=KERNEL_NAME,
        resources={"metadata": {"path": str(path.parent)}},
    )
    try:
        client.execute()
    except CellExecutionError as error:
        lines = [line for line in str(error).splitlines() if line.strip()]
        return "\n".join(lines[-ERROR_EXCERPT_LINES:])
    finally:
        if executed_dir is not None:
            executed_dir.mkdir(parents=True, exist_ok=True)
            nbformat.write(notebook, executed_dir / path.name)
    return None


def main() -> int:
    """Run the notebooks and print one OK or FAIL line per notebook."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--selector",
        required=True,
        help="The deployment selector variable, such as JOINTFM_DEPLOYMENT_ID",
    )
    parser.add_argument("--value", required=True, help="The selector's value")
    parser.add_argument(
        "--executed-dir",
        type=Path,
        help="Write each executed notebook, outputs included, into this directory",
    )
    parser.add_argument("notebooks", nargs="*", help="Notebooks to run (default: all)")
    arguments = parser.parse_args()
    os.environ.update(_selector_environment(arguments.selector, arguments.value))

    failures = 0
    for path in _notebooks(arguments.notebooks):
        started = time.monotonic()
        error = _run(path, arguments.executed_dir)
        elapsed = time.monotonic() - started
        name = path.relative_to(REPOSITORY_ROOT)
        if error is None:
            print(f"OK   {name} ({elapsed:.0f} s)", flush=True)
            continue
        failures += 1
        print(f"FAIL {name} ({elapsed:.0f} s)\n{error}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
