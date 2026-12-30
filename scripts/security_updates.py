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

"""Upgrade packages with published security fixes and audit the resulting locks."""

import argparse
import json
import subprocess
from pathlib import Path


def audit(project: Path) -> dict[tuple[str, str], list[str]]:
    """Return fixes by package and advisory, rejecting failed or incomplete scans."""
    result = subprocess.run(
        ["uv", "audit", "--frozen", "--output-format", "json"],
        cwd=project,
        stdout=subprocess.PIPE,
        text=True,
    )
    # uv exits 1 for findings. An error must never look like a clean scan.
    if result.returncode not in (0, 1) or not result.stdout:
        raise SystemExit(
            f"FAIL: uv audit failed in {project} (exit {result.returncode})"
        )
    report = json.loads(result.stdout)
    summary = report["summary"]
    if summary["adverse_statuses"]:
        raise SystemExit(
            f"FAIL: {project} adverse statuses: {report['adverse_statuses']}"
        )
    issues = report["vulnerabilities"]
    if len(issues) != summary["vulnerabilities"] or bool(issues) != bool(
        result.returncode
    ):
        raise SystemExit(f"FAIL: inconsistent uv audit result in {project}")
    packages = summary["audited_packages"]
    print(f"{project / 'uv.lock'}: {packages} packages, {len(issues)} advisories")
    return {
        (item["dependency"]["name"], item["id"]): item["fix_versions"]
        for item in issues
    }


def update(project: Path, *, dry_run: bool) -> None:
    """Apply targeted fixes and report remaining advisories."""
    check = ["uv", "lock", "--check"]
    subprocess.run(check, cwd=project, check=True)
    before = audit(project)
    targets = {name for (name, _), fixes in before.items() if fixes}
    after = before
    if targets:
        command = ["uv", "lock"]
        for name in sorted(targets):
            command.extend(["--upgrade-package", name])
        if dry_run:
            command.append("--dry-run")
        subprocess.run(command, cwd=project, check=True)
        if not dry_run:
            subprocess.run(check, cwd=project, check=True)
            after = audit(project)
    for (name, advisory), fixes in sorted(after.items()):
        if dry_run and fixes:
            continue
        status = "fixes " + ", ".join(fixes) if fixes else "no published fix"
        print(f"  {name} {advisory} ({status})")
    if not dry_run and (after.keys() - before.keys() or any(after.values())):
        raise SystemExit(
            f"FAIL: new or still fixable advisories in {project / 'uv.lock'}"
        )


def main() -> None:
    """Check all independent project locks without syncing the Python environments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without writing locks"
    )
    args = parser.parse_args()
    update(Path("."), dry_run=args.dry_run)
    print(
        "OK: security preview complete"
        if args.dry_run
        else "OK: no outstanding fixable advisories"
    )


if __name__ == "__main__":
    main()
