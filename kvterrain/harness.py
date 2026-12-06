"""
kvterrain.harness
=================

Run Terraform's offline harnesses on an export: its `Tools/Harnesses~/run-suite.sh`,
which runs the jobs as parallel processes and prints one line per finished job,

    PASS|FAIL|SKIP <job> <seconds>s <log>

then `harnesses: PASS|FAIL (...)`. The harnesses' Python references (step1's
build_hierarchy, the river walks) import this checkout's kvterrain through the
interpreter running this, so they test the exporter code that made the export.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

from .dataset import PROJECT_ROOT

DEFAULT_TERRAFORM = os.path.expanduser("~/Unity/Terrain Generator/Assets/Terraform")
SUITE = os.path.join("Tools", "Harnesses~", "run-suite.sh")


@dataclass
class JobResult:
    verdict: str        # PASS, FAIL or SKIP
    job: str
    seconds: int
    log: str


@dataclass
class SuiteResult:
    ok: bool
    summary: str
    jobs: list = field(default_factory=list)


def _script(terraform: str) -> str:
    script = os.path.join(terraform, SUITE)
    if not os.path.isfile(script):
        raise FileNotFoundError(f"no {SUITE} in {terraform}; is it the Terraform folder, "
                                f"on a branch that has the suite?")
    return script


def list_jobs(terraform: str = DEFAULT_TERRAFORM) -> list:
    """Every job the suite knows, slowest first."""
    out = subprocess.run(["bash", _script(terraform), "--list"], capture_output=True,
                         text=True, check=True).stdout
    return out.split()


def run_suite(export_dir: str, jobs: Optional[list] = None, *,
              terraform: str = DEFAULT_TERRAFORM, parallel: int = 4,
              on_line: Optional[Callable[[str], None]] = None) -> SuiteResult:
    """Run `jobs` (all when None) on `export_dir`; `on_line` sees every line printed."""
    script = _script(terraform)
    env = dict(os.environ, KV_TOOL=PROJECT_ROOT, PY=sys.executable, JOBS=str(parallel))
    proc = subprocess.Popen(["bash", script, os.path.abspath(export_dir), *(jobs or [])],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    res = SuiteResult(ok=False, summary="")
    for line in proc.stdout:
        line = line.rstrip("\n")
        if on_line:
            on_line(line)
        parts = line.split(" ", 3)
        if len(parts) == 4 and parts[0] in ("PASS", "FAIL", "SKIP") and parts[2].endswith("s"):
            res.jobs.append(JobResult(parts[0], parts[1], int(parts[2][:-1]), parts[3]))
        elif line.startswith("harnesses: "):
            res.summary = line
    res.ok = proc.wait() == 0
    return res
