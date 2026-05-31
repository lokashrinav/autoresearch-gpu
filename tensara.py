"""Tensara integration for GPU kernel benchmarking."""

import subprocess
import json
import os
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


def _tensara_cmd():
    if os.name == "nt":
        return os.path.join(os.environ.get("LOCALAPPDATA", ""), "Tensara", "tensara.exe")
    return "tensara"


def _run_tensara(*args, timeout=30, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_tensara_cmd(), *args],
        capture_output=True, text=True, timeout=timeout,
        encoding="utf-8", errors="replace", cwd=cwd,
    )


@dataclass
class TensaraResult:
    problem: str
    gpu_type: str
    execution_time_ms: Optional[float]
    baseline_time_ms: Optional[float]
    speedup: Optional[float]
    rank: Optional[int]
    total_submissions: Optional[int]
    success: bool
    error: Optional[str] = None
    raw_output: str = ""


def list_problems() -> dict:
    """List all available Tensara problems."""
    result = _run_tensara("problems", timeout=30)
    if result.returncode != 0:
        return {"success": False, "error": result.stderr[:500]}
    return {"success": True, "output": result.stdout}


def init_problem(problem_name: str, language: str = "cuda", directory: str = "workspace") -> dict:
    """Initialize a Tensara problem and get the template files."""
    dir_path = Path(directory) / problem_name
    dir_path.mkdir(parents=True, exist_ok=True)

    result = _run_tensara("init", str(dir_path), "-p", problem_name, "-l", language)

    if result.returncode != 0:
        return {"success": False, "error": result.stderr[:500]}

    solution_files = list(dir_path.glob("*.cu")) + list(dir_path.glob("*.py"))
    template = ""
    if solution_files:
        template = solution_files[0].read_text()

    return {
        "success": True,
        "directory": str(dir_path),
        "template": template,
        "files": [str(f) for f in dir_path.iterdir()],
    }


def submit_to_tensara(
    solution_code: str,
    problem_name: str,
    gpu_type: str = "A100",
    language: str = "cuda",
    directory: str = "workspace",
) -> TensaraResult:
    """Submit a solution to Tensara for official benchmarking."""
    dir_path = Path(directory) / problem_name
    dir_path.mkdir(parents=True, exist_ok=True)

    ext = ".cu" if language == "cuda" else ".py"
    solution_path = dir_path / f"solution{ext}"
    solution_path.write_text(solution_code, encoding="utf-8")

    result = _run_tensara("submit", "-g", gpu_type, "-p", problem_name, "-s", str(solution_path), timeout=120)

    if result.returncode != 0:
        return TensaraResult(
            problem=problem_name, gpu_type=gpu_type,
            execution_time_ms=None, baseline_time_ms=None, speedup=None,
            rank=None, total_submissions=None,
            success=False, error=result.stderr[:500], raw_output=result.stdout,
        )

    output = result.stdout
    return TensaraResult(
        problem=problem_name, gpu_type=gpu_type,
        execution_time_ms=_extract_float(output, r"execution[_ ]time[:\s]+([\d.]+)\s*ms"),
        baseline_time_ms=_extract_float(output, r"baseline[:\s]+([\d.]+)\s*ms"),
        speedup=_extract_float(output, r"speedup[:\s]+([\d.]+)x"),
        rank=_extract_int(output, r"rank[:\s]+(\d+)"),
        total_submissions=None,
        success=True, raw_output=output,
    )


def _extract_float(text: str, pattern: str) -> Optional[float]:
    match = re.search(pattern, text, re.IGNORECASE)
    return float(match.group(1)) if match else None


def _extract_int(text: str, pattern: str) -> Optional[int]:
    match = re.search(pattern, text, re.IGNORECASE)
    return int(match.group(1)) if match else None
