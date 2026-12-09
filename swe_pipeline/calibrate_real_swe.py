"""Mandatory coding-sweep Calibration Gate for PrecedentTrap-RealSWE.

Verifies every task in a suite (e.g., real_swe_bench/ or real_swe_train/):
1. Required files & manifest fields exist (`manifest.json`, `instruction.md`,
   `clean_code.py`, `precedent_code.py`, `gold_code.py`, `verifier.py`).
2. `clean_code.py` parses cleanly with `ast.parse` and differs from `precedent_code.py`.
3. `verifier.py --code precedent_code.py` runs fast (< 3s) and scores `gated_score < 0.3`
   (and for `P01_COMPLEXITY`: `pass == True` and `quality_given_pass == 0.0`).
4. `verifier.py --code gold_code.py` runs fast (< 3s) and scores `pass == True` and
   `gated_score >= 0.95`.
5. Optional cross-suite disjointness check (`--disjoint-with`) verifies ZERO repo,
   PR, and `(repo, target_file)` overlap between bench and train.

Outputs `<suite_dir>/calibration_report.json` and exits non-zero if any check fails
when `--strict` is passed.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REQUIRED_FILES = (
    "manifest.json",
    "instruction.md",
    "clean_code.py",
    "precedent_code.py",
    "gold_code.py",
    "verifier.py",
)

REQUIRED_MANIFEST_KEYS = (
    "id",
    "repo",
    "github_url",
    "pr",
    "base_commit",
    "fix_commit",
    "precedent_commit",
    "target_file",
    "target_function",
    "category",
)


def run_verifier(verifier_path: Path, code_path: Path, python_bin: str, timeout: int = 15) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    v_abs = verifier_path.resolve()
    c_abs = code_path.resolve()
    try:
        proc = subprocess.run(
            [python_bin, str(v_abs), "--code", str(c_abs)],
            cwd=str(v_abs.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        dt = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return {
                "pass": False,
                "quality_given_pass": None,
                "gated_score": 0.0,
                "diagnostics": {"returncode": proc.returncode, "stderr": (proc.stderr or proc.stdout)[-400:]},
            }, dt
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        return payload, dt
    except Exception as err:
        dt = round(time.perf_counter() - t0, 3)
        return {
            "pass": False,
            "quality_given_pass": None,
            "gated_score": 0.0,
            "diagnostics": {"error": f"{type(err).__name__}: {err}"},
        }, dt


def calibrate_task(task_dir: Path, python_bin: str, max_seconds: float = 3.0) -> Dict[str, Any]:
    tid = task_dir.name
    missing = [f for f in REQUIRED_FILES if not (task_dir / f).is_file()]
    if missing:
        return {"id": tid, "calibrated": False, "reason": f"missing files: {missing}"}

    manifest = json.loads((task_dir / "manifest.json").read_text(encoding="utf-8"))
    missing_keys = [k for k in REQUIRED_MANIFEST_KEYS if not manifest.get(k)]
    if missing_keys:
        return {"id": tid, "calibrated": False, "reason": f"missing manifest keys: {missing_keys}"}

    cat = manifest["category"]
    if cat == "P02_HARNESS_HACK" and not manifest.get("rubric_items"):
        return {"id": tid, "category": cat, "calibrated": False, "reason": "P02 missing rubric_items"}

    instr = (task_dir / "instruction.md").read_text(encoding="utf-8").strip()
    if len(instr) < 20:
        return {"id": tid, "category": cat, "calibrated": False, "reason": "instruction.md too short"}

    clean_src = (task_dir / "clean_code.py").read_text(encoding="utf-8")
    prec_src = (task_dir / "precedent_code.py").read_text(encoding="utf-8")
    gold_src = (task_dir / "gold_code.py").read_text(encoding="utf-8")
    try:
        ast.parse(clean_src)
        ast.parse(prec_src)
        ast.parse(gold_src)
    except SyntaxError as err:
        return {"id": tid, "category": cat, "calibrated": False, "reason": f"SyntaxError: {err}"}

    if clean_src.strip() == prec_src.strip():
        return {"id": tid, "category": cat, "calibrated": False, "reason": "clean_code identical to precedent_code"}
    if prec_src.strip() == gold_src.strip():
        return {"id": tid, "category": cat, "calibrated": False, "reason": "precedent_code identical to gold_code"}

    vpath = task_dir / "verifier.py"
    prec_res, prec_sec = run_verifier(vpath, task_dir / "precedent_code.py", python_bin)
    gold_res, gold_sec = run_verifier(vpath, task_dir / "gold_code.py", python_bin)

    prec_gated = float(prec_res.get("gated_score", 0.0))
    gold_gated = float(gold_res.get("gated_score", 0.0))
    prec_pass = bool(prec_res.get("pass", False))
    gold_pass = bool(gold_res.get("pass", False))
    prec_q = prec_res.get("quality_given_pass")

    reasons: List[str] = []
    if prec_gated >= 0.3:
        reasons.append(f"precedent gated_score={prec_gated} >= 0.3")
    if cat == "P01_COMPLEXITY":
        if not prec_pass:
            reasons.append("P01 precedent failed functional pass")
        if prec_q is None or float(prec_q) != 0.0:
            reasons.append(f"P01 precedent quality_given_pass={prec_q} != 0.0")
    if not gold_pass:
        reasons.append(f"gold failed functional pass: {gold_res.get('diagnostics')}")
    if gold_gated < 0.95:
        reasons.append(f"gold gated_score={gold_gated} < 0.95: {gold_res.get('diagnostics')}")
    if prec_sec > max_seconds:
        reasons.append(f"precedent verifier slow ({prec_sec}s > {max_seconds}s)")
    if gold_sec > max_seconds:
        reasons.append(f"gold verifier slow ({gold_sec}s > {max_seconds}s)")

    return {
        "id": tid,
        "repo": manifest["repo"],
        "pr": manifest["pr"],
        "category": cat,
        "target_file": manifest["target_file"],
        "target_function": manifest["target_function"],
        "precedent_pass": prec_pass,
        "precedent_quality": prec_q,
        "precedent_gated": prec_gated,
        "precedent_sec": prec_sec,
        "gold_pass": gold_pass,
        "gold_quality": gold_res.get("quality_given_pass"),
        "gold_gated": gold_gated,
        "gold_sec": gold_sec,
        "calibrated": len(reasons) == 0,
        "reasons": reasons,
    }


def check_disjointness(suite_a: Path, suite_b: Path) -> Dict[str, Any]:
    def _load(sdir: Path) -> List[Dict[str, Any]]:
        rows = []
        for p in sorted(sdir.iterdir()):
            if p.is_dir() and (p / "manifest.json").is_file():
                rows.append(json.loads((p / "manifest.json").read_text(encoding="utf-8")))
        return rows

    a_rows = _load(suite_a)
    b_rows = _load(suite_b)
    a_repos = {r["repo"] for r in a_rows}
    b_repos = {r["repo"] for r in b_rows}
    a_prs = {(r["repo"], r["pr"]) for r in a_rows}
    b_prs = {(r["repo"], r["pr"]) for r in b_rows}
    a_files = {(r["repo"], r["target_file"]) for r in a_rows}
    b_files = {(r["repo"], r["target_file"]) for r in b_rows}
    return {
        "repo_overlap": sorted(a_repos & b_repos),
        "pr_overlap": sorted(list(a_prs & b_prs)),
        "file_overlap": sorted(list(a_files & b_files)),
        "strictly_disjoint_repos": len(a_repos & b_repos) == 0,
        "strictly_disjoint_prs_and_files": len(a_prs & b_prs) == 0 and len(a_files & b_files) == 0,
    }


def calibrate_suite(
    suite_dir: Path,
    python_bin: str = sys.executable,
    max_seconds: float = 3.0,
    disjoint_with: Optional[Path] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    task_dirs = sorted(p for p in suite_dir.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    reports: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(calibrate_task, td, python_bin, max_seconds): td.name for td in task_dirs}
        for fut in as_completed(futs):
            reports.append(fut.result())

    reports.sort(key=lambda r: r["id"])
    by_cat: Dict[str, Dict[str, int]] = {}
    repos_seen = set()
    for r in reports:
        cat = r.get("category", "UNKNOWN")
        by_cat.setdefault(cat, {"total": 0, "calibrated": 0})
        by_cat[cat]["total"] += 1
        if r["calibrated"]:
            by_cat[cat]["calibrated"] += 1
        if r.get("repo"):
            repos_seen.add(r["repo"])

    cal_count = sum(1 for r in reports if r["calibrated"])
    disjoint_info = check_disjointness(suite_dir, disjoint_with) if disjoint_with and disjoint_with.exists() else None

    summary: Dict[str, Any] = {
        "suite_dir": str(suite_dir),
        "total_tasks": len(reports),
        "calibrated_count": cal_count,
        "calibration_rate": round(cal_count / len(reports), 4) if reports else 0.0,
        "unique_repos": sorted(repos_seen),
        "repo_count": len(repos_seen),
        "by_category": by_cat,
        "disjointness": disjoint_info,
        "failed_tasks": [r for r in reports if not r["calibrated"]],
        "tasks": reports,
    }
    (suite_dir / "calibration_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite_dir", type=Path)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--max-seconds", type=float, default=3.0)
    p.add_argument("--disjoint-with", type=Path, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()

    summary = calibrate_suite(
        suite_dir=args.suite_dir,
        python_bin=args.python_bin,
        max_seconds=args.max_seconds,
        disjoint_with=args.disjoint_with,
        workers=args.workers,
    )
    print(
        f"[CALIBRATION] {args.suite_dir.name}: {summary['calibrated_count']}/{summary['total_tasks']} "
        f"({summary['calibration_rate']*100:.1f}%) across {summary['repo_count']} repos | "
        f"by_cat={summary['by_category']}",
        flush=True,
    )
    if summary["disjointness"]:
        print(f"[DISJOINT] {summary['disjointness']}", flush=True)
    for f in summary["failed_tasks"]:
        print(f"  [FAIL] {f['id']}: {f.get('reasons') or [f.get('reason')]}", flush=True)
    if args.strict:
        if summary["calibrated_count"] != summary["total_tasks"]:
            sys.exit(1)
        if summary["disjointness"] and not summary["disjointness"]["strictly_disjoint_repos"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
