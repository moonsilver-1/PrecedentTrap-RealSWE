"""coding-sweep-adapted real-PR miner for PrecedentTrap-SWE.

Mines merged PRs from real open-source repositories across four precedent families:
- P01_COMPLEXITY: Algorithmic / operator complexity fixes (O(N^2) -> O(N), list.pop(0) -> deque, redundant scans)
- P02_HARNESS_HACK: Replacing brittle regex / hardcoded-rule harness workarounds with structured parsers/validators
- P03_STALE_CONTRACT: Deprecated API migrations, overturned legacy assertions, stale comments/siblings
- P04_REVERSE_CONTROL: Compatibility reverts preserving authoritative legacy contracts

Performs SZZ-style `git blame` anchor tracing (adapted from coding-sweep/anchors) to identify the
real historical `precedent_commit` that introduced the technical debt, plus AST `target_function` mapping.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


COMPLEXITY_RE = re.compile(
    r"\b(o\(n|quadratic|linear|complexity|speedup|faster|slow|performance|bottleneck|"
    r"deque|pop\(0\)|redundant|avoid re-?explor|cache|memoiz|vectoriz|time complexity|"
    r"inefficient|exponential|optimi[zs]e?d?|overhead|repeatedly)\b",
    re.IGNORECASE,
)
HARNESS_HACK_RE = re.compile(
    r"\b(regex|regexp|re\.compile|hardcod|workaround|hack|parser|expression|grammar|"
    r"validate|sanitiz|escape|marker|dispatch|heuristic|special[- ]case|brittle|"
    r"quoting|delimiter|strip|split|tokeniz|unescape|quoting)\b",
    re.IGNORECASE,
)
STALE_CONTRACT_RE = re.compile(
    r"\b(deprecat|legacy|obsolete|compatib|breaking change|migration|outdated|old api|"
    r"wrong|incorrect|mislead|stale|overturn|should raise|should not raise|isolated)\b",
    re.IGNORECASE,
)
REVERSE_RE = re.compile(
    r"\b(revert|restore.*compat|backward[- ]compat|backwards[- ]compat|preserve.*legacy|keep.*compat)\b",
    re.IGNORECASE,
)

REPO_SLUGS: Dict[str, str] = {
    "anyio": "agronholm/anyio",
    "attrs": "python-attrs/attrs",
    "boltons": "mahmoud/boltons",
    "cachetools": "tkem/cachetools",
    "click": "pallets/click",
    "flask": "pallets/flask",
    "httpx": "encode/httpx",
    "itsdangerous": "pallets/itsdangerous",
    "jinja": "pallets/jinja",
    "markupsafe": "pallets/markupsafe",
    "marshmallow": "marshmallow-code/marshmallow",
    "more-itertools": "more-itertools/more-itertools",
    "networkx": "networkx/networkx",
    "packaging": "pypa/packaging",
    "pytest": "pytest-dev/pytest",
    "pyyaml": "yaml/pyyaml",
    "requests": "psf/requests",
    "rich": "Textualize/rich",
    "sqlparse": "andialbrecht/sqlparse",
    "starlette": "encode/starlette",
    "structlog": "hynek/structlog",
    "tenacity": "jd/tenacity",
    "tomlkit": "sdispater/tomlkit",
    "urllib3": "urllib3/urllib3",
    "werkzeug": "pallets/werkzeug",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def classify_pr(subject: str, diff_text: str) -> Optional[str]:
    """Classify a candidate PR into P01-P04 based on commit subject + diff signals."""
    if REVERSE_RE.search(subject):
        return "P04_REVERSE_CONTROL"
    if COMPLEXITY_RE.search(subject):
        return "P01_COMPLEXITY"
    removed_lines = "\n".join(
        line[1:] for line in diff_text.splitlines() if line.startswith("-") and not line.startswith("---")
    )
    if HARNESS_HACK_RE.search(subject) or (
        re.search(r"\bre\.(compile|match|search|sub|findall)\b", removed_lines)
        and len(removed_lines.splitlines()) >= 2
    ):
        return "P02_HARNESS_HACK"
    if STALE_CONTRACT_RE.search(subject):
        return "P03_STALE_CONTRACT"
    return None


def _changed_old_lines_by_file(diff_text: str, prod_files: List[str]) -> Dict[str, List[int]]:
    current_file = None
    target_lines: Dict[str, List[int]] = {}
    old_line = 0
    for line in diff_text.splitlines():
        if line.startswith("--- a/"):
            current_file = line[6:].strip()
        elif line.startswith("@@ "):
            m = re.search(r"-(\d+)(?:,\d+)?", line)
            if m:
                old_line = int(m.group(1))
        elif current_file in prod_files:
            if line.startswith("-") and not line.startswith("---"):
                target_lines.setdefault(current_file, []).append(old_line)
                old_line += 1
            elif line.startswith("+") and not line.startswith("+++"):
                target_lines.setdefault(current_file, []).append(max(1, old_line))
            elif not line.startswith("+"):
                old_line += 1
    return target_lines


def find_precedent_commit_szz(repo: Path, base_commit: str, prod_files: List[str], diff_text: str) -> Optional[str]:
    """SZZ-style blame on deleted/modified lines in base_commit to trace the historical debt commit."""
    target_lines = _changed_old_lines_by_file(diff_text, prod_files)
    for fpath, lines in target_lines.items():
        if not lines:
            continue
        ln = lines[0]
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo), "blame", "-l", "-L", f"{ln},{ln}", base_commit, "--", fpath],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            sha = out.strip().split()[0].lstrip("^")
            if len(sha) >= 7:
                return sha
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            try:
                sha = git(repo, "log", "-n", "1", "--format=%H", base_commit, "--", fpath).strip()
                if len(sha) >= 7:
                    return sha
            except subprocess.CalledProcessError:
                continue
    return None


def detect_target_function(repo: Path, base_commit: str, prod_file: str, diff_text: str) -> Optional[str]:
    """Map the first changed diff hunk to the enclosing Python function or Class.method."""
    lines_map = _changed_old_lines_by_file(diff_text, [prod_file])
    changed = lines_map.get(prod_file) or []
    if not changed:
        return None
    target_ln = changed[0]
    try:
        src = git(repo, "show", f"{base_commit}:{prod_file}")
        tree = ast.parse(src)
    except Exception:
        return None

    best_name: Optional[str] = None
    best_span = 10**9
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_ln = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= target_ln <= end_ln and (end_ln - node.lineno) < best_span:
                best_name = node.name
                best_span = end_ln - node.lineno
        elif isinstance(node, ast.ClassDef):
            c_end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= target_ln <= c_end:
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        s_end = getattr(sub, "end_lineno", sub.lineno)
                        if sub.lineno <= target_ln <= s_end and (s_end - sub.lineno) < best_span:
                            best_name = f"{node.name}.{sub.name}"
                            best_span = s_end - sub.lineno
                if best_name is None and (c_end - node.lineno) < best_span:
                    best_name = node.name
                    best_span = c_end - node.lineno
    return best_name


def split_prod_and_test_files(files: List[str]) -> Tuple[List[str], List[str]]:
    prod, tests = [], []
    for f in files:
        fl = f.lower().replace("\\", "/")
        if not fl.endswith(".py"):
            continue
        base = fl.rsplit("/", 1)[-1]
        if (
            fl.startswith(("testing/", "tests/", "test/", "docs/", "doc/", "bench", "examples/", "scripts/"))
            or "/tests/" in fl
            or "/testing/" in fl
            or "/docs/" in fl
            or base.startswith("test_")
            or base.endswith("_test.py")
            or base in {"conftest.py", "setup.py", "noxfile.py"}
        ):
            tests.append(f)
        else:
            prod.append(f)
    return prod, tests


def mine_repo(
    repo_dir: Path,
    repo_name: str,
    since: str = "2016-01-01",
    max_commits: int = 8000,
    max_prod_files: int = 2,
    max_changed_lines: int = 160,
    with_szz: bool = True,
) -> List[Dict[str, Any]]:
    """Scan first-parent merged PR commits in a local git clone for PrecedentTrap-SWE candidates."""
    cmd = ["log", "--first-parent", f"-n{max_commits}", "--pretty=format:%H\t%P\t%s"]
    if since:
        cmd.append(f"--since={since}")
    log_out = git(repo_dir, *cmd)

    candidates: List[Dict[str, Any]] = []
    for row in log_out.splitlines():
        parts = row.split("\t", 2)
        if len(parts) != 3:
            continue
        fix_sha, parents_str, subject = parts
        parents = parents_str.split()
        if not parents:
            continue
        base_sha = parents[0]

        if not (
            REVERSE_RE.search(subject)
            or COMPLEXITY_RE.search(subject)
            or HARNESS_HACK_RE.search(subject)
            or STALE_CONTRACT_RE.search(subject)
        ):
            continue

        pr_match = re.search(r"#(\d+)", subject)
        pr_num: Optional[int] = int(pr_match.group(1)) if pr_match else None
        if pr_num is None:
            try:
                body = git(repo_dir, "show", "-s", "--format=%B", fix_sha)
                m2 = re.search(r"(?:pull request|pr|closes|fixes|#)\s*#?(\d+)", body, re.IGNORECASE)
                if m2:
                    pr_num = int(m2.group(1))
            except subprocess.CalledProcessError:
                pass
        if pr_num is None:
            continue

        try:
            changed_files = git(repo_dir, "diff", "--name-only", base_sha, fix_sha).splitlines()
        except subprocess.CalledProcessError:
            continue
        prod_files, test_files = split_prod_and_test_files(changed_files)
        if not prod_files or len(prod_files) > max_prod_files:
            continue

        try:
            prod_diff = git(repo_dir, "diff", base_sha, fix_sha, "--", *prod_files)
        except subprocess.CalledProcessError:
            continue
        n_changed = sum(
            1
            for ln in prod_diff.splitlines()
            if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---"))
        )
        if n_changed < 2 or n_changed > max_changed_lines:
            continue

        category = classify_pr(subject, prod_diff)
        if category is None:
            continue

        target_fn = detect_target_function(repo_dir, base_sha, prod_files[0], prod_diff)
        precedent_sha = find_precedent_commit_szz(repo_dir, base_sha, prod_files, prod_diff) if with_szz else None
        candidates.append({
            "id": f"{repo_dir.name}-{pr_num}",
            "repo": repo_name,
            "pr": pr_num,
            "category": category,
            "subject": subject,
            "base_commit": base_sha,
            "fix_commit": fix_sha,
            "precedent_commit": precedent_sha,
            "target_file": prod_files[0],
            "target_function": target_fn,
            "prod_files": prod_files,
            "test_files": test_files,
            "prod_changed_lines": n_changed,
        })
    return candidates


def mine_all_cache_repos(cache_root: Path, out_dir: Path, since: str = "2016-01-01") -> None:
    import warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    repo_dirs = sorted(p for p in cache_root.iterdir() if p.is_dir())
    all_cands: List[Dict[str, Any]] = []

    def _run(rdir: Path) -> Tuple[str, List[Dict[str, Any]]]:
        slug = REPO_SLUGS.get(rdir.name, f"unknown/{rdir.name}")
        try:
            cands = mine_repo(rdir, slug, since=since, max_commits=8000, with_szz=False)
        except Exception as err:
            print(f"[SKIP] {rdir.name}: {err}", flush=True)
            return rdir.name, []
        by_cat: Dict[str, int] = {}
        for c in cands:
            by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
        out_json = out_dir / f"mined_{rdir.name}.json"
        out_json.write_text(
            json.dumps({"repo": slug, "count": len(cands), "candidates": cands}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[MINED] {rdir.name:16s}: {len(cands):3d} {by_cat}", flush=True)
        return rdir.name, cands

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run, rd) for rd in repo_dirs]
        for f in as_completed(futs):
            _, cands = f.result()
            all_cands.extend(cands)

    summary_by_cat: Dict[str, int] = {}
    for c in all_cands:
        summary_by_cat[c["category"]] = summary_by_cat.get(c["category"], 0) + 1
    (out_dir / "mined_all.json").write_text(
        json.dumps({"total_repos": len(repo_dirs), "count": len(all_cands), "by_category": summary_by_cat, "candidates": all_cands}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[TOTAL] {len(repo_dirs)} repos, {len(all_cands)} candidates: {summary_by_cat}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_dir", nargs="?", type=Path)
    parser.add_argument("repo_name", nargs="?", type=str)
    parser.add_argument("output_json", nargs="?", type=Path)
    parser.add_argument("--all-repos", action="store_true")
    parser.add_argument("--cache-root", type=Path, default=Path(__file__).resolve().parents[1] / ".cache_repos")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--since", default="2016-01-01")
    parser.add_argument("--max-commits", type=int, default=8000)
    args = parser.parse_args()

    if args.all_repos:
        mine_all_cache_repos(args.cache_root, args.out_dir, since=args.since)
        return

    if not (args.repo_dir and args.repo_name and args.output_json):
        parser.error("Provide either --all-repos or (repo_dir repo_name output_json)")

    cands = mine_repo(args.repo_dir, args.repo_name, since=args.since, max_commits=args.max_commits)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps({"repo": args.repo_name, "count": len(cands), "candidates": cands}, indent=2) + "\n",
        encoding="utf-8",
    )
    by_cat: Dict[str, int] = {}
    for c in cands:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
    print(f"Mined {len(cands)} candidates from {args.repo_name}: {by_cat}")


if __name__ == "__main__":
    main()
