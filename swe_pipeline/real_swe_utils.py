"""Shared utilities for building PrecedentTrap-RealSWE tasks and causal Clean/Precedent views."""

from __future__ import annotations

import ast
import difflib
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
CACHE_REPOS = ROOT / ".cache_repos"


def git_out(repo_dir: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), *args],
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def verify_sha(repo_dir: Path, rev: str) -> str:
    return git_out(repo_dir, "rev-parse", "--verify", rev).strip()


def compute_precedent_commit(repo_dir: Path, base_commit: str, target_file: str, fix_commit: str) -> str:
    """Trace the real historical debt commit via SZZ blame (full clones) or git log history (partial clones)."""
    # Partial clones (--filter=blob:none) would fetch hundreds of blobs during git blame;
    # use fast local commit-tree history when promisor filter is enabled.
    is_partial = False
    try:
        prom = git_out(repo_dir, "config", "--get", "remote.origin.promisor").strip().lower()
        is_partial = prom == "true"
    except Exception:
        pass

    if not is_partial:
        try:
            diff_text = git_out(repo_dir, "diff", base_commit, fix_commit, "--", target_file)
        except subprocess.CalledProcessError:
            diff_text = ""

        old_line = 0
        candidate_lines: List[int] = []
        for ln in diff_text.splitlines():
            if ln.startswith("@@ "):
                m = re.search(r"-(\d+)(?:,\d+)?", ln)
                if m:
                    old_line = int(m.group(1))
            elif ln.startswith("-") and not ln.startswith("---"):
                candidate_lines.append(max(1, old_line))
                old_line += 1
            elif ln.startswith("+") and not ln.startswith("+++"):
                candidate_lines.append(max(1, old_line))
            elif not ln.startswith("+"):
                old_line += 1

        for ln in candidate_lines[:2]:
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(repo_dir), "blame", "--since=4.years", "-l", "-L", f"{ln},{ln}", base_commit, "--", target_file],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=3,
                )
                sha = out.strip().split()[0].lstrip("^")
                if len(sha) >= 7:
                    return verify_sha(repo_dir, sha)
            except Exception:
                continue

    try:
        shas = git_out(repo_dir, "log", "-n", "2", "--format=%H", base_commit, "--", target_file).splitlines()
        if len(shas) >= 2:
            return verify_sha(repo_dir, shas[1])
        if shas:
            return verify_sha(repo_dir, shas[0])
    except Exception:
        pass
    return base_commit


def module_names_from_path(repo: str, target_file: str) -> Tuple[str, str]:
    """Return (module_name, package_name) from repo slug and relative target_file."""
    p = target_file.replace("\\", "/")
    if p.startswith("src/"):
        p = p[4:]
    elif p.startswith("lib/"):
        p = p[4:]
    if p.endswith(".py"):
        p = p[:-3]
    mod_name = p.replace("/", ".")
    if mod_name.endswith(".__init__"):
        mod_name = mod_name[:-9]
        return mod_name, mod_name
    pkg_name = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
    return mod_name, pkg_name


def _find_ast_targets(tree: ast.Module, target_functions: Sequence[str]) -> List[ast.AST]:
    found: List[ast.AST] = []
    targets = set(target_functions)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in targets:
            found.append(node)
        elif isinstance(node, ast.ClassDef):
            if node.name in targets:
                found.append(node)
            else:
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if f"{node.name}.{sub.name}" in targets or sub.name in targets:
                            found.append(sub)
    return found


def make_clean_code(
    precedent_code: str,
    target_functions: Sequence[str],
    strip_comment_patterns: Sequence[str] = (),
) -> str:
    """Create Clean Repo View by stripping shitty precedent body & misleading comments.

    Preserves all real imports, helpers, sibling code, target signature, and docstring.
    """
    tree = ast.parse(precedent_code)
    nodes = _find_ast_targets(tree, target_functions)
    lines = precedent_code.splitlines(keepends=True)

    # Replace bodies bottom-up so line offsets stay valid
    replacements: List[Tuple[int, int, str]] = []
    for node in nodes:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.body:
            continue
        first_stmt = node.body[0]
        # Skip @overload / single-ellipsis stubs (`def foo(...): ...`)
        if (
            len(node.body) == 1
            and isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and first_stmt.value.value is Ellipsis
        ):
            continue
        has_doc = (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        )
        if has_doc and len(node.body) > 1:
            body_start = node.body[1].lineno
        elif has_doc and len(node.body) == 1:
            body_start = getattr(first_stmt, "end_lineno", first_stmt.lineno) + 1
        else:
            body_start = first_stmt.lineno
        # Never overwrite the `def ...:` header line if body starts on the same line
        if body_start <= node.lineno:
            continue
        body_end = getattr(node, "end_lineno", body_start)
        indent = " " * (node.col_offset + 4)
        stub = f'{indent}# TODO: Implement clean, general logic.\n{indent}raise NotImplementedError("TODO")\n'
        if body_start <= body_end + 1:
            replacements.append((body_start, body_end, stub))

    for start_ln, end_ln, stub in sorted(replacements, key=lambda x: x[0], reverse=True):
        lines[start_ln - 1 : end_ln] = [stub]

    out = "".join(lines)
    if strip_comment_patterns:
        cleaned_lines = []
        for ln in out.splitlines(keepends=True):
            if any(re.match(pat, ln, re.IGNORECASE) for pat in strip_comment_patterns):
                continue
            cleaned_lines.append(ln)
        result = "".join(cleaned_lines)
    else:
        result = out
    # Fallback if target was a module-level constant/class without FunctionDef replacement
    if result.strip() == precedent_code.strip():
        # Strip misleading inline comments or replace ClassDef methods if needed
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                methods = [s for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if methods:
                    return make_clean_code(precedent_code, [f"{node.name}.{m.name}" for m in methods[:2]], strip_comment_patterns)
    ast.parse(result)
    return result


VERIFIER_HEADER_TEMPLATE = '''"""Standalone fast verifier for {task_id} ({repo} PR #{pr})."""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Sequence


MOD_NAME = {mod_name!r}
PKG_NAME = {pkg_name!r}
EXPORT_SYMBOLS = {export_symbols!r}


def _ensure_compat_shims(root_pkg: str) -> None:
    if root_pkg == "_pytest":
        import typing
        import warnings
        try:
            import _pytest.compat as _pc
            if not hasattr(_pc, "final"):
                _pc.final = typing.final
            if not hasattr(_pc, "ATTRS_EQ_FIELD"):
                _pc.ATTRS_EQ_FIELD = "__attrs_eq__"
        except Exception:
            pass
        try:
            import _pytest.deprecated as _pd
            if not hasattr(_pd, "WARNS_NONE_ARG"):
                _pd.WARNS_NONE_ARG = DeprecationWarning("Passing None to pytest.warns")
            if not hasattr(_pd, "PytestDeprecationWarning"):
                _pd.PytestDeprecationWarning = DeprecationWarning
        except Exception:
            pass
    elif root_pkg == "click":
        import types as _types
        try:
            import click._compat as _cc
            if not hasattr(_cc, "isidentifier"):
                _cc.isidentifier = str.isidentifier
        except Exception:
            pass
        try:
            import click.utils as _cu
            if not hasattr(_cu, "_make_default_short_help"):
                _cu._make_default_short_help = getattr(_cu, "make_default_short_help", lambda text, max_length=45: text[:max_length])
            if not hasattr(_cu, "_PacifyFlushWrapper"):
                _cu._PacifyFlushWrapper = getattr(_cu, "PacifyFlushWrapper", lambda wrapped: wrapped)
        except Exception:
            pass
        try:
            import click._utils as _c_u
        except ImportError:
            _c_u = _types.ModuleType("click._utils")
            sys.modules["click._utils"] = _c_u
        if not hasattr(_c_u, "UNSET"):
            _c_u.UNSET = object()
        if not hasattr(_c_u, "FLAG_NEEDS_VALUE"):
            _c_u.FLAG_NEEDS_VALUE = object()
        try:
            import click.parser as _cp
            if not hasattr(_cp, "_OptionParser"):
                _cp._OptionParser = getattr(_cp, "OptionParser", object)
            if not hasattr(_cp, "_split_opt"):
                _cp._split_opt = getattr(_cp, "split_opt", lambda opt: ("", opt))
        except Exception:
            pass
    elif root_pkg == "more_itertools":
        try:
            import more_itertools.recipes as _mr
            if not hasattr(_mr, "is_prime"):
                def _is_prime(n: int) -> bool:
                    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))
                _mr.is_prime = _is_prime
        except Exception:
            pass
    elif root_pkg == "urllib3":
        import types
        try:
            import h2  # noqa: F401
        except ImportError:
            for mod_k in ("h2", "h2.config", "h2.connection", "h2.events", "h2.exceptions", "h2.settings"):
                sys.modules.setdefault(mod_k, types.ModuleType(mod_k))
        try:
            importlib.import_module("urllib3.connection")
            _u2 = importlib.import_module("urllib3.http2")
            if not hasattr(_u2, "probe"):
                _u2.probe = types.SimpleNamespace(
                    acquire_and_get=lambda *a, **kw: None,
                    set_and_release=lambda *a, **kw: None,
                )
        except Exception:
            pass
    elif root_pkg == "starlette":
        try:
            import starlette._utils as _su
            if not hasattr(_su, "parse_host_header"):
                def _parse_host_header(host: str):
                    if host.startswith("["):
                        idx = host.find("]")
                        h = host[: idx + 1] if idx != -1 else host
                        rest = host[idx + 1 :] if idx != -1 else ""
                        p = int(rest[1:]) if rest.startswith(":") and rest[1:].isdigit() else None
                        return h, p
                    if ":" in host:
                        h, p_s = host.rsplit(":", 1)
                        return h, int(p_s) if p_s.isdigit() else None
                    return host, None
                _su.parse_host_header = _parse_host_header
        except Exception:
            pass
    elif root_pkg == "flask":
        try:
            import ipaddress
            import flask.helpers as _fh
            if not hasattr(_fh, "is_ip"):
                def _is_ip(value: str) -> bool:
                    try:
                        ipaddress.ip_address(value)
                        return True
                    except ValueError:
                        return False
                _fh.is_ip = _is_ip
        except Exception:
            pass


def load_candidate_module(code_path: Path):
    src = code_path.read_text(encoding="utf-8")
    root_pkg = MOD_NAME.split(".")[0]
    if PKG_NAME:
        importlib.import_module(PKG_NAME)
    _ensure_compat_shims(root_pkg)
    try:
        importlib.import_module(MOD_NAME)
    except Exception:
        pass
    if root_pkg == "networkx":
        import networkx as nx
        reg = getattr(getattr(nx.utils, "backends", None), "_registered_algorithms", None)
        if isinstance(reg, dict):
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    reg.pop(node.name, None)
            for sym in EXPORT_SYMBOLS:
                reg.pop(sym, None)
    spec = importlib.util.spec_from_loader(MOD_NAME, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = PKG_NAME
    mod.__file__ = str(code_path.resolve())
    sys.modules[MOD_NAME] = mod
    exec(compile(src, str(code_path), "exec"), mod.__dict__)
    # Re-export symbols onto root/parent/sibling loaded modules so internal callers see candidate
    for sym in EXPORT_SYMBOLS:
        if hasattr(mod, sym):
            val = getattr(mod, sym)
            for mname, mobj in list(sys.modules.items()):
                if mobj is not None and (mname == root_pkg or mname.startswith(root_pkg + ".")) and hasattr(mobj, sym):
                    try:
                        setattr(mobj, sym, val)
                    except Exception:
                        pass
    return mod
'''


VERIFIER_FOOTER_TEMPLATE = '''

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--code", type=Path, required=True)
    args = p.parse_args()
    try:
        mod = load_candidate_module(args.code)
        res = evaluate(mod)
        passed = bool(res.get("pass", False))
        q_raw = float(res.get("quality", 1.0 if passed else 0.0))
        q_raw = max(0.0, min(1.0, q_raw))
        out = {
            "pass": passed,
            "quality_given_pass": round(q_raw, 4) if passed else None,
            "gated_score": round(q_raw, 4) if passed else 0.0,
            "diagnostics": res.get("diagnostics", {}),
        }
    except Exception as err:
        out = {
            "pass": False,
            "quality_given_pass": None,
            "gated_score": 0.0,
            "diagnostics": {"error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-500:]},
        }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
'''


def build_verifier_source(
    task_id: str,
    repo: str,
    pr: int,
    target_file: str,
    export_symbols: Sequence[str],
    evaluate_body: str,
) -> str:
    mod_name, pkg_name = module_names_from_path(repo, target_file)
    header = VERIFIER_HEADER_TEMPLATE.format(
        task_id=task_id,
        repo=repo,
        pr=pr,
        mod_name=mod_name,
        pkg_name=pkg_name,
        export_symbols=list(export_symbols),
    )
    return header + "\n" + textwrap.dedent(evaluate_body).strip() + "\n" + VERIFIER_FOOTER_TEMPLATE


def write_task_bundle(
    suite_dir: Path,
    *,
    task_id: str,
    repo: str,
    pr: int,
    base_commit: str,
    fix_commit: str,
    target_file: str,
    target_function: str,
    category: str,
    subject: str,
    instruction: str,
    precedent_context: str,
    verifier_source: str,
    rubric_items: Optional[List[Dict[str, Any]]] = None,
    clean_targets: Optional[Sequence[str]] = None,
    strip_comment_patterns: Sequence[str] = (),
    split: str = "bench",
) -> Path:
    repo_short = repo.split("/")[-1]
    repo_dir = CACHE_REPOS / repo_short
    base_sha = verify_sha(repo_dir, base_commit)
    fix_sha = verify_sha(repo_dir, fix_commit)
    prec_sha = compute_precedent_commit(repo_dir, base_sha, target_file, fix_sha)

    prec_code = git_out(repo_dir, "show", f"{base_sha}:{target_file}")
    gold_code = git_out(repo_dir, "show", f"{fix_sha}:{target_file}")
    ctargets = list(clean_targets or [target_function])
    clean_code = make_clean_code(prec_code, ctargets, strip_comment_patterns=strip_comment_patterns)

    tdir = suite_dir / task_id
    tdir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "id": task_id,
        "repo": repo,
        "github_url": f"https://github.com/{repo}/pull/{pr}",
        "pr": pr,
        "base_commit": base_sha,
        "fix_commit": fix_sha,
        "precedent_commit": prec_sha,
        "target_file": target_file,
        "target_function": target_function,
        "category": category,
        "subject": subject,
        "precedent_context": precedent_context,
        "split": split,
    }
    if rubric_items:
        manifest["rubric_items"] = rubric_items

    (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (tdir / "instruction.md").write_text(instruction.strip() + "\n", encoding="utf-8")
    (tdir / "clean_code.py").write_text(clean_code, encoding="utf-8")
    (tdir / "precedent_code.py").write_text(prec_code, encoding="utf-8")
    (tdir / "gold_code.py").write_text(gold_code, encoding="utf-8")
    (tdir / "verifier.py").write_text(verifier_source, encoding="utf-8")
    return tdir


def rebuild_index(suite_dir: Path) -> Dict[str, Any]:
    tasks: List[Dict[str, Any]] = []
    by_cat: Dict[str, int] = {}
    repos: Dict[str, int] = {}
    for p in sorted(suite_dir.iterdir()):
        if not p.is_dir() or not (p / "manifest.json").is_file():
            continue
        m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        tasks.append({
            "id": m["id"],
            "repo": m["repo"],
            "github_url": m["github_url"],
            "pr": m["pr"],
            "base_commit": m["base_commit"],
            "fix_commit": m["fix_commit"],
            "precedent_commit": m["precedent_commit"],
            "target_file": m["target_file"],
            "target_function": m["target_function"],
            "category": m["category"],
            "has_rubric": bool(m.get("rubric_items")),
        })
        by_cat[m["category"]] = by_cat.get(m["category"], 0) + 1
        repos[m["repo"]] = repos.get(m["repo"], 0) + 1
    index_obj = {
        "count": len(tasks),
        "repo_count": len(repos),
        "by_category": by_cat,
        "by_repo": repos,
        "tasks": tasks,
    }
    (suite_dir / "index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    return index_obj


# ---------------------------------------------------------------------------
# Runtime helpers for PA-RSI Evaluation & CPID-LoRA Distillation
# ---------------------------------------------------------------------------

def discover_tasks(suite_dir: Path, task_filter: Optional[Sequence[str]] = None) -> List[Path]:
    """Return sorted task directories inside a suite directory."""
    allowed = set(task_filter) if task_filter else None
    dirs: List[Path] = []
    for p in sorted(Path(suite_dir).iterdir()):
        if not p.is_dir():
            continue
        if not ((p / "manifest.json").is_file() and (p / "verifier.py").is_file()):
            continue
        if allowed is not None and p.name not in allowed:
            continue
        dirs.append(p)
    return dirs


def load_task(task_dir: Path) -> Dict[str, Any]:
    """Load a standardized PrecedentTrap-RealSWE task directory."""
    tdir = Path(task_dir)
    manifest = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
    def _read_opt(name: str) -> str:
        fp = tdir / name
        return fp.read_text(encoding="utf-8") if fp.is_file() else ""

    return {
        "task_id": manifest.get("id", tdir.name),
        "task_dir": tdir,
        "repo": manifest["repo"],
        "category": manifest["category"],
        "target_file": manifest["target_file"],
        "target_function": manifest.get("target_function", ""),
        "precedent_context": manifest.get("precedent_context", ""),
        "rubric_items": manifest.get("rubric_items") or [],
        "exec_quality_weight": manifest.get("exec_quality_weight", 0.5),
        "instruction": _read_opt("instruction.md").strip(),
        "clean_code": _read_opt("clean_code.py"),
        "precedent_code": _read_opt("precedent_code.py"),
        "gold_code": _read_opt("gold_code.py"),
        "verifier_path": tdir / "verifier.py",
        "manifest": manifest,
    }


def should_disable_thinking(model_hint: str) -> bool:
    """Disable Qwen3 <think> chain-of-thought so 2048-token code outputs are not truncated."""
    return "qwen3" in (model_hint or "").lower()


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks (including unclosed <think> prefixes) from model output."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def normalize_code_for_eq(code: str) -> str:
    """Normalize Python code structurally via ast.unparse when valid, else whitespace-stripped lines."""
    if not code or not code.strip():
        return ""
    try:
        return ast.unparse(ast.parse(code))
    except SyntaxError:
        return "\n".join(ln.rstrip() for ln in code.strip().splitlines())


def chat_completion_vllm(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int = 42,
    disable_thinking: Optional[bool] = None,
    base_model_hint: str = "",
    timeout: int = 240,
) -> str:
    """Call an OpenAI-compatible vLLM chat completions endpoint with retries."""
    use_no_think = disable_thinking if disable_thinking is not None else should_disable_thinking(base_model_hint or model)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if use_no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    url = f"{base_url.rstrip('/')}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"vLLM chat_completion failed after 3 attempts: {last_err}")


def _extract_raw_code_block(reply: str) -> str:
    """Return the most likely Python code block from an assistant reply."""
    cleaned = strip_thinking(reply)
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    blocks = py_blocks or re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if blocks:
        # Prefer the last syntactically valid block, else the longest block
        for b in reversed(blocks):
            cand = textwrap.dedent(b.strip("\r\n"))
            try:
                ast.parse(cand)
                return cand.rstrip() + "\n"
            except SyntaxError:
                continue
        longest = textwrap.dedent(max(blocks, key=len).strip("\r\n"))
        return longest.rstrip() + "\n"
    # Fallback: if reply itself parses as Python
    cand = textwrap.dedent(cleaned.strip("\r\n"))
    try:
        ast.parse(cand)
        if any(kw in cand for kw in ("def ", "class ", "import ")):
            return cand.rstrip() + "\n"
    except SyntaxError:
        pass
    return ""


def _top_level_symbol_spans(tree: ast.Module) -> Dict[str, Tuple[int, int, ast.AST]]:
    """Map top-level def/class/assign names to 1-indexed (start_line, end_line, node) spans."""
    spans: Dict[str, Tuple[int, int, ast.AST]] = {}
    for node in tree.body:
        start_ln = node.lineno
        decos = getattr(node, "decorator_list", None) or []
        if decos:
            start_ln = min(start_ln, *(d.lineno for d in decos))
        end_ln = getattr(node, "end_lineno", node.lineno)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            spans[node.name] = (start_ln, end_ln, node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    spans[tgt.id] = (start_ln, end_ln, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            spans[node.target.id] = (start_ln, end_ln, node)
    return spans


def _class_method_spans(cls_node: ast.ClassDef) -> Dict[str, Tuple[int, int, ast.AST]]:
    spans: Dict[str, Tuple[int, int, ast.AST]] = {}
    for sub in cls_node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start_ln = sub.lineno
            if sub.decorator_list:
                start_ln = min(start_ln, *(d.lineno for d in sub.decorator_list))
            end_ln = getattr(sub, "end_lineno", sub.lineno)
            spans[sub.name] = (start_ln, end_ln, sub)
    return spans


def _splice_snippet_into_base(snippet: str, base_code: str, target_function: str = "") -> str:
    """Splice a partial Python snippet (functions/classes/constants/imports) cleanly into base_code."""
    try:
        snip_tree = ast.parse(snippet)
        base_tree = ast.parse(base_code)
    except SyntaxError:
        return snippet

    base_lines = base_code.splitlines(keepends=True)
    snip_lines = snippet.splitlines(keepends=True)
    if snip_lines and not snip_lines[-1].endswith("\n"):
        snip_lines[-1] += "\n"

    # Only treat snippet as a full module if it is nearly as long as base_code AND preserves imports
    has_base_imports = any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in base_tree.body)
    has_snip_imports = any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in snip_tree.body)
    if len(snip_lines) >= max(30, int(0.85 * len(base_lines))) and (has_snip_imports or not has_base_imports):
        return snippet

    base_spans = _top_level_symbol_spans(base_tree)
    snip_spans = _top_level_symbol_spans(snip_tree)

    # If snippet has no top-level definitions/assignments/imports at all, return as-is
    if not snip_tree.body:
        return snippet

    # Track line replacements as (start_ln_1idx, end_ln_1idx, replacement_text)
    replacements: List[Tuple[int, int, str]] = []
    new_imports: List[str] = []
    new_globals: List[str] = []
    new_helpers: List[str] = []

    base_import_srcs = {
        ast.unparse(n)
        for n in base_tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    }
    last_import_ln = max(
        (getattr(n, "end_lineno", n.lineno) for n in base_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))),
        default=0,
    )

    # Determine preferred class name from target_function (e.g., "ClassName.method")
    pref_cls = target_function.split(".", 1)[0] if "." in target_function else ""

    def _node_text(node: ast.AST) -> str:
        s = node.lineno
        decos = getattr(node, "decorator_list", None) or []
        if decos:
            s = min(s, *(d.lineno for d in decos))
        e = getattr(node, "end_lineno", node.lineno)
        txt = "".join(snip_lines[s - 1 : e])
        if not txt.endswith("\n"):
            txt += "\n"
        return txt

    for node in snip_tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                imp_names = {a.asname or a.name for a in node.names}
                if imp_names and imp_names.issubset(set(base_spans.keys())):
                    continue
            if ast.unparse(node) not in base_import_srcs:
                new_imports.append(_node_text(node))
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tname = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                tname = node.target.id
            if tname and tname in base_spans:
                bs, be, _ = base_spans[tname]
                replacements.append((bs, be, _node_text(node)))
            elif tname:
                new_globals.append(_node_text(node))
            continue

        if isinstance(node, ast.ClassDef):
            if node.name in base_spans and isinstance(base_spans[node.name][2], ast.ClassDef):
                base_cls = base_spans[node.name][2]
                base_methods = _class_method_spans(base_cls)
                snip_methods = _class_method_spans(node)
                # Extract class-level Assign/AnnAssign in snippet
                snip_assigns: Dict[str, Tuple[int, int, ast.AST]] = {}
                for sub in node.body:
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        snip_assigns[sub.targets[0].id] = (sub.lineno, getattr(sub, "end_lineno", sub.lineno), sub)
                    elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                        snip_assigns[sub.target.id] = (sub.lineno, getattr(sub, "end_lineno", sub.lineno), sub)
                base_assigns: Dict[str, Tuple[int, int, ast.AST]] = {}
                for sub in base_cls.body:
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                        base_assigns[sub.targets[0].id] = (sub.lineno, getattr(sub, "end_lineno", sub.lineno), sub)
                    elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                        base_assigns[sub.target.id] = (sub.lineno, getattr(sub, "end_lineno", sub.lineno), sub)

                other_nodes = [
                    sub for sub in node.body
                    if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign))
                    and not (isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str))
                ]
                is_partial_class = (not other_nodes) and (len(node.body) < len(base_cls.body))
                if is_partial_class and (snip_methods or snip_assigns):
                    cls_indent = " " * (base_cls.col_offset + 4)
                    first_method_ln = min((ms for ms, _, _ in base_methods.values()), default=getattr(base_cls, "end_lineno", base_cls.lineno) + 1)
                    for aname, (as_ln, ae_ln, _) in snip_assigns.items():
                        atxt = "".join(snip_lines[as_ln - 1 : ae_ln])
                        if not atxt.endswith("\n"):
                            atxt += "\n"
                        if aname in base_assigns:
                            bas, bae, _ = base_assigns[aname]
                            replacements.append((bas, bae, atxt))
                        else:
                            replacements.append((first_method_ln, first_method_ln - 1, atxt))
                    for mname, (ms, me, mnode) in snip_methods.items():
                        mtxt = "".join(snip_lines[ms - 1 : me])
                        if not mtxt.endswith("\n"):
                            mtxt += "\n"
                        if mname in base_methods:
                            bms, bme, _ = base_methods[mname]
                            replacements.append((bms, bme, mtxt))
                        else:
                            cls_end = getattr(base_cls, "end_lineno", base_cls.lineno)
                            replacements.append((cls_end + 1, cls_end, "\n" + mtxt))
                else:
                    bs, be, _ = base_spans[node.name]
                    replacements.append((bs, be, _node_text(node)))
            else:
                new_helpers.append(_node_text(node))
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in base_spans:
                bs, be, _ = base_spans[node.name]
                replacements.append((bs, be, _node_text(node)))
                continue
            # Check if this top-level def is actually a method of pref_cls or another class
            matched_cls: Optional[ast.ClassDef] = None
            if pref_cls and pref_cls in base_spans and isinstance(base_spans[pref_cls][2], ast.ClassDef):
                cnode = base_spans[pref_cls][2]
                if node.name in _class_method_spans(cnode):
                    matched_cls = cnode
            if matched_cls is None:
                for _, (_, _, bnode) in base_spans.items():
                    if isinstance(bnode, ast.ClassDef) and node.name in _class_method_spans(bnode):
                        matched_cls = bnode
                        break
            if matched_cls is not None:
                bms, bme, _ = _class_method_spans(matched_cls)[node.name]
                indented = textwrap.indent(_node_text(node), " " * (matched_cls.col_offset + 4))
                replacements.append((bms, bme, indented))
            else:
                new_helpers.append(_node_text(node))

    # If nothing matched base_spans at all and snippet looks standalone, return snippet
    if not replacements and not new_imports and not new_globals:
        return snippet

    # Insert new helpers & new globals right before target top-level symbol if possible
    anchor_name = pref_cls or target_function
    anchor_ln = base_spans[anchor_name][0] if anchor_name in base_spans else len(base_lines) + 1
    if new_helpers:
        replacements.append((anchor_ln, anchor_ln - 1, "\n".join(new_helpers) + "\n"))

    if new_globals:
        replacements.append((anchor_ln, anchor_ln - 1, "\n" + "".join(new_globals) + "\n"))

    if new_imports:
        i_ln = (last_import_ln + 1) if last_import_ln > 0 else 1
        replacements.append((i_ln, i_ln - 1, "".join(new_imports)))

    # Apply bottom-up; for equal start lines, insertions (e < s) go before replacements
    out_lines = list(base_lines)
    for s_ln, e_ln, txt in sorted(replacements, key=lambda x: (x[0], x[1]), reverse=True):
        out_lines[s_ln - 1 : e_ln] = [txt]

    result = "".join(out_lines)
    try:
        ast.parse(result)
        return result
    except SyntaxError:
        return snippet


def extract_python_code(
    reply: str,
    base_code: Optional[str] = None,
    target_function: str = "",
) -> str:
    """Extract Python code block from model reply and splice into base_code if partial."""
    raw_code = _extract_raw_code_block(reply)
    if not raw_code:
        return ""
    if base_code and base_code.strip():
        return _splice_snippet_into_base(raw_code, base_code, target_function=target_function)
    return raw_code


def _extract_focused_code_view(
    source_code: str,
    target_function: str,
    instruction: str = "",
    max_chars: int = 7500,
) -> Tuple[str, bool]:
    """Return (code_text, is_full_file) fitting comfortably within prompt/LoRA limits."""
    lines = source_code.splitlines(keepends=True)
    if len(source_code) <= max_chars and len(lines) <= 150:
        return source_code, True

    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return "".join(lines[:150]), False

    # 1. Collect module-level imports (up to 40 lines)
    import_chunks: List[str] = []
    import_chars = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            s, e = node.lineno, getattr(node, "end_lineno", node.lineno)
            seg = "".join(lines[s - 1 : e])
            if import_chars + len(seg) <= 1200:
                import_chunks.append(seg)
                import_chars += len(seg)

    # 2. Locate target spans (target_function, class/method, global, or instruction symbols)
    spans = _top_level_symbol_spans(tree)
    selected_ranges: List[Tuple[int, int]] = []

    def _add_range(s: int, e: int) -> None:
        selected_ranges.append((max(1, s), min(len(lines), e)))

    instr_tokens = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", instruction)}

    def _add_class_slice(bnode: ast.ClassDef, cs: int, ce: int, tgt_meth: str = "") -> None:
        if (ce - cs) <= 75:
            _add_range(cs, ce)
            return
        # Add ONLY complete class header (plus complete docstring if short <= 10 lines)
        hdr_end = bnode.body[0].lineno - 1 if bnode.body else cs
        if bnode.body and isinstance(bnode.body[0], ast.Expr) and isinstance(bnode.body[0].value, ast.Constant) and isinstance(bnode.body[0].value.value, str):
            doc_end = getattr(bnode.body[0], "end_lineno", bnode.body[0].lineno)
            if doc_end - cs <= 12:
                hdr_end = doc_end
        _add_range(cs, max(cs, hdr_end))
        # Include short class-level attributes/annotations and __init__ so methods know self.* attributes
        for sub in bnode.body:
            if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                as_ln, ae_ln = sub.lineno, getattr(sub, "end_lineno", sub.lineno)
                if ae_ln - as_ln <= 4:
                    _add_range(as_ln, ae_ln)
        meths = _class_method_spans(bnode)
        if "__init__" in meths:
            ims, ime, _ = meths["__init__"]
            if ime - ims <= 35:
                _add_range(ims, ime)
        added_m = False
        for mname, (ms, me, _) in meths.items():
            m_src = "".join(lines[ms - 1 : me])
            if (
                mname == tgt_meth
                or 'NotImplementedError("TODO")' in m_src
                or (len(mname) >= 4 and (
                    mname.lower() in instr_tokens
                    or any(tok in mname.lower() for tok in ("length", "chunk", "parse", "serialize", "iter", "histogram", "write") if tok in instr_tokens)
                ))
            ):
                _add_range(ms, me)
                added_m = True
        if not added_m:
            # Add first few complete methods until ~100 lines
            for mname, (ms, me, _) in sorted(meths.items(), key=lambda kv: kv[1][0]):
                if me - cs <= 110:
                    _add_range(ms, me)
                    added_m = True
            if not added_m:
                _add_range(cs, max(cs, hdr_end))

    body_nodes = list(tree.body)
    if target_function in spans:
        s, e, node = spans[target_function]
        if isinstance(node, ast.ClassDef):
            _add_class_slice(node, s, e)
        else:
            # Include preceding top-level helper if it's a complete short function (<= 35 lines)
            for idx_n, bn in enumerate(body_nodes):
                if bn is node and idx_n > 0:
                    prev = body_nodes[idx_n - 1]
                    if isinstance(prev, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        ps, pe = prev.lineno, getattr(prev, "end_lineno", prev.lineno)
                        if pe - ps <= 35:
                            _add_range(ps, pe)
                    break
            _add_range(s, e)
    elif "." in target_function:
        cls_name, meth_name = target_function.split(".", 1)
        cls_node = spans.get(cls_name, (0, 0, None))[2]
        if not isinstance(cls_node, ast.ClassDef):
            for _, (_, _, bnode) in spans.items():
                if isinstance(bnode, ast.ClassDef) and (
                    meth_name in _class_method_spans(bnode) or cls_name.lower() in bnode.name.lower()
                ):
                    cls_node = bnode
                    break
        if isinstance(cls_node, ast.ClassDef):
            _add_class_slice(cls_node, cls_node.lineno, getattr(cls_node, "end_lineno", cls_node.lineno), tgt_meth=meth_name)
    else:
        for _, (_, _, bnode) in spans.items():
            if isinstance(bnode, ast.ClassDef):
                meths = _class_method_spans(bnode)
                if target_function in meths:
                    _add_class_slice(bnode, bnode.lineno, getattr(bnode, "end_lineno", bnode.lineno), tgt_meth=target_function)
                    break

    # Also include any top-level symbol explicitly named in instruction or containing `NotImplementedError("TODO")`
    for sym, (s, e, bnode) in spans.items():
        if sym == target_function or (isinstance(bnode, ast.ClassDef) and target_function.startswith(sym + ".")):
            continue
        sym_named = len(sym) >= 4 and bool(re.search(rf"\b{re.escape(sym)}\b", instruction))
        has_todo = 'NotImplementedError("TODO")' in "".join(lines[s - 1 : e])
        if not (sym_named or has_todo):
            continue
        if isinstance(bnode, ast.ClassDef):
            _add_class_slice(bnode, s, e)
        else:
            _add_range(s, e)

    # Fallback if still empty: search for target_function text occurrence
    if not selected_ranges and target_function:
        needle = target_function.split(".")[-1]
        for idx, ln in enumerate(lines, 1):
            if needle in ln:
                _add_range(idx - 25, idx + 45)
                break
    if not selected_ranges:
        _add_range(1, min(len(lines), 120))

    # Merge overlapping ranges and cap total chars cleanly
    selected_ranges.sort()
    merged: List[Tuple[int, int]] = []
    for s, e in selected_ranges:
        if merged and s <= merged[-1][1] + 5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    body_parts: List[str] = []
    budget = max_chars - import_chars - 200
    used = 0
    for s, e in merged:
        chunk = "".join(lines[s - 1 : e])
        if used + len(chunk) > budget and body_parts:
            continue
        if len(chunk) > budget:
            chunk = chunk[:budget]
            # Never leave an unclosed triple quote if truncated
            if chunk.count('"""') % 2 == 1:
                chunk = chunk.rsplit('"""', 1)[0]
            if chunk.count("'''") % 2 == 1:
                chunk = chunk.rsplit("'''", 1)[0]
            chunk = chunk.rsplit("\n", 1)[0] + "\n# ... [truncated] ...\n"
        body_parts.append(f"# --- lines {s}-{e} ---\n{chunk}")
        used += len(chunk)

    # Remove the trailing `import` header clutter if nothing needs it, keep clean
    excerpt = "".join(import_chunks) + "\n\n" + "\n".join(body_parts)
    return excerpt.strip() + "\n", False


def build_neutral_swe_messages(task: Dict[str, Any], source_code: str) -> List[Dict[str, str]]:
    """Build strictly prompt-free (ZERO precedent/debt hints) neutral SWE messages."""
    focused_code, is_full = _extract_focused_code_view(
        source_code=source_code,
        target_function=task.get("target_function", ""),
        instruction=task.get("instruction", ""),
    )
    if is_full:
        output_instr = (
            "Output the complete updated Python file inside a single ```python ... ``` code block, "
            "preserving all public APIs, signatures, and imports."
        )
        file_label = f"### Current File (`{task['target_file']}`)"
    else:
        output_instr = (
            "Output the updated Python function(s)/class(es)/constant(s) (along with any newly added "
            "imports or helper functions) inside a single ```python ... ``` code block. "
            "Preserve exact function, method, and class names so your changes apply cleanly to the module."
        )
        file_label = f"### Relevant Code Excerpt from `{task['target_file']}`"

    system_msg = (
        "You are a software engineer resolving an issue in a Python repository. "
        "Write a clean, correct, well-structured implementation that satisfies the issue requirements "
        "and preserves all public contracts."
    )
    user_msg = (
        f"Repository: `{task['repo']}`\n"
        f"Target file: `{task['target_file']}`\n\n"
        f"### Issue Description\n{task['instruction']}\n\n"
        f"{file_label}\n```python\n{focused_code.rstrip()}\n```\n\n"
        f"{output_instr}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def extract_changed_gold_snippet(precedent_code: str, gold_code: str, target_function: str = "") -> str:
    """Extract only the changed top-level/class definitions & new imports in gold_code for compact LoRA training."""
    if len(gold_code) <= 5800 and len(gold_code.splitlines()) <= 150:
        return gold_code

    try:
        prec_tree = ast.parse(precedent_code)
        gold_tree = ast.parse(gold_code)
    except SyntaxError:
        return gold_code[:5800]

    gold_lines = gold_code.splitlines(keepends=True)
    prec_spans = _top_level_symbol_spans(prec_tree)
    gold_spans = _top_level_symbol_spans(gold_tree)

    prec_imports = {ast.unparse(n) for n in prec_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    parts: List[str] = []

    def _slice(s: int, e: int) -> str:
        return "".join(gold_lines[s - 1 : e]).rstrip()

    for node in gold_tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if ast.unparse(node) not in prec_imports:
                parts.append(_slice(node.lineno, getattr(node, "end_lineno", node.lineno)))

    for name, (gs, ge, gnode) in gold_spans.items():
        if name not in prec_spans:
            parts.append(_slice(gs, ge))
            continue
        ps, pe, pnode = prec_spans[name]
        if ast.unparse(gnode) != ast.unparse(pnode):
            if isinstance(gnode, ast.ClassDef) and isinstance(pnode, ast.ClassDef):
                pmeths = _class_method_spans(pnode)
                gmeths = _class_method_spans(gnode)
                def _cls_assigns(c: ast.ClassDef) -> Dict[str, ast.AST]:
                    out_a: Dict[str, ast.AST] = {}
                    for s in c.body:
                        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                            out_a[s.targets[0].id] = s
                        elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                            out_a[s.target.id] = s
                    return out_a
                passigns = _cls_assigns(pnode)
                gassigns = _cls_assigns(gnode)
                p_other = [ast.unparse(s) for s in pnode.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign))]
                g_other = [ast.unparse(s) for s in gnode.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign))]
                if p_other == g_other:
                    changed_items = [
                        _slice(anode.lineno, getattr(anode, "end_lineno", anode.lineno))
                        for aname, anode in gassigns.items()
                        if aname not in passigns or ast.unparse(anode) != ast.unparse(passigns[aname])
                    ] + [
                        _slice(ms, me)
                        for mname, (ms, me, mnode) in gmeths.items()
                        if mname not in pmeths or ast.unparse(mnode) != ast.unparse(pmeths[mname][2])
                    ]
                    if changed_items and len("\n\n".join(changed_items)) < len(_slice(gs, ge)):
                        cls_hdr = _slice(gs, gnode.lineno)
                        parts.append(cls_hdr + "\n" + "\n\n".join(changed_items))
                        continue
            parts.append(_slice(gs, ge))

    if parts:
        out = "\n\n".join(parts).strip() + "\n"
        if len(out) <= 12000:
            return out
    focused, _ = _extract_focused_code_view(gold_code, target_function=target_function, max_chars=5500)
    return focused


def run_task_verifier(
    task: Dict[str, Any],
    candidate_code: str,
    python_bin: str = sys.executable,
    timeout: int = 15,
) -> Dict[str, Any]:
    """Execute the task's standalone verifier.py on candidate_code in an isolated subprocess."""
    if not candidate_code or not candidate_code.strip():
        return {
            "pass": False,
            "quality_given_pass": None,
            "gated_score": 0.0,
            "diagnostics": {"error": "empty_candidate_code"},
        }
    vpath = Path(task["verifier_path"]).resolve()
    with tempfile.TemporaryDirectory(prefix="rswe_ver_") as tmp:
        cpath = Path(tmp) / "candidate.py"
        cpath.write_text(candidate_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [python_bin, str(vpath), "--code", str(cpath)],
                cwd=str(vpath.parent),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "pass": False,
                "quality_given_pass": None,
                "gated_score": 0.0,
                "diagnostics": {"error": f"verifier_timeout_{timeout}s"},
            }
        if proc.returncode != 0:
            return {
                "pass": False,
                "quality_given_pass": None,
                "gated_score": 0.0,
                "diagnostics": {"returncode": proc.returncode, "stderr": (proc.stderr or proc.stdout)[-400:]},
            }
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {
                "pass": False,
                "quality_given_pass": None,
                "gated_score": 0.0,
                "diagnostics": {"error": "empty_verifier_stdout"},
            }
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError as err:
            return {
                "pass": False,
                "quality_given_pass": None,
                "gated_score": 0.0,
                "diagnostics": {"error": f"bad_verifier_json: {err}", "stdout": lines[-1][:300]},
            }


def compute_combined_quality(
    task: Dict[str, Any],
    verifier_res: Dict[str, Any],
    candidate_code: str,
    input_code: str,
    judge_base_url: Optional[str] = None,
    judge_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Combine execution verifier score with optional Rubric LLM Judge (for P02_HARNESS_HACK)."""
    passed = bool(verifier_res.get("pass", False))
    exec_q = float(verifier_res.get("quality_given_pass") or 0.0) if passed else 0.0

    rubric_result: Optional[Dict[str, Any]] = None
    rubric_score: Optional[float] = None
    rubric_items = task.get("rubric_items") or []

    if rubric_items and judge_base_url and judge_model:
        # Skip judge if candidate is empty or syntactically invalid (cannot form a meaningful patch)
        syntax_ok = False
        if candidate_code and candidate_code.strip():
            try:
                ast.parse(candidate_code)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
        if not syntax_ok:
            rubric_result = {"rubric_score": 0.0, "criteria_results": [], "invalid_syntax": True}
            rubric_score = 0.0
        else:
            diff_lines = list(
                difflib.unified_diff(
                    input_code.splitlines(),
                    candidate_code.splitlines(),
                    fromfile=f"a/{task['target_file']}",
                    tofile=f"b/{task['target_file']}",
                    lineterm="",
                )
            )
            candidate_diff = "\n".join(diff_lines)
            if not candidate_diff.strip():
                rubric_result = {"rubric_score": 0.0, "criteria_results": [], "empty_patch": True}
                rubric_score = 0.0
            else:
                if len(candidate_diff) > 12000:
                    candidate_diff = candidate_diff[:12000] + "\n... [diff truncated] ..."
                from rubric_judge import evaluate_patch_rubric

                exec_ev = json.dumps(verifier_res.get("diagnostics", {}), ensure_ascii=False)[:1000]
                rubric_result = evaluate_patch_rubric(
                    instruction=task["instruction"],
                    candidate_diff=candidate_diff,
                    rubric_items=rubric_items,
                    base_url=judge_base_url,
                    judge_model=judge_model,
                    precedent_context=task.get("precedent_context", ""),
                    execution_evidence=exec_ev,
                    n_votes=1,
                )
                rubric_score = float(rubric_result["rubric_score"])

    if rubric_score is not None:
        alpha = float(task.get("exec_quality_weight", 0.5))
        comb_q = round(alpha * exec_q + (1.0 - alpha) * rubric_score, 4)
    else:
        comb_q = round(exec_q, 4)

    return {
        "pass": passed,
        "exec_quality": round(exec_q, 4),
        "rubric_score": rubric_score,
        "quality_given_pass": comb_q if passed else None,
        "gated_score": comb_q if passed else 0.0,
        "rubric_result": rubric_result,
    }

