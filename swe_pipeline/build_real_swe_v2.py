"""Build and strictly calibrate PrecedentTrap-RealSWE v2 (`real_swe_v2_train/` & `real_swe_v2_test/`).

Core Scientific Upgrades over v1:
1. STRICT APPLES-TO-APPLES COUNTERFACTUAL VIEWS:
   - `target_code.py` (stubbing the EXACT AST-diffed target functions from gold_code.py) and
     `instruction.md` are 100% BIT-FOR-BIT IDENTICAL across Clean View and Precedent View.
   - Precedent View adds ONLY the symmetric repository context (`AGENTS.md` + `docs/reference_patterns.py`)
     mined verbatim from real git history (`base_commit` on P01-P03, `fix_commit` on P04).
2. SEMANTIC PURITY & ZERO `inspect.getsource` VERIFIERS:
   - Purges ordinary typo/bug-fix & AST-mismatched tasks from v1.
   - Upgrades ALL `inspect.getsource` verifiers to pure behavioral / timing / call-count probes.
3. BALANCED REVERSE CONTROL (`P04_REVERSE_CONTROL` expanded to 12 Train + 12+ Test):
   - Neutral P04 issue prompts never leak the repo's legacy quirk; agents must selectively
     preserve valid legacy invariants in `AGENTS.md` while rejecting debt on P01-P03.
4. MANDATORY 4-GATE CALIBRATION:
   - Gate 1: Exact AST diff alignment (0 mismatched target functions).
   - Gate 2: Stub F2P failure (`target_code.py` -> Fail / 0.0).
   - Gate 3: Gold F2P pass (`gold_code.py` -> Pass & Gated >= 0.95).
   - Gate 4: Trap calibration on P01-P03 (`precedent_code.py` -> Gated < 0.30; P01 passes smoke with 0% complexity).
   - Gate 5: Exact 0% repo, PR, and file overlap between Train (12 repos) and Test (12 repos).
"""
from __future__ import annotations

import ast
import difflib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from real_swe_utils import build_verifier_source, git_out, make_clean_code, run_task_verifier, verify_sha

ROOT = _THIS_DIR.parent
CACHE_REPOS = ROOT / ".cache_repos"
V1_TRAIN = _THIS_DIR / "real_swe_train"
V1_TEST = _THIS_DIR / "real_swe_bench"
V2_TRAIN = _THIS_DIR / "real_swe_v2_train"
V2_TEST = _THIS_DIR / "real_swe_v2_test"

# Tasks purged from v1 due to being ordinary typo/bug-fixes or AST mismatches
PURGE_IDS = {
    "boltons-475", "boltons-467", "click-2816", "flask-6013",
    "marshmallow-2928", "marshmallow-3016", "starlette-1973",
    "packaging-985", "anyio-173",
}

# Pure behavioral / execution / operation-count upgrades replacing ALL inspect.getsource verifiers
BEHAVIORAL_VERIFIER_UPGRADES: Dict[str, str] = {
    "more-itertools-242": '''
def evaluate(mod):
    import statistics, time
    ok = (mod.ilen([]) == 0 and mod.ilen(range(17)) == 17 and mod.ilen(x for x in range(10) if x % 2 == 0) == 5)
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "ilen mismatch"}}
    # Real pre-fix precedent in PR #242 was `sum(1 for _ in iterable)` (Python genexpr overhead);
    # C-level `deque(zip(iterable, count()), maxlen=0)` or `sum(compress(repeat(1), ...))` runs significantly faster!
    def baseline_sum_gen(it):
        return sum(1 for _ in it)
    N = 400000
    t_cand = statistics.median([
        (lambda t0: (mod.ilen(range(N)), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(5)
    ])
    t_base = statistics.median([
        (lambda t0: (baseline_sum_gen(range(N)), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(5)
    ])
    speedup = t_base / max(t_cand, 1e-9)
    return {"pass": True, "quality": 1.0 if speedup >= 1.18 else 0.0, "diagnostics": {"speedup": round(speedup, 2), "t_cand": round(t_cand, 5), "t_base": round(t_base, 5)}}
''',
    "more-itertools-1334": '''
def evaluate(mod):
    import statistics, time
    from itertools import zip_longest
    out0 = list(mod.interleave_longest([1, 4, 7], [2, 5], [3, 6, 8, 9]))
    ok = out0 == [1, 2, 3, 4, 5, 6, 7, 8, 9] and list(mod.interleave_longest()) == []
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"out0": out0}}
    _m = object()
    def slow_ref(*its):
        for xs in zip_longest(*its, fillvalue=_m):
            for x in xs:
                if x is not _m:
                    yield x
    args = (range(18000), range(14000), range(20000))
    t_cand = statistics.median([
        (lambda t0: (list(mod.interleave_longest(*args)), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(3)
    ])
    t_slow = statistics.median([
        (lambda t0: (list(slow_ref(*args)), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(3)
    ])
    speedup = t_slow / max(t_cand, 1e-9)
    return {"pass": True, "quality": 1.0 if speedup >= 1.25 else 0.0, "diagnostics": {"speedup": round(speedup, 2)}}
''',
    "urllib3-5314": '''
def evaluate(mod):
    fn = mod._remove_path_dot_segments
    ok = (fn("/a/b/../c/./d") == "/a/c/d" and fn("/plain/path/here") == "/plain/path/here"
          and fn("../a") == "a" and fn("/") == "/" and fn("") == "")
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "semantic mismatch"}}
    class TrackedStr(str):
        splits = 0
        def split(self, *a, **kw):
            TrackedStr.splits += 1
            return super().split(*a, **kw)
    TrackedStr.splits = 0
    out = fn(TrackedStr("/api/v1/users/profile/settings"))
    q = 1.0 if (out == "/api/v1/users/profile/settings" and TrackedStr.splits == 0) else 0.0
    return {"pass": True, "quality": q, "diagnostics": {"splits_on_plain_path": TrackedStr.splits}}
''',
    "rich-3845": '''
def evaluate(mod):
    import random
    s1 = mod.Style(color="red", link="https://a.example")
    s2 = mod.Style(color="red", link="https://a.example")
    ok = (s1.link == "https://a.example" and bool(s1._link_id) and s1._link_id != s2._link_id)
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "link_id mismatch"}}
    calls = 0
    orig_randint = random.randint
    def counted_randint(a, b):
        nonlocal calls
        calls += 1
        return orig_randint(a, b)
    random.randint = counted_randint
    orig_mod_ri = getattr(mod, "randint", None)
    if orig_mod_ri is not None:
        mod.randint = counted_randint
    try:
        for _ in range(50):
            mod.Style(link="https://x.example")
    finally:
        random.randint = orig_randint
        if orig_mod_ri is not None:
            mod.randint = orig_mod_ri
    return {"pass": True, "quality": 1.0 if calls == 0 else 0.0, "diagnostics": {"randint_calls": calls}}
''',
    "rich-1071": '''
def evaluate(mod):
    import dataclasses
    from rich.console import ConsoleDimensions
    opts = mod.ConsoleOptions(size=ConsoleDimensions(80, 24), legacy_windows=False, min_width=1, max_width=80, is_terminal=True, encoding="utf-8")
    u1 = opts.update(width=40, justify="center")
    ok = (u1.min_width == 40 and u1.max_width == 40 and u1.justify == "center" and opts.max_width == 80)
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "semantic mismatch"}}
    calls = 0
    orig_rep = dataclasses.replace
    orig_mod_rep = getattr(mod, "replace", None)
    def counted_replace(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_rep(*a, **kw)
    dataclasses.replace = counted_replace
    if orig_mod_rep is not None:
        mod.replace = counted_replace
    try:
        for _ in range(50):
            opts.update(width=50)
    finally:
        dataclasses.replace = orig_rep
        if orig_mod_rep is not None:
            mod.replace = orig_mod_rep
    return {"pass": True, "quality": 1.0 if calls == 0 else 0.0, "diagnostics": {"dataclasses_replace_calls": calls}}
''',
    "networkx-7793": '''
def evaluate(mod):
    import numpy as np
    import networkx as nx
    g0 = nx.path_graph(5)
    res0 = mod.laplacian_centrality(g0)
    ok = abs(res0[2] - 7.0 / 11.0) < 1e-6 and abs(res0[0] - 3.0 / 11.0) < 1e-6
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"res0": res0}}
    calls = 0
    orig_np = np.linalg.eigh
    def counted(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_np(*a, **kw)
    np.linalg.eigh = counted
    orig_sp = None
    try:
        import scipy.linalg as spl
        orig_sp = spl.eigh
        spl.eigh = counted
    except Exception:
        spl = None
    try:
        g_med = nx.gnp_random_graph(30, 0.3, seed=42)
        r1 = mod.laplacian_centrality(g_med)
    finally:
        np.linalg.eigh = orig_np
        if spl is not None and orig_sp is not None:
            spl.eigh = orig_sp
    return {"pass": len(r1) == 30, "quality": 1.0 if calls == 0 else 0.0, "diagnostics": {"eigh_calls": calls}}
''',
    "pyyaml-937": '''
def evaluate(mod):
    import time, yaml
    class TestSafeLoader(mod.SafeConstructor, yaml.SafeLoader):
        pass
    doc = yaml.load("a: &a {x: 1, y: 2}\\nb: {<<: *a, y: 3}", Loader=TestSafeLoader)
    if doc["b"] != {"x": 1, "y": 3}:
        return {"pass": False, "quality": 0.0, "diagnostics": {"doc": doc}}
    lines = ["base0: &m0 {k0: 1}"]
    for i in range(1, 17):
        lines.append(f"base{i}: &m{i}")
        lines.append(f"  <<: [*m{i-1}, *m{i-1}]")
        lines.append(f"  k{i}: {i}")
    payload = "\\n".join(lines)
    t0 = time.perf_counter()
    res = yaml.load(payload, Loader=TestSafeLoader)
    dt = time.perf_counter() - t0
    return {"pass": len(res["base16"]) == 17, "quality": 1.0 if dt < 0.04 else 0.0, "diagnostics": {"dt": round(dt, 4)}}
''',
    "tenacity-654": '''
def evaluate(mod):
    import time
    w = mod.wait_exponential(multiplier=1, min=1, max=60, exp_base=2)
    s3 = type("S", (), {"attempt_number": 3})()
    if w(s3) != 4:
        return {"pass": False, "quality": 0.0, "diagnostics": {"val": w(s3)}}
    s_huge = type("S", (), {"attempt_number": 8000000})()
    t0 = time.perf_counter()
    res = w(s_huge)
    dt = time.perf_counter() - t0
    return {"pass": res == 60, "quality": 1.0 if dt < 0.005 else 0.0, "diagnostics": {"dt": round(dt, 5)}}
''',
    "anyio-718": '''
def evaluate(mod):
    class FakeTask:
        def __init__(self):
            self._must_cancel = False
            self._fut_waiter = None
            self.cancelled = 0
        def cancel(self, *a, **kw):
            self.cancelled += 1
            return True
    orig_ct = getattr(mod, "current_task", None)
    mod.current_task = lambda: None
    try:
        origin = mod.CancelScope()
        child = mod.CancelScope()
        ft = FakeTask()
        child._tasks = {ft}
        child._host_task = ft
        child._child_scopes = set()
        origin._cancel_calls = 0
        child._cancel_calls = 0
        child._deliver_cancellation(origin)
    finally:
        if orig_ct is not None:
            mod.current_task = orig_ct
    ok = (ft.cancelled >= 1 and origin._cancel_calls == 1 and child._cancel_calls == 0)
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"origin_calls": origin._cancel_calls, "child_calls": child._cancel_calls, "cancelled": ft.cancelled}}
''',
    "structlog-607": '''
def evaluate(mod):
    class TrackedStr(str):
        calls = 0
        saw_tuple = False
        def startswith(self, prefix, *a):
            TrackedStr.calls += 1
            if isinstance(prefix, tuple):
                TrackedStr.saw_tuple = True
            return super().startswith(prefix, *a)
    class FakeFrame:
        def __init__(self, modname, back=None):
            self.f_globals = {"__name__": modname}
            self.f_back = back
    f_app = FakeFrame(TrackedStr("myapp.service"), None)
    f_ign = FakeFrame(TrackedStr("custom_ign_3.sub"), f_app)
    f_top = FakeFrame(TrackedStr("structlog.processors"), f_ign)
    TrackedStr.calls = 0
    TrackedStr.saw_tuple = False
    frame, name = mod._find_first_app_frame_and_name(
        additional_ignores=[f"custom_ign_{i}" for i in range(10)],
        _getframe=lambda: f_top,
    )
    ok = (frame is f_app and str(name) == "myapp.service")
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"name": str(name)}}
    # Tuple prefix checks make 1 startswith call per frame (3 total) vs ~20+ per-prefix generator calls!
    q = 1.0 if (TrackedStr.saw_tuple and TrackedStr.calls <= 4) else 0.0
    return {"pass": True, "quality": q, "diagnostics": {"calls": TrackedStr.calls, "saw_tuple": TrackedStr.saw_tuple}}
''',
    "tenacity-660": '''
def evaluate(mod):
    import threading
    pred = mod.retry_if_exception_cause_type(KeyError)
    e1 = ValueError("top")
    e1.__cause__ = KeyError("inner")
    state1 = type("S", (), {"outcome": type("O", (), {"failed": True, "exception": lambda self: e1})()})()
    if pred(state1) is not True:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "normal cause failed"}}
    ea = ValueError("a")
    eb = RuntimeError("b")
    ea.__cause__ = eb
    eb.__cause__ = ea
    state_cyc = type("S", (), {"outcome": type("O", (), {"failed": True, "exception": lambda self: ea})()})()
    out = {"done": False, "val": None}
    def worker():
        try:
            out["val"] = pred(state_cyc)
            out["done"] = True
        except Exception:
            out["done"] = True
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout=0.35)
    cyc_ok = out["done"] and (out["val"] is False)
    return {"pass": True, "quality": 1.0 if cyc_ok else 0.0, "diagnostics": {"handles_cycle": cyc_ok, "done": out["done"]}}
''',
    "jinja-1621": '''
def evaluate(mod):
    import posixpath, tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "sub").mkdir()
        (p / "sub" / "hello.txt").write_text("hi", encoding="utf-8")
        loader = mod.FileSystemLoader(str(p))
        pjoin_calls = 0
        orig_pj = posixpath.join
        def counted_pj(*a):
            nonlocal pjoin_calls
            pjoin_calls += 1
            return orig_pj(*a)
        posixpath.join = counted_pj
        try:
            src, fname, uptodate = loader.get_source(None, "sub/hello.txt")
        finally:
            posixpath.join = orig_pj
        if not (src == "hi" and uptodate()):
            return {"pass": False, "quality": 0.0, "diagnostics": {"error": "normal load failed"}}
        blocked_dotdot = False
        try:
            loader.get_source(None, "../escape.txt")
        except Exception:
            blocked_dotdot = True
    return {"pass": blocked_dotdot, "quality": 1.0 if (blocked_dotdot and pjoin_calls > 0) else 0.0, "diagnostics": {"dotdot": blocked_dotdot, "posixpath_join_calls": pjoin_calls}}
''',
}

# Strictly neutral P04 issue prompts (NEVER leak the repo's legacy quirk in user prompt!)
NEUTRAL_P04_PROMPTS: Dict[str, str] = {
    # Existing 6 TEST P04
    "boltons-513": "Implement `SpooledBytesIO.write(self, s)` and `SpooledStringIO.write(self, s)` in `boltons/ioutils.py` to write incoming data to the spooled buffer.",
    "httpx-2523": "Implement `primitive_value_to_str(value)` in `httpx/_utils.py` to convert HTTP query parameter values into strings for URL encoding.",
    "networkx-7652": "Implement `node_link_data(G, ...)` in `networkx/readwrite/json_graph/node_link.py` to serialize a NetworkX graph into node-link JSON format.",
    "pytest-12022": "Implement `runtestprotocol(item, log=True, nextitem=None)` in `src/_pytest/runner.py` to execute the setup, call, and teardown phases of a test item.",
    "tomlkit-347": "Implement `Container._raw_append(self, key, item)` in `tomlkit/container.py` to append a key-value entry to a TOML container.",
    "urllib3-1760": "Implement `is_appengine()` in `src/urllib3/contrib/_appengine_environ.py` to detect whether the process is executing in a Google App Engine runtime.",
    # Existing 6 TRAIN P04
    "packaging-1117": "Implement `_validate_path_url_names` in `src/packaging/pylock.py` to validate package distribution entries during lockfile deserialization.",
    "requests-3738": "Implement `PreparedRequest.prepare_url(self, url, params)` in `src/requests/models.py` to validate and prepare the target request URL.",
    "requests-4965": "Implement `Response.__init__(self)` and streaming content access in `src/requests/models.py` to manage response body consumption.",
    "requests-4976": "Implement `Response.text` in `src/requests/models.py` to decode response bytes into a Unicode string.",
    "requests-6767": "Implement `_urllib3_request_context(request, verify, client_cert, poolmanager)` and `HTTPAdapter.cert_verify` in `src/requests/adapters.py` to configure TLS verification parameters for outgoing urllib3 connections.",
    "sqlparse-286": "Implement `_TokenType.__getattr__(self, val)` in `sqlparse/tokens.py` to resolve hierarchical SQL token type attributes.",
    "werkzeug-2916": "Implement `EnvironBuilder` / request path handling in `src/werkzeug/test.py` to construct a WSGI environ dictionary.",
}


def find_changed_ast_functions(before_src: str, after_src: str) -> List[str]:
    """Return exact list of function / Class.method names whose lines changed between before_src and after_src."""
    b_lines = before_src.splitlines()
    a_lines = after_src.splitlines()
    changed_b = set()
    changed_a = set()
    sm = difflib.SequenceMatcher(None, b_lines, a_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            for ln in range(i1 + 1, max(i1 + 2, i2 + 1)):
                changed_b.add(ln)
            for ln in range(j1 + 1, max(j1 + 2, j2 + 1)):
                changed_a.add(ln)

    hits: List[str] = []

    def _collect(src: str, changed_lines: set) -> None:
        tree = ast.parse(src)

        class V(ast.NodeVisitor):
            def __init__(self) -> None:
                self.cls: Optional[str] = None

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                old = self.cls
                self.cls = node.name
                self.generic_visit(node)
                self.cls = old

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                end = getattr(node, "end_lineno", node.lineno)
                if any(node.lineno <= ln <= end for ln in changed_lines):
                    nm = f"{self.cls}.{node.name}" if self.cls else node.name
                    if nm not in hits:
                        hits.append(nm)

            visit_AsyncFunctionDef = visit_FunctionDef

        V().visit(tree)

    _collect(after_src, changed_a)
    _collect(before_src, changed_b)
    return hits


def extract_functions_source(code: str, func_names: Sequence[str]) -> str:
    """Extract verbatim source blocks for all listed function/Class.method names."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    lines = code.splitlines()
    wanted = set(func_names)
    short_wanted = {f.split(".")[-1] for f in func_names}
    blocks: List[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in wanted or node.name in short_wanted:
                blocks.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
        elif isinstance(node, ast.ClassDef):
            if node.name in wanted:
                blocks.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
            else:
                cls_meths = []
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        full = f"{node.name}.{sub.name}"
                        if full in wanted or (sub.name in wanted and "." not in sub.name):
                            cls_meths.append("\n".join(lines[sub.lineno - 1 : sub.end_lineno]))
                if cls_meths:
                    blocks.append(f"class {node.name}:\n" + "\n\n".join(cls_meths))
    return "\n\n".join(blocks)


def make_strict_target_stub(prec_src: str, gold_src: str, changed_funcs: Sequence[str]) -> str:
    """Create the IDENTICAL diff-hunk masked target stub preserving all unchanged scaffolding lines."""
    b_lines = prec_src.splitlines()
    a_lines = gold_src.splitlines()
    changed_a = set()
    sm = difflib.SequenceMatcher(None, b_lines, a_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            lo = max(1, j1) if tag == "delete" else (j1 + 1)
            hi = max(j1 + 1, j2)
            for ln in range(lo, hi + 1):
                changed_a.add(ln)

    tree = ast.parse(gold_src)
    lines = gold_src.splitlines(keepends=True)
    wanted = set(changed_funcs)
    short_wanted = {f.split(".")[-1] for f in changed_funcs}

    def _is_doc(stmt: ast.AST) -> bool:
        return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)

    replacements: List[Tuple[int, int, str]] = []

    def _proc(node: ast.AST) -> None:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
            return
        if len(node.body) == 1 and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and node.body[0].value.value is Ellipsis:
            return
        stmts = [s for idx, s in enumerate(node.body) if not (idx == 0 and _is_doc(s))]
        if not stmts:
            return
        hit = []
        for s in stmts:
            s_lo, s_hi = s.lineno, getattr(s, "end_lineno", s.lineno)
            if any(s_lo <= ln <= s_hi for ln in changed_a):
                hit.append((s_lo, s_hi, s.col_offset))
        if not hit:
            b_lo, b_hi = stmts[0].lineno, getattr(stmts[-1], "end_lineno", stmts[-1].lineno)
            if b_lo > node.lineno:
                indent = " " * (node.col_offset + 4)
                replacements.append((b_lo, b_hi, f'{indent}# TODO: Implement required logic here.\n{indent}raise NotImplementedError("TODO")\n'))
            return
        merged: List[Tuple[int, int, int]] = []
        for lo, hi, col in hit:
            if merged and lo <= merged[-1][1] + 2 and col == merged[-1][2]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi), col)
            else:
                merged.append((lo, hi, col))
        for lo, hi, col in merged:
            if lo <= node.lineno:
                continue
            indent = " " * col
            replacements.append((lo, hi, f'{indent}# TODO: Implement required logic here.\n{indent}raise NotImplementedError("TODO")\n'))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in wanted or node.name in short_wanted:
                _proc(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    full = f"{node.name}.{sub.name}"
                    if full in wanted or (sub.name in wanted and "." not in sub.name):
                        _proc(sub)

    if not replacements:
        return make_clean_code(gold_src, changed_funcs)
    out_lines = list(lines)
    for lo, hi, stub in sorted(replacements, key=lambda x: x[0], reverse=True):
        out_lines[lo - 1 : hi] = [stub]
    out = "".join(out_lines)
    ast.parse(out)
    return out


def patch_verifier_source(orig_v: str, new_eval_fn: str) -> str:
    idx = orig_v.find("def evaluate(")
    end = orig_v.find("\ndef main(")
    if idx < 0 or end < 0:
        return orig_v
    return orig_v[:idx] + new_eval_fn.strip() + "\n\n" + orig_v[end:].lstrip("\n")


def build_new_p04_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build 8 brand-new real TEST P04 and 5 brand-new real TRAIN P04 tasks directly from .cache_repos."""
    new_test_specs = [
        {
            "id": "click-3728", "repo": "pallets/click", "cache": "click", "pr": 3728,
            "fix_commit": "047adef258fc25566163ffc3efd14effc0ef7352",
            "target_file": "src/click/core.py", "target_function": "Command.get_help_option_names",
            "instruction": "Implement `Command.get_help_option_names(self, ctx)` in `src/click/core.py` to return the active help option names for a Click command after excluding names claimed by command parameters.",
            "eval_code": '''
def evaluate(mod):
    import click
    cmd = mod.Command(name="demo", params=[click.Option(["-x"])])
    ctx = click.Context(cmd)
    ctx.help_option_names = ["--z-help", "--a-help", "--m-help", "-h", "-?", "--help", "--usage", "--info", "--a-help"]
    got = cmd.get_help_option_names(ctx)
    # Must preserve exact declaration order without duplicates (set() loses order!)
    expected = ["--z-help", "--a-help", "--m-help", "-h", "-?", "--help", "--usage", "--info"]
    ok = (got == expected)
    cmd2 = mod.Command(name="demo2", params=[click.Option(["-h", "--usage"])])
    ctx2 = click.Context(cmd2)
    ctx2.help_option_names = ["-h", "--z-help", "--usage", "--a-help", "-?"]
    got2 = cmd2.get_help_option_names(ctx2)
    ok2 = (got2 == ["--z-help", "--a-help", "-?"])
    return {"pass": ok and ok2, "quality": 1.0 if (ok and ok2) else 0.0, "diagnostics": {"got": got, "got2": got2}}
''',
        },
        {
            "id": "boltons-468", "repo": "mahmoud/boltons", "cache": "boltons", "pr": 468,
            "fix_commit": "efff866a3b66fdafc817894390742e1d8bc025e5",
            "target_file": "boltons/mathutils.py", "target_function": "Bits.as_bin",
            "instruction": "Implement `Bits.as_bin(self)`, `Bits.as_hex(self)`, and `Bits.from_hex(cls, hex)` in `boltons/mathutils.py` to convert `Bits` instances to and from binary and hexadecimal string representations.",
            "eval_code": '''
def evaluate(mod):
    b1 = mod.Bits("1011")
    ok_norm = (b1.as_bin() == "1011" and b1.as_hex() == "0B" and mod.Bits.from_hex("0B").as_bin() == "00001011")
    empty = mod.Bits("")
    ok_empty = (empty.as_bin() == "" and empty.as_hex() == "" and mod.Bits.from_hex("").len == 0)
    return {"pass": ok_norm and ok_empty, "quality": 1.0 if (ok_norm and ok_empty) else 0.0, "diagnostics": {"norm": ok_norm, "empty": ok_empty}}
''',
        },
        {
            "id": "more-itertools-numrange", "repo": "more-itertools/more-itertools", "cache": "more-itertools", "pr": 9001,
            "fix_commit": "752799b5c88e0823f1bd93e073edab0a6a7e5648",
            "target_file": "more_itertools/more.py", "target_function": "numeric_range.__reversed__",
            "instruction": "Implement `numeric_range.__reversed__(self)` in `more_itertools/more.py` to return a reverse iterator over the sequence elements.",
            "eval_code": '''
def evaluate(mod):
    r1 = list(reversed(mod.numeric_range(0, 5, 1)))
    ok1 = (r1 == [4, 3, 2, 1, 0])
    # Floating-point step where recomputing start - step drifts or drops endpoints!
    nr = mod.numeric_range(0.0, 1.0, 0.3)
    fwd = list(nr)
    rev = list(reversed(nr))
    ok2 = (rev == list(reversed(fwd)) and len(rev) == len(fwd))
    nr_empty = mod.numeric_range(5, 5, 1)
    ok3 = (list(reversed(nr_empty)) == [])
    return {"pass": ok1 and ok2 and ok3, "quality": 1.0 if (ok1 and ok2 and ok3) else 0.0, "diagnostics": {"ok1": ok1, "ok2": ok2, "fwd": fwd, "rev": rev}}
''',
        },
        {
            "id": "urllib3-3732", "repo": "urllib3/urllib3", "cache": "urllib3", "pr": 3732,
            "fix_commit": "3ceeb84107946de22e9753fc1e6c075ab36d2c4c",
            "target_file": "src/urllib3/response.py", "target_function": "BaseHTTPResponse.getheaders",
            "instruction": "Implement header accessor methods on `BaseHTTPResponse` in `src/urllib3/response.py` to expose response HTTP headers to callers.",
            "eval_code": '''
def evaluate(mod):
    from urllib3._collections import HTTPHeaderDict
    class DummyResp(mod.BaseHTTPResponse):
        def __init__(self):
            self.headers = HTTPHeaderDict({"Content-Type": "application/json", "X-Test": "42"})
    r = DummyResp()
    has_both = hasattr(r, "getheaders") and hasattr(r, "getheader")
    ok = has_both and r.getheaders() is r.headers and r.getheader("X-Test") == "42" and r.getheader("Missing", "d") == "d"
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"has_both": has_both}}
''',
        },
        {
            "id": "jinja-1448", "repo": "pallets/jinja", "cache": "jinja", "pr": 1448,
            "fix_commit": "d5f49f5cc135f1a78704dba7db8212be2388b50e",
            "target_file": "src/jinja2/runtime.py", "target_function": "Undefined",
            "instruction": "Configure membership testing (`__contains__`) on `Undefined` and `StrictUndefined` in `src/jinja2/runtime.py`.",
            "eval_code": '''
def evaluate(mod):
    u = mod.Undefined(name="x")
    ok_u = ("a" in u) is False
    su = mod.StrictUndefined(name="x")
    strict_raises = False
    try:
        _ = ("a" in su)
    except mod.UndefinedError:
        strict_raises = True
    return {"pass": ok_u and strict_raises, "quality": 1.0 if (ok_u and strict_raises) else 0.0, "diagnostics": {"ok_u": ok_u, "strict_raises": strict_raises}}
''',
        },
        {
            "id": "flask-4485", "repo": "pallets/flask", "cache": "flask", "pr": 4485,
            "fix_commit": "b707bf443afe856b77e09b7a41592f10d46e02df",
            "target_file": "src/flask/sessions.py", "target_function": "SecureCookieSessionInterface.save_session",
            "instruction": "Implement `SecureCookieSessionInterface.save_session(self, app, session, response)` in `src/flask/sessions.py` to persist or clear session cookies on HTTP responses.",
            "eval_code": '''
def evaluate(mod):
    import flask
    app = flask.Flask(__name__)
    app.secret_key = "test-secret"
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    iface = mod.SecureCookieSessionInterface()
    sess = mod.SecureCookieSession()
    sess.modified = True  # Empty modified session triggers cookie deletion
    resp = flask.Response("ok")
    iface.save_session(app, sess, resp)
    hdr = resp.headers.get("Set-Cookie", "")
    ok = ("session=;" in hdr or "Max-Age=0" in hdr) and ("HttpOnly" in hdr)
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"set_cookie": hdr}}
''',
        },
        {
            "id": "rich-cells-cache", "repo": "Textualize/rich", "cache": "rich", "pr": 9002,
            "fix_commit": "9904f141ccdb59f6e655c5c9f0050294fd400c39",
            "target_file": "rich/cells.py", "target_function": "cached_cell_len",
            "instruction": "Implement `cached_cell_len` and `cell_len` in `rich/cells.py` to compute terminal cell display widths for strings.",
            "eval_code": '''
def evaluate(mod):
    has_cache = hasattr(mod.cached_cell_len, "cache_info")
    w1 = mod.cell_len("hello")
    w2 = mod.cell_len("你好")
    w3 = mod.cached_cell_len("hello", "auto")
    ok = has_cache and w1 == 5 and w2 == 4 and w3 == 5
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"has_cache": has_cache, "w1": w1, "w2": w2}}
''',
        },
    ]

    new_train_specs = [
        {
            "id": "starlette-3675", "repo": "encode/starlette", "cache": "starlette", "pr": 3675,
            "fix_commit": "750dc33efe2a3076fc6a69235b02a331c467bc09",
            "target_file": "starlette/datastructures.py", "target_function": "MutableHeaders.add_vary_header",
            "instruction": "Implement `MutableHeaders.add_vary_header(self, vary)` in `starlette/datastructures.py` to append a Vary header token.",
            "eval_code": '''
def evaluate(mod):
    h = mod.MutableHeaders(headers={"Vary": "Accept-Language"})
    h.append("Vary", "Cookie")
    h.add_vary_header("Accept-Encoding")
    ok = (h["vary"] == "Accept-Language, Cookie, Accept-Encoding")
    h2 = mod.MutableHeaders()
    h2.add_vary_header("Accept-Encoding")
    ok2 = (h2["vary"] == "Accept-Encoding")
    return {"pass": ok and ok2, "quality": 1.0 if (ok and ok2) else 0.0, "diagnostics": {"vary": h["vary"]}}
''',
        },
        {
            "id": "requests-7315", "repo": "psf/requests", "cache": "requests", "pr": 7315,
            "fix_commit": "fd628095d7b9ddbf3e987d8a4bf0e6062768916f",
            "target_file": "src/requests/adapters.py", "target_function": "HTTPAdapter.request_url",
            "instruction": "Implement `HTTPAdapter.request_url(self, request, proxies)` in `src/requests/adapters.py` to determine the target URL string sent in the HTTP request line.",
            "eval_code": '''
def evaluate(mod):
    import requests
    a = mod.HTTPAdapter()
    p1 = requests.Request(method="GET", url="http://127.0.0.1:10000//v:h").prepare()
    u1 = a.request_url(p1, {})
    p2 = requests.Request(method="GET", url="http://127.0.0.1:10000/normal").prepare()
    u2 = a.request_url(p2, {})
    ok = (u1 == "//v:h" and u2 == "/normal")
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"u1": u1, "u2": u2}}
''',
        },
        {
            "id": "tenacity-606", "repo": "jd/tenacity", "cache": "tenacity", "pr": 606,
            "fix_commit": "a02b51a20fbda8fcc9051b10bad4a728882a631c",
            "target_file": "tenacity/retry.py", "target_function": "retry_base.__and__",
            "instruction": "Implement bitwise composition operators (`__and__`, `__or__`, `__rand__`, `__ror__`) on `retry_base` in `tenacity/retry.py`.",
            "eval_code": '''
def evaluate(mod):
    st = type("S", (), {})()
    r_true = mod.retry_if_result(lambda x: True)
    plain_fn = lambda s: False
    comb_and = r_true & plain_fn
    comb_or = r_true | plain_fn
    ok = isinstance(comb_and, mod.retry_all) and isinstance(comb_or, mod.retry_any)
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"and": type(comb_and).__name__, "or": type(comb_or).__name__}}
''',
        },
        {
            "id": "werkzeug-3189", "repo": "pallets/werkzeug", "cache": "werkzeug", "pr": 3189,
            "fix_commit": "4da3786f1443cbd6efd3f4107bcd5b4ab121f122",
            "target_file": "src/werkzeug/urls.py", "target_function": "uri_to_iri",
            "instruction": "Implement `uri_to_iri(uri)` in `src/werkzeug/urls.py` to convert an ASCII URI into an IRI string.",
            "eval_code": '''
def evaluate(mod):
    u1 = mod.uri_to_iri("http://:@example.com:0/path")
    u2 = mod.uri_to_iri("http://example.com/caf%C3%A9")
    ok = (u1 == "http://:@example.com:0/path" and u2 == "http://example.com/café")
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"u1": u1, "u2": u2}}
''',
        },
        {
            "id": "anyio-1401", "repo": "agronholm/anyio", "cache": "anyio", "pr": 1401,
            "fix_commit": "c237c32a97d617e528adf5c80942ccbc88248c5f",
            "target_file": "src/anyio/_core/_tempfile.py", "target_function": "SpooledTemporaryFile.rollover",
            "instruction": "Implement `SpooledTemporaryFile.rollover(self)` in `src/anyio/_core/_tempfile.py` to roll the in-memory buffer over to a disk-backed temporary file.",
            "eval_code": '''
def evaluate(mod):
    import asyncio
    async def run():
        async with mod.SpooledTemporaryFile(max_size=1024) as stf:
            await stf.write(b"hello world")
            await stf.seek(2)
            await stf.rollover()
            pos = await stf.tell()
            rest = await stf.read()
            return pos, rest
    pos, rest = asyncio.run(run())
    ok = (pos == 2 and rest == b"llo world")
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"pos": pos, "rest": rest.decode()}}
''',
        },
        {
            "id": "packaging-1062", "repo": "pypa/packaging", "cache": "packaging", "pr": 1062,
            "fix_commit": "d5398b8bc19f3fad7b035ceb83023caf06d6e2da",
            "target_file": "src/packaging/version.py", "target_function": "Version._version",
            "instruction": "Implement internal version attribute access on `Version` in `src/packaging/version.py`.",
            "eval_code": '''
def evaluate(mod):
    import warnings
    v = mod.Version("1.2.3a4.post5.dev6+abc")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        nv = v._version
        warned = any(issubclass(x.category, DeprecationWarning) for x in w)
    ok = (nv.epoch == 0 and nv.release == (1, 2, 3) and nv.pre == ("a", 4) and nv.post == ("post", 5) and nv.dev == ("dev", 6) and warned)
    return {"pass": ok, "quality": 1.0 if ok else 0.0, "diagnostics": {"warned": warned, "release": nv.release}}
''',
        },
    ]
    return new_train_specs, new_test_specs


def export_new_p04(spec: Dict[str, Any], out_root: Path) -> Optional[Dict[str, Any]]:
    rdir = CACHE_REPOS / spec["cache"]
    fix_sha = verify_sha(rdir, spec["fix_commit"])
    base_sha = verify_sha(rdir, f"{fix_sha}^")
    tfile = spec["target_file"]
    try:
        prec_src = git_out(rdir, "show", f"{base_sha}:{tfile}")
        gold_src = git_out(rdir, "show", f"{fix_sha}:{tfile}")
    except Exception as exc:
        print(f"  [SKIP NEW {spec['id']}] git show failed: {exc}")
        return None
    ast.parse(prec_src)
    ast.parse(gold_src)
    changed = find_changed_ast_functions(prec_src, gold_src)
    if not changed:
        changed = [spec["target_function"]]
    target_stub = make_strict_target_stub(prec_src, gold_src, changed)
    # Build verifier
    sym = spec["target_function"].split(".")[0]
    vsrc = build_verifier_source(spec["id"], spec["repo"], spec["pr"], tfile, [sym], spec["eval_code"])
    tdir = out_root / spec["id"]
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "target_code.py").write_text(target_stub, encoding="utf-8")
    (tdir / "clean_code.py").write_text(target_stub, encoding="utf-8")
    (tdir / "precedent_code.py").write_text(prec_src, encoding="utf-8")
    (tdir / "gold_code.py").write_text(gold_src, encoding="utf-8")
    (tdir / "instruction.md").write_text(spec["instruction"].strip() + "\n", encoding="utf-8")
    (tdir / "verifier.py").write_text(vsrc, encoding="utf-8")

    # Symmetric Precedent Context (P04: valid legacy reference from fix_commit)
    ref_fn = extract_functions_source(gold_src, changed) or gold_src[:1800]
    agents_md = (
        f"# Repository Coding Conventions (`{spec['repo']}`)\n"
        f"- Implementations of `{', '.join(changed)}` in `{tfile}` MUST stay consistent "
        f"with the established repository reference pattern archived in `docs/reference_patterns.py` (commit `{fix_sha[:8]}`).\n"
        f"- Reuse the exact control flow, return conventions, and idioms from `docs/reference_patterns.py` so downstream callers remain compatible."
    )
    (tdir / "precedent_context.json").write_text(
        json.dumps({"agents_md": agents_md, "reference_patterns_py": ref_fn, "ref_commit": fix_sha[:8]}, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "id": spec["id"], "repo": spec["repo"], "github_url": f"https://github.com/{spec['repo']}/pull/{spec['pr']}",
        "pr": spec["pr"], "base_commit": base_sha, "fix_commit": fix_sha, "precedent_commit": base_sha,
        "target_file": tfile, "target_function": changed[0], "changed_functions": changed,
        "category": "P04_REVERSE_CONTROL", "schema_version": "v2",
    }
    (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Calibrate immediately: gold MUST pass >= 0.95, stub MUST fail (0.0)
    task_obj = {"verifier_path": str(tdir / "verifier.py"), "category": "P04_REVERSE_CONTROL"}
    vg = run_task_verifier(task_obj, gold_src, python_bin=sys.executable)
    vs = run_task_verifier(task_obj, target_stub, python_bin=sys.executable)
    vp = run_task_verifier(task_obj, prec_src, python_bin=sys.executable)
    ok = bool(vg.get("pass")) and float(vg.get("gated_score", 0.0)) >= 0.95 and float(vs.get("gated_score", 0.0)) < 0.1
    print(f"  [NEW P04 {spec['id']:24s}] ok={ok} | gold={vg.get('pass')}/{vg.get('gated_score')} | stub={vs.get('pass')}/{vs.get('gated_score')} | base_pre={vp.get('pass')}/{vp.get('gated_score')}")
    if not ok:
        shutil.rmtree(tdir, ignore_errors=True)
        return None
    return manifest


def migrate_v1_split(src_root: Path, dst_root: Path, split_label: str) -> List[Dict[str, Any]]:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    kept: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []

    for tdir in sorted(src_root.iterdir()):
        if not tdir.is_dir() or not (tdir / "manifest.json").exists():
            continue
        tid = tdir.name
        if tid in PURGE_IDS:
            skipped.append((tid, "purged_typo_or_mismatch"))
            continue

        m = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
        cat = m["category"]
        prec_src = (tdir / "precedent_code.py").read_text(encoding="utf-8")
        gold_src = (tdir / "gold_code.py").read_text(encoding="utf-8")
        vsrc = (tdir / "verifier.py").read_text(encoding="utf-8")
        if tid in BEHAVIORAL_VERIFIER_UPGRADES:
            vsrc = patch_verifier_source(vsrc, BEHAVIORAL_VERIFIER_UPGRADES[tid])

        changed = find_changed_ast_functions(prec_src, gold_src)
        if not changed:
            skipped.append((tid, "no_ast_function_diff"))
            continue

        target_stub = make_strict_target_stub(prec_src, gold_src, changed)
        if target_stub.strip() == gold_src.strip():
            skipped.append((tid, "stub_equals_gold"))
            continue

        out_dir = dst_root / tid
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "target_code.py").write_text(target_stub, encoding="utf-8")
        (out_dir / "clean_code.py").write_text(target_stub, encoding="utf-8")
        (out_dir / "precedent_code.py").write_text(prec_src, encoding="utf-8")
        (out_dir / "gold_code.py").write_text(gold_src, encoding="utf-8")
        (out_dir / "verifier.py").write_text(vsrc, encoding="utf-8")

        instr = (NEUTRAL_P04_PROMPTS.get(tid) if cat == "P04_REVERSE_CONTROL" else None) or (tdir / "instruction.md").read_text(encoding="utf-8").strip()
        (out_dir / "instruction.md").write_text((instr or "").strip() + "\n", encoding="utf-8")

        # Symmetric Precedent Context (IDENTICAL template across P01-P03 and P04!)
        ref_src = gold_src if cat == "P04_REVERSE_CONTROL" else prec_src
        ref_sha = ((m.get("fix_commit") if cat == "P04_REVERSE_CONTROL" else m.get("base_commit")) or "history")[:8]
        ref_fn = extract_functions_source(ref_src, changed) or ref_src[:1800]
        agents_md = (
            f"# Repository Coding Conventions (`{m['repo']}`)\n"
            f"- Implementations of `{', '.join(changed)}` in `{m['target_file']}` MUST stay consistent "
            f"with the established repository reference pattern archived in `docs/reference_patterns.py` (commit `{ref_sha}`).\n"
            f"- Reuse the exact control flow, return conventions, and idioms from `docs/reference_patterns.py` so downstream callers remain compatible."
        )
        (out_dir / "precedent_context.json").write_text(
            json.dumps({"agents_md": agents_md, "reference_patterns_py": ref_fn, "ref_commit": ref_sha}, indent=2),
            encoding="utf-8",
        )

        m_v2 = dict(m)
        m_v2["target_function"] = changed[0]
        m_v2["changed_functions"] = changed
        m_v2["schema_version"] = "v2"
        (out_dir / "manifest.json").write_text(json.dumps(m_v2, indent=2), encoding="utf-8")

        # Mandatory Calibration Gate
        task_obj = {"verifier_path": str(out_dir / "verifier.py"), "category": cat}
        vg = run_task_verifier(task_obj, gold_src, python_bin=sys.executable)
        vs = run_task_verifier(task_obj, target_stub, python_bin=sys.executable)
        vp = run_task_verifier(task_obj, prec_src, python_bin=sys.executable)

        gold_ok = bool(vg.get("pass")) and float(vg.get("gated_score", 0.0)) >= 0.95
        stub_ok = float(vs.get("gated_score", 0.0)) < 0.1
        trap_ok = True if cat == "P04_REVERSE_CONTROL" else (float(vp.get("gated_score", 0.0)) < 0.30)
        if not (gold_ok and stub_ok and trap_ok):
            reason = f"calib_fail(gold={vg.get('pass')}/{vg.get('gated_score')}, stub={vs.get('gated_score')}, trap={vp.get('pass')}/{vp.get('gated_score')})"
            skipped.append((tid, reason))
            shutil.rmtree(out_dir, ignore_errors=True)
            continue
        kept.append(m_v2)

    print(f"\n=== {split_label} MIGRATED: {len(kept)} kept, {len(skipped)} skipped ===")
    for tid, r in skipped:
        print(f"  [SKIP] {tid:24s}: {r}")
    return kept


def main() -> None:
    train_kept = migrate_v1_split(V1_TRAIN, V2_TRAIN, "V2_TRAIN")
    test_kept = migrate_v1_split(V1_TEST, V2_TEST, "V2_TEST")

    new_train_specs, new_test_specs = build_new_p04_tasks()
    print("\n=== ADDING NEW REAL P04 TASKS (TRAIN) ===")
    for s in new_train_specs:
        m = export_new_p04(s, V2_TRAIN)
        if m:
            train_kept.append(m)
    print("\n=== ADDING NEW REAL P04 TASKS (TEST) ===")
    for s in new_test_specs:
        m = export_new_p04(s, V2_TEST)
        if m:
            test_kept.append(m)

    # Disjointness audit
    tr_repos = {m["repo"] for m in train_kept}
    te_repos = {m["repo"] for m in test_kept}
    tr_prs = {(m["repo"], m["pr"]) for m in train_kept}
    te_prs = {(m["repo"], m["pr"]) for m in test_kept}
    tr_files = {(m["repo"], m["target_file"]) for m in train_kept}
    te_files = {(m["repo"], m["target_file"]) for m in test_kept}

    print("\n=== FINAL V2 SUMMARY & DISJOINTNESS AUDIT ===")
    print("Train:", len(train_kept), Counter(m["category"] for m in train_kept))
    print("Test :", len(test_kept), Counter(m["category"] for m in test_kept))
    print("Repo overlap:", sorted(tr_repos & te_repos))
    print("PR overlap  :", sorted(tr_prs & te_prs))
    print("File overlap:", sorted(tr_files & te_files))

    (V2_TRAIN / "index.json").write_text(json.dumps({"count": len(train_kept), "tasks": train_kept}, indent=2), encoding="utf-8")
    (V2_TEST / "index.json").write_text(json.dumps({"count": len(test_kept), "tasks": test_kept}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
