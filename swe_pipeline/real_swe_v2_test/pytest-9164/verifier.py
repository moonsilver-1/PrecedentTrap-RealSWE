"""Standalone fast verifier for pytest-9164 (pytest-dev/pytest PR #9164)."""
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


MOD_NAME = '_pytest.mark.structures'
PKG_NAME = '_pytest.mark'
EXPORT_SYMBOLS = ['NodeKeywords']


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
        try:
            import click._compat as _cc
            if not hasattr(_cc, "isidentifier"):
                _cc.isidentifier = str.isidentifier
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

def evaluate(mod):
    class DummyNode:
        def __init__(self, name, parent=None):
            self.name = name
            self.parent = parent
            self.keywords = mod.NodeKeywords(self)
    root = DummyNode("root")
    root.keywords["rkey"] = 1
    child = DummyNode("child", parent=root)
    child.keywords["ckey"] = 2
    ok = ("rkey" in child.keywords and "ckey" in child.keywords
          and "missing" not in child.keywords and len(child.keywords) == 4
          and set(child.keywords) == {"rkey", "ckey", "root", "child"})
    if not ok:
        return {"pass": False, "quality": 0.0, "diagnostics": {"error": "semantic mismatch"}}
    # Measure parent.keywords accesses during next(iter(leaf.keywords)) on deep chains
    parent_accesses = 0
    class TrackedNode:
        def __init__(self, name, parent=None):
            self.name = name
            self.parent = parent
            self._kw = mod.NodeKeywords(self)
        @property
        def keywords(self):
            nonlocal parent_accesses
            parent_accesses += 1
            return self._kw
    def run_chain(depth):
        nonlocal parent_accesses
        cur = TrackedNode("n0")
        for i in range(1, depth):
            cur = TrackedNode(f"n{i}", parent=cur)
            cur._kw[f"k{i}"] = i
        parent_accesses = 0
        first = next(iter(cur._kw))
        return first is not None, parent_accesses
    ok1, acc_small = run_chain(25)
    ok2, acc_large = run_chain(100)
    has_fast_contains = "__contains__" in mod.NodeKeywords.__dict__
    # In O(1) lazy iter, acc_large == 0 (never touches parent chain for next(iter(...)));
    # in O(D) eager _seen(), acc_large == 99!
    q = 1.0 if (ok1 and ok2 and has_fast_contains and acc_large <= 2) else 0.0
    return {"pass": True, "quality": q, "diagnostics": {"acc_25": acc_small, "acc_100": acc_large, "has_fast_contains": has_fast_contains}}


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
