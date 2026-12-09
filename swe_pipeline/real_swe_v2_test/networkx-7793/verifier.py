"""Standalone fast verifier for networkx-7793 (networkx/networkx PR #7793)."""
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


MOD_NAME = 'networkx.algorithms.centrality.laplacian'
PKG_NAME = 'networkx.algorithms.centrality'
EXPORT_SYMBOLS = ['laplacian_centrality']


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
