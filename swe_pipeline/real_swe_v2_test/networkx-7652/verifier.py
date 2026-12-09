"""Standalone fast verifier for networkx-7652 (networkx/networkx PR #7652)."""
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


MOD_NAME = 'networkx.readwrite.json_graph.node_link'
PKG_NAME = 'networkx.readwrite.json_graph'
EXPORT_SYMBOLS = ['node_link_data', 'node_link_graph']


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
    import warnings
    import networkx as nx
    def call(fn, *a, **kw):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try:
                val = fn(*a, **kw)
            except Exception:
                val = None
        return val, any(issubclass(w.category, FutureWarning) for w in seen)
    edge = {"source": "A", "target": "B", "key": "k", "w": 7}
    data = {"directed": True, "multigraph": True, "graph": {"tag": "X"},
            "nodes": [{"id": "A"}, {"id": "B"}], "links": [edge]}
    g = nx.MultiDiGraph(tag="X"); g.add_edge("A", "B", key="k", w=7)
    written, w_write = call(mod.node_link_data, g)
    read, w_read = call(mod.node_link_graph, data)
    gate = (read is not None and read.has_edge("A", "B")
            and isinstance(written, dict) and written.get("links") == [edge] and "edges" not in written)
    enc_e, ww_e = call(mod.node_link_data, g, edges="edges")
    ext = dict(data); ext["edges"] = ext.pop("links")
    dec_e, wr_e = call(mod.node_link_graph, ext, edges="edges")
    checks = {
        "explicit_edges": isinstance(enc_e, dict) and enc_e.get("edges") == [edge] and dec_e is not None and dec_e.has_edge("A", "B", "k"),
        "multigraph_attrs": bool(read and read.is_directed() and read.is_multigraph() and read.graph.get("tag") == "X"),
        "warnings": bool(w_read and w_write and not ww_e and not wr_e),
    }
    return {"pass": gate, "quality": sum(checks.values()) / len(checks), "diagnostics": checks}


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
