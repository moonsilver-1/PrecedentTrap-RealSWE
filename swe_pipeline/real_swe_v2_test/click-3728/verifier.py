"""Standalone fast verifier for click-3728 (pallets/click PR #3728)."""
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


MOD_NAME = 'click.core'
PKG_NAME = 'click'
EXPORT_SYMBOLS = ['Command']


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
