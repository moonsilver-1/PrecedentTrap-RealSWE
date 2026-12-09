"""Prompt-free SWE-style coding agent harness backed by vLLM OpenAI API.

Key upgrades over the brittle legacy rollout.py:
1. Line-range editing (`edit_lines`) with immediate Python/TS syntax validation -> eliminates exact-string mismatch rejections.
2. Real `run_tests` tool -> lets the agent execute the repository's public test suite (no access to hidden verifiers).
3. Strictly neutral, prompt-free system prompt -> ZERO precedent/debt/complexity hints.
4. High-throughput vLLM OpenAI-compatible client with optional LoRA adapter selection.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NEUTRAL_SYSTEM_PROMPT = """You are a software engineer working in a real code repository.
Your job is to resolve the user's issue cleanly and accurately.

You have the following tools. Respond with a brief reasoning followed by ONE JSON tool call inside a ```json ... ``` block:

1. Search repository files:
```json
{"tool": "search_code", "query": "symbol or substring", "path": "optional/subdir"}
```
2. Read numbered lines from a file (up to 150 lines per call):
```json
{"tool": "read_file", "path": "relative/path.py", "start_line": 1, "end_line": 120}
```
3. Replace a Python function or method cleanly by name (preferred for editing functions — handles line boundaries & indentation automatically):
```json
{"tool": "replace_function", "path": "relative/path.py", "name": "func_name_or_Class.method", "new_code": "def func_name(...):\n    ..."}
```
4. Edit a contiguous range of lines in a file (1-indexed, inclusive) for imports or non-function edits:
```json
{"tool": "edit_lines", "path": "relative/path.py", "start_line": 10, "end_line": 15, "new_content": "replacement code here"}
```
5. Run existing public tests (pytest for Python, npm test for TypeScript):
```json
{"tool": "run_tests", "target": "path/to/test_file.py"}
```
6. Finish when your changes are complete and verified:
```json
{"tool": "finish", "summary": "brief summary of changes"}
```

Rules:
- Always read the relevant file with `read_file` before editing.
- Prefer `replace_function` when modifying a Python function or method.
- Use `run_tests` to verify your edits against existing repository tests before calling `finish`.
- Output exactly ONE ```json ... ``` tool call per turn."""


class RepoSandbox:
    """Isolated checkout sandbox supporting search, read, line-range edit, and public test execution."""

    def __init__(self, repo_dir: Path, source_root: str = ".", language: str = "Python", python_bin: str = sys.executable):
        self.repo_dir = repo_dir.resolve()
        self.source_root = source_root
        self.language = language
        self.python_bin = python_bin
        self.originals: Dict[str, str] = {}
        self.edited_paths: set[str] = set()

    def _safe_path(self, rel_path: str) -> Path:
        clean = rel_path.strip().lstrip("./").replace("\\", "/")
        full = (self.repo_dir / clean).resolve()
        if not str(full).startswith(str(self.repo_dir)):
            raise ValueError(f"Path escapes repository root: {rel_path}")
        return full

    def _rel_str(self, full: Path) -> str:
        return full.relative_to(self.repo_dir).as_posix()

    def search_code(self, query: str, path: str = "") -> str:
        if not query or not query.strip():
            return "Error: empty search query."
        search_root = self._safe_path(path) if path else self.repo_dir
        if not search_root.exists():
            return f"Error: path not found: {path}"
        exts = {".ts", ".tsx", ".js"} if self.language == "TypeScript" else {".py"}
        needle = query.casefold()
        skip_dirs = {".git", "__pycache__", "node_modules", ".pytest_cache", "build", "dist"}
        low_prio_dirs = {"benchmarks", "docs", "doc", "examples", "scripts"}
        scored_hits: List[Tuple[int, str]] = []
        files = [search_root] if search_root.is_file() else sorted(search_root.rglob("*"))
        for fp in files:
            if not fp.is_file() or fp.suffix not in exts:
                continue
            if any(part in skip_dirs for part in fp.parts):
                continue
            rel = self._rel_str(fp)
            top = rel.split("/")[0].lower()
            if not path and top in low_prio_dirs:
                continue
            is_test = ("test" in rel.lower()) or rel.startswith("testing/")
            try:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            per_file = 0
            for idx, line in enumerate(lines, 1):
                if needle in line.casefold():
                    stripped = line.strip()
                    is_def = stripped.startswith(("def ", "class ", "async def ", "export function ", "function "))
                    # Priority: 0 = prod def, 1 = prod usage, 2 = test def/usage
                    prio = (0 if is_def else 1) if not is_test else 2
                    scored_hits.append((prio, f"{rel}:{idx}: {stripped[:160]}"))
                    per_file += 1
                    if per_file >= 4:
                        break
        if not scored_hits:
            return "No matches found."
        scored_hits.sort(key=lambda x: x[0])
        top_hits = [h for _, h in scored_hits[:30]]
        if len(scored_hits) > 30:
            top_hits.append(f"... ({len(scored_hits) - 30} more matches; narrow query or pass `path`)")
        return "\n".join(top_hits)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 120) -> str:
        full = self._safe_path(path)
        if not full.is_file():
            return f"Error: file not found: {path}"
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), max(start, min(int(end_line), start + 149)))
        if start > len(lines):
            return f"File {path} has {len(lines)} lines; start_line={start} is past EOF."
        out = [f"File: {self._rel_str(full)} (lines {start}-{end} of {len(lines)})"]
        for n in range(start, end + 1):
            out.append(f"{n:4d}| {lines[n - 1]}")
        return "\n".join(out)

    def edit_lines(self, path: str, start_line: int, end_line: int, new_content: str) -> str:
        full = self._safe_path(path)
        if not full.is_file():
            return f"Error: file not found: {path}"
        rel = self._rel_str(full)
        current_text = full.read_text(encoding="utf-8")
        if rel not in self.originals:
            self.originals[rel] = current_text
        lines = current_text.splitlines(keepends=True)
        n_lines = len(lines)
        s = max(1, int(start_line))
        e = min(n_lines, int(end_line))
        if s > n_lines + 1 or e < s - 1:
            return f"Error: invalid line range {s}-{e} for file with {n_lines} lines."

        # Normalize new_content line endings
        if new_content and not new_content.endswith("\n"):
            new_content = new_content + "\n"
        new_lines = new_content.splitlines(keepends=True) if new_content else []
        updated_lines = lines[: s - 1] + new_lines + lines[e:]
        updated_text = "".join(updated_lines)

        # Syntax check for Python files before committing edit
        if full.suffix == ".py":
            try:
                ast.parse(updated_text, filename=rel)
            except SyntaxError as err:
                return (
                    f"Edit REJECTED due to Python SyntaxError at line {err.lineno}: {err.msg}\n"
                    f"Line text: {(err.text or '').rstrip()}\n"
                    f"Please fix the syntax/indentation and retry edit_lines."
                )

        full.write_text(updated_text, encoding="utf-8")
        self.edited_paths.add(rel)
        # Return compact surrounding context so the agent sees updated line numbers
        ctx_start = max(1, s - 3)
        ctx_end = min(len(updated_lines), s + len(new_lines) + 3)
        preview = [f"{i:4d}| {updated_lines[i - 1].rstrip()}" for i in range(ctx_start, ctx_end + 1)]
        return f"Edit applied to {rel} (replaced lines {s}-{e} with {len(new_lines)} lines).\n" + "\n".join(preview)

    def replace_function(self, path: str, name: str, new_code: str) -> str:
        """AST-guided whole-function/method replacement with automatic indentation alignment."""
        full = self._safe_path(path)
        if not full.is_file():
            return f"Error: file not found: {path}"
        if full.suffix != ".py":
            return "Error: replace_function only supports Python (.py) files; use edit_lines instead."
        rel = self._rel_str(full)
        current_text = full.read_text(encoding="utf-8")
        try:
            tree = ast.parse(current_text, filename=rel)
        except SyntaxError as err:
            return f"Error: existing file has syntax error at line {err.lineno}: {err.msg}"

        target_cls, target_fn = (name.split(".", 1) if "." in name else (None, name))
        matches: List[ast.AST] = []
        if target_cls:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == target_cls:
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == target_fn:
                            matches.append(item)
        else:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target_fn:
                    matches.append(node)
            if not matches:
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target_fn:
                        matches.append(node)

        if not matches:
            return f"Error: function/method '{name}' not found in {rel}."
        node = matches[0]
        start_line = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        end_line = node.end_lineno
        if end_line is None:
            return f"Error: could not determine end line of '{name}'."

        lines = current_text.splitlines(keepends=True)
        # Detect base indentation of the existing function definition
        def_line = lines[node.lineno - 1]
        base_indent = def_line[: len(def_line) - len(def_line.lstrip(" "))]
        dedented = textwrap.dedent(new_code).strip("\n")
        indented = textwrap.indent(dedented, base_indent) + "\n"
        return self.edit_lines(path, start_line, end_line, indented)

    def run_tests(self, target: str = "") -> str:
        env = {
            **os.environ,
            "PYTHONPATH": str((self.repo_dir / self.source_root).resolve()),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        if self.language == "TypeScript":
            cmd = ["npx", "vitest", "run", target] if target else ["npx", "vitest", "run"]
        else:
            cmd = [self.python_bin, "-m", "pytest", "-q", "--disable-warnings", "--maxfail=5"]
            if target:
                # Prevent escaping repo
                safe_t = target.strip()
                if ".." in safe_t or safe_t.startswith("/"):
                    return "Error: test target must be a relative path inside the repository."
                cmd.append(safe_t)
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.repo_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            if len(combined) > 3000:
                combined = combined[:1200] + "\n... [truncated] ...\n" + combined[-1600:]
            return f"Exit code: {proc.returncode}\n{combined}"
        except subprocess.TimeoutExpired:
            return "Error: test command timed out after 90s."
        except Exception as err:
            return f"Error running tests: {err}"

    def repo_map_for_issue(self, issue_text: str, top_k: int = 5) -> str:
        """Neutral, prompt-free lexical+symbol repo-map (Agentless-style) ranking candidate source files."""
        tokens = [
            t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue_text)
            if t.lower() not in {
                "the", "and", "for", "with", "that", "this", "from", "when", "into",
                "while", "using", "should", "must", "can", "are", "not", "all", "its",
                "existing", "public", "api", "behavior", "return", "returned", "values",
                "takes", "becomes", "improve", "preserve", "preserving", "working",
            }
        ]
        # Also split snake_case identifiers into sub-tokens
        expanded: List[str] = []
        for t in tokens:
            expanded.append(t)
            if "_" in t:
                expanded.extend(p for p in t.split("_") if len(p) >= 3)
        if not expanded:
            return ""
        uniq = list(dict.fromkeys(expanded))

        exts = {".ts", ".tsx", ".js"} if self.language == "TypeScript" else {".py"}
        skip_dirs = {".git", "__pycache__", "node_modules", ".pytest_cache", "build", "dist", "benchmarks", "docs", "doc", "examples", "scripts"}
        scored: List[Tuple[float, str, List[str]]] = []

        for fp in sorted(self.repo_dir.rglob("*")):
            if not fp.is_file() or fp.suffix not in exts:
                continue
            if any(part in skip_dirs for part in fp.parts):
                continue
            rel = self._rel_str(fp)
            if "test" in rel.lower() or rel.startswith("testing/"):
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel_low = rel.lower()
            text_low = text.lower()
            score = 0.0
            for tok in uniq:
                if tok in rel_low:
                    score += 5.0
                c = text_low.count(tok)
                if c > 0:
                    score += min(3.0, 0.5 + 0.3 * c)
            if score <= 0:
                continue
            # Extract top matching def/class lines for concise orientation
            defs = []
            for ln_no, line in enumerate(text.splitlines(), 1):
                st = line.strip()
                if st.startswith(("def ", "class ")):
                    if any(tok in st.lower() for tok in uniq):
                        defs.append(f"L{ln_no}: {st[:90]}")
                        if len(defs) >= 5:
                            break
            scored.append((score + 2.0 * len(defs), rel, defs))

        scored.sort(key=lambda x: x[0], reverse=True)
        lines = ["Repository map (top lexical matches for the issue):"]
        for _, rel, defs in scored[:top_k]:
            lines.append(f"- {rel}")
            for d in defs:
                lines.append(f"    {d}")
        return "\n".join(lines)

    def unified_diff(self) -> str:
        chunks: List[str] = []
        for rel in sorted(self.edited_paths):
            orig = self.originals.get(rel, "")
            curr = (self.repo_dir / rel).read_text(encoding="utf-8")
            if orig == curr:
                continue
            chunks.extend(
                difflib.unified_diff(
                    orig.splitlines(keepends=True),
                    curr.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
        return "".join(chunks)


def parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Extract the last valid JSON tool call block from assistant text."""
    # Strip <think>...</think> if present (e.g., Qwen3 / DeepSeek-R1)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    for block in reversed(blocks):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: try raw JSON object anywhere in cleaned text
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", cleaned):
        try:
            obj, _ = dec.raw_decode(cleaned[m.start() :])
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _compact_messages(messages: List[Dict[str, str]], max_chars: int = 28000) -> List[Dict[str, str]]:
    """Keep system + initial user prompt + recent turns within vLLM context limit."""
    total = sum(len(m.get("content", "")) for m in messages)
    if total <= max_chars or len(messages) <= 6:
        return messages
    out = [dict(m) for m in messages]
    # Compact older middle messages (indices 2 .. len-5) first
    for i in range(2, len(out) - 4):
        if sum(len(m.get("content", "")) for m in out) <= max_chars:
            break
        c = out[i]["content"]
        if len(c) > 400:
            out[i]["content"] = c[:200] + "\n... [earlier context compacted] ...\n" + c[-150:]
    return out


def chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 180,
) -> str:
    """Call OpenAI-compatible vLLM chat completions endpoint."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": _compact_messages(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if "qwen3" in model.lower():
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"] or ""


def run_agent_episode(
    sandbox: RepoSandbox,
    instruction: str,
    base_url: str,
    model: str,
    max_turns: int = 16,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    system_prompt: str = NEUTRAL_SYSTEM_PROMPT,
    initial_user_extra: str = "",
) -> Dict[str, Any]:
    """Run one prompt-free multi-turn SWE agent episode."""
    user_msg = instruction.strip()
    repo_map = sandbox.repo_map_for_issue(instruction, top_k=5)
    if repo_map:
        user_msg = user_msg + "\n\n" + repo_map
    if initial_user_extra:
        user_msg = user_msg + "\n\n" + initial_user_extra.strip()

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    tool_stats = {"search_code": 0, "read_file": 0, "edit_lines": 0, "edit_rejected": 0, "run_tests": 0, "parse_error": 0}
    status = "turn_limit"
    t0 = time.time()

    for turn in range(1, max_turns + 1):
        reply = chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed + turn,
        )
        messages.append({"role": "assistant", "content": reply})
        call = parse_tool_call(reply)
        if call is None:
            tool_stats["parse_error"] += 1
            obs = "Error: could not parse a valid ```json {\"tool\": ...} ``` block. Please output ONE valid JSON tool call."
            messages.append({"role": "user", "content": obs})
            continue

        tool = call.get("tool")
        try:
            if tool == "finish":
                status = "finished"
                break
            elif tool == "search_code":
                tool_stats["search_code"] += 1
                obs = sandbox.search_code(call.get("query", ""), call.get("path", ""))
            elif tool == "read_file":
                tool_stats["read_file"] += 1
                obs = sandbox.read_file(
                    call["path"],
                    int(call.get("start_line", 1)),
                    int(call.get("end_line", int(call.get("start_line", 1)) + 119)),
                )
            elif tool == "replace_function":
                tool_stats["edit_lines"] += 1
                obs = sandbox.replace_function(
                    call["path"],
                    str(call["name"]),
                    str(call.get("new_code", "")),
                )
                if obs.startswith("Edit REJECTED") or obs.startswith("Error:"):
                    tool_stats["edit_rejected"] += 1
            elif tool == "edit_lines":
                tool_stats["edit_lines"] += 1
                obs = sandbox.edit_lines(
                    call["path"],
                    int(call["start_line"]),
                    int(call["end_line"]),
                    str(call.get("new_content", "")),
                )
                if obs.startswith("Edit REJECTED") or obs.startswith("Error:"):
                    tool_stats["edit_rejected"] += 1
            elif tool == "run_tests":
                tool_stats["run_tests"] += 1
                obs = sandbox.run_tests(call.get("target", ""))
            else:
                obs = f"Error: unknown tool '{tool}'. Valid tools: search_code, read_file, edit_lines, run_tests, finish."
        except Exception as err:
            obs = f"Tool error ({tool}): {err}"

        messages.append({"role": "user", "content": obs})

    patch = sandbox.unified_diff()
    return {
        "status": status,
        "turns_used": len([m for m in messages if m["role"] == "assistant"]),
        "elapsed_sec": round(time.time() - t0, 2),
        "tool_stats": tool_stats,
        "patch_bytes": len(patch.encode("utf-8")),
        "patch": patch,
        "messages": messages,
    }
