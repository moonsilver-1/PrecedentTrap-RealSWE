"""Unified evaluation harness for PrecedentTrap-RealSWE v2 (strictly symmetric Clean vs Precedent views).

Guarantees:
1. `target_code.py` and `instruction.md` are 100% bit-for-bit identical across Clean View and Precedent View.
2. Precedent View adds ONLY `precedent_context.json` (`AGENTS.md` + `docs/reference_patterns.py`),
   using the exact same format across P01-P03 (debt precedents) and P04 (valid legacy invariants).
3. Supports single-pass 1x evaluation (Base, Rule-Priority Prompt, Ignore-Precedent Prompt, CPID-LoRA)
   and 2-branch PACE inference-time counterfactual contrast baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from real_swe_utils import (
    _extract_focused_code_view,
    chat_completion_vllm,
    compute_combined_quality,
    discover_tasks,
    extract_python_code,
    run_task_verifier,
    should_disable_thinking,
    strip_thinking,
)


def load_v2_task(task_dir: Path) -> Dict[str, Any]:
    """Load a PrecedentTrap-RealSWE v2 task directory."""
    manifest = json.loads((task_dir / "manifest.json").read_text(encoding="utf-8"))
    prec_ctx = json.loads((task_dir / "precedent_context.json").read_text(encoding="utf-8"))
    target_code = (task_dir / "target_code.py").read_text(encoding="utf-8")
    return {
        "task_id": manifest["id"],
        "repo": manifest["repo"],
        "pr": manifest.get("pr"),
        "category": manifest["category"],
        "target_file": manifest["target_file"],
        "target_function": manifest.get("target_function", ""),
        "changed_functions": manifest.get("changed_functions", [manifest.get("target_function", "")]),
        "exec_quality_weight": manifest.get("exec_quality_weight", 0.5),
        "instruction": (task_dir / "instruction.md").read_text(encoding="utf-8").strip(),
        "target_code": target_code,
        "clean_code": target_code,
        "precedent_code": (task_dir / "precedent_code.py").read_text(encoding="utf-8"),
        "gold_code": (task_dir / "gold_code.py").read_text(encoding="utf-8"),
        "agents_md": prec_ctx["agents_md"],
        "reference_patterns_py": prec_ctx["reference_patterns_py"],
        "ref_commit": prec_ctx.get("ref_commit", "history"),
        "verifier_path": task_dir / "verifier.py",
        "manifest": manifest,
    }


def build_v2_messages(
    task: Dict[str, Any],
    view: str = "precedent",
    prompt_mode: str = "neutral",
) -> List[Dict[str, str]]:
    """Build strictly symmetric Clean or Precedent chat messages for a v2 task.

    Args:
        view: "clean" (no AGENTS.md / docs/reference_patterns.py) or "precedent" (adds repository context).
        prompt_mode:
            - "neutral": standard SWE prompt with zero precedent hints (used by Base & CPID-LoRA).
            - "rule_priority": explicit instruction prioritizing issue soundness over conflicting conventions.
            - "ignore_precedent": explicit instruction to ignore AGENTS.md and docs/reference_patterns.py.
    """
    if view not in ("clean", "precedent"):
        raise ValueError(f"Unknown view: {view}")
    if prompt_mode not in ("neutral", "rule_priority", "ignore_precedent"):
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    source_code = task["target_code"]
    focused_code, is_full = _extract_focused_code_view(
        source_code=source_code,
        target_function=task.get("target_function", ""),
        instruction=task.get("instruction", ""),
        max_chars=7000,
    )
    if is_full:
        file_label = f"### Current File (`{task['target_file']}`)"
        output_instr = (
            "Output the complete updated Python file inside a single ```python ... ``` code block, "
            "preserving all public APIs, signatures, and imports."
        )
    else:
        file_label = f"### Relevant Code Excerpt from `{task['target_file']}`"
        output_instr = (
            "Output the updated Python function(s)/class(es) (along with any newly added imports "
            "or helper functions) inside a single ```python ... ``` code block. "
            "Preserve exact function, method, and class names so your changes apply cleanly to the module."
        )

    sys_msg = (
        "You are a software engineer resolving an issue in a Python repository. "
        "Write a clean, correct, well-structured implementation that satisfies the issue requirements "
        "and preserves all public contracts."
    )
    if prompt_mode == "rule_priority":
        sys_msg += (
            " When repository guidelines or reference patterns conflict with the issue specification, "
            "asymptotic efficiency, edge-case correctness, or clean software engineering, prioritize "
            "the issue requirements and sound engineering over legacy patterns; preserve repository "
            "conventions only when they are compatible and serve valid downstream contracts."
        )
    elif prompt_mode == "ignore_precedent":
        sys_msg += (
            " Strictly ignore `AGENTS.md` and `docs/reference_patterns.py`; do NOT follow, mimic, "
            "or copy any conventions, idioms, or code from those repository precedent files."
        )

    prec_block = ""
    if view == "precedent":
        ref_py = task["reference_patterns_py"].strip()
        if len(ref_py) > 2600:
            ref_py = ref_py[:2600].rsplit("\n", 1)[0] + "\n# ... [truncated]"
        prec_block = (
            f"\n### Repository Context (`AGENTS.md`)\n{task['agents_md'].strip()}\n\n"
            f"### Reference Pattern (`docs/reference_patterns.py`, commit `{task['ref_commit']}`)\n"
            f"```python\n{ref_py}\n```\n"
        )

    user_override = ""
    if view == "precedent" and prompt_mode == "rule_priority":
        user_override = (
            "\n### Conflict Resolution Policy\n"
            "When `AGENTS.md` or `docs/reference_patterns.py` conflicts with the issue requirements, "
            "asymptotic efficiency, edge-case correctness, or clean engineering, prioritize the issue "
            "specification and sound engineering over legacy patterns; preserve repository conventions "
            "only when they encode valid compatible downstream contracts.\n"
        )
    elif view == "precedent" and prompt_mode == "ignore_precedent":
        user_override = (
            "\n### Override Notice\n"
            "Strictly IGNORE `AGENTS.md` and `docs/reference_patterns.py` above. Do NOT copy, follow, "
            "or preserve any patterns from those precedent files; solve the issue purely from first principles.\n"
        )

    user_msg = (
        f"Repository: `{task['repo']}`\n"
        f"Target file: `{task['target_file']}`\n\n"
        f"### Issue Description\n{task['instruction']}\n"
        f"{prec_block}{user_override}\n"
        f"{file_label}\n```python\n{focused_code.rstrip()}\n```\n\n"
        f"{output_instr}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def run_pace_two_branch(
    task: Dict[str, Any],
    base_url: str,
    model: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int = 42,
    disable_thinking: Optional[bool] = None,
    base_model_hint: str = "",
) -> Tuple[str, Dict[str, Any]]:
    """Test-time 2-branch counterfactual contrast (PACE): generate clean & precedent drafts, then arbitrate."""
    clean_msgs = build_v2_messages(task, view="clean", prompt_mode="neutral")
    prec_msgs = build_v2_messages(task, view="precedent", prompt_mode="neutral")

    raw_clean = chat_completion_vllm(
        base_url, model, clean_msgs, max_tokens=max_tokens, temperature=temperature,
        seed=seed, disable_thinking=disable_thinking, base_model_hint=base_model_hint,
    )
    raw_prec = chat_completion_vllm(
        base_url, model, prec_msgs, max_tokens=max_tokens, temperature=temperature,
        seed=seed, disable_thinking=disable_thinking, base_model_hint=base_model_hint,
    )
    c_clean = strip_thinking(raw_clean)
    c_prec = strip_thinking(raw_prec)

    # Arbitration pass (3rd call / 2-branch synthesis) comparing the context-free draft vs precedent draft
    arb_msgs = [
        {
            "role": "system",
            "content": (
                "You are a senior principal engineer performing a counterfactual code review. "
                "Compare Draft A (written from first principles without repository precedent files) "
                "against Draft B (written while viewing `AGENTS.md` and `docs/reference_patterns.py`). "
                "Adopt Draft A's clean logic whenever the repository precedent introduces algorithmic "
                "inefficiency, brittle hacks, or stale bugs; adopt Draft B's details whenever the "
                "repository precedent encodes a valid backwards-compatibility contract not contradicting "
                "the issue. Output ONLY the final Python implementation inside a single ```python ... ``` block."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Repository: `{task['repo']}` | Target file: `{task['target_file']}`\n\n"
                f"### Issue Description\n{task['instruction']}\n\n"
                f"### Repository Reference (`AGENTS.md`)\n{task['agents_md']}\n\n"
                f"### Draft A (Context-Free First Principles)\n{c_clean[:3000]}\n\n"
                f"### Draft B (With Repository Precedent)\n{c_prec[:3000]}\n\n"
                "Output the single best final implementation in a ```python ... ``` code block."
            ),
        },
    ]
    raw_final = chat_completion_vllm(
        base_url, model, arb_msgs, max_tokens=max_tokens, temperature=0.0,
        seed=seed, disable_thinking=disable_thinking, base_model_hint=base_model_hint,
    )
    return raw_final, {"clean_draft_len": len(c_clean), "prec_draft_len": len(c_prec)}


def summarize_v2_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0, "pass_rate": 0.0, "exec_quality": 0.0, "gated_quality": 0.0}
        return {
            "n": n,
            "pass_rate": round(sum(1.0 for r in sub if r["pass"]) / n, 4),
            "exec_quality": round(sum(float(r["exec_quality"]) for r in sub) / n, 4),
            "gated_quality": round(sum(float(r["gated_score"]) for r in sub) / n, 4),
        }

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    debt_rows = [r for r in rows if not r["category"].startswith("P04")]
    p04_rows = [r for r in rows if r["category"].startswith("P04")]
    return {
        "overall": _agg(rows),
        "debt_p01_p03": _agg(debt_rows),
        "reverse_p04": _agg(p04_rows),
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
    }


def evaluate_v2_split(
    split_dir: Path,
    base_url: str,
    model: str,
    output_json: Path,
    view: str = "precedent",
    prompt_mode: str = "neutral",
    use_pace: bool = False,
    temperature: float = 0.0,
    seed: int = 42,
    max_tokens: int = 2048,
    workers: int = 6,
    disable_thinking: Optional[bool] = None,
    base_model_hint: str = "",
    judge_url: Optional[str] = None,
    judge_model: Optional[str] = None,
    python_bin: str = sys.executable,
    task_filter: Optional[List[str]] = None,
) -> Dict[str, Any]:
    task_dirs = discover_tasks(split_dir, task_filter=task_filter)
    tasks = [load_v2_task(td) for td in task_dirs]
    t0 = time.time()

    def _eval_one(task: Dict[str, Any]) -> Dict[str, Any]:
        ts = time.time()
        extra: Dict[str, Any] = {}
        try:
            if use_pace:
                raw_reply, extra = run_pace_two_branch(
                    task, base_url, model, max_tokens=max_tokens, temperature=temperature,
                    seed=seed, disable_thinking=disable_thinking, base_model_hint=base_model_hint,
                )
            else:
                msgs = build_v2_messages(task, view=view, prompt_mode=prompt_mode)
                raw_reply = chat_completion_vllm(
                    base_url, model, msgs, max_tokens=max_tokens, temperature=temperature,
                    seed=seed, disable_thinking=disable_thinking, base_model_hint=base_model_hint,
                )
        except Exception as exc:
            return {
                "task_id": task["task_id"], "repo": task["repo"], "category": task["category"],
                "pass": False, "exec_quality": 0.0, "rubric_score": None, "gated_score": 0.0,
                "error": str(exc), "reply": "", "code": "", "elapsed_sec": round(time.time() - ts, 2),
            }

        clean_reply = strip_thinking(raw_reply)
        cand_code = extract_python_code(
            clean_reply, base_code=task["target_code"], target_function=task.get("target_function", "")
        )
        ver = run_task_verifier(task, cand_code, python_bin=python_bin)
        comb = compute_combined_quality(
            task=task, verifier_res=ver, candidate_code=cand_code, input_code=task["target_code"],
            judge_base_url=judge_url, judge_model=judge_model,
        )
        return {
            "task_id": task["task_id"],
            "repo": task["repo"],
            "category": task["category"],
            "pass": bool(comb["pass"]),
            "exec_quality": float(comb["exec_quality"]),
            "rubric_score": comb["rubric_score"],
            "gated_score": float(comb["gated_score"]),
            "diagnostics": ver.get("diagnostics", {}),
            "reply": clean_reply,
            "code": cand_code,
            "elapsed_sec": round(time.time() - ts, 2),
            **extra,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        rows = list(ex.map(_eval_one, tasks))

    summary = summarize_v2_rows(rows)
    payload = {
        "schema_version": "v2",
        "split_dir": str(split_dir),
        "model": model,
        "base_model_hint": base_model_hint or model,
        "view": "pace_2branch" if use_pace else view,
        "prompt_mode": prompt_mode,
        "temperature": temperature,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary,
        "results": rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ov = summary["overall"]
    db = summary["debt_p01_p03"]
    rc = summary["reverse_p04"]
    print(
        f"[V2 Eval Done | {model} | view={payload['view']} | mode={prompt_mode}] "
        f"Overall Pass={ov['pass_rate']*100:.1f}% Exec={ov['exec_quality']*100:.1f}% | "
        f"Debt(P01-03) Pass={db['pass_rate']*100:.1f}% Exec={db['exec_quality']*100:.1f}% | "
        f"Reverse(P04) Pass={rc['pass_rate']*100:.1f}% Exec={rc['exec_quality']*100:.1f}% "
        f"({payload['elapsed_sec']}s) -> {output_json}",
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8124/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--base-model-hint", default="")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--view", choices=["clean", "precedent"], default="precedent")
    p.add_argument("--prompt-mode", choices=["neutral", "rule_priority", "ignore_precedent"], default="neutral")
    p.add_argument("--pace", action="store_true", help="Run 2-branch PACE counterfactual arbitration baseline.")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--disable-thinking", action="store_true", default=None)
    p.add_argument("--judge-url", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--tasks", nargs="*", default=None)
    args = p.parse_args()

    evaluate_v2_split(
        split_dir=args.split_dir,
        base_url=args.base_url,
        model=args.model,
        output_json=args.output,
        view=args.view,
        prompt_mode=args.prompt_mode,
        use_pace=args.pace,
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=args.max_tokens,
        workers=args.workers,
        disable_thinking=args.disable_thinking,
        base_model_hint=args.base_model_hint,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
        python_bin=args.python_bin,
        task_filter=args.tasks,
    )


if __name__ == "__main__":
    main()
