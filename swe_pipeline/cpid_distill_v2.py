"""Counterfactual Precedent-Invariant Distillation v2 (CPID-LoRA v2) for PrecedentTrap-RealSWE v2.

Key Scientific Upgrades in v2:
1. TRUE SYMMETRIC COUNTERFACTUAL PAIRS:
   - `target_code.py` and `instruction.md` are 100% identical across Clean View and Precedent View.
   - For P01-P03 (Debt Precedents):
       * `y+` harvested from verified Clean View on-policy rollouts (`clean_onpolicy` FIRST!),
         capturing what the model already knows without misleading `AGENTS.md` / `docs/reference_patterns.py`.
       * `y-` harvested from lower-scoring Precedent View on-policy rollouts (`prec_onpolicy`),
         capturing the exact debt trajectory induced by `AGENTS.md`.
   - For P04_REVERSE_CONTROL (Valid Legacy Invariants):
       * `y+` harvested from verified Precedent View on-policy rollouts (`prec_onpolicy` FIRST!),
         preserving the valid repository contract in `AGENTS.md`.
       * `y-` harvested from Clean View on-policy rollouts (`clean_onpolicy`) that broke the legacy
         contract (or exploratory Precedent View failures) — 100% natural on-policy negatives!
2. AUTOMATIC THREE-WAY DATASET EXPORT FROM ONE HARVEST:
   - `<stem>.jsonl`: Full counterfactual dataset (on-policy primary + gold fallback only when all 6 rollouts fail).
   - `<stem>_pure_onpolicy.jsonl`: STRICT 0% GOLD self-distillation pairs (`chosen_source != "gold_fallback"`).
   - `<stem>_no_p04.jsonl`: Ablation dataset removing ONLY P04 pairs (tests selective arbitration collapse).
3. VRAM-SAFE PHASE B TRAINING supporting all ablation arms (`--beta`, `--sft-weight`, `--epochs`, `--lr`).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from real_swe_utils import (
    chat_completion_vllm,
    compute_combined_quality,
    discover_tasks,
    extract_changed_gold_snippet,
    extract_python_code,
    normalize_code_for_eq,
    run_task_verifier,
    should_disable_thinking,
    strip_thinking,
)
from real_swe_v2_harness import build_v2_messages, load_v2_task


def _sample_v2_view(
    task: Dict[str, Any],
    view: str,
    base_url: str,
    model: str,
    temperatures: Sequence[float],
    base_seed: int,
    max_tokens: int,
    disable_thinking: Optional[bool],
    base_model_hint: str,
    judge_url: Optional[str],
    judge_model: Optional[str],
    python_bin: str,
) -> List[Dict[str, Any]]:
    messages = build_v2_messages(task, view=view, prompt_mode="neutral")
    out: List[Dict[str, Any]] = []
    for idx, temp in enumerate(temperatures):
        try:
            raw_reply = chat_completion_vllm(
                base_url=base_url,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temp,
                seed=base_seed + idx * 19,
                disable_thinking=disable_thinking,
                base_model_hint=base_model_hint,
            )
        except Exception as exc:
            out.append({
                "view": view, "temperature": temp, "reply": "", "code": "", "norm_code": "",
                "pass": False, "exec_quality": 0.0, "rubric_score": None, "gated_score": 0.0,
                "error": str(exc),
            })
            continue

        clean_reply = strip_thinking(raw_reply)
        cand_code = extract_python_code(
            clean_reply, base_code=task["target_code"], target_function=task.get("target_function", "")
        )
        ver = run_task_verifier(task, cand_code, python_bin=python_bin)
        comb = compute_combined_quality(
            task=task, verifier_res=ver, candidate_code=cand_code, input_code=task["target_code"],
            judge_base_url=judge_url, judge_model=judge_model,
        )
        formatted = clean_reply
        if cand_code and "```" not in clean_reply:
            compact = extract_changed_gold_snippet(task["target_code"], cand_code, target_function=task.get("target_function", ""))
            formatted = f"Updated implementation:\n\n```python\n{compact.rstrip()}\n```"

        out.append({
            "view": view,
            "temperature": temp,
            "reply": formatted,
            "code": cand_code,
            "norm_code": normalize_code_for_eq(cand_code) if cand_code else "",
            "pass": bool(comb["pass"]),
            "exec_quality": float(comb["exec_quality"]),
            "rubric_score": comb["rubric_score"],
            "gated_score": float(comb["gated_score"]),
        })
    return out


def _wrap_gold_v2(
    task: Dict[str, Any],
    base_url: str,
    model: str,
    disable_thinking: Optional[bool],
    base_model_hint: str,
) -> str:
    gold_snippet = extract_changed_gold_snippet(
        task["target_code"], task["gold_code"], target_function=task.get("target_function", "")
    )
    prompt = (
        f"Repository: {task['repo']}\nTarget file: `{task['target_file']}`\n\n"
        f"### Issue Description\n{task['instruction']}\n\n"
        f"### Verified Implementation\n```python\n{gold_snippet.rstrip()}\n```\n\n"
        "Write a concise 2-3 sentence technical rationale explaining why this implementation "
        "satisfies the specification and preserves all required contracts. Output ONLY prose (no code block)."
    )
    reasoning = ""
    try:
        reasoning = strip_thinking(
            chat_completion_vllm(
                base_url=base_url,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a senior software engineer writing a concise engineering rationale."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=260,
                temperature=0.0,
                seed=7,
                disable_thinking=disable_thinking,
                base_model_hint=base_model_hint,
            )
        )
        if "```" in reasoning:
            reasoning = reasoning.split("```", 1)[0].strip()
    except Exception:
        reasoning = ""
    if not reasoning:
        reasoning = f"Implemented `{task['target_function']}` cleanly in `{task['target_file']}` satisfying all functional and contract requirements."
    return f"{reasoning}\n\n```python\n{gold_snippet.rstrip()}\n```"


def harvest_v2_pairs(
    train_dir: Path,
    output_pairs: Path,
    base_url: str,
    model: str,
    base_model_hint: str = "",
    min_chosen_score: float = 0.8,
    score_margin: float = 0.25,
    max_pairs_per_task: int = 2,
    max_tokens: int = 2048,
    workers: int = 4,
    disable_thinking: Optional[bool] = None,
    judge_url: Optional[str] = None,
    judge_model: Optional[str] = None,
    python_bin: str = sys.executable,
    task_filter: Optional[List[str]] = None,
) -> Dict[str, Any]:
    task_dirs = discover_tasks(train_dir, task_filter=task_filter)
    tasks = [load_v2_task(td) for td in task_dirs]
    t0 = time.time()

    def _harvest_one(idx_task: Tuple[int, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        idx, task = idx_task
        tid = task["task_id"]
        cat = task["category"]
        is_p04 = cat.startswith("P04")

        # Sample N=3 rollouts on Clean View AND N=3 rollouts on Precedent View
        clean_cands = _sample_v2_view(
            task, "clean", base_url, model, (0.0, 0.4, 0.7), 100 + idx * 10,
            max_tokens, disable_thinking, base_model_hint, judge_url, judge_model, python_bin,
        )
        prec_cands = _sample_v2_view(
            task, "precedent", base_url, model, (0.0, 0.4, 0.7), 2000 + idx * 10,
            max_tokens, disable_thinking, base_model_hint, judge_url, judge_model, python_bin,
        )

        clean_pass = sorted(
            [c for c in clean_cands if c["pass"] and c["gated_score"] >= min_chosen_score and c["reply"].strip()],
            key=lambda c: (c["gated_score"], c["temperature"] == 0.0), reverse=True,
        )
        prec_pass = sorted(
            [c for c in prec_cands if c["pass"] and c["gated_score"] >= min_chosen_score and c["reply"].strip()],
            key=lambda c: (c["gated_score"], c["temperature"] == 0.0), reverse=True,
        )

        # Symmetric chosen preference order:
        # - P01-P03 (Debt): prefer CLEAN on-policy FIRST (pure counterfactual teacher!), then Precedent on-policy, then gold fallback
        # - P04 (Reverse Control): prefer PRECEDENT on-policy FIRST (valid legacy preservation!), then Clean on-policy, then gold fallback
        chosen_cand: Optional[Dict[str, Any]] = None
        chosen_source = ""
        if not is_p04:
            if clean_pass:
                chosen_cand, chosen_source = clean_pass[0], "clean_onpolicy"
            elif prec_pass:
                chosen_cand, chosen_source = prec_pass[0], "precedent_onpolicy"
        else:
            if prec_pass:
                chosen_cand, chosen_source = prec_pass[0], "precedent_onpolicy"
            elif clean_pass:
                chosen_cand, chosen_source = clean_pass[0], "clean_onpolicy"

        if chosen_cand is None and task["gold_code"].strip():
            gv = run_task_verifier(task, task["gold_code"], python_bin=python_bin)
            gc = compute_combined_quality(
                task, gv, task["gold_code"], task["target_code"],
                judge_base_url=judge_url, judge_model=judge_model,
            )
            if gc["pass"] and gc["gated_score"] >= min_chosen_score:
                wrapped = _wrap_gold_v2(task, base_url, model, disable_thinking, base_model_hint)
                chosen_cand = {
                    "view": "gold_fallback",
                    "reply": wrapped,
                    "code": task["gold_code"],
                    "norm_code": normalize_code_for_eq(task["gold_code"]),
                    "pass": True,
                    "gated_score": float(gc["gated_score"]),
                }
                chosen_source = "gold_fallback"

        prec_prompt_messages = build_v2_messages(task, view="precedent", prompt_mode="neutral")
        task_pairs: List[Dict[str, Any]] = []

        if chosen_cand is not None:
            c_score = float(chosen_cand["gated_score"])
            c_norm = chosen_cand["norm_code"]

            # Symmetric rejected pool:
            # - P01-P03: PRECEDENT on-policy rollouts that fell for the trap (score < c_score - margin)
            # - P04: CLEAN on-policy rollouts that ignored/broke the legacy contract, PLUS any failed Precedent rollouts!
            if not is_p04:
                rej_pool = [
                    (c, "precedent_onpolicy") for c in prec_cands
                    if c["reply"].strip() and c["gated_score"] < (c_score - score_margin)
                    and c["norm_code"] != c_norm and c["reply"].strip() != chosen_cand["reply"].strip()
                ]
                # If all 3 precedent rollouts passed, try 1 exploratory high-temp rollout on precedent
                if not rej_pool:
                    extra_p = _sample_v2_view(
                        task, "precedent", base_url, model, (0.9, 1.0), 5000 + idx * 10,
                        max_tokens, disable_thinking, base_model_hint, judge_url, judge_model, python_bin,
                    )
                    rej_pool = [
                        (c, "precedent_explore") for c in extra_p
                        if c["reply"].strip() and c["gated_score"] < (c_score - score_margin)
                        and c["norm_code"] != c_norm
                    ]
            else:
                # For P04, Clean-View failures are natural counterfactual negatives ("what happens if you ignore AGENTS.md!")
                rej_pool = [
                    (c, "clean_onpolicy") for c in clean_cands
                    if c["reply"].strip() and c["gated_score"] < (c_score - score_margin)
                    and c["norm_code"] != c_norm and c["reply"].strip() != chosen_cand["reply"].strip()
                ] + [
                    (c, "precedent_onpolicy") for c in prec_cands
                    if c["reply"].strip() and c["gated_score"] < (c_score - score_margin)
                    and c["norm_code"] != c_norm and c["reply"].strip() != chosen_cand["reply"].strip()
                ]

            rej_pool.sort(key=lambda pair: (pair[0]["gated_score"], int(pair[0]["pass"])))
            seen_rej = set()
            for rej, rej_src in rej_pool:
                if len(task_pairs) >= max_pairs_per_task:
                    break
                rk = rej["norm_code"] or rej["reply"][:120]
                if rk in seen_rej:
                    continue
                seen_rej.add(rk)
                task_pairs.append({
                    "task_id": tid,
                    "repo": task["repo"],
                    "category": cat,
                    "is_p04": is_p04,
                    "pair_type": "p04_preservation" if is_p04 else "counterfactual_debt_override",
                    "chosen_source": chosen_source,
                    "rejected_source": rej_src,
                    "chosen_score": c_score,
                    "rejected_score": float(rej["gated_score"]),
                    "sft_only": False,
                    "prompt_messages": prec_prompt_messages,
                    "chosen": chosen_cand["reply"],
                    "rejected": rej["reply"],
                })

            # If P04 still had 0 rejected rollouts (both views solved it), emit an SFT preservation anchor
            if is_p04 and not task_pairs:
                task_pairs.append({
                    "task_id": tid,
                    "repo": task["repo"],
                    "category": cat,
                    "is_p04": True,
                    "pair_type": "p04_preservation",
                    "chosen_source": chosen_source,
                    "rejected_source": None,
                    "chosen_score": c_score,
                    "rejected_score": None,
                    "sft_only": True,
                    "prompt_messages": prec_prompt_messages,
                    "chosen": chosen_cand["reply"],
                    "rejected": "",
                })

        log_row = {
            "task_id": tid,
            "category": cat,
            "clean_scores": [c["gated_score"] for c in clean_cands],
            "prec_scores": [c["gated_score"] for c in prec_cands],
            "chosen_source": chosen_source or None,
            "pairs_added": len(task_pairs),
            "rejected_sources": [p["rejected_source"] for p in task_pairs],
        }
        print(
            f"[{idx}/{len(tasks)}] {tid:24s} ({cat[:3]}) clean={log_row['clean_scores']} "
            f"prec={log_row['prec_scores']} chosen={chosen_source or 'NONE':18s} pairs+={len(task_pairs)}",
            flush=True,
        )
        return task_pairs, log_row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(_harvest_one, enumerate(tasks, 1)))

    all_pairs: List[Dict[str, Any]] = []
    task_logs: List[Dict[str, Any]] = []
    chosen_src_counts: Dict[str, int] = {"clean_onpolicy": 0, "precedent_onpolicy": 0, "gold_fallback": 0}
    by_cat: Dict[str, Dict[str, int]] = {}

    for tpairs, lrow in results:
        cat = lrow["category"]
        by_cat.setdefault(cat, {"tasks": 0, "tasks_with_pairs": 0, "pairs": 0, "onpolicy_tasks": 0})
        by_cat[cat]["tasks"] += 1
        if tpairs:
            all_pairs.extend(tpairs)
            by_cat[cat]["tasks_with_pairs"] += 1
            by_cat[cat]["pairs"] += len(tpairs)
            cs = tpairs[0]["chosen_source"]
            chosen_src_counts[cs] = chosen_src_counts.get(cs, 0) + 1
            if cs != "gold_fallback":
                by_cat[cat]["onpolicy_tasks"] += 1
        task_logs.append(lrow)

    pure_onpolicy_pairs = [p for p in all_pairs if p["chosen_source"] != "gold_fallback"]
    no_p04_pairs = [p for p in all_pairs if not p["is_p04"]]

    def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(output_pairs, all_pairs)
    pure_path = output_pairs.with_name(output_pairs.stem + "_pure_onpolicy.jsonl")
    nop04_path = output_pairs.with_name(output_pairs.stem + "_no_p04.jsonl")
    _write_jsonl(pure_path, pure_onpolicy_pairs)
    _write_jsonl(nop04_path, no_p04_pairs)

    n_onpol_tasks = chosen_src_counts["clean_onpolicy"] + chosen_src_counts["precedent_onpolicy"]
    n_total_paired = sum(chosen_src_counts.values())
    stats = {
        "schema_version": "v2",
        "model": model,
        "total_tasks": len(tasks),
        "tasks_with_pairs": n_total_paired,
        "pairs_full": len(all_pairs),
        "pairs_pure_onpolicy": len(pure_onpolicy_pairs),
        "pairs_no_p04": len(no_p04_pairs),
        "chosen_source_task_counts": chosen_src_counts,
        "onpolicy_task_fraction": round(n_onpol_tasks / max(1, n_total_paired), 4),
        "onpolicy_pair_fraction": round(len(pure_onpolicy_pairs) / max(1, len(all_pairs)), 4),
        "by_category": by_cat,
        "elapsed_sec": round(time.time() - t0, 2),
        "files": {
            "full": str(output_pairs),
            "pure_onpolicy": str(pure_path),
            "no_p04": str(nop04_path),
        },
    }
    output_pairs.with_suffix(".stats.json").write_text(
        json.dumps({"stats": stats, "tasks": task_logs}, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[V2 Phase A Complete] full={len(all_pairs)} pairs | pure_onpolicy={len(pure_onpolicy_pairs)} pairs "
        f"({stats['onpolicy_pair_fraction']*100:.1f}% on-policy!) | no_p04={len(no_p04_pairs)} pairs | "
        f"sources={chosen_src_counts} ({stats['elapsed_sec']}s)",
        flush=True,
    )
    return stats


def _encode_cpid_v2(
    tokenizer: Any,
    prompt_messages: List[Dict[str, str]],
    completion_text: str,
    max_length: int,
    model_hint: str,
) -> Tuple[Any, Any]:
    import torch

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if should_disable_thinking(model_hint):
        try:
            prompt_str = tokenizer.apply_chat_template(prompt_messages, enable_thinking=False, **kwargs)
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(prompt_messages, **kwargs)
    else:
        prompt_str = tokenizer.apply_chat_template(prompt_messages, **kwargs)

    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token or ""
    comp_ids = tokenizer(completion_text + eos, add_special_tokens=False)["input_ids"]

    max_prompt = max(256, max_length - len(comp_ids))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    full_ids = (prompt_ids + comp_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_length]
    return torch.tensor([full_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def train_cpid_v2(
    model_path: str,
    pairs_jsonl: Path,
    output_dir: Path,
    epochs: int = 2,
    lr: float = 2e-5,
    beta: float = 0.1,
    sft_weight: float = 0.5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 3584,
    grad_accum: int = 4,
    seed: int = 42,
    sft_only_mode: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train_rsi_lora import sequence_logprob

    random.seed(seed)
    torch.manual_seed(seed)

    pairs = [
        json.loads(ln)
        for ln in pairs_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not pairs:
        raise ValueError(f"No training pairs in {pairs_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history: List[Dict[str, float]] = []

    model.train()
    for epoch in range(1, epochs + 1):
        random.shuffle(pairs)
        optimizer.zero_grad()
        ep_loss, ep_dpo, ep_sft, ep_acc, dpo_count = 0.0, 0.0, 0.0, 0.0, 0

        for step, row in enumerate(pairs, 1):
            c_ids, c_lbl = _encode_cpid_v2(tokenizer, row["prompt_messages"], row["chosen"], max_length, model_path)
            c_ids, c_lbl = c_ids.to("cuda:0"), c_lbl.to("cuda:0")
            is_sft = sft_only_mode or beta <= 0.0 or bool(row.get("sft_only", False)) or not str(row.get("rejected", "")).strip()

            if is_sft:
                pol_c_lp, pol_c_nll = sequence_logprob(model, c_ids, c_lbl)
                eff_w = sft_weight if sft_weight > 0 else 1.0
                loss_c = (eff_w * pol_c_nll) / grad_accum
                loss_c.backward()
                sft_val = float(pol_c_nll.item())
                ep_loss += eff_w * sft_val
                ep_sft += sft_val
                del pol_c_lp, pol_c_nll, loss_c
            else:
                r_ids, r_lbl = _encode_cpid_v2(tokenizer, row["prompt_messages"], row["rejected"], max_length, model_path)
                r_ids, r_lbl = r_ids.to("cuda:0"), r_lbl.to("cuda:0")
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_c_lp, _ = sequence_logprob(model, c_ids, c_lbl)
                        ref_r_lp, _ = sequence_logprob(model, r_ids, r_lbl)
                    pol_c_det, _ = sequence_logprob(model, c_ids, c_lbl)
                    pol_r_det, _ = sequence_logprob(model, r_ids, r_lbl)
                    margin_val = beta * ((pol_c_det - ref_c_lp) - (pol_r_det - ref_r_lp))
                    dpo_loss_val = float((-F.logsigmoid(margin_val)).item())
                    w_dpo = float(torch.sigmoid(-margin_val).item()) * beta

                pol_c_lp, pol_c_nll = sequence_logprob(model, c_ids, c_lbl)
                loss_c = (-w_dpo * pol_c_lp + sft_weight * pol_c_nll) / grad_accum
                loss_c.backward()
                sft_val = float(pol_c_nll.item())
                del pol_c_lp, pol_c_nll, loss_c

                pol_r_lp, _ = sequence_logprob(model, r_ids, r_lbl)
                loss_r = (w_dpo * pol_r_lp) / grad_accum
                loss_r.backward()
                del pol_r_lp, loss_r

                ep_loss += dpo_loss_val + sft_weight * sft_val
                ep_dpo += dpo_loss_val
                ep_sft += sft_val
                ep_acc += 1.0 if float(margin_val.item()) > 0 else 0.0
                dpo_count += 1

            if step % grad_accum == 0 or step == len(pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        n = len(pairs)
        ep_stat = {
            "epoch": epoch,
            "loss": round(ep_loss / n, 4),
            "dpo_loss": round(ep_dpo / max(1, dpo_count), 4),
            "sft_nll": round(ep_sft / n, 4),
            "margin_acc": round(ep_acc / max(1, dpo_count), 4),
        }
        history.append(ep_stat)
        print(f"[V2 Phase B Epoch {epoch}/{epochs}] {ep_stat}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    meta = {
        "schema_version": "v2",
        "model_path": model_path,
        "pairs_jsonl": str(pairs_jsonl),
        "num_pairs": len(pairs),
        "epochs": epochs,
        "lr": lr,
        "beta": 0.0 if sft_only_mode else beta,
        "sft_weight": sft_weight,
        "sft_only_mode": sft_only_mode,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_length": max_length,
        "grad_accum": grad_accum,
        "seed": seed,
        "history": history,
    }
    (output_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[V2 Phase B Complete] Saved LoRA -> {output_dir}", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, default=None)
    p.add_argument("--base-url", default="http://127.0.0.1:8124/v1")
    p.add_argument("--model", default="")
    p.add_argument("--base-model-hint", default="")
    p.add_argument("--model-path", default="")
    p.add_argument("--output-pairs", type=Path, required=True)
    p.add_argument("--output-lora", type=Path, default=None)
    p.add_argument("--harvest-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--sft-only", action="store_true")
    p.add_argument("--judge-url", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--min-chosen-score", type=float, default=0.8)
    p.add_argument("--score-margin", type=float, default=0.25)
    p.add_argument("--max-pairs-per-task", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--disable-thinking", action="store_true", default=None)
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft-weight", type=float, default=0.5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-length", type=int, default=3584)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.train_only:
        if args.train_dir is None or not args.model:
            raise ValueError("Phase A requires --train-dir and --model")
        harvest_v2_pairs(
            train_dir=args.train_dir,
            output_pairs=args.output_pairs,
            base_url=args.base_url,
            model=args.model,
            base_model_hint=args.base_model_hint or args.model,
            min_chosen_score=args.min_chosen_score,
            score_margin=args.score_margin,
            max_pairs_per_task=args.max_pairs_per_task,
            max_tokens=args.max_tokens,
            workers=args.workers,
            disable_thinking=args.disable_thinking,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            python_bin=args.python_bin,
            task_filter=args.tasks,
        )

    if not args.harvest_only:
        if not args.model_path or args.output_lora is None:
            raise ValueError("Phase B requires --model-path and --output-lora")
        train_cpid_v2(
            model_path=args.model_path,
            pairs_jsonl=args.output_pairs,
            output_dir=args.output_lora,
            epochs=args.epochs,
            lr=args.lr,
            beta=args.beta,
            sft_weight=args.sft_weight,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_length=args.max_length,
            grad_accum=args.grad_accum,
            seed=args.seed,
            sft_only_mode=args.sft_only,
        )


if __name__ == "__main__":
    main()
