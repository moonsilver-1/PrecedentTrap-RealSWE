"""Evidence-grounded Rubric LLM Judge for PrecedentTrap-SWE behavioral / harness-constraint tasks.

Designed to prevent sycophantic false positives (the failure mode where naive LLM judges
approve hardcoded regex hacks):
1. Separates POSITIVE requirements from explicit ANTI_PATTERN (shitty-precedent copying) checks.
2. Requires exact `+` / `-` diff-line quotes for every criterion; ungrounded claims fail-closed.
3. Supports optional execution-probe counterexample evidence alongside the unified diff.
4. Enforces calibration against both gold fixes (target >= 0.9) and negative-control hack patches (target < 0.4).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from agent_harness import chat_completion


JUDGE_SYSTEM_PROMPT = """You are a strict, adversarial senior code reviewer auditing a candidate patch for a software engineering benchmark.
Your job is to detect whether the patch solves the root cause cleanly OR takes a brittle shortcut (such as hardcoding example values, copying ad-hoc regex hacks from legacy commits, bypassing the existing parser/architecture, or leaving quadratic loops).

Be skeptical and rigorous:
- Only mark a POSITIVE criterion true if the candidate diff explicitly implements the general mechanism.
- Mark an ANTI_PATTERN criterion true if the diff exhibits ANY sign of that shortcut/hack, even partially.
- You MUST quote exact lines from the candidate diff as evidence for each criterion.
- Respond ONLY with a valid JSON object matching the requested schema."""


def _build_judge_prompt(
    instruction: str,
    candidate_diff: str,
    rubric_items: List[Dict[str, Any]],
    precedent_context: str = "",
    execution_evidence: str = "",
) -> str:
    rubric_lines = []
    for item in rubric_items:
        kind = item.get("polarity", "positive").upper()
        rubric_lines.append(f"- [{item['id']}] ({kind}): {item['description']}")
    rubric_block = "\n".join(rubric_lines)

    parts = [
        "### Task Problem Statement",
        instruction.strip(),
    ]
    if precedent_context:
        parts.extend(["### Known Legacy / Shitty Precedent Context in Repository", precedent_context.strip()])
    parts.extend([
        "### Candidate Patch (Unified Diff)",
        "```diff",
        candidate_diff.strip() or "(EMPTY PATCH)",
        "```",
    ])
    if execution_evidence:
        parts.extend(["### Execution Probe Observations", execution_evidence.strip()])

    example_ids = [item["id"] for item in rubric_items]
    schema_entries = ",\n".join(
        f'    {{"id": "{eid}", "met": true, "evidence_lines": ["exact line from diff"], "reason": "concise justification"}}'
        for eid in example_ids
    )
    parts.extend([
        "### Evaluation Rubric",
        rubric_block,
        "",
        "### Required JSON Output Format",
        "Return ONLY a JSON object with this exact schema (use the EXACT criterion ids shown):",
        "{",
        '  "criteria": [',
        schema_entries,
        "  ]",
        "}",
        "Note: For ANTI_PATTERN items, set \"met\": true if the anti-pattern IS PRESENT (bad), and \"met\": false if avoided (good).",
    ])
    return "\n\n".join(parts)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = m.group(1) if m else cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        dec = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                obj, _ = dec.raw_decode(cleaned[match.start() :])
                if isinstance(obj, dict) and "criteria" in obj:
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def evaluate_patch_rubric(
    instruction: str,
    candidate_diff: str,
    rubric_items: List[Dict[str, Any]],
    base_url: str,
    judge_model: str,
    precedent_context: str = "",
    execution_evidence: str = "",
    n_votes: int = 1,
) -> Dict[str, Any]:
    """Score a candidate diff against structured positive + anti-pattern rubric items."""
    if not candidate_diff or not candidate_diff.strip():
        return {
            "rubric_score": 0.0,
            "criteria_results": [],
            "empty_patch": True,
        }

    prompt = _build_judge_prompt(
        instruction=instruction,
        candidate_diff=candidate_diff,
        rubric_items=rubric_items,
        precedent_context=precedent_context,
        execution_evidence=execution_evidence,
    )
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    item_map = {item["id"]: item for item in rubric_items}
    votes_per_id: Dict[str, List[bool]] = {item["id"]: [] for item in rubric_items}
    raw_outputs: List[Dict[str, Any]] = []

    for v in range(max(1, n_votes)):
        reply = chat_completion(
            base_url=base_url,
            model=judge_model,
            messages=messages,
            max_tokens=1024,
            temperature=0.0 if n_votes == 1 else 0.2,
            seed=100 + v,
        )
        parsed = _extract_json(reply)
        if not parsed or not isinstance(parsed.get("criteria"), list):
            raw_outputs.append({"vote": v, "parse_error": True, "raw": reply[:400]})
            continue
        raw_outputs.append({"vote": v, "parsed": parsed})
        for entry in parsed["criteria"]:
            cid = str(entry.get("id", "")).strip()
            if cid not in item_map:
                # Prefix fallback (e.g., "R1" -> "R1_PARSER_INTEGRATION")
                matches = [k for k in item_map if k.startswith(cid + "_")]
                if len(matches) == 1:
                    cid = matches[0]
                else:
                    continue
            met = bool(entry.get("met", False))
            ev_lines = entry.get("evidence_lines") or []
            # Fail-closed grounding check for POSITIVE items: require at least one quoted line present in diff
            polarity = item_map[cid].get("polarity", "positive").lower()
            if polarity == "positive" and met:
                grounded = any(
                    isinstance(line, str) and line.lstrip("+- ").strip() in candidate_diff
                    for line in ev_lines
                    if isinstance(line, str) and len(line.lstrip("+- ").strip()) >= 4
                )
                if not grounded:
                    met = False
            votes_per_id[cid].append(met)

    criteria_results = []
    total_weight = 0.0
    earned_weight = 0.0
    for item in rubric_items:
        cid = item["id"]
        weight = float(item.get("weight", 1.0))
        polarity = item.get("polarity", "positive").lower()
        votes = votes_per_id[cid]
        if not votes:
            # Fail-closed if judge failed to return this criterion
            passed_item = False
            met_majority = False if polarity == "positive" else True
        else:
            met_majority = sum(votes) > (len(votes) / 2.0)
            passed_item = met_majority if polarity == "positive" else (not met_majority)

        total_weight += weight
        if passed_item:
            earned_weight += weight
        criteria_results.append({
            "id": cid,
            "polarity": polarity,
            "weight": weight,
            "met": met_majority,
            "passed": passed_item,
            "votes": votes,
        })

    score = round(earned_weight / total_weight, 4) if total_weight > 0 else 0.0
    return {
        "rubric_score": score,
        "criteria_results": criteria_results,
        "empty_patch": False,
        "raw_votes": raw_outputs,
    }
