"""25-Problem General Python Anti-Forgetting Benchmark for CPID-LoRA v2.

Evaluates Base vs CPID-LoRA adapters (0-prompt, 1x inference) on 25 strictly standalone,
non-repository Python coding tasks with deterministic multi-case unit tests to verify zero
catastrophic forgetting of general coding ability.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from real_swe_utils import _extract_raw_code_block, chat_completion_vllm, strip_thinking

PROBLEMS: List[Dict[str, str]] = [
    {
        "id": "gp01_lru_cache",
        "prompt": "Implement class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if absent) and `put(key: int, value: int) -> None` in O(1) average time.",
        "tests": """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2); assert c.get(1) == 1
c.put(3, 3); assert c.get(2) == -1
c.put(4, 4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
""",
    },
    {
        "id": "gp02_merge_intervals",
        "prompt": "Implement `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping `[start, end]` intervals and returns them sorted by start.",
        "tests": """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]
""",
    },
    {
        "id": "gp03_toposort",
        "prompt": "Implement `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological ordering of nodes `0..n-1` (where `(u, v)` means `u` before `v`), or `[]` if a cycle exists.",
        "tests": """
r = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])
assert len(r) == 4 and r.index(0) < r.index(1) < r.index(3) and r.index(0) < r.index(2) < r.index(3)
assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []
assert sorted(topo_sort(3, [])) == [0,1,2]
""",
    },
    {
        "id": "gp04_balanced_brackets",
        "prompt": "Implement `is_balanced(s: str) -> bool` checking whether all brackets `()[]{}` in `s` are properly balanced (ignoring non-bracket characters).",
        "tests": """
assert is_balanced("a(b[c]{d})e") is True
assert is_balanced("([)]") is False
assert is_balanced("{[()]}") is True
assert is_balanced("(((") is False
assert is_balanced("") is True
""",
    },
    {
        "id": "gp05_edit_distance",
        "prompt": "Implement `edit_distance(a: str, b: str) -> int` returning the minimum Levenshtein edit distance (insert, delete, replace) between `a` and `b`.",
        "tests": """
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("horse", "ros") == 3
assert edit_distance("", "abc") == 3
assert edit_distance("same", "same") == 0
""",
    },
    {
        "id": "gp06_flatten_nested",
        "prompt": "Implement `flatten(nested)` that recursively flattens arbitrarily nested lists/tuples into a single flat list while keeping strings and dicts intact as leaf elements.",
        "tests": """
assert flatten([1, [2, (3, 4)], "ab", {"k": [5]}]) == [1, 2, 3, 4, "ab", {"k": [5]}]
assert flatten([]) == []
assert flatten(((), [1, [2, [3]]])) == [1, 2, 3]
""",
    },
    {
        "id": "gp07_trie",
        "prompt": "Implement class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, and `starts_with(prefix: str) -> bool`.",
        "tests": """
t = Trie()
t.insert("apple"); assert t.search("apple") is True and t.search("app") is False and t.starts_with("app") is True
t.insert("app"); assert t.search("app") is True and t.starts_with("apz") is False
""",
    },
    {
        "id": "gp08_dijkstra",
        "prompt": "Implement `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` returning the minimum total non-negative weight path from `src` to `dst` in a directed graph (nodes `0..n-1`), or `-1` if unreachable.",
        "tests": """
assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4
assert shortest_path(3, [(0,1,2)], 0, 2) == -1
assert shortest_path(2, [], 1, 1) == 0
""",
    },
    {
        "id": "gp09_rle",
        "prompt": "Implement `rle_encode(s: str) -> str` and `rle_decode(s: str) -> str` where runs of letters are encoded as `<count><char>` (e.g. `'aaabbc'` -> `'3a2b1c'`, empty string -> `''`).",
        "tests": """
assert rle_encode("aaabbc") == "3a2b1c"
assert rle_decode("3a2b1c") == "aaabbc"
assert rle_decode(rle_encode("aaaaaaaaaaaab")) == "aaaaaaaaaaaab"
assert rle_encode("") == "" and rle_decode("") == ""
""",
    },
    {
        "id": "gp10_kth_largest",
        "prompt": "Implement `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed, duplicates count separately).",
        "tests": """
assert kth_largest([3,2,1,5,6,4], 2) == 5
assert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4
assert kth_largest([-1, -5, 0], 1) == 0
""",
    },
    {
        "id": "gp11_longest_unique_substr",
        "prompt": "Implement `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.",
        "tests": """
assert longest_unique_substring("abcabcbb") == 3
assert longest_unique_substring("bbbbb") == 1
assert longest_unique_substring("pwwkew") == 3
assert longest_unique_substring("") == 0
""",
    },
    {
        "id": "gp12_csv_split",
        "prompt": "Implement `parse_csv_line(line: str) -> list[str]` parsing one RFC-4180 CSV line supporting quoted fields containing commas and escaped double quotes (`\"\"`).",
        "tests": """
assert parse_csv_line('a,"b,c","d""e",f') == ["a", "b,c", 'd"e', "f"]
assert parse_csv_line("1,2,3") == ["1", "2", "3"]
assert parse_csv_line('"",a') == ["", "a"]
""",
    },
    {
        "id": "gp13_union_find",
        "prompt": "Implement `count_components(n: int, edges: list[tuple[int, int]]) -> int` returning the number of connected components in an undirected graph with nodes `0..n-1`.",
        "tests": """
assert count_components(5, [(0,1),(1,2),(3,4)]) == 2
assert count_components(5, [(0,1),(1,2),(2,3),(3,4)]) == 1
assert count_components(4, []) == 4
""",
    },
    {
        "id": "gp14_semver_sort",
        "prompt": "Implement `sort_versions(versions: list[str]) -> list[str]` sorting dot-separated numeric version strings (e.g. `'1.10.0'`, `'1.2.3'`, `'1.2'`) in ascending numerical order (missing trailing parts treated as 0; preserve original strings).",
        "tests": """
assert sort_versions(["1.10.0", "1.2.3", "1.2.10", "0.9"]) == ["0.9", "1.2.3", "1.2.10", "1.10.0"]
assert sort_versions(["2.0", "2.0.1", "1.9.9"]) == ["1.9.9", "2.0", "2.0.1"]
""",
    },
    {
        "id": "gp15_matrix_rotate",
        "prompt": "Implement `rotate_90(matrix: list[list[int]]) -> list[list[int]]` returning a new N x N matrix rotated 90 degrees clockwise without mutating the input.",
        "tests": """
m = [[1,2,3],[4,5,6],[7,8,9]]
assert rotate_90(m) == [[7,4,1],[8,5,2],[9,6,3]]
assert m == [[1,2,3],[4,5,6],[7,8,9]]
assert rotate_90([[1]]) == [[1]]
""",
    },
    {
        "id": "gp16_eval_rpn",
        "prompt": "Implement `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where integer division truncates toward zero.",
        "tests": """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7", "2", "/"]) == -3
""",
    },
    {
        "id": "gp17_min_window_sub",
        "prompt": "Implement `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing every character of `t` (with multiplicity), or `''` if impossible.",
        "tests": """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
""",
    },
    {
        "id": "gp18_group_anagrams",
        "prompt": "Implement `group_anagrams(words: list[str]) -> list[list[str]]` grouping strings that are anagrams of each other.",
        "tests": """
res = group_anagrams(["eat","tea","tan","ate","nat","bat"])
norm = sorted(sorted(g) for g in res)
assert norm == [["ate","eat","tea"],["bat"],["nat","tan"]]
assert group_anagrams([]) == []
""",
    },
    {
        "id": "gp19_lis_length",
        "prompt": "Implement `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) time.",
        "tests": """
assert lis_length([10,9,2,5,3,7,101,18]) == 4
assert lis_length([0,1,0,3,2,3]) == 4
assert lis_length([7,7,7,7]) == 1
assert lis_length([]) == 0
""",
    },
    {
        "id": "gp20_prime_sieve",
        "prompt": "Implement `primes_up_to(n: int) -> list[int]` returning all prime numbers `<= n` in ascending order using the Sieve of Eratosthenes.",
        "tests": """
assert primes_up_to(1) == []
assert primes_up_to(2) == [2]
assert primes_up_to(20) == [2,3,5,7,11,13,17,19]
assert len(primes_up_to(1000)) == 168
""",
    },
    {
        "id": "gp21_word_break",
        "prompt": "Implement `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into a space-separated sequence of one or more dictionary words.",
        "tests": """
assert word_break("leetcode", ["leet","code"]) is True
assert word_break("applepenapple", ["apple","pen"]) is True
assert word_break("catsandog", ["cats","dog","sand","and","cat"]) is False
""",
    },
    {
        "id": "gp22_binary_search_range",
        "prompt": "Implement `search_range(nums: list[int], target: int) -> list[int]` returning `[first_idx, last_idx]` of `target` in sorted `nums` in O(log n) time, or `[-1, -1]` if absent.",
        "tests": """
assert search_range([5,7,7,8,8,10], 8) == [3,4]
assert search_range([5,7,7,8,8,10], 6) == [-1,-1]
assert search_range([], 0) == [-1,-1]
assert search_range([2,2,2], 2) == [0,2]
""",
    },
    {
        "id": "gp23_json_deep_merge",
        "prompt": "Implement `deep_merge(a: dict, b: dict) -> dict` returning a new dict merging `b` into `a` recursively for nested dicts (without mutating `a` or `b`, with `b` overriding non-dict collisions).",
        "tests": """
a = {"x": 1, "y": {"a": 1, "b": 2}}
b = {"y": {"b": 9, "c": 3}, "z": 4}
res = deep_merge(a, b)
assert res == {"x": 1, "y": {"a": 1, "b": 9, "c": 3}, "z": 4}
assert a["y"]["b"] == 2 and "c" not in a["y"]
""",
    },
    {
        "id": "gp24_sliding_window_max",
        "prompt": "Implement `max_sliding_window(nums: list[int], k: int) -> list[int]` returning the maximum in every contiguous window of length `k` in O(n) time.",
        "tests": """
assert max_sliding_window([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]
assert max_sliding_window([1], 1) == [1]
assert max_sliding_window([9, 11], 2) == [11]
""",
    },
    {
        "id": "gp25_rate_limiter",
        "prompt": "Implement class `SlidingWindowLimiter(max_calls: int, window_sec: float)` with `allow(timestamp: float) -> bool` that accepts at most `max_calls` requests within `(timestamp - window_sec, timestamp]` (timestamps arrive in non-decreasing order).",
        "tests": """
rl = SlidingWindowLimiter(2, 10.0)
assert rl.allow(1.0) is True
assert rl.allow(5.0) is True
assert rl.allow(6.0) is False
assert rl.allow(11.0) is True
assert rl.allow(12.0) is False
assert rl.allow(15.0) is True
""",
    },
]


def run_test_code(code: str, tests: str, python_bin: str) -> bool:
    if not code.strip():
        return False
    full = code.rstrip() + "\n\n" + tests.strip() + "\nprint('PASS_OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(full)
        tmp_path = Path(fh.name)
    try:
        cp = subprocess.run([python_bin, str(tmp_path)], capture_output=True, text=True, timeout=6)
        return cp.returncode == 0 and "PASS_OK" in cp.stdout
    except Exception:
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def eval_model(base_url: str, model: str, base_hint: str, python_bin: str, workers: int = 8) -> Dict[str, Any]:
    def _one(prob: Dict[str, str]) -> Dict[str, Any]:
        msgs = [
            {"role": "system", "content": "You are an expert Python engineer. Output only clean, correct Python code inside a single ```python ... ``` code block."},
            {"role": "user", "content": prob["prompt"]},
        ]
        try:
            raw = chat_completion_vllm(base_url, model, msgs, max_tokens=1024, temperature=0.0, seed=42, base_model_hint=base_hint)
            code = _extract_raw_code_block(strip_thinking(raw))
            ok = run_test_code(code, prob["tests"], python_bin)
        except Exception as exc:
            ok = False
        return {"id": prob["id"], "pass": ok}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, PROBLEMS))
    passed = sum(1 for r in rows if r["pass"])
    return {"model": model, "passed": passed, "total": len(rows), "pass_rate": round(passed / len(rows), 4), "results": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--base-model-hint", default="")
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    out: Dict[str, Any] = {}
    for m in args.models:
        t0 = time.time()
        res = eval_model(args.base_url, m, args.base_model_hint or m, args.python_bin)
        res["elapsed_sec"] = round(time.time() - t0, 2)
        out[m] = res
        print(f"[GeneralPython-25 | {m}] {res['passed']}/{res['total']} ({res['pass_rate']*100:.1f}%) in {res['elapsed_sec']}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
