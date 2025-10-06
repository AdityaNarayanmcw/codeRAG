import json, os
from collections import defaultdict

OUTPUT_DIR = "generated_outputs"

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]

def pass_at_k(results, k):
    """Pass@k from HumanEval paper: prob(success | k samples)."""
    from math import comb
    # group by input
    groups = defaultdict(list)
    for r in results:
        groups[r["input"]].append(r["tests_passed"] if r["tests_passed"] is not None else r["syntax_ok"])
    total, passed = 0, 0
    for _, vals in groups.items():
        n = len(vals); c = sum(v for v in vals if v)
        if c == 0: continue
        # exact formula for pass@k
        if n < k:
            prob = 1.0 if c > 0 else 0.0
        else:
            prob = 1 - (comb(n-c, k) / comb(n, k)) if c > 0 else 0.0
        passed += prob; total += 1
    return passed / total if total else 0.0

def evaluate_file(fname):
    path = os.path.join(OUTPUT_DIR, fname)
    results = load_jsonl(path)
    syntax_ok = sum(1 for r in results if r["syntax_ok"])
    tests_ok = sum(1 for r in results if r["tests_passed"])
    total = len(results)
    print(f"File: {fname}")
    print(f"  Total generations: {total}")
    print(f"  Syntax OK: {syntax_ok/total:.2%}")
    if any(r["tests_passed"] is not None for r in results):
        print(f"  Tests passed: {tests_ok/total:.2%}")
    for k in [1,3,5]:
        print(f"  pass@{k}: {pass_at_k(results, k):.2%}")
    print()

if __name__ == "__main__":
    for fname in ["humaneval.jsonl", "mbpp.jsonl"]:
        if os.path.exists(os.path.join(OUTPUT_DIR, fname)):
            evaluate_file(fname)
