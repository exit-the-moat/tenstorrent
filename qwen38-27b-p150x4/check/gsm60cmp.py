#!/usr/bin/env python3
"""Compare the answer texts of two check/gsm8k.py runs (labels under CHECK_DIR). gsm60cmp.py A B"""
import json, sys
import os
D = os.environ.get("CHECK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
ld = lambda n: [json.loads(l) for l in open(f"{D}/{n}/answers.jsonl")]
a, b = ld(sys.argv[1]), ld(sys.argv[2])
key = "text" if "text" in a[0] else [k for k in a[0] if isinstance(a[0][k], str) and len(a[0][k]) > 40][0]
same = sum(x[key] == y[key] for x, y in zip(a, b))
print(f"GSM60CMP {sys.argv[1]} vs {sys.argv[2]}: {same}/{len(a)} identical texts")
