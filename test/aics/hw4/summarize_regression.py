# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Summarize HW4 4-model regression JSON results into a Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


MODELS = [
    ("Qwen3.5-0.8B", "reg_0.8b_tp2.json"),
    ("Qwen3.5-4B", "reg_4b_tp2.json"),
    ("Qwen3.5-9B", "reg_9b_tp2.json"),
    ("Qwen3.5-27B", "reg_27b_tp2.json"),
]

CASES = [
    ("case_1_same_session_restore", "C1:Restore"),
    ("case_2_hybrid_state_boundary", "C2:HybridState"),
    ("case_3_multi_session_isolation", "C3:Isolation"),
    ("case_4_host_budget_eviction", "C4:HostEvict"),
    ("case_5a_repeated_lifecycle_no_leak", "C5a:NoLeak"),
    ("case_5b_retraction_hybrid_restore", "C5b:Retract"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args()

    header = ["Model", "TP", "Overall"] + [label for _, label in CASES] + ["TP=1 Ref"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join([":---"] * len(header)) + " |")

    all_ok = True
    for name, fname in MODELS:
        p = args.dir / fname
        if not p.exists():
            print(f"| {name} | 2 | MISSING |" + " - |" * (len(CASES) + 1))
            all_ok = False
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        cases = data.get("cases") or {}
        overall = bool(data.get("all_passed", False))
        all_ok = all_ok and overall
        row = [name, str(data.get("tp")), "PASS" if overall else "FAIL"]
        for key, _ in CASES:
            c = cases.get(key) or {}
            row.append("PASS" if c.get("pass") else "FAIL")
        c1 = cases.get("case_1_same_session_restore") or {}
        tp1_cmp = c1.get("tp1_ref_exact_match")
        row.append("-" if tp1_cmp is None else ("PASS" if tp1_cmp else "FAIL"))
        print("| " + " | ".join(row) + " |")

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
