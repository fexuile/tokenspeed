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

"""Geometry-aware TP=2 + Host L2 offload verifier for all Qwen3.5 models (0.8B/4B/9B/27B)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from aics.hw3.hw3_common import (
    build_natural_session_tokens,
    diff_cache_stats,
    make_engine,
    run_stream_generate,
    wait_transfers_settled,
)
from transformers import AutoTokenizer


def _compute_uncached_references(
    model_path: str,
    tp: int,
    max_total_tokens: int,
    chunked_prefill_size: int,
    max_model_len: int,
    prompts: dict[str, tuple[list[int], int]],
) -> dict[str, dict[str, Any]]:
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=max_total_tokens,
        enable_offload=False,
        enable_prefix_caching=False,
        chunked_prefill_size=chunked_prefill_size,
        max_model_len=max_model_len,
        max_num_seqs=2,
    )
    refs: dict[str, dict[str, Any]] = {}
    try:
        for name, (tokens, max_new_tokens) in prompts.items():
            out = run_stream_generate(
                engine, tokens, max_new_tokens=max_new_tokens, ignore_eos=True
            )
            refs[name] = {
                "output_ids": out["output_ids"],
                "ttft_ms": out["ttft_ms"],
            }
    finally:
        engine.shutdown()
    return refs


def run_verification(
    *,
    model_path: str,
    tp: int,
    lcm_tokens: int,
    small_host_gb: float,
    large_host_gb: float,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    L = int(lcm_tokens)
    tail_len = L + 512
    junc_len = 2 * L
    device_tokens = 8 * L
    max_model_len = max(4096, 4 * L)

    p_a_seed = build_natural_session_tokens(tokenizer, "A", L)
    p_a_followup = build_natural_session_tokens(
        tokenizer, "A", L, "为什么单级 HBM 缓存在多会话交替时会频繁重算？"
    )
    p_tail_seed = build_natural_session_tokens(tokenizer, "B", tail_len)
    p_tail_followup = build_natural_session_tokens(
        tokenizer, "B", tail_len, "为什么 GDN 递推状态不能在任意中间位置切片回退？"
    )
    p_junc_seed = build_natural_session_tokens(tokenizer, "C", junc_len)
    p_junc_branch1 = p_junc_seed[:L] + tokenizer.encode(
        "\n\n分支提问一：TP=2 下每个 rank 的缓存分片如何管理？\n答：",
        add_special_tokens=False,
    )
    p_junc_branch2 = p_junc_seed[:L] + tokenizer.encode(
        "\n\n分支提问二：双芯片恢复缓存时需要跨卡通信吗？\n答：",
        add_special_tokens=False,
    )
    p_d_seed = build_natural_session_tokens(tokenizer, "D", L)
    p_d_followup = build_natural_session_tokens(
        tokenizer, "D", L, "抢占发生时末尾未满页的数据保存在哪里？"
    )
    p_e_seed = build_natural_session_tokens(tokenizer, "E", L)
    p_e_followup = build_natural_session_tokens(
        tokenizer, "E", L, "低复用场景下后台写回为什么几乎不影响首字延迟？"
    )
    fillers = [
        build_natural_session_tokens(tokenizer, f"FILL_{idx}", 2 * L) for idx in range(5)
    ]
    p_retract = build_natural_session_tokens(
        tokenizer, "D", L, "请分三点说明分层缓存下抢占快照与恢复的执行步骤。"
    )

    print(
        f"[1/5] Computing uncached greedy reference outputs (TP={tp}, lcm={L}, device_tokens={device_tokens})...",
        flush=True,
    )
    refs = _compute_uncached_references(
        model_path,
        tp,
        device_tokens,
        L,
        max_model_len,
        {
            "a_followup": (p_a_followup, 24),
            "tail_followup": (p_tail_followup, 24),
            "junc_branch1": (p_junc_branch1, 24),
            "junc_branch2": (p_junc_branch2, 24),
            "d_followup": (p_d_followup, 24),
            "e_followup": (p_e_followup, 24),
            "retract": (p_retract, 20),
        },
    )

    results: dict[str, Any] = {
        "model": model_path,
        "tp": tp,
        "lcm_tokens": L,
        "max_total_tokens": device_tokens,
        "reference_outputs": refs,
        "cases": {},
    }

    print(
        "[2/5] Running Case 1 (same-session restore), Case 2 (hybrid state boundaries), Case 3 (multi-session isolation), Case 5a (lifecycle leak check)...",
        flush=True,
    )
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=device_tokens,
        enable_offload=True,
        kvstore_size_gb=large_host_gb,
        chunked_prefill_size=L,
        max_model_len=max_model_len,
        max_num_seqs=4,
    )
    try:
        s0 = wait_transfers_settled(engine)
        run_stream_generate(engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        s1 = wait_transfers_settled(engine)
        seed_delta = diff_cache_stats(s0, s1)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s2 = wait_transfers_settled(engine)
        evict_delta = diff_cache_stats(s1, s2)
        out_a = run_stream_generate(
            engine, p_a_followup, max_new_tokens=24, ignore_eos=True, tokenizer=tokenizer
        )
        s3 = wait_transfers_settled(engine)
        restore_delta = diff_cache_stats(s2, s3)
        exact_a = out_a["output_ids"] == refs["a_followup"]["output_ids"]
        results["cases"]["case_1_same_session_restore"] = {
            "pass": bool(
                exact_a
                and seed_delta["offload_bytes"] > 0
                and evict_delta["device_evictions"] >= 1
                and restore_delta["host_prefix_hits"] == 1
                and restore_delta["host_hit_tokens"] == L
            ),
            "exact_match": exact_a,
            "host_hit_tokens": restore_delta["host_hit_tokens"],
            "offload_bytes": seed_delta["offload_bytes"],
            "restore_bytes": restore_delta["restore_bytes"],
            "restore_dma_ms": restore_delta["restore_dma_ms"],
            "uncached_ttft_ms": refs["a_followup"]["ttft_ms"],
            "restored_ttft_ms": out_a["ttft_ms"],
        }

        # Case 2a: Non-LCM tail boundary (L + 512)
        engine.flush_cache()
        wait_transfers_settled(engine)
        run_stream_generate(engine, p_tail_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        st0 = wait_transfers_settled(engine)
        out_tail = run_stream_generate(
            engine, p_tail_followup, max_new_tokens=24, ignore_eos=True, tokenizer=tokenizer
        )
        st1 = wait_transfers_settled(engine)
        tail_delta = diff_cache_stats(st0, st1)
        exact_tail = out_tail["output_ids"] == refs["tail_followup"]["output_ids"]

        # Case 2b: Hybrid state junction recompute & checkpoint reuse
        engine.flush_cache()
        wait_transfers_settled(engine)
        run_stream_generate(engine, p_junc_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_host_sub0 = wait_transfers_settled(engine)
        out_host_sub = run_stream_generate(
            engine, p_junc_branch1, max_new_tokens=24, ignore_eos=True, tokenizer=tokenizer
        )
        s_host_sub1 = wait_transfers_settled(engine)
        host_sub_delta = diff_cache_stats(s_host_sub0, s_host_sub1)

        engine.flush_cache()
        wait_transfers_settled(engine)
        run_stream_generate(engine, p_junc_seed, max_new_tokens=8, ignore_eos=True)
        s_j0 = wait_transfers_settled(engine)
        out_j1 = run_stream_generate(
            engine, p_junc_branch1, max_new_tokens=24, ignore_eos=True, tokenizer=tokenizer
        )
        s_j1 = wait_transfers_settled(engine)
        j1_delta = diff_cache_stats(s_j0, s_j1)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_j2_before = wait_transfers_settled(engine)
        out_j2 = run_stream_generate(
            engine, p_junc_branch2, max_new_tokens=24, ignore_eos=True, tokenizer=tokenizer
        )
        s_j2_after = wait_transfers_settled(engine)
        j2_delta = diff_cache_stats(s_j2_before, s_j2_after)

        exact_host_sub = out_host_sub["output_ids"] == refs["junc_branch1"]["output_ids"]
        exact_j1 = out_j1["output_ids"] == refs["junc_branch1"]["output_ids"]
        exact_j2 = out_j2["output_ids"] == refs["junc_branch2"]["output_ids"]
        results["cases"]["case_2_hybrid_state_boundary"] = {
            "pass": bool(
                exact_tail
                and exact_host_sub
                and exact_j1
                and exact_j2
                and tail_delta["host_hit_tokens"] == tail_len
                and host_sub_delta["host_hit_tokens"] == 0
                and host_sub_delta["prefill_computed_tokens"] == len(p_junc_branch1)
                and j1_delta["state_junction_recompute_tokens"] == L
                and j2_delta["host_hit_tokens"] == L
                and j2_delta["state_junction_recompute_tokens"] == 0
            ),
            "tail_host_hit_tokens": tail_delta["host_hit_tokens"],
            "branch1_state_junction_recompute_tokens": j1_delta["state_junction_recompute_tokens"],
            "branch2_host_hit_tokens": j2_delta["host_hit_tokens"],
        }

        # Case 3: Multi-session interleaved isolation
        engine.flush_cache()
        wait_transfers_settled(engine)
        run_stream_generate(engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        run_stream_generate(engine, p_d_seed, max_new_tokens=8, ignore_eos=True)
        run_stream_generate(engine, p_e_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_iso_before = wait_transfers_settled(engine)
        out_iso_d = run_stream_generate(engine, p_d_followup, max_new_tokens=24, ignore_eos=True)
        out_iso_a = run_stream_generate(engine, p_a_followup, max_new_tokens=24, ignore_eos=True)
        out_iso_e = run_stream_generate(engine, p_e_followup, max_new_tokens=24, ignore_eos=True)
        s_iso_after = wait_transfers_settled(engine)
        iso_delta = diff_cache_stats(s_iso_before, s_iso_after)
        iso_ok = (
            out_iso_d["output_ids"] == refs["d_followup"]["output_ids"]
            and out_iso_a["output_ids"] == refs["a_followup"]["output_ids"]
            and out_iso_e["output_ids"] == refs["e_followup"]["output_ids"]
        )
        results["cases"]["case_3_multi_session_isolation"] = {
            "pass": bool(iso_ok and iso_delta["host_prefix_hits"] >= 3),
            "exact_match_all_sessions": iso_ok,
            "host_prefix_hits": iso_delta["host_prefix_hits"],
        }

        # Case 5a: Repeated offload / evict / restore lifecycle without leaks
        for cycle in range(4):
            for f_toks in fillers[:4]:
                run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
            out_rep = run_stream_generate(engine, p_a_followup, max_new_tokens=24, ignore_eos=True)
            assert out_rep["output_ids"] == refs["a_followup"]["output_ids"], f"mismatch on cycle {cycle}"
        s_end = wait_transfers_settled(engine)
        sched_end = (s_end.get("cache_stats") or {}).get("scheduler") or {}
        exec_end = (s_end.get("cache_stats") or {}).get("host_executor") or {}
        no_leak = (
            int(sched_end.get("host_pinned_blocks", -1)) == 0
            and int(sched_end.get("retracted_requests", -1)) == 0
            and int(sched_end.get("snapshot_free_lcm_blocks", -1))
            == int(sched_end.get("snapshot_total_lcm_blocks", -2))
            and int(exec_end.get("in_flight_transfers", -1)) == 0
            and int(sched_end.get("abort_count", -1)) == 0
        )
        results["cases"]["case_5a_repeated_lifecycle_no_leak"] = {
            "pass": no_leak,
            "host_pinned_blocks": sched_end.get("host_pinned_blocks"),
            "in_flight_transfers": exec_end.get("in_flight_transfers"),
            "abort_count": sched_end.get("abort_count"),
        }
    finally:
        engine.shutdown()

    print(
        f"[3/5] Running Case 4 (Host budget eviction & miss recompute, kvstore_size={small_host_gb} GB)...",
        flush=True,
    )
    small_engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=device_tokens,
        enable_offload=True,
        kvstore_size_gb=small_host_gb,
        chunked_prefill_size=L,
        max_model_len=max_model_len,
        max_num_seqs=2,
    )
    try:
        run_stream_generate(small_engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers:
            run_stream_generate(small_engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_ev_before = wait_transfers_settled(small_engine)
        sched_ev = (s_ev_before.get("cache_stats") or {}).get("scheduler") or {}
        out_miss = run_stream_generate(small_engine, p_a_followup, max_new_tokens=24, ignore_eos=True)
        s_ev_after = wait_transfers_settled(small_engine)
        miss_delta = diff_cache_stats(s_ev_before, s_ev_after)
        exact_miss = out_miss["output_ids"] == refs["a_followup"]["output_ids"]
        results["cases"]["case_4_host_budget_eviction"] = {
            "pass": bool(
                exact_miss
                and int(sched_ev.get("host_evictions", 0)) > 0
                and miss_delta["prefix_misses"] == 1
                and miss_delta["host_hit_tokens"] == 0
            ),
            "host_total_lcm_blocks": sched_ev.get("host_total_lcm_blocks"),
            "cumulative_host_evictions": sched_ev.get("host_evictions"),
            "miss_recompute_exact_match": exact_miss,
        }
    finally:
        small_engine.shutdown()

    print("[4/5] Running Case 5b (Retraction hybrid state suspend & restore)...", flush=True)
    retract_engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=device_tokens,
        enable_offload=True,
        kvstore_size_gb=large_host_gb,
        chunked_prefill_size=L,
        max_model_len=max_model_len,
        max_num_seqs=2,
        retraction_snapshot_max_requests=4,
        debug_force_retraction_interval=2,
    )
    try:
        sr0 = wait_transfers_settled(retract_engine)
        out_ret = run_stream_generate(retract_engine, p_retract, max_new_tokens=20, ignore_eos=True)
        sr1 = wait_transfers_settled(retract_engine)
        ret_delta = diff_cache_stats(sr0, sr1)
        exact_ret = out_ret["output_ids"] == refs["retract"]["output_ids"]
        tp_ranks_ret = sr1.get("tp_ranks") or []
        tp_ret_consistent = (
            len({int((r.get("scheduler") or {}).get("restore_count", -1)) for r in tp_ranks_ret}) == 1
        )
        results["cases"]["case_5b_retraction_hybrid_restore"] = {
            "pass": bool(
                exact_ret
                and tp_ret_consistent
                and ret_delta["retraction_count"] > 0
                and ret_delta["restore_count"] == ret_delta["retraction_count"]
                and ret_delta["abort_count"] == 0
            ),
            "exact_match": exact_ret,
            "tp_ranks_consistent": tp_ret_consistent,
            "retraction_count": ret_delta["retraction_count"],
            "restore_count": ret_delta["restore_count"],
            "snapshot_bytes": ret_delta["snapshot_store"]["bytes"],
            "retract_restore_bytes": ret_delta["snapshot_restore"]["bytes"],
        }
    finally:
        retract_engine.shutdown()

    all_passed = all(bool(v.get("pass")) for v in results["cases"].values())
    results["all_passed"] = all_passed
    print(f"[5/5] Verification finished: all_passed={all_passed}", flush=True)
    for k, v in results["cases"].items():
        print(f"  - {k}: {'PASS' if v.get('pass') else 'FAIL'}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=2)
    parser.add_argument("--lcm-tokens", type=int, default=1024)
    parser.add_argument("--small-host-gb", type=float, default=0.15)
    parser.add_argument("--large-host-gb", type=float, default=2.0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    res = run_verification(
        model_path=args.model,
        tp=args.tp,
        lcm_tokens=args.lcm_tokens,
        small_host_gb=args.small_host_gb,
        large_host_gb=args.large_host_gb,
    )
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
