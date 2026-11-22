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

"""End-to-end correctness and lifecycle verification for AICS HW3 Host Offloading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from aics.hw3.hw3_common import (
    build_natural_session_tokens,
    default_model_08b,
    diff_cache_stats,
    make_engine,
    run_stream_generate,
    wait_transfers_settled,
)
from transformers import AutoTokenizer


def _compute_uncached_references(
    model_path: str, tp: int, prompts: dict[str, tuple[list[int], int]]
) -> dict[str, dict[str, Any]]:
    """Run all target prompts on an uncached baseline engine to obtain exact greedy references."""
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=8192,
        enable_offload=False,
        enable_prefix_caching=False,
        chunked_prefill_size=1024,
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
    small_host_gb: float,
    large_host_gb: float,
    compare_ref_json: str | None = None,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    # Prompts used across all 6 correctness scenarios:
    # 1. Same-session offload -> Device eviction -> restore (1024 prefix + question)
    p_a_seed = build_natural_session_tokens(tokenizer, "A", 1024)
    p_a_followup = build_natural_session_tokens(
        tokenizer, "A", 1024, "为什么单级 HBM 缓存在多会话交替时会频繁重算？"
    )
    # 2a. Non-LCM tail boundary (1536 = 1024 full LCM + 512 tail)
    p_tail_seed = build_natural_session_tokens(tokenizer, "B", 1536)
    p_tail_followup = build_natural_session_tokens(
        tokenizer, "B", 1536, "为什么 GDN 递推状态不能在任意中间位置切片回退？"
    )
    # 2b. Hybrid state-junction recompute: 2048-token chunked prefill (chunk=1024)
    # publishes Full KV at 1024 (kChunk) and GDN/Conv state only at 2048 (kFinal).
    # Diverging at 1024 triggers state_junction_recompute_tokens = 1024 on first branch,
    # then hits 1024 on second branch!
    p_junc_seed = build_natural_session_tokens(tokenizer, "C", 2048)
    p_junc_branch1 = p_junc_seed[:1024] + tokenizer.encode(
        "\n\n分支提问一：TP=2 下每个 rank 的缓存分片如何管理？\n答：",
        add_special_tokens=False,
    )
    p_junc_branch2 = p_junc_seed[:1024] + tokenizer.encode(
        "\n\n分支提问二：双芯片恢复缓存时需要跨卡通信吗？\n答：",
        add_special_tokens=False,
    )
    # 3. Multi-session interleaved A / D / E (each 1024 prefix + follow-up)
    p_d_seed = build_natural_session_tokens(tokenizer, "D", 1024)
    p_d_followup = build_natural_session_tokens(
        tokenizer, "D", 1024, "抢占发生时末尾未满页的数据保存在哪里？"
    )
    p_e_seed = build_natural_session_tokens(tokenizer, "E", 1024)
    p_e_followup = build_natural_session_tokens(
        tokenizer, "E", 1024, "低复用场景下后台写回为什么几乎不影响首字延迟？"
    )
    # Fillers to force Device HBM eviction (Device budget = 8192 tokens = 8 LCMBlocks)
    fillers = [
        build_natural_session_tokens(tokenizer, f"FILL_{idx}", 2048) for idx in range(5)
    ]
    # 5b. Retraction & restore prompt (24 decode steps under forced retraction interval=2)
    p_retract = build_natural_session_tokens(
        tokenizer, "D", 1024, "请分三点说明分层缓存下抢占快照与恢复的执行步骤。"
    )

    print(f"[1/5] Computing uncached greedy reference outputs (TP={tp})...", flush=True)
    refs = _compute_uncached_references(
        model_path,
        tp,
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

    ext_refs: dict[str, Any] | None = None
    if compare_ref_json:
        ext_refs = json.loads(Path(compare_ref_json).read_text(encoding="utf-8")).get(
            "reference_outputs"
        )

    results: dict[str, Any] = {
        "model": model_path,
        "tp": tp,
        "reference_outputs": refs,
        "cases": {},
    }

    # --- Main Offload Engine (Device=8192 tokens / 8 LCMBlocks, Host=large_host_gb) ---
    print(
        f"[2/5] Running Case 1 (same-session restore), Case 2 (hybrid state boundaries), "
        f"Case 3 (multi-session isolation), Case 5a (lifecycle leak check)...",
        flush=True,
    )
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=8192,
        enable_offload=True,
        kvstore_size_gb=large_host_gb,
        chunked_prefill_size=1024,
        max_num_seqs=4,
    )
    try:
        # Case 1: Same-session offload -> Device eviction -> Host L2 restore
        s0 = wait_transfers_settled(engine)
        run_stream_generate(engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_mid = wait_transfers_settled(engine)
        evict_delta = diff_cache_stats(s0, s_mid)

        out_a = run_stream_generate(
            engine,
            p_a_followup,
            max_new_tokens=24,
            ignore_eos=True,
            tokenizer=tokenizer,
        )
        s1 = wait_transfers_settled(engine)
        restore_delta = diff_cache_stats(s_mid, s1)
        exact_a = out_a["output_ids"] == refs["a_followup"]["output_ids"]
        tp1_exact_a = (
            True
            if not ext_refs
            else out_a["output_ids"] == ext_refs["a_followup"]["output_ids"]
        )
        tp_ranks_s1 = s1.get("tp_ranks") or []
        tp_consistent_a = (
            len(
                {
                    int((r.get("scheduler") or {}).get("host_hit_tokens", -1))
                    for r in tp_ranks_s1
                }
            )
            == 1
        )
        results["cases"]["case_1_same_session_restore"] = {
            "pass": bool(
                exact_a
                and tp1_exact_a
                and tp_consistent_a
                and evict_delta["device_evictions"] > 0
                and restore_delta["host_prefix_hits"] >= 1
                and restore_delta["host_hit_tokens"] == 1024
                and restore_delta["restore_bytes"] > 0
            ),
            "exact_match": exact_a,
            "tp1_exact_match": tp1_exact_a,
            "tp_rank_consistent": tp_consistent_a,
            "device_evictions_before_restore": evict_delta["device_evictions"],
            "offload_bytes_before_restore": evict_delta["offload_bytes"],
            "host_hit_tokens": restore_delta["host_hit_tokens"],
            "restore_bytes": restore_delta["restore_bytes"],
            "restore_dma_ms": restore_delta["restore_dma_ms"],
            "uncached_ttft_ms": refs["a_followup"]["ttft_ms"],
            "restored_ttft_ms": out_a["ttft_ms"],
            "sample_text": out_a["text"],
        }

        # Case 2a: Non-LCM tail checkpoint (1536 tokens = 1024 + 512 tail)
        run_stream_generate(engine, p_tail_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_tail_before = wait_transfers_settled(engine)
        out_tail = run_stream_generate(
            engine,
            p_tail_followup,
            max_new_tokens=24,
            ignore_eos=True,
            tokenizer=tokenizer,
        )
        s_tail_after = wait_transfers_settled(engine)
        tail_delta = diff_cache_stats(s_tail_before, s_tail_after)
        exact_tail = out_tail["output_ids"] == refs["tail_followup"]["output_ids"]

        # Case 2b: Hybrid State Checkpoints across Host & Device Junctions
        # (i) Host sub-prefix divergence: 2048-token prompt offloaded & evicted from Device;
        # Host L2 holds full_attention KV [0..2048) but GDN/Conv state ONLY at 2048 (kFinal).
        # A branched request at 1024 cannot restore KV alone without state -> full recompute!
        run_stream_generate(engine, p_junc_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_host_sub0 = wait_transfers_settled(engine)
        out_host_sub = run_stream_generate(
            engine,
            p_junc_branch1,
            max_new_tokens=24,
            ignore_eos=True,
            tokenizer=tokenizer,
        )
        s_host_sub1 = wait_transfers_settled(engine)
        host_sub_delta = diff_cache_stats(s_host_sub0, s_host_sub1)

        # (ii) Device junction materialization -> Host L2 checkpoint reuse:
        # While 2048-token prompt sits in Device L1 (kv_tokens=1024, hit_tokens=0),
        # branch1 triggers state_junction_recompute_tokens=1024, cutting Chunk 1 at 1024
        # (kOwnerContinues) to publish & offload a new GDN/Conv checkpoint at 1024.
        # After Device eviction, branch2 restores 1024 tokens directly from Host L2!
        engine.flush_cache()
        wait_transfers_settled(engine)
        run_stream_generate(engine, p_junc_seed, max_new_tokens=8, ignore_eos=True)
        s_j0 = wait_transfers_settled(engine)
        out_j1 = run_stream_generate(
            engine,
            p_junc_branch1,
            max_new_tokens=24,
            ignore_eos=True,
            tokenizer=tokenizer,
        )
        s_j1 = wait_transfers_settled(engine)
        j1_delta = diff_cache_stats(s_j0, s_j1)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_j2_before = wait_transfers_settled(engine)
        out_j2 = run_stream_generate(
            engine,
            p_junc_branch2,
            max_new_tokens=24,
            ignore_eos=True,
            tokenizer=tokenizer,
        )
        s_j2_after = wait_transfers_settled(engine)
        j2_delta = diff_cache_stats(s_j2_before, s_j2_after)

        exact_host_sub = (
            out_host_sub["output_ids"] == refs["junc_branch1"]["output_ids"]
        )
        exact_j1 = out_j1["output_ids"] == refs["junc_branch1"]["output_ids"]
        exact_j2 = out_j2["output_ids"] == refs["junc_branch2"]["output_ids"]
        results["cases"]["case_2_hybrid_state_boundary"] = {
            "pass": bool(
                exact_tail
                and exact_host_sub
                and exact_j1
                and exact_j2
                and tail_delta["host_hit_tokens"] == 1536
                and host_sub_delta["host_hit_tokens"] == 0
                and host_sub_delta["prefill_computed_tokens"] == len(p_junc_branch1)
                and j1_delta["state_junction_recompute_tokens"] == 1024
                and j2_delta["host_hit_tokens"] == 1024
                and j2_delta["state_junction_recompute_tokens"] == 0
            ),
            "tail_1536": {
                "exact_match": exact_tail,
                "host_hit_tokens": tail_delta["host_hit_tokens"],
                "recomputed_suffix_tokens": tail_delta["prefill_computed_tokens"],
                "restore_bytes": tail_delta["restore_bytes"],
                "restore_dma_ms": tail_delta["restore_dma_ms"],
                "ttft_ms": out_tail["ttft_ms"],
            },
            "junction_1024": {
                "host_subprefix_exact_match": exact_host_sub,
                "host_subprefix_recomputed_tokens": host_sub_delta[
                    "prefill_computed_tokens"
                ],
                "host_subprefix_ttft_ms": out_host_sub["ttft_ms"],
                "branch1_exact_match": exact_j1,
                "branch1_state_junction_recompute_tokens": j1_delta[
                    "state_junction_recompute_tokens"
                ],
                "branch1_ttft_ms": out_j1["ttft_ms"],
                "branch2_exact_match": exact_j2,
                "branch2_host_hit_tokens": j2_delta["host_hit_tokens"],
                "branch2_state_junction_recompute_tokens": j2_delta[
                    "state_junction_recompute_tokens"
                ],
                "branch2_restore_bytes": j2_delta["restore_bytes"],
                "branch2_restore_dma_ms": j2_delta["restore_dma_ms"],
                "branch2_ttft_ms": out_j2["ttft_ms"],
            },
        }

        # Case 3: Multi-session interleaved isolation (A, D, E)
        run_stream_generate(engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        run_stream_generate(engine, p_d_seed, max_new_tokens=8, ignore_eos=True)
        run_stream_generate(engine, p_e_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers[:4]:
            run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_iso_before = wait_transfers_settled(engine)
        out_iso_d = run_stream_generate(
            engine, p_d_followup, max_new_tokens=24, ignore_eos=True
        )
        out_iso_a = run_stream_generate(
            engine, p_a_followup, max_new_tokens=24, ignore_eos=True
        )
        out_iso_e = run_stream_generate(
            engine, p_e_followup, max_new_tokens=24, ignore_eos=True
        )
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
            "host_hit_tokens": iso_delta["host_hit_tokens"],
            "restore_bytes": iso_delta["restore_bytes"],
        }

        # Case 5a: Repeated offload / evict / restore lifecycle without leaks (4 cycles)
        for cycle in range(4):
            for f_toks in fillers[:4]:
                run_stream_generate(engine, f_toks, max_new_tokens=4, ignore_eos=True)
            out_rep = run_stream_generate(
                engine, p_a_followup, max_new_tokens=24, ignore_eos=True
            )
            assert (
                out_rep["output_ids"] == refs["a_followup"]["output_ids"]
            ), f"mismatch on lifecycle cycle {cycle}"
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
            "snapshot_free_lcm_blocks": sched_end.get("snapshot_free_lcm_blocks"),
            "snapshot_total_lcm_blocks": sched_end.get("snapshot_total_lcm_blocks"),
            "in_flight_transfers": exec_end.get("in_flight_transfers"),
            "device_available_lcm_blocks": sched_end.get("device_available_lcm_blocks"),
            "device_total_lcm_blocks": sched_end.get("device_total_lcm_blocks"),
            "tp_ranks_end": s_end.get("tp_ranks"),
        }
    finally:
        engine.shutdown()

    # --- Case 4: Small Host Budget Eviction & Miss Fallback ---
    print(
        f"[3/5] Running Case 4 (Host budget eviction & miss recompute, kvstore_size={small_host_gb} GB)...",
        flush=True,
    )
    small_engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=8192,
        enable_offload=True,
        kvstore_size_gb=small_host_gb,
        chunked_prefill_size=1024,
        max_num_seqs=2,
    )
    try:
        run_stream_generate(small_engine, p_a_seed, max_new_tokens=8, ignore_eos=True)
        for f_toks in fillers:
            run_stream_generate(small_engine, f_toks, max_new_tokens=4, ignore_eos=True)
        s_ev_before = wait_transfers_settled(small_engine)
        sched_ev = (s_ev_before.get("cache_stats") or {}).get("scheduler") or {}
        out_miss = run_stream_generate(
            small_engine, p_a_followup, max_new_tokens=24, ignore_eos=True
        )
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
            "miss_host_hit_tokens": miss_delta["host_hit_tokens"],
            "miss_ttft_ms": out_miss["ttft_ms"],
        }
    finally:
        small_engine.shutdown()

    # --- Case 5b: Retraction Snapshot & Hybrid State Restore ---
    print(
        "[4/5] Running Case 5b (Retraction hybrid state suspend & restore)...",
        flush=True,
    )
    retract_engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=8192,
        enable_offload=True,
        kvstore_size_gb=large_host_gb,
        chunked_prefill_size=1024,
        max_num_seqs=2,
        retraction_snapshot_max_requests=4,
        debug_force_retraction_interval=2,
    )
    try:
        sr0 = wait_transfers_settled(retract_engine)
        out_ret = run_stream_generate(
            retract_engine, p_retract, max_new_tokens=20, ignore_eos=True
        )
        sr1 = wait_transfers_settled(retract_engine)
        ret_delta = diff_cache_stats(sr0, sr1)
        exact_ret = out_ret["output_ids"] == refs["retract"]["output_ids"]
        tp1_exact_ret = (
            True
            if not ext_refs
            else out_ret["output_ids"] == ext_refs["retract"]["output_ids"]
        )
        tp_ranks_ret = sr1.get("tp_ranks") or []
        tp_ret_consistent = (
            len(
                {
                    int((r.get("scheduler") or {}).get("restore_count", -1))
                    for r in tp_ranks_ret
                }
            )
            == 1
        )
        results["cases"]["case_5b_retraction_hybrid_restore"] = {
            "pass": bool(
                exact_ret
                and tp1_exact_ret
                and tp_ret_consistent
                and ret_delta["retraction_count"] > 0
                and ret_delta["restore_count"] == ret_delta["retraction_count"]
                and ret_delta["abort_count"] == 0
            ),
            "exact_match": exact_ret,
            "tp1_exact_match": tp1_exact_ret,
            "tp_rank_consistent": tp_ret_consistent,
            "retraction_count": ret_delta["retraction_count"],
            "restore_count": ret_delta["restore_count"],
            "abort_count": ret_delta["abort_count"],
            "snapshot_store_bytes": ret_delta["snapshot_store"]["bytes"],
            "snapshot_restore_bytes": ret_delta["snapshot_restore"]["bytes"],
            "write_back_bytes": ret_delta["write_back"]["bytes"],
        }
    finally:
        retract_engine.shutdown()

    all_passed = all(c["pass"] for c in results["cases"].values())
    results["all_passed"] = all_passed
    print(f"[5/5] Verification finished: all_passed={all_passed}", flush=True)
    for cname, cval in results["cases"].items():
        print(f"  - {cname}: {'PASS' if cval['pass'] else 'FAIL'}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_model_08b())
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--small-host-gb", type=float, default=0.06)
    parser.add_argument("--large-host-gb", type=float, default=1.0)
    parser.add_argument("--compare-ref-json", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    res = run_verification(
        model_path=args.model,
        tp=args.tp,
        small_host_gb=args.small_host_gb,
        large_host_gb=args.large_host_gb,
        compare_ref_json=args.compare_ref_json,
    )
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
