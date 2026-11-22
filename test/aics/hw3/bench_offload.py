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

"""Capacity and performance benchmark comparing Offload OFF vs Offload ON across access patterns."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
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


def _summarize_latencies(rows: list[dict[str, Any]]) -> dict[str, float]:
    ttfts = [float(r["ttft_ms"]) for r in rows]
    tpots = [float(r["tpot_ms"]) for r in rows if r["output_tokens"] > 1]
    e2es = [float(r["e2e_ms"]) for r in rows]
    total_out = sum(int(r["output_tokens"]) for r in rows)
    total_s = sum(e2es) / 1000.0 if e2es else 0.0
    return {
        "count": len(rows),
        "ttft_mean_ms": statistics.fmean(ttfts) if ttfts else 0.0,
        "ttft_median_ms": statistics.median(ttfts) if ttfts else 0.0,
        "tpot_mean_ms": statistics.fmean(tpots) if tpots else 0.0,
        "e2e_mean_ms": statistics.fmean(e2es) if e2es else 0.0,
        "output_tokens_per_s": (total_out / total_s) if total_s > 0 else 0.0,
        "requests_per_s": (len(rows) / total_s) if total_s > 0 else 0.0,
    }


def _run_config_workloads(
    *,
    label: str,
    model_path: str,
    tp: int,
    max_total_tokens: int,
    enable_offload: bool,
    kvstore_size_gb: float,
    tokenizer: Any,
) -> dict[str, Any]:
    print(
        f"=== Running config [{label}] (tp={tp}, offload={enable_offload}, host_gb={kvstore_size_gb}) ===",
        flush=True,
    )
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=max_total_tokens,
        enable_offload=enable_offload,
        kvstore_size_gb=kvstore_size_gb,
        chunked_prefill_size=2048,
        max_num_seqs=4,
        retraction_snapshot_max_requests=4 if enable_offload else 0,
    )
    try:
        # Warmup kernel compilation and allocator
        warm_ids = build_natural_session_tokens(tokenizer, "WARM", 256, "预热测试")
        run_stream_generate(engine, warm_ids, max_new_tokens=16, ignore_eos=True)
        engine.flush_cache()
        init_state = wait_transfers_settled(engine)
        cs_init = init_state.get("cache_stats") or {}

        # 1. Fair Fitting Workload (2 sessions x 1024 prefix = 2 LCMBlocks, fits easily in 8-block HBM)
        fair_seeds = [
            build_natural_session_tokens(tokenizer, tag, 1024) for tag in ("FA", "FB")
        ]
        for s in fair_seeds:
            run_stream_generate(engine, s, max_new_tokens=8, ignore_eos=True)
        sf0 = wait_transfers_settled(engine)
        fair_rows = []
        for round_idx in range(2):
            for idx, tag in enumerate(("FA", "FB")):
                q_ids = build_natural_session_tokens(
                    tokenizer,
                    tag,
                    1024,
                    f"第{round_idx + 1}次提问：请总结核心观点（{idx}）。",
                )
                fair_rows.append(
                    run_stream_generate(
                        engine, q_ids, max_new_tokens=32, ignore_eos=True
                    )
                )
        sf1 = wait_transfers_settled(engine)
        fair_delta = diff_cache_stats(sf0, sf1)

        engine.flush_cache()
        wait_transfers_settled(engine)

        # 2. High-Reuse Overflow Workload (4 sessions x 2048 prefix = 8 LCMBlocks + decode pages > 8 Device LCMBlocks!)
        sessions = ("A", "B", "C", "D")
        for tag in sessions:
            seed_ids = build_natural_session_tokens(tokenizer, tag, 2048)
            run_stream_generate(engine, seed_ids, max_new_tokens=8, ignore_eos=True)
        sh0 = wait_transfers_settled(engine)
        high_rows = []
        t_high_start = time.perf_counter()
        for round_idx in range(2):
            for tag in sessions:
                q_ids = build_natural_session_tokens(
                    tokenizer,
                    tag,
                    2048,
                    f"第{round_idx + 1}轮追问：结合会话 {tag} 的技术细节，概括其关键机制与代价。",
                )
                high_rows.append(
                    run_stream_generate(
                        engine, q_ids, max_new_tokens=32, ignore_eos=True
                    )
                )
        high_wall_s = time.perf_counter() - t_high_start
        sh1 = wait_transfers_settled(engine)
        high_delta = diff_cache_stats(sh0, sh1)

        engine.flush_cache()
        wait_transfers_settled(engine)

        # 3. Low-Reuse Workload (6 unique 2048-token prompts, zero prefix sharing)
        sl0 = wait_transfers_settled(engine)
        low_rows = []
        t_low_start = time.perf_counter()
        for idx in range(6):
            u_ids = build_natural_session_tokens(
                tokenizer,
                f"UNIQ_{idx}",
                2000,
                f"独立任务编号 {idx}：请列出本段文档的三个关键词。",
            )
            low_rows.append(
                run_stream_generate(engine, u_ids, max_new_tokens=32, ignore_eos=True)
            )
        low_wall_s = time.perf_counter() - t_low_start
        sl1 = wait_transfers_settled(engine)
        low_delta = diff_cache_stats(sl0, sl1)

        engine.flush_cache()
        wait_transfers_settled(engine)

        # 4. Concurrent Capacity-Overload Workload:
        # Pause scheduler -> admit 3 concurrent ~3000-token prompts each decoding 160 tokens ->
        # combined extent = 3 * 3160 = 9480 tokens > 8192 Device HBM budget!
        # Without snapshot/offload pool, scheduler must abort a victim when capacity runs out;
        # with Host L2 + Snapshot Pool, scheduler retracts & restores so all 3 succeed!
        sc0 = wait_transfers_settled(engine)
        overload_prompts = [
            build_natural_session_tokens(
                tokenizer, f"CONC_{idx}", 2900, f"并发长请求 {idx}：请详细展开论述。"
            )
            for idx in range(3)
        ]

        def _submit_one(p_ids: list[int]) -> dict[str, Any]:
            return run_stream_generate(
                engine, p_ids, max_new_tokens=160, ignore_eos=True
            )

        t_conc_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_submit_one, p) for p in overload_prompts]
            conc_rows = [f.result() for f in futs]
        conc_wall_s = time.perf_counter() - t_conc_start
        sc1 = wait_transfers_settled(engine)
        conc_delta = diff_cache_stats(sc0, sc1)
        completed_full = sum(1 for r in conc_rows if r["output_tokens"] == 160)

        cs_end = sc1.get("cache_stats") or {}
        hbm_end = cs_end.get("hbm") or {}
        host_exec_end = cs_end.get("host_executor") or {}
        sched_end = cs_end.get("scheduler") or {}

        out = {
            "label": label,
            "enable_offload": enable_offload,
            "kvstore_size_gb": kvstore_size_gb if enable_offload else 0.0,
            "device_total_lcm_blocks": sched_end.get("device_total_lcm_blocks"),
            "host_total_lcm_blocks": sched_end.get("host_total_lcm_blocks"),
            "snapshot_total_lcm_blocks": sched_end.get("snapshot_total_lcm_blocks"),
            "host_l2_mb": float(host_exec_end.get("host_l2_bytes", 0)) / 1e6,
            "host_l2_pinned_mb": float(host_exec_end.get("host_l2_pinned_bytes", 0))
            / 1e6,
            "snapshot_mb": float(host_exec_end.get("snapshot_bytes", 0)) / 1e6,
            "hbm_max_allocated_gib": float(hbm_end.get("max_allocated_bytes", 0))
            / (1024**3),
            "hbm_max_reserved_gib": float(hbm_end.get("max_reserved_bytes", 0))
            / (1024**3),
            "tp_ranks_hbm": [
                {
                    "tp_rank": r.get("tp_rank"),
                    "max_allocated_gib": float(
                        ((r.get("hbm") or {}).get("max_allocated_bytes", 0))
                    )
                    / (1024**3),
                    "max_reserved_gib": float(
                        ((r.get("hbm") or {}).get("max_reserved_bytes", 0))
                    )
                    / (1024**3),
                }
                for r in (sc1.get("tp_ranks") or [])
            ],
            "fair_fitting": {
                "latency": _summarize_latencies(fair_rows),
                "stats": fair_delta,
            },
            "high_reuse": {
                "wall_s": high_wall_s,
                "latency": _summarize_latencies(high_rows),
                "stats": high_delta,
            },
            "low_reuse": {
                "wall_s": low_wall_s,
                "latency": _summarize_latencies(low_rows),
                "stats": low_delta,
            },
            "concurrent_overload": {
                "wall_s": conc_wall_s,
                "completed_full_160": f"{completed_full}/3",
                "output_tokens_each": [r["output_tokens"] for r in conc_rows],
                "finish_reasons": [r["finish_reason"] for r in conc_rows],
                "stats": conc_delta,
            },
        }
        print(
            f"  [High-Reuse] TTFT median={out['high_reuse']['latency']['ttft_median_ms']:.1f} ms, "
            f"host_hits={high_delta['host_prefix_hits']}, host_evictions={high_delta['host_evictions']}, "
            f"restore_MB={high_delta['restore_bytes'] / 1e6:.2f}\n"
            f"  [Low-Reuse]  TTFT mean={out['low_reuse']['latency']['ttft_mean_ms']:.1f} ms, "
            f"offload_MB={low_delta['offload_bytes'] / 1e6:.2f}\n"
            f"  [Overload]   completed={completed_full}/3, retractions={conc_delta['retraction_count']}, "
            f"restores={conc_delta['restore_count']}, aborts={conc_delta['abort_count']}",
            flush=True,
        )
        return out
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_model_08b())
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--small-host-gb", type=float, default=0.10)
    parser.add_argument("--large-host-gb", type=float, default=1.0)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    configs = [
        ("offload_off", False, 0.0),
        ("offload_on_small_host", True, args.small_host_gb),
        ("offload_on_large_host", True, args.large_host_gb),
    ]
    results = {
        "model": args.model,
        "tp": args.tp,
        "max_total_tokens": args.max_total_tokens,
        "configs": {},
    }
    for label, enable_offload, host_gb in configs:
        results["configs"][label] = _run_config_workloads(
            label=label,
            model_path=args.model,
            tp=args.tp,
            max_total_tokens=args.max_total_tokens,
            enable_offload=enable_offload,
            kvstore_size_gb=host_gb,
            tokenizer=tokenizer,
        )
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
