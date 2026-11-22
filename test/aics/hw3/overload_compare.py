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

"""Compare fair HBM-resident latency and mid-decode HBM exhaustion (Offload OFF abort vs Offload ON retract/restore)."""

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


def _run_fair_hbm_resident(
    *,
    model_path: str,
    tp: int,
    enable_offload: bool,
    host_gb: float,
    tokenizer: Any,
) -> dict[str, Any]:
    """Both sessions FA and FB stay resident in 16-LCMBlock HBM (max_total_tokens=16384)."""
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=16384,
        enable_offload=enable_offload,
        kvstore_size_gb=host_gb,
        chunked_prefill_size=1024,
        max_model_len=3072,
        max_num_seqs=2,
        retraction_snapshot_max_requests=4 if enable_offload else 0,
    )
    try:
        warm = build_natural_session_tokens(tokenizer, "WARM_F", 128, "预热")
        run_stream_generate(engine, warm, max_new_tokens=8, ignore_eos=True)
        engine.flush_cache()

        for tag in ("FA", "FB"):
            s_ids = build_natural_session_tokens(tokenizer, tag, 1024)
            run_stream_generate(engine, s_ids, max_new_tokens=8, ignore_eos=True)
        s0 = wait_transfers_settled(engine)
        rows = []
        for round_idx in range(2):
            for idx, tag in enumerate(("FA", "FB")):
                q_ids = build_natural_session_tokens(
                    tokenizer,
                    tag,
                    1024,
                    f"第{round_idx + 1}次提问：请总结核心观点（{idx}）。",
                )
                rows.append(
                    run_stream_generate(
                        engine, q_ids, max_new_tokens=32, ignore_eos=True
                    )
                )
        s1 = wait_transfers_settled(engine)
        delta = diff_cache_stats(s0, s1)
        ttfts = [float(r["ttft_ms"]) for r in rows]
        tpots = [float(r["tpot_ms"]) for r in rows]
        e2es = [float(r["e2e_ms"]) for r in rows]
        return {
            "enable_offload": enable_offload,
            "ttft_mean_ms": statistics.fmean(ttfts),
            "ttft_median_ms": statistics.median(ttfts),
            "tpot_mean_ms": statistics.fmean(tpots),
            "e2e_mean_ms": statistics.fmean(e2es),
            "output_tokens_per_s": (sum(int(r["output_tokens"]) for r in rows) * 1000.0)
            / sum(e2es),
            "stats": delta,
        }
    finally:
        engine.shutdown()


def _run_overload_mode(
    *,
    model_path: str,
    tp: int,
    enable_offload: bool,
    host_gb: float,
    prompts: list[list[int]],
    max_new_tokens: int,
    ref_outputs: list[list[int]] | None = None,
) -> dict[str, Any]:
    # max_total_tokens=8192 with max_num_seqs=4 allocates ceil((64+8)/8)=9 KV LCMBlocks (72 KV pages = 9216 KV tokens).
    # 4 concurrent requests x ~1830 prompt tokens = 60 KV pages (< 72, so all 4 enter Decoding together!),
    # then each decodes 560 tokens -> 4 x 2390 tokens = 76 KV pages (> 72), exhausting HBM mid-decode!
    engine = make_engine(
        model_path=model_path,
        tp=tp,
        max_total_tokens=8192,
        enable_offload=enable_offload,
        kvstore_size_gb=host_gb,
        chunked_prefill_size=2048,
        max_model_len=3072,
        max_num_seqs=4,
        retraction_snapshot_max_requests=4 if enable_offload else 0,
    )
    try:
        ref_ids: list[list[int]] | None = ref_outputs
        if ref_ids is None and not enable_offload:
            ref_ids = []
            for p_ids in prompts:
                r = run_stream_generate(
                    engine, p_ids, max_new_tokens=max_new_tokens, ignore_eos=True
                )
                ref_ids.append(r["output_ids"])
            engine.flush_cache()

        s0 = wait_transfers_settled(engine)

        # Freeze scheduler briefly so all 3 requests queue together and enter concurrent Decoding
        engine.pause_scheduler(mode="keep")

        def _worker(p_ids: list[int]) -> dict[str, Any]:
            try:
                return run_stream_generate(
                    engine, p_ids, max_new_tokens=max_new_tokens, ignore_eos=True
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "prompt_tokens": len(p_ids),
                    "output_tokens": 0,
                    "output_ids": [],
                    "finish_reason": f"exception: {exc}",
                    "ttft_ms": 0.0,
                    "tpot_ms": 0.0,
                    "e2e_ms": 0.0,
                }

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futs = [pool.submit(_worker, p) for p in prompts]
            time.sleep(0.25)
            engine.resume_scheduler()
            rows = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        s1 = wait_transfers_settled(engine)
        delta = diff_cache_stats(s0, s1)
        completed = sum(1 for r in rows if r["output_tokens"] == max_new_tokens)
        exact_matches = (
            [r["output_ids"] == ref_ids[i] for i, r in enumerate(rows)]
            if ref_ids is not None
            else []
        )
        return {
            "enable_offload": enable_offload,
            "wall_s": wall_s,
            "max_new_tokens": max_new_tokens,
            "completed_full": f"{completed}/{len(prompts)}",
            "output_tokens_each": [r["output_tokens"] for r in rows],
            "exact_match_each": exact_matches,
            "finish_reasons": [r.get("finish_reason") for r in rows],
            "ref_ids": ref_ids,
            "stats": delta,
        }
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=default_model_08b())
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--host-gb", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=560)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    print(
        "=== Fair HBM-Resident Test (16384 tokens, 2 alternating 1024-tok sessions) ===",
        flush=True,
    )
    fair_off = _run_fair_hbm_resident(
        model_path=args.model,
        tp=args.tp,
        enable_offload=False,
        host_gb=0.0,
        tokenizer=tokenizer,
    )
    fair_on = _run_fair_hbm_resident(
        model_path=args.model,
        tp=args.tp,
        enable_offload=True,
        host_gb=args.host_gb,
        tokenizer=tokenizer,
    )
    print(
        f"  Fair OFF: TTFT med={fair_off['ttft_median_ms']:.1f} ms, dev_hits={fair_off['stats']['device_prefix_hits']}\n"
        f"  Fair ON:  TTFT med={fair_on['ttft_median_ms']:.1f} ms, dev_hits={fair_on['stats']['device_prefix_hits']}",
        flush=True,
    )

    prompts = [
        build_natural_session_tokens(
            tokenizer, f"OV_{i}", 1800, f"并发解码压力测试会话 {i}：请详细阐述。"
        )
        for i in range(4)
    ]

    print("=== Overload Test: Offload OFF (expect capacity abort) ===", flush=True)
    off = _run_overload_mode(
        model_path=args.model,
        tp=args.tp,
        enable_offload=False,
        host_gb=0.0,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        ref_outputs=None,
    )
    ref_ids = off.pop("ref_ids", None)
    print(
        f"  Offload OFF: completed={off['completed_full']}, "
        f"aborts={off['stats']['abort_count']}, each={off['output_tokens_each']}",
        flush=True,
    )

    print(
        "=== Overload Test: Offload ON (expect retract & restore, 3/3 exact complete) ===",
        flush=True,
    )
    on = _run_overload_mode(
        model_path=args.model,
        tp=args.tp,
        enable_offload=True,
        host_gb=args.host_gb,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        ref_outputs=ref_ids,
    )
    on.pop("ref_ids", None)
    print(
        f"  Offload ON:  completed={on['completed_full']}, "
        f"exact_match={on['exact_match_each']}, "
        f"retractions={on['stats']['retraction_count']}, restores={on['stats']['restore_count']}, "
        f"aborts={on['stats']['abort_count']}, each={on['output_tokens_each']}",
        flush=True,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "tp": args.tp,
                "fair_hbm_resident": {"offload_off": fair_off, "offload_on": fair_on},
                "prompt_tokens": len(prompts[0]),
                "max_new_tokens": args.max_new_tokens,
                "device_lcm_blocks": 8,
                "offload_off": off,
                "offload_on": on,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
