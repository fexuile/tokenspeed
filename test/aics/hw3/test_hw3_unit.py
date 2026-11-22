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

"""Unit tests for HW3 scheduler cache_stats, hybrid junction accounting, and float Host sizing."""

from __future__ import annotations

import argparse

import tokenspeed_scheduler as ts

from tokenspeed.runtime.cache.l2.sizing import gigabytes_to_lcm_blocks
from tokenspeed.runtime.utils.server_args import ServerArgs


def _hybrid_scheduler(
    *,
    device_lcm_blocks: int = 4,
    host_lcm_blocks: int = 4,
    snapshot_lcm_blocks: int = 2,
    max_scheduled_tokens: int = 64,
    page_granularity: int = 4,
) -> ts.Scheduler:
    """Build a real C++ Scheduler with hybrid Full + State cache groups."""
    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = page_granularity
    cfg.num_device_pages = device_lcm_blocks + 1
    cfg.num_host_pages = host_lcm_blocks + 1 if host_lcm_blocks > 0 else 0
    cfg.num_snapshot_pages = snapshot_lcm_blocks + 1
    cfg.max_retracted_requests = 2 if snapshot_lcm_blocks > 0 else 0
    cfg.max_scheduled_tokens = max_scheduled_tokens
    cfg.max_batch_size = 4
    cfg.enable_l3_storage = False
    cfg.disable_l2_cache = host_lcm_blocks <= 0
    cfg.disable_prefix_cache = False
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full_attention",
            block_granularity=page_granularity,
            total_pages=cfg.num_device_pages,
            attn_kind=ts.AttnKind.Full,
        ),
        ts.CacheGroupConfig(
            group_id="linear_attention",
            block_granularity=0,
            total_pages=cfg.num_device_pages,
            attn_kind=ts.AttnKind.State,
        ),
    ]
    return ts.Scheduler(cfg)


def _drive_to_completion(sched: ts.Scheduler, rid: str, tokens: list[int]) -> None:
    """Submit one prompt and drive its prefill chunks + finish + writeback/loadback ACKs."""
    spec = ts.RequestSpec()
    spec.request_id = rid
    spec.tokens = list(tokens)
    sched.submit_requests([spec])

    finished = False
    for _ in range(24):
        plan = sched.next_execution_plan()
        events = ts.ExecutionEvent()
        has_events = False
        for cache_op in plan.cache:
            if isinstance(cache_op, ts.Cache.WriteBackOp):
                has_events = True
                for op_id in cache_op.op_ids:
                    ev = ts.Cache.WriteBackDoneEvent()
                    ev.op_id = int(op_id)
                    events.add_event(ev)
            elif isinstance(cache_op, ts.Cache.LoadBackOp):
                has_events = True
                for op_id in cache_op.op_ids:
                    events.add_event(ts.Cache.LoadBackDoneEvent(int(op_id)))
        for fwd_op in plan.forward:
            num_ext = fwd_op.num_extends()
            for i, req_id in enumerate(fwd_op.request_ids):
                has_events = True
                if i < num_ext:
                    ext_ev = ts.ForwardEvent.ExtendResult()
                    ext_ev.request_id = req_id
                    done_len = int(fwd_op.extend_prefix_lens[i]) + int(
                        fwd_op.input_lengths[i]
                    )
                    ext_ev.tokens = [77] if done_len >= len(tokens) else []
                    events.add_event(ext_ev)
                    if done_len >= len(tokens) and not finished:
                        fin = ts.ForwardEvent.Finish()
                        fin.request_id = req_id
                        events.add_event(fin)
                        finished = True
                elif not finished:
                    fin = ts.ForwardEvent.Finish()
                    fin.request_id = req_id
                    events.add_event(fin)
                    finished = True
        if not has_events:
            break
        sched.advance(events)


def test_sub_gigabyte_kvstore_size_cli_parsing() -> None:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(["--model", "dummy", "--kvstore-size", "0.06"])
    assert abs(parsed.kvstore_size - 0.06) < 1e-9
    # Qwen3.5-0.8B TP=1 host LCM block is 12,582,912 bytes -> 0.06 GB = 4 blocks.
    blocks = gigabytes_to_lcm_blocks(0.06, host_lcm_block_bytes=12_582_912)
    assert blocks == 4


def test_scheduler_cache_stats_offload_restore_and_host_eviction() -> None:
    sched = _hybrid_scheduler(
        device_lcm_blocks=8,
        host_lcm_blocks=3,
        snapshot_lcm_blocks=2,
        max_scheduled_tokens=64,
        page_granularity=4,
    )
    init = sched.cache_stats()
    assert init["device_total_lcm_blocks"] == 8
    assert init["host_total_lcm_blocks"] == 3
    assert init["snapshot_total_lcm_blocks"] == 2

    prompt_a = [100 + i for i in range(8)]
    _drive_to_completion(sched, "req-a1", prompt_a)
    after_a = sched.cache_stats()
    assert after_a["prefix_admissions"] == 1
    assert after_a["prefix_misses"] == 1
    assert after_a["host_cached_blocks"] > 0

    # Clear Device L1 only, keeping Host L2 intact -> extension of A hits Host L2!
    assert sched.clear_l1_cache()
    _drive_to_completion(sched, "req-a2", prompt_a + [901, 902, 903, 904])
    after_restore = sched.cache_stats()
    assert after_restore["host_prefix_hits"] == 1
    assert after_restore["host_hit_tokens"] == 8

    # Overflow 3-block Host L2 with four more distinct 8-token prefixes -> host_evictions > 0.
    for idx in range(4):
        other = [(idx + 2) * 1000 + i for i in range(8)]
        _drive_to_completion(sched, f"req-fill-{idx}", other)
    after_overflow = sched.cache_stats()
    assert after_overflow["host_evictions"] > 0


def test_scheduler_hybrid_state_junction_recompute_counter() -> None:
    # Chunk size 4 on an 8-token prompt: chunk 1 [0..4) publishes Full KV at 4
    # (kChunk), while State only publishes its checkpoint at 8 (kFinal).
    sched = _hybrid_scheduler(
        device_lcm_blocks=6,
        host_lcm_blocks=6,
        snapshot_lcm_blocks=2,
        max_scheduled_tokens=4,
        page_granularity=4,
    )
    base_8 = [300 + i for i in range(8)]
    _drive_to_completion(sched, "r1", base_8)

    # Request r2 shares only the first 4 tokens + new 2-token suffix:
    # Full KV matches 4, but State has no checkpoint at 4 -> junction recompute = 4!
    diverged = base_8[:4] + [801, 802]
    _drive_to_completion(sched, "r2", diverged)
    stats_r2 = sched.cache_stats()
    assert stats_r2["state_junction_recompute_tokens"] == 4

    # Request r2 cut its first chunk at the 4-token junction and published a State checkpoint,
    # so Request r3 sharing those same 4 tokens now hits BOTH KV and State at 4!
    diverged_again = base_8[:4] + [901, 902]
    _drive_to_completion(sched, "r3", diverged_again)
    stats_r3 = sched.cache_stats()
    assert stats_r3["device_hit_tokens"] + stats_r3["host_hit_tokens"] >= 4
    assert stats_r3["state_junction_recompute_tokens"] == 4
