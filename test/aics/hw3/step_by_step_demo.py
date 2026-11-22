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

"""Step-by-step HTTP client and interactive REPL for experiencing Offload vs No-Offload."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any

from aics.hw3.hw3_common import (
    SESSION_DOCUMENTS,
    default_model_08b,
    diff_cache_stats,
    make_engine,
    run_stream_generate,
    wait_transfers_settled,
)
from transformers import AutoTokenizer


def build_interactive_chat_tokens(
    tokenizer: Any,
    session_tag: str,
    prefix_tokens: int = 2048,
    followup_question: str | None = None,
) -> list[int]:
    """Build Qwen3.5 chat-formatted tokens whose Turn-1 prompt ends at exact ``prefix_tokens``.

    - When ``followup_question`` is ``None`` (Turn 1 / seed), the returned prompt has
      exact length ``prefix_tokens`` and ends with ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``,
      so prefill publishes both Attention KV and GDN/Conv state checkpoints right at ``prefix_tokens``.
    - When ``followup_question`` is given (Turn 2 / ask), the returned prompt starts with the
      exact same ``prefix_tokens`` token IDs and appends a second user chat turn, hitting the
      ``prefix_tokens`` checkpoint in Host L2 and generating fluent Chinese answers.
    """
    base_doc = SESSION_DOCUMENTS.get(
        session_tag,
        f"【会话档案 {session_tag}】本段材料记录分布式推理系统的缓存实验编号 {session_tag}。",
    )
    header_ids = tokenizer.encode(
        f"<|im_start|>user\n请阅读以下【会话 {session_tag}】技术档案：\n",
        add_special_tokens=False,
    )
    closing_ids = tokenizer.encode(
        f"\n\n请用两句话概括【会话 {session_tag}】的核心机制。<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    body_budget = prefix_tokens - len(header_ids) - len(closing_ids)
    if body_budget <= 0:
        raise ValueError(f"prefix_tokens={prefix_tokens} too small for chat template")

    repeated = "\n".join(
        f"第{idx + 1}节（会话 {session_tag}）：{base_doc}" for idx in range(64)
    )
    body_ids = tokenizer.encode(repeated, add_special_tokens=False)
    if len(body_ids) < body_budget:
        factor = (body_budget // max(len(body_ids), 1)) + 2
        body_ids = (body_ids * factor)[:body_budget]
    else:
        body_ids = body_ids[:body_budget]

    turn1_ids = header_ids + body_ids + closing_ids
    assert len(turn1_ids) == prefix_tokens

    if not followup_question:
        return turn1_ids

    turn2_suffix = (
        f"已读完【会话 {session_tag}】技术档案并掌握其核心机制。<|im_end|>\n"
        f"<|im_start|>user\n结合上述【会话 {session_tag}】资料简洁回答：{followup_question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return turn1_ids + tokenizer.encode(turn2_suffix, add_special_tokens=False)


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_stream_generate(
    server_url: str,
    input_ids: list[int],
    tokenizer: Any,
    *,
    max_new_tokens: int = 80,
    echo_stream: bool = True,
) -> dict[str, Any]:
    """Stream tokens from ``/generate`` so token IDs match exact prefix boundaries."""
    url = f"{server_url.rstrip('/')}/generate"
    payload = {
        "input_ids": input_ids,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": False,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    printed = ""
    meta: dict[str, Any] = {}
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            now = time.perf_counter()
            text = chunk.get("text") or ""
            meta = chunk.get("meta_info") or meta
            cur_tokens = int(meta.get("completion_tokens", 0) or 0)
            if text and len(text) > len(printed):
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                delta = text[len(printed) :]
                printed = text
                if echo_stream:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
            elif cur_tokens > completion_tokens:
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
            completion_tokens = max(completion_tokens, cur_tokens)
    if echo_stream:
        sys.stdout.write("\n")
        sys.stdout.flush()
    ended = last_token_at or time.perf_counter()
    ttft_ms = ((first_token_at or ended) - started) * 1000.0
    tpot_ms = (
        (ended - first_token_at) * 1000.0 / max(completion_tokens - 1, 1)
        if first_token_at is not None and completion_tokens > 1
        else 0.0
    )
    return {
        "prompt_tokens": len(input_ids),
        "output_tokens": completion_tokens,
        "text": printed,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": (ended - started) * 1000.0,
        "cached_tokens": int(meta.get("cached_tokens", 0) or 0),
    }


def print_stats_card(state: dict[str, Any], title: str = "当前缓存状态") -> None:
    cs = state.get("cache_stats") or {}
    sched = cs.get("scheduler") or {}
    host_exec = cs.get("host_executor") or {}
    transfers = host_exec.get("transfers") or {}
    wb = transfers.get("write_back") or {}
    lb = transfers.get("load_back") or {}
    hbm = cs.get("hbm") or {}
    print(f"\n┌── {title} ──────────────────────────────────────────────")
    print(
        f"│ HBM 块池 (Device LCM): 总计 {sched.get('device_total_lcm_blocks', 0)} 块 | "
        f"空闲 {sched.get('device_empty_lcm_blocks', 0)} | "
        f"仅缓存 {sched.get('device_cached_only_lcm_blocks', 0)} | "
        f"可分配 {sched.get('device_available_lcm_blocks', 0)} | "
        f"设备驱逐 {sched.get('device_evictions', 0)} 次"
    )
    print(
        f"│ Host L2 池 (Pinned):   启用={host_exec.get('l2_enabled', False)} | "
        f"已用 {sched.get('host_used_lcm_blocks', 0)}/{sched.get('host_total_lcm_blocks', 0)} 块 "
        f"({float(host_exec.get('host_l2_bytes', 0)) / 1e6:.1f} MB) | "
        f"缓存子块 {sched.get('host_cached_blocks', 0)} | "
        f"Host 淘汰 {sched.get('host_evictions', 0)} 次"
    )
    print(
        f"│ 命中统计:              准入 {sched.get('prefix_admissions', 0)} 次 | "
        f"Device 命中 {sched.get('device_prefix_hits', 0)} ({sched.get('device_hit_tokens', 0)} tok) | "
        f"Host 命中 {sched.get('host_prefix_hits', 0)} ({sched.get('host_hit_tokens', 0)} tok) | "
        f"未命中 {sched.get('prefix_misses', 0)}"
    )
    print(
        f"│ 累计 DMA 搬运:         D2H 卸载 {float(wb.get('bytes', 0)) / 1e6:.2f} MB "
        f"(硬件耗时 {float(wb.get('device_ms', 0.0)):.2f} ms) | "
        f"H2D 恢复 {float(lb.get('bytes', 0)) / 1e6:.2f} MB "
        f"(硬件耗时 {float(lb.get('device_ms', 0.0)):.2f} ms)"
    )
    if hbm:
        print(
            f"│ HBM 显存水位:          allocated={float(hbm.get('allocated_bytes', 0)) / (1024**3):.2f} GiB, "
            f"reserved={float(hbm.get('reserved_bytes', 0)) / (1024**3):.2f} GiB"
        )
    print("└──────────────────────────────────────────────────────────────────────")


def _run_http_command(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ctrl = args.control_url.rstrip("/")

    if args.command == "stats":
        print_stats_card(_http_json(f"{ctrl}/cache_stats"))
        return

    if args.command == "step1-seed":
        before = _http_json(f"{ctrl}/cache_stats")
        ids = build_interactive_chat_tokens(
            tokenizer, args.session, args.prefix_tokens, None
        )
        print(
            f">>> [Step 1] 发送会话 {args.session} 初次长文档请求 "
            f"(精确 {len(ids)} tokens 前缀检查点)...",
            flush=True,
        )
        sys.stdout.write("模型生成: ")
        res = _http_stream_generate(
            args.server_url, ids, tokenizer, max_new_tokens=args.max_new_tokens
        )
        time.sleep(0.15)
        after = _http_json(f"{ctrl}/cache_stats")
        delta = diff_cache_stats(before, after)
        print(
            f"--- 耗时统计: TTFT = {res['ttft_ms']:.1f} ms | TPOT = {res['tpot_ms']:.1f} ms/tok | "
            f"本轮卸载到 Host = {delta['offload_bytes'] / 1e6:.2f} MB"
        )
        print_stats_card(after, "Step 1 完成后缓存状态")
        return

    if args.command == "step2-evict":
        before = _http_json(f"{ctrl}/cache_stats")
        print(
            ">>> [Step 2] 连续发送 B、C、D、E 四个 2048-token 长文档会话，挤满 8192-token HBM 池，迫使会话 A 从显存驱逐...",
            flush=True,
        )
        for tag in ("B", "C", "D", "E"):
            ids = build_interactive_chat_tokens(tokenizer, tag, 2048, None)
            sys.stdout.write(f"  [会话 {tag}] 生成: ")
            res = _http_stream_generate(
                args.server_url, ids, tokenizer, max_new_tokens=32
            )
            print(f"             (TTFT={res['ttft_ms']:.1f} ms)")
        time.sleep(0.15)
        after = _http_json(f"{ctrl}/cache_stats")
        delta = diff_cache_stats(before, after)
        print(
            f"--- Step 2 汇总: HBM 发生驱逐 {delta['device_evictions']} 次 | "
            f"累计新卸载到 Host = {delta['offload_bytes'] / 1e6:.2f} MB"
        )
        print_stats_card(after, "Step 2 显存换出后缓存状态")
        return

    if args.command == "step3-ask":
        before = _http_json(f"{ctrl}/cache_stats")
        ids = build_interactive_chat_tokens(
            tokenizer, args.session, args.prefix_tokens, args.question
        )
        print(
            f">>> [Step 3] 回到已被挤出 HBM 的会话 {args.session}，基于同一 {args.prefix_tokens}-token 长背景追问：\n"
            f"    问题：{args.question}",
            flush=True,
        )
        sys.stdout.write("模型生成: ")
        res = _http_stream_generate(
            args.server_url, ids, tokenizer, max_new_tokens=args.max_new_tokens
        )
        time.sleep(0.15)
        after = _http_json(f"{ctrl}/cache_stats")
        delta = diff_cache_stats(before, after)
        print(
            f"\n=== 关键对比指标 ===\n"
            f"  首字延迟 (TTFT):      {res['ttft_ms']:.1f} ms\n"
            f"  解码速度 (TPOT):      {res['tpot_ms']:.1f} ms/token\n"
            f"  Host 缓存命中 token:  {delta['host_hit_tokens']} tokens (host_hits=+{delta['host_prefix_hits']})\n"
            f"  实际重算/新算 token:  {delta['prefill_computed_tokens']} tokens\n"
            f"  Host->HBM 恢复流量:   {delta['restore_bytes'] / 1e6:.2f} MB (硬件 DMA 耗时 {delta['restore_dma_ms']:.2f} ms)"
        )
        print_stats_card(after, "Step 3 追问完成后缓存状态")
        return


def _run_interactive_repl(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    enable_offload = args.mode == "offload"
    print(
        f"正在启动本地交互式 Engine (mode={args.mode}, max_total_tokens={args.max_total_tokens}, "
        f"host_gb={args.host_gb if enable_offload else 0.0})...",
        flush=True,
    )
    engine = make_engine(
        model_path=args.model,
        tp=args.tp,
        max_total_tokens=args.max_total_tokens,
        enable_offload=enable_offload,
        kvstore_size_gb=args.host_gb,
        chunked_prefill_size=2048,
        max_num_seqs=4,
    )
    try:
        # Warm up both 2048-token prefill and ~2100-token 2-chunk prefill so timing reflects pure compute/DMA
        warm1 = build_interactive_chat_tokens(tokenizer, "W", 2048, None)
        run_stream_generate(engine, warm1, max_new_tokens=4, ignore_eos=True)
        warm2 = build_interactive_chat_tokens(tokenizer, "W2", 2048, "预热")
        run_stream_generate(engine, warm2, max_new_tokens=4, ignore_eos=True)
        engine.flush_cache()
        wait_transfers_settled(engine)

        print(
            "\n======================================================================\n"
            f"  TokenSpeed HW3 交互式实验室（当前模式：{'开启 Host Offload' if enable_offload else '关闭 Host Offload'}）\n"
            "  内置长文档会话：A / B / C / D / E / F（默认每篇 2048 tokens，HBM 总容量仅 8192 tokens = 4 篇上限）\n"
            "  可用命令：\n"
            "    seed A            -> 阅读会话 A 的 2048-token 长文档并建立检查点\n"
            "    evict             -> 连续运行 B, C, D, E 四个长会话，将会话 A 挤出 HBM\n"
            "    ask A <你的问题>   -> 对会话 A 追问，实时流式打印中文回答与 TTFT / DMA 恢复指标\n"
            "    docs              -> 查看 A~F 各会话长文档摘要\n"
            "    stats             -> 查看当前 HBM 块池、Host L2 池与 DMA 搬运统计\n"
            "    flush             -> 清空缓存\n"
            "    quit              -> 退出\n"
            "======================================================================",
            flush=True,
        )
        while True:
            try:
                line = input(f"\n[{args.mode}]> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("quit", "exit", "q"):
                break
            if line == "docs":
                for k, v in SESSION_DOCUMENTS.items():
                    print(f"  [{k}] {v[:72]}...")
                continue
            if line == "stats":
                print_stats_card(wait_transfers_settled(engine))
                continue
            if line == "flush":
                ok = engine.flush_cache()
                print(f"flush_cache={ok}")
                print_stats_card(wait_transfers_settled(engine))
                continue
            if line == "evict":
                before = wait_transfers_settled(engine)
                for tag in ("B", "C", "D", "E"):
                    ids = build_interactive_chat_tokens(tokenizer, tag, 2048, None)
                    sys.stdout.write(f"  [会话 {tag}] ")
                    r = run_stream_generate(
                        engine,
                        ids,
                        max_new_tokens=32,
                        ignore_eos=False,
                        tokenizer=tokenizer,
                        echo_stream=True,
                    )
                    print(f"    (TTFT={r['ttft_ms']:.1f} ms)")
                after = wait_transfers_settled(engine)
                d = diff_cache_stats(before, after)
                print(
                    f"-> 已挤满 HBM：device_evictions=+{d['device_evictions']}, "
                    f"D2H offload=+{d['offload_bytes'] / 1e6:.2f} MB"
                )
                continue
            parts = line.split(maxsplit=2)
            cmd = parts[0].lower()
            if cmd == "seed" and len(parts) >= 2:
                tag = parts[1].upper()
                before = wait_transfers_settled(engine)
                ids = build_interactive_chat_tokens(tokenizer, tag, 2048, None)
                sys.stdout.write(f"[会话 {tag} 初次生成] ")
                r = run_stream_generate(
                    engine,
                    ids,
                    max_new_tokens=64,
                    ignore_eos=False,
                    tokenizer=tokenizer,
                    echo_stream=True,
                )
                after = wait_transfers_settled(engine)
                d = diff_cache_stats(before, after)
                print(
                    f"  TTFT={r['ttft_ms']:.1f} ms | TPOT={r['tpot_ms']:.1f} ms/tok | "
                    f"D2H offload=+{d['offload_bytes'] / 1e6:.2f} MB"
                )
                continue
            if cmd == "ask" and len(parts) >= 3:
                tag = parts[1].upper()
                question = parts[2]
                before = wait_transfers_settled(engine)
                ids = build_interactive_chat_tokens(tokenizer, tag, 2048, question)
                sys.stdout.write(f"[会话 {tag} 回答] ")
                r = run_stream_generate(
                    engine,
                    ids,
                    max_new_tokens=96,
                    ignore_eos=False,
                    tokenizer=tokenizer,
                    echo_stream=True,
                )
                after = wait_transfers_settled(engine)
                d = diff_cache_stats(before, after)
                print(
                    f"  TTFT={r['ttft_ms']:.1f} ms | TPOT={r['tpot_ms']:.1f} ms/tok | "
                    f"Device命中={d['device_hit_tokens']} tok | Host恢复={d['host_hit_tokens']} tok | "
                    f"重算/新算={d['prefill_computed_tokens']} tok | "
                    f"H2D流量={d['restore_bytes'] / 1e6:.2f} MB ({d['restore_dma_ms']:.2f} ms)"
                )
                continue
            print(
                "未知命令，请输入 seed A / evict / ask A <问题> / stats / docs / flush / quit"
            )
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("stats", "step1-seed", "step2-evict", "step3-ask"):
        p = sub.add_parser(name)
        p.add_argument("--server-url", default="http://127.0.0.1:31905")
        p.add_argument("--control-url", default="http://127.0.0.1:31906")
        p.add_argument("--model", default=default_model_08b())
        if name in ("step1-seed", "step3-ask"):
            p.add_argument("--session", default="A")
            p.add_argument("--prefix-tokens", type=int, default=2048)
            p.add_argument("--max-new-tokens", type=int, default=80)
        if name == "step3-ask":
            p.add_argument(
                "--question",
                default="当旧会话被挤出显存后再次提问，没有二级缓存会导致什么后果？",
            )

    repl = sub.add_parser("repl")
    repl.add_argument("--mode", choices=("offload", "no-offload"), required=True)
    repl.add_argument("--model", default=default_model_08b())
    repl.add_argument("--tp", type=int, choices=(1, 2), default=1)
    repl.add_argument("--max-total-tokens", type=int, default=8192)
    repl.add_argument("--host-gb", type=float, default=1.0)

    args = parser.parse_args()
    if args.command == "repl":
        _run_interactive_repl(args)
    else:
        _run_http_command(args)


if __name__ == "__main__":
    main()
