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

"""Generate deterministic, replayable multi-turn tool-calling Agent traces."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

SYSTEM_HEADER = (
    "你是一名智能计算系统工程师 Agent，负责在 Ascend 910C 推理集群上分析性能瓶颈、"
    "阅读日志、调用工具验证假设并给出优化方案。你可以使用以下工具：\n"
    "1. read_file(path, start_line, end_line): 读取代码或日志片段。\n"
    "2. run_profiler(model, stage, tp): 采集算子与集合通信耗时剖面。\n"
    "3. query_cache_stats(port): 查询 L1 HBM 与 L2 Host 分层缓存命中、驱逐与 DMA 带宽。\n"
    "4. run_benchmark(config_id, concurrency): 运行可重放回归与性能对照。\n"
    "每次调用工具请输出 JSON 块 {\"tool\": ..., \"args\": ...}，收到工具返回后再继续分析。\n"
)

TOPIC_PARAGRAPHS = [
    "在混合架构 Qwen3.5 中，每四层包含三层 Gated DeltaNet (GDN) 线性注意力与一层传统多头注意力(MHA)。"
    "GDN 的递推状态尺寸固定且与序列长度无关，而 MHA 的 KV Cache 随上下文长度线性增长。",
    "在双芯片张量并行 TP=2 下，列并行投影切分输出通道，行并行投影需要跨芯片集合通信汇总隐藏状态。"
    "若使用 Full-K AllGather 方案，每层通信次数会增加一倍，且 MLP 中间维度通信量显著放大。",
    "在多会话并发的 Agent 工作负载中，用户会话在等待外部工具返回期间处于空闲状态。"
    "当活跃会话总上下文超出 HBM 容量时，分层缓存可将冷前缀写回 Kunpeng 主机内存，下一轮按层预取恢复。",
    "采用 Chunked Prefill 可以将长输入拆分为固定大小的块，避免单个长 Prefill 长时间阻塞正在进行 Decode 的并发请求，"
    "但块过小会降低计算密度并增加调度开销，需要针对 TTFT 敏感与高吞吐场景分别权衡。",
    "在 Ascend 910C 上，原生 CANN Cube 矩阵乘针对大矩阵做了硬件流水优化，而固定小分块的 Triton 归约内核虽然"
    "保证批打包逐位一致，却可能显著拉长 Prefill 与大批量 Decode 的计算耗时。",
]


def _exact_token_block(tokenizer: Any, seed_text: str, target_tokens: int) -> list[int]:
    ids = tokenizer.encode(seed_text, add_special_tokens=False)
    idx = 0
    while len(ids) < target_tokens:
        chunk = (
            f"\n[段{idx}] "
            + TOPIC_PARAGRAPHS[idx % len(TOPIC_PARAGRAPHS)]
            + f" 采样序号={idx}，上下文记录持续增长用于验证多轮前缀复用与缓存换出换回。"
        )
        ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
        idx += 1
    return ids[:target_tokens]


def build_trace(
    *,
    tokenizer_path: str,
    name: str,
    num_sessions: int,
    concurrency: int,
    turns_per_session: int,
    system_tokens: int,
    init_user_tokens: int,
    tool_return_tokens: int,
    output_tokens_per_turn: list[int],
    tool_wait_range_s: tuple[float, float],
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    shared_sys = _exact_token_block(tokenizer, SYSTEM_HEADER, system_tokens)

    sessions: list[dict[str, Any]] = []
    for s_idx in range(num_sessions):
        session_id = f"{name}_S{s_idx:03d}"
        prefix = list(shared_sys)
        user_init = _exact_token_block(
            tokenizer,
            f"\n[Session {session_id}][User Turn 0] 请诊断任务 #{s_idx} 在 Ascend 910C 上的推理延迟问题，先调用工具收集日志。",
            init_user_tokens,
        )
        prefix.extend(user_init)

        turns: list[dict[str, Any]] = []
        for t_idx in range(turns_per_session):
            out_toks = output_tokens_per_turn[min(t_idx, len(output_tokens_per_turn) - 1)]
            is_last = t_idx == turns_per_session - 1
            wait_s = 0.0 if is_last else round(rng.uniform(*tool_wait_range_s), 3)
            turns.append(
                {
                    "turn_idx": t_idx,
                    "input_ids": list(prefix),
                    "prompt_tokens": len(prefix),
                    "max_new_tokens": int(out_toks),
                    "tool_name": None if is_last else ["read_file", "run_profiler", "query_cache_stats", "run_benchmark"][t_idx % 4],
                    "tool_wait_s": wait_s,
                }
            )
            if not is_last:
                # Deterministic fixed assistant tool-call + tool return for fair cross-config replay.
                tool_name = turns[-1]["tool_name"]
                tool_block = _exact_token_block(
                    tokenizer,
                    f"\n[Assistant ToolCall {t_idx}] {{\"tool\": \"{tool_name}\", \"args\": {{\"session\": \"{session_id}\", \"step\": {t_idx}}}}}\n"
                    f"[Tool Result {t_idx}] 执行完成，返回指标日志与上下文数据如下：",
                    tool_return_tokens,
                )
                prefix.extend(tool_block)

        sessions.append(
            {
                "session_id": session_id,
                "arrival_delay_s": round(rng.uniform(0.0, 0.25 * min(s_idx, concurrency)), 3) if s_idx > 0 else 0.0,
                "turns": turns,
            }
        )

    return {
        "name": name,
        "seed": seed,
        "tokenizer_path": tokenizer_path,
        "mode": "fixed_tool_return_and_wait",
        "num_sessions": num_sessions,
        "concurrency": concurrency,
        "turns_per_session": turns_per_session,
        "total_turns": num_sessions * turns_per_session,
        "system_tokens": system_tokens,
        "init_user_tokens": init_user_tokens,
        "tool_return_tokens": tool_return_tokens,
        "output_tokens_per_turn": output_tokens_per_turn,
        "tool_wait_range_s": list(tool_wait_range_s),
        "sessions": sessions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default=os.path.join(os.environ.get("MODELS_DIR", os.path.expanduser("~/models")), "Qwen3.5-4B"))
    parser.add_argument("--out-dir", type=Path, default=Path("test/aics/hw4/traces"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    presets = [
        dict(
            name="agent_low",
            num_sessions=5,
            concurrency=2,
            turns_per_session=4,
            system_tokens=512,
            init_user_tokens=512,
            tool_return_tokens=512,
            output_tokens_per_turn=[64, 64, 64, 128],
            tool_wait_range_s=(0.4, 0.8),
            seed=42,
        ),
        dict(
            name="agent_high",
            num_sessions=16,
            concurrency=8,
            turns_per_session=4,
            system_tokens=512,
            init_user_tokens=512,
            tool_return_tokens=512,
            output_tokens_per_turn=[64, 64, 64, 128],
            tool_wait_range_s=(0.5, 1.0),
            seed=100,
        ),
        dict(
            name="agent_ttft",
            num_sessions=10,
            concurrency=4,
            turns_per_session=4,
            system_tokens=512,
            init_user_tokens=1024,
            tool_return_tokens=512,
            output_tokens_per_turn=[48, 48, 48, 96],
            tool_wait_range_s=(0.3, 0.6),
            seed=202,
        ),
        dict(
            name="agent_throughput",
            num_sessions=24,
            concurrency=12,
            turns_per_session=4,
            system_tokens=512,
            init_user_tokens=512,
            tool_return_tokens=512,
            output_tokens_per_turn=[96, 96, 96, 192],
            tool_wait_range_s=(0.5, 1.2),
            seed=303,
        ),
    ]

    for p in presets:
        trace = build_trace(tokenizer_path=args.tokenizer, **p)
        out_path = args.out_dir / f"{p['name']}.json"
        out_path.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
        t0 = trace["sessions"][0]["turns"]
        lens = [t["prompt_tokens"] for t in t0]
        print(
            f"Generated {out_path}: sessions={trace['num_sessions']}, concurrency={trace['concurrency']}, "
            f"total_turns={trace['total_turns']}, turn_prompt_lens={lens}"
        )

    # 5. Zero-prefix-reuse short single-turn boundary trace (32 unique prompts, 256t in, 48t out, c=8)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rng = random.Random(777)
    noreuse_sessions = []
    for i in range(32):
        text = (
            f"独立无复用短任务编号#{i:03d}随机盐{rng.randint(100000, 999999)}："
            f"请简述第{i}号硬件模块的状态检查要点。"
        )
        ids = tok.encode(text, add_special_tokens=False)
        while len(ids) < 256:
            ids.extend(
                tok.encode(
                    f" 独特片段{i}_{len(ids)}_{rng.randint(1000, 9999)}：测试无前缀复用边界退化场景。",
                    add_special_tokens=False,
                )
            )
        noreuse_sessions.append(
            {
                "session_id": f"noreuse_S{i:03d}",
                "arrival_delay_s": round(rng.uniform(0.0, 0.3), 3),
                "turns": [
                    {
                        "turn_idx": 0,
                        "input_ids": ids[:256],
                        "prompt_tokens": 256,
                        "max_new_tokens": 48,
                        "tool_name": None,
                        "tool_wait_s": 0.0,
                    }
                ],
            }
        )
    boundary_trace = {
        "name": "boundary_noreuse",
        "seed": 777,
        "tokenizer_path": args.tokenizer,
        "mode": "zero_prefix_reuse_short_burst",
        "num_sessions": 32,
        "concurrency": 8,
        "turns_per_session": 1,
        "total_turns": 32,
        "sessions": noreuse_sessions,
    }
    bnd_path = args.out_dir / "boundary_noreuse.json"
    bnd_path.write_text(json.dumps(boundary_trace, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {bnd_path}: sessions=32, concurrency=8, total_turns=32, turn_prompt_lens=[256]")


if __name__ == "__main__":
    main()
