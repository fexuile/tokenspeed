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

"""Shared helpers for AICS HW3 Host Offloading tests, benchmarks, and interactive demos."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any


def default_model_08b() -> str:
    return os.environ.get(
        "HW3_MODEL_08B",
        str(Path.home() / "models" / "Qwen3.5-0.8B"),
    )


def default_model_4b() -> str:
    return os.environ.get(
        "HW3_MODEL_4B",
        str(Path.home() / "models" / "Qwen3.5-4B"),
    )


SESSION_DOCUMENTS: dict[str, str] = {
    "A": (
        "【技术档案 A：分层推理缓存系统】在大语言模型推理服务中，显存（HBM）带宽极高但容量昂贵且有限，"
        "主机内存（Host DRAM）容量充裕但需要经过总线与 DMA 引擎搬运数据。当多轮对话或多个长文档会话交替到达时，"
        "若仅保留单级 HBM 缓存，一旦活跃工作集超过设备缓存块上限，旧会话的历史 KV 与递推状态就会被直接驱逐，"
        "下一轮追问不得不从头重算整段长上下文，导致首字延迟（TTFT）剧烈升高。通过引入 HBM 与 Host Pinned 内存构成的两级缓存，"
        "系统可以在后台写流（write_stream）异步将已完成前缀卸载到主机锁页内存，安全释放 HBM 块供新会话复用；"
        "当旧会话再次提问时，再通过高优先级读流（load_stream）按层恢复缓存并由事件（Event）同步计算流。"
    ),
    "B": (
        "【技术档案 B：混合注意力状态边界】Qwen3.5 采用每四层插入一层标准分组查询注意力（GQA）、其余三层采用门控线性注意力"
        "（Gated DeltaNet，简称 GDN）配搭短因果卷积（宽度为 4）的混合架构。标准注意力的 KV 缓存具有严格的位置可加性，"
        "任意 128-token 页边界均可独立索引与恢复；而 GDN 的 FP32 递推矩阵状态与 BF16 卷积历史窗口属于压缩马尔可夫状态，"
        "只记录某一时刻的累积摘要，无法通过切片回退到更早的中间位置。因此调度器仅在完整提示词结束、自然检查点或抢占挂起时发布状态快照。"
    ),
    "C": (
        "【技术档案 C：张量并行下的缓存协同】在双芯片张量并行（TP=2）配置下，两个 rank 运行完全镜像的确定性 C++ 调度器，"
        "共享相同的链式前缀哈希、块表槽位编号与淘汰决策，而物理张量按注意力头和卷积通道均匀切分在各自芯片的 HBM 与本地锁页内存中。"
        "因此每个 rank 独立执行本分片的 D2H 卸载与 H2D 恢复，无需跨芯片搬运历史状态，单 rank 传输字节数恰好降为单芯片模式的一半。"
    ),
    "D": (
        "【技术档案 D：容量淘汰与抢占恢复】当并发解码导致设备空闲块不足以支撑下一步生成时，调度器若关闭快照池只能中止（Abort）受害请求；"
        "而在启用 Host L2 与抢占快照池（Retraction Snapshot Pool）后，已对齐前缀直接固定在 Host L2，末尾未满页的键值与槽位元数据"
        "导出至快照池，待前序请求释放空间后再完整恢复断点继续解码，实现零重算、零中断的弹性容量扩展。"
    ),
    "E": (
        "【技术档案 E：算子流水与带宽分析】在昇腾 910 平台上，锁页主机内存与 HBM 之间的异步拷贝通过独立流执行。"
        "在低复用场景下，D2H 写回与前向计算高度重叠，几乎不增加在线请求的首字延迟；而在高复用且工作集超出 HBM 容量的多会话场景中，"
        "几毫秒的 H2D DMA 恢复即可替代上千毫秒的长序列重算，显著降低首字延迟并提升整体吞吐。"
    ),
    "F": (
        "【技术档案 F：主机预算与缓存颠簸】二级缓存的收益取决于主机缓存容量能否容纳活跃工作集。如果主机预算过小、恰好小于轮询会话总块数，"
        "每次新卸载都会按访问价值与时间戳驱逐尚未被复用的旧块，形成缓存颠簸（Thrashing）：此时命中率退化为零，请求仍可通过未命中回退路径"
        "从头重算保证结果正确，但无法获得延迟收益。因此合理规划设备与主机两级预算至关重要。"
    ),
}


def build_natural_session_tokens(
    tokenizer: Any,
    session_tag: str,
    prefix_tokens: int,
    question: str | None = None,
) -> list[int]:
    """Build deterministic, natural-Chinese prompt token IDs with an exact shared prefix length.

    Every call with the same ``(session_tag, prefix_tokens)`` produces the exact
    same first ``prefix_tokens`` token IDs, followed by the tokenized ``question``
    suffix when supplied.
    """
    base_doc = SESSION_DOCUMENTS.get(
        session_tag,
        f"【会话档案 {session_tag}】本段材料记录分布式推理系统的缓存实验编号 {session_tag}。",
    )
    repeated = f"会话标识[{session_tag}] 背景资料开始：\n" + "\n".join(
        f"第{idx + 1}节（会话 {session_tag}）：{base_doc}" for idx in range(48)
    )
    doc_ids = tokenizer.encode(repeated, add_special_tokens=False)
    if len(doc_ids) < prefix_tokens:
        factor = (prefix_tokens // max(len(doc_ids), 1)) + 2
        doc_ids = (doc_ids * factor)[:prefix_tokens]
    else:
        doc_ids = doc_ids[:prefix_tokens]

    if not question:
        return doc_ids

    suffix_text = (
        f"\n\n请基于以上【会话 {session_tag}】的技术资料简洁作答：{question}\n答："
    )
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    return doc_ids + suffix_ids


def make_engine(
    *,
    model_path: str,
    tp: int,
    max_total_tokens: int,
    enable_offload: bool,
    kvstore_size_gb: float = 1.0,
    enable_prefix_caching: bool = True,
    chunked_prefill_size: int = 1024,
    max_model_len: int = 4096,
    max_num_seqs: int = 4,
    retraction_snapshot_ratio: float | None = None,
    retraction_snapshot_max_requests: int = 0,
    retraction_snapshot_host_gb: float = 0.0,
    debug_force_retraction_interval: int = 0,
    io_backend: str = "kernel",
    log_level: str = "error",
):
    from tokenspeed.runtime.entrypoints.engine import Engine

    kwargs: dict[str, Any] = {
        "model": model_path,
        "device": "npu",
        "dtype": "bfloat16",
        "world_size": tp,
        "attn_tp_size": tp,
        "dense_tp_size": tp,
        "lm_head_tp_size": tp,
        "data_parallel_size": 1,
        "language_model_only": True,
        "skip_tokenizer_init": True,
        "kv_cache_dtype": "auto",
        "attention_backend": "mha",
        "sampling_backend": "greedy",
        "mamba_ssm_dtype": "float32",
        "enforce_eager": True,
        "disable_prefill_graph": True,
        "disable_pdl": True,
        "disable_autotune": True,
        "enable_prefix_caching": enable_prefix_caching,
        "disable_kvstore": not enable_offload,
        "kvstore_io_backend": io_backend,
        "seed": 0,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "max_total_tokens": max_total_tokens,
        "chunked_prefill_size": chunked_prefill_size,
        "prefix_granularity": 128,
        "debug_force_retraction_interval": debug_force_retraction_interval,
        "log_level": log_level,
    }
    if enable_offload:
        kwargs["kvstore_size"] = kvstore_size_gb
        if retraction_snapshot_ratio is not None:
            kwargs["retraction_snapshot_ratio"] = retraction_snapshot_ratio
        if retraction_snapshot_host_gb > 0:
            kwargs["retraction_snapshot_host_gb"] = retraction_snapshot_host_gb
        kwargs["retraction_snapshot_max_requests"] = (
            retraction_snapshot_max_requests
            if retraction_snapshot_max_requests > 0
            else max_num_seqs
        )
    else:
        kwargs["retraction_snapshot_ratio"] = (
            0.0 if retraction_snapshot_ratio is None else retraction_snapshot_ratio
        )
        if retraction_snapshot_max_requests > 0:
            kwargs["retraction_snapshot_max_requests"] = (
                retraction_snapshot_max_requests
            )
    return Engine(**kwargs)


def run_stream_generate(
    engine: Any,
    input_ids: list[int],
    *,
    max_new_tokens: int = 32,
    ignore_eos: bool = True,
    tokenizer: Any = None,
    echo_stream: bool = False,
) -> dict[str, Any]:
    """Run one streaming greedy generation and record TTFT, TPOT, E2E, and output tokens."""
    started = time.perf_counter()
    stream = engine.generate(
        input_ids=input_ids,
        sampling_params={
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
            "skip_special_tokens": False,
        },
        stream=True,
    )
    arrival_times: list[float] = []
    output_ids: list[int] = []
    printed_len = 0
    finish_reason: Any = None
    last_chunk: dict[str, Any] = {}
    for chunk in stream:
        now = time.perf_counter()
        last_chunk = chunk
        cur_ids = list(chunk.get("output_ids") or [])
        if len(cur_ids) > len(output_ids):
            added = len(cur_ids) - len(output_ids)
            arrival_times.extend([now] * added)
            output_ids = cur_ids
            if echo_stream and tokenizer is not None:
                decoded = tokenizer.decode(output_ids, skip_special_tokens=True)
                if len(decoded) > printed_len:
                    sys.stdout.write(decoded[printed_len:])
                    sys.stdout.flush()
                    printed_len = len(decoded)
        meta = chunk.get("meta_info") or {}
        if meta.get("finish_reason") is not None:
            finish_reason = meta.get("finish_reason")
    if echo_stream and tokenizer is not None:
        sys.stdout.write("\n")
        sys.stdout.flush()

    ended = arrival_times[-1] if arrival_times else time.perf_counter()
    ttft_ms = (
        (arrival_times[0] - started) * 1000.0
        if arrival_times
        else (ended - started) * 1000.0
    )
    e2e_ms = (ended - started) * 1000.0
    tpot_ms = (
        (arrival_times[-1] - arrival_times[0]) * 1000.0 / (len(output_ids) - 1)
        if len(output_ids) > 1
        else 0.0
    )
    meta = last_chunk.get("meta_info") or {}
    text = (
        tokenizer.decode(output_ids, skip_special_tokens=True)
        if tokenizer is not None
        else ""
    )
    return {
        "prompt_tokens": len(input_ids),
        "output_tokens": len(output_ids),
        "output_ids": output_ids,
        "text": text,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "cached_tokens": int(meta.get("cached_tokens", 0) or 0),
        "finish_reason": finish_reason,
    }


def wait_transfers_settled(engine: Any, timeout_s: float = 5.0) -> dict[str, Any]:
    """Poll cache_stats briefly until asynchronous D2H/H2D ACKs settle."""
    deadline = time.perf_counter() + timeout_s
    latest = engine.get_cache_stats()
    while time.perf_counter() < deadline:
        cs = latest.get("cache_stats") or {}
        sched = cs.get("scheduler") or {}
        host_exec = cs.get("host_executor") or {}
        if (
            not sched.get("transfers_in_flight")
            and int(host_exec.get("in_flight_transfers", 0)) == 0
        ):
            return latest
        time.sleep(0.02)
        latest = engine.get_cache_stats()
    return latest


def diff_cache_stats(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute a readable delta between two ``Engine.get_cache_stats()`` snapshots."""
    b_cs = before.get("cache_stats") or {}
    a_cs = after.get("cache_stats") or {}
    b_s = b_cs.get("scheduler") or {}
    a_s = a_cs.get("scheduler") or {}
    b_t = ((b_cs.get("host_executor") or {}).get("transfers")) or {}
    a_t = ((a_cs.get("host_executor") or {}).get("transfers")) or {}

    def s_delta(key: str) -> int:
        return int(a_s.get(key, 0)) - int(b_s.get(key, 0))

    def t_delta(kind: str) -> dict[str, float | int]:
        bk = b_t.get(kind) or {}
        ak = a_t.get(kind) or {}
        return {
            "ops": int(ak.get("ops", 0)) - int(bk.get("ops", 0)),
            "blocks": int(ak.get("blocks", 0)) - int(bk.get("blocks", 0)),
            "bytes": int(ak.get("bytes", 0)) - int(bk.get("bytes", 0)),
            "device_ms": float(ak.get("device_ms", 0.0))
            - float(bk.get("device_ms", 0.0)),
            "wall_ms": float(ak.get("wall_ms", 0.0)) - float(bk.get("wall_ms", 0.0)),
        }

    wb = t_delta("write_back")
    lb = t_delta("load_back")
    ss = t_delta("snapshot_store")
    sr = t_delta("snapshot_restore")
    return {
        "prefix_admissions": s_delta("prefix_admissions"),
        "device_prefix_hits": s_delta("device_prefix_hits"),
        "host_prefix_hits": s_delta("host_prefix_hits"),
        "prefix_misses": s_delta("prefix_misses"),
        "device_hit_tokens": s_delta("device_hit_tokens"),
        "host_hit_tokens": s_delta("host_hit_tokens"),
        "prefill_computed_tokens": s_delta("prefill_computed_tokens"),
        "state_junction_recompute_tokens": s_delta("state_junction_recompute_tokens"),
        "device_evictions": s_delta("device_evictions"),
        "host_evictions": s_delta("host_evictions"),
        "retraction_count": s_delta("retraction_count"),
        "restore_count": s_delta("restore_count"),
        "abort_count": s_delta("abort_count"),
        "write_back": wb,
        "load_back": lb,
        "snapshot_store": ss,
        "snapshot_restore": sr,
        "offload_bytes": int(wb["bytes"]) + int(ss["bytes"]),
        "restore_bytes": int(lb["bytes"]) + int(sr["bytes"]),
        "offload_dma_ms": float(wb["device_ms"]) + float(ss["device_ms"]),
        "restore_dma_ms": float(lb["device_ms"]) + float(sr["device_ms"]),
    }
