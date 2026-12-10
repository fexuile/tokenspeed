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

"""Replayable multi-turn Agent workload benchmark with /cache_stats and NPU/Host resource monitoring."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp
import psutil
from aics.hw3.hw3_common import diff_cache_stats


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return float(xs[f])
    return float(xs[f] + (xs[c] - xs[f]) * (k - f))


def _summarize(values: list[float]) -> dict[str, Any]:
    n = len(values)
    res: dict[str, Any] = {
        "n": n,
        "mean": round(statistics.fmean(values), 3) if n else 0.0,
        "median": round(statistics.median(values), 3) if n else 0.0,
        "p95": round(_percentile(values, 95.0), 3) if n else 0.0,
        "min": round(min(values), 3) if n else 0.0,
        "max": round(max(values), 3) if n else 0.0,
    }
    if n < 20:
        res["p95_warning"] = f"sample_size_below_20 (n={n})"
    return res


class ResourceMonitor:
    """Background 1s sampler for NPU AICore/HBM (via npu-smi) and Host CPU/RAM."""

    def __init__(self, chip_ids: list[int], interval_s: float = 1.0) -> None:
        self.chip_ids = set(chip_ids)
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def _poll_npu_smi(self) -> dict[int, dict[str, float]]:
        out: dict[int, dict[str, float]] = {}
        try:
            txt = subprocess.check_output(
                ["npu-smi", "info"], stderr=subprocess.DEVNULL, text=True, timeout=3
            )
        except Exception:
            return out
        # Parse chip lines: | chip phy_id | bus_id | aicore(%) mem_used/tot hbm_used/tot |
        pat = re.compile(
            r"^\|\s*(\d+)\s+(\d+)\s+\|\s*[0-9A-Fa-f:.]+\s+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|"
        )
        for line in txt.splitlines():
            m = pat.match(line.strip())
            if not m:
                continue
            phy_id = int(m.group(2))
            if self.chip_ids and phy_id not in self.chip_ids:
                continue
            out[phy_id] = {
                "aicore_pct": float(m.group(3)),
                "hbm_used_mb": float(m.group(4)),
                "hbm_total_mb": float(m.group(5)),
            }
        return out

    def _run(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            t0 = time.monotonic()
            vm = psutil.virtual_memory()
            ts_rss_mb = 0.0
            for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
                try:
                    cmd = " ".join(proc.info.get("cmdline") or [])
                    if "tokenspeed" in cmd or "smg_grpc_servicer" in cmd:
                        mi = proc.info.get("memory_info")
                        if mi:
                            ts_rss_mb += mi.rss / (1024 * 1024)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.samples.append(
                {
                    "ts": round(time.time(), 2),
                    "host_cpu_pct": psutil.cpu_percent(interval=None),
                    "host_mem_used_gb": round(vm.used / (1024**3), 2),
                    "server_rss_gb": round(ts_rss_mb / 1024.0, 2),
                    "npu": self._poll_npu_smi(),
                }
            )
            dt = time.monotonic() - t0
            self._stop.wait(max(0.05, self.interval_s - dt))

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        cpu = [s["host_cpu_pct"] for s in self.samples]
        rss = [s["server_rss_gb"] for s in self.samples]
        per_chip: dict[str, Any] = {}
        for cid in sorted(self.chip_ids):
            ai = [s["npu"][cid]["aicore_pct"] for s in self.samples if cid in s["npu"]]
            hbm = [s["npu"][cid]["hbm_used_mb"] for s in self.samples if cid in s["npu"]]
            per_chip[str(cid)] = {
                "aicore_mean_pct": round(statistics.fmean(ai), 2) if ai else 0.0,
                "aicore_max_pct": round(max(ai), 2) if ai else 0.0,
                "hbm_mean_mb": round(statistics.fmean(hbm), 1) if hbm else 0.0,
                "hbm_peak_mb": round(max(hbm), 1) if hbm else 0.0,
            }
        return {
            "num_samples": len(self.samples),
            "host_cpu_mean_pct": round(statistics.fmean(cpu), 2) if cpu else 0.0,
            "host_cpu_max_pct": round(max(cpu), 2) if cpu else 0.0,
            "server_rss_mean_gb": round(statistics.fmean(rss), 2) if rss else 0.0,
            "server_rss_peak_gb": round(max(rss), 2) if rss else 0.0,
            "npu_chips": per_chip,
        }


async def _fetch_json(session: aiohttp.ClientSession, url: str) -> dict[str, Any] | None:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 200:
                return await resp.json()
    except Exception:
        return None
    return None


async def _stream_turn(
    session: aiohttp.ClientSession,
    server_url: str,
    input_ids: list[int],
    max_new_tokens: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = f"{server_url.rstrip('/')}/generate"
    payload = {
        "input_ids": input_ids,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        },
    }
    started = time.perf_counter()
    token_times: list[float] = []
    printed = ""
    meta: dict[str, Any] = {}
    completion_tokens = 0
    error: str | None = None

    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)
        ) as resp:
            if resp.status != 200:
                error = f"HTTP {resp.status}: {(await resp.text())[:200]}"
            else:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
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
                    delta_tokens = cur_tokens - completion_tokens
                    if delta_tokens > 0:
                        for _ in range(delta_tokens):
                            token_times.append(now)
                        completion_tokens = cur_tokens
                    elif text and len(text) > len(printed) and not token_times:
                        token_times.append(now)
                    if len(text) > len(printed):
                        printed = text
    except Exception as exc:
        error = repr(exc)

    ended = token_times[-1] if token_times else time.perf_counter()
    first = token_times[0] if token_times else ended
    ttft_ms = (first - started) * 1000.0
    e2e_ms = (ended - started) * 1000.0
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, len(token_times))
    ]
    tpot_ms = (
        (ended - first) * 1000.0 / max(completion_tokens - 1, 1)
        if token_times and completion_tokens > 1
        else 0.0
    )
    return {
        "ok": error is None and completion_tokens == max_new_tokens,
        "error": error,
        "prompt_tokens": len(input_ids),
        "output_tokens": completion_tokens,
        "expected_output_tokens": max_new_tokens,
        "cached_tokens": int(meta.get("cached_tokens", 0) or 0),
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "itl_ms_list": [round(x, 3) for x in itls_ms],
        "e2e_ms": round(e2e_ms, 3),
        "text_preview": printed[:120],
    }


async def _run_session(
    sem: asyncio.Semaphore,
    http: aiohttp.ClientSession,
    server_url: str,
    sess_spec: dict[str, Any],
) -> dict[str, Any]:
    if sess_spec.get("arrival_delay_s", 0.0) > 0:
        await asyncio.sleep(float(sess_spec["arrival_delay_s"]))
    async with sem:
        sess_start = time.perf_counter()
        turn_results: list[dict[str, Any]] = []
        inf_ms = 0.0
        tool_wait_ms = 0.0
        for t in sess_spec["turns"]:
            r = await _stream_turn(
                http, server_url, t["input_ids"], int(t["max_new_tokens"])
            )
            r["session_id"] = sess_spec["session_id"]
            r["turn_idx"] = t["turn_idx"]
            r["tool_name"] = t.get("tool_name")
            r["tool_wait_s"] = float(t.get("tool_wait_s", 0.0))
            turn_results.append(r)
            inf_ms += r["e2e_ms"]
            if r["tool_wait_s"] > 0:
                w0 = time.perf_counter()
                await asyncio.sleep(r["tool_wait_s"])
                tool_wait_ms += (time.perf_counter() - w0) * 1000.0
        sess_total_ms = (time.perf_counter() - sess_start) * 1000.0
        return {
            "session_id": sess_spec["session_id"],
            "ok": all(r["ok"] for r in turn_results),
            "session_total_ms": round(sess_total_ms, 3),
            "session_inference_ms": round(inf_ms, 3),
            "session_tool_wait_ms": round(tool_wait_ms, 3),
            "session_client_overhead_ms": round(max(0.0, sess_total_ms - inf_ms - tool_wait_ms), 3),
            "turns": turn_results,
        }


async def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    concurrency = int(args.concurrency or trace["concurrency"])
    sessions_spec = trace["sessions"][: args.max_sessions] if args.max_sessions else trace["sessions"]
    chip_ids = [int(x) for x in args.chips.split(",") if x.strip()]

    connector = aiohttp.TCPConnector(limit=max(64, concurrency * 2))
    async with aiohttp.ClientSession(connector=connector) as http:
        # Warmup 1 short turn to ensure router & kernels are ready
        if not args.skip_warmup:
            warm_ids = sessions_spec[0]["turns"][0]["input_ids"][:128]
            w = await _stream_turn(http, args.server_url, warm_ids, 4)
            if not w["ok"]:
                raise RuntimeError(f"Warmup failed: {w}")

        # Flush cache before benchmark so every run starts from identical cold state
        if args.flush_before:
            try:
                async with http.post(f"{args.server_url.rstrip('/')}/flush_cache", timeout=aiohttp.ClientTimeout(total=15)):
                    pass
            except Exception:
                pass
            await asyncio.sleep(0.3)

        cache_before = await _fetch_json(http, f"{args.control_url.rstrip('/')}/cache_stats")
        monitor = ResourceMonitor(chip_ids=chip_ids, interval_s=1.0)
        monitor.start()
        wall_start = time.perf_counter()

        sem = asyncio.Semaphore(concurrency)
        tasks = [
            asyncio.create_task(_run_session(sem, http, args.server_url, s))
            for s in sessions_spec
        ]
        session_results = await asyncio.gather(*tasks)

        wall_s = time.perf_counter() - wall_start
        resource_summary = monitor.stop()
        await asyncio.sleep(0.3)
        cache_after = await _fetch_json(http, f"{args.control_url.rstrip('/')}/cache_stats")

    cache_delta = (
        diff_cache_stats(cache_before, cache_after)
        if cache_before and cache_after
        else None
    )

    all_turns = [t for s in session_results for t in s["turns"]]
    ok_turns = [t for t in all_turns if t["ok"]]
    failed_turns = [t for t in all_turns if not t["ok"]]
    all_itls = [x for t in ok_turns for x in t["itl_ms_list"]]
    total_prompt = sum(t["prompt_tokens"] for t in ok_turns)
    total_out = sum(t["output_tokens"] for t in ok_turns)
    total_cached = sum(t["cached_tokens"] for t in ok_turns)

    # Strip per-token itl lists from saved per-turn detail to keep JSON compact
    compact_sessions = []
    for s in session_results:
        cs = dict(s)
        cs["turns"] = [{k: v for k, v in t.items() if k != "itl_ms_list"} for t in s["turns"]]
        compact_sessions.append(cs)

    report = {
        "label": args.label,
        "trace_name": trace["name"],
        "trace_mode": trace["mode"],
        "server_url": args.server_url,
        "control_url": args.control_url,
        "concurrency": concurrency,
        "num_sessions": len(session_results),
        "total_turns": len(all_turns),
        "ok_turns": len(ok_turns),
        "failed_turns": len(failed_turns),
        "failure_rate": round(len(failed_turns) / max(len(all_turns), 1), 4),
        "wall_time_s": round(wall_s, 3),
        "throughput": {
            "input_tok_per_s": round(total_prompt / max(wall_s, 1e-6), 2),
            "output_tok_per_s": round(total_out / max(wall_s, 1e-6), 2),
            "computed_prefill_tok_per_s": (
                round(cache_delta["prefill_computed_tokens"] / max(wall_s, 1e-6), 2)
                if cache_delta
                else None
            ),
            "req_per_s": round(len(ok_turns) / max(wall_s, 1e-6), 3),
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_out,
            "total_cached_tokens_reported": total_cached,
        },
        "latency_ms": {
            "ttft": _summarize([t["ttft_ms"] for t in ok_turns]),
            "tpot": _summarize([t["tpot_ms"] for t in ok_turns if t["output_tokens"] > 1]),
            "itl": _summarize(all_itls),
            "req_e2e": _summarize([t["e2e_ms"] for t in ok_turns]),
            "session_total": _summarize([s["session_total_ms"] for s in session_results]),
            "session_inference": _summarize([s["session_inference_ms"] for s in session_results]),
            "session_tool_wait": _summarize([s["session_tool_wait_ms"] for s in session_results]),
        },
        "cache_delta": cache_delta,
        "resources": resource_summary,
        "sessions": compact_sessions,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--server-url", default="http://127.0.0.1:31905")
    parser.add_argument("--control-url", default="http://127.0.0.1:31906")
    parser.add_argument("--chips", default="0,1")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--concurrency", type=int, default=0)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--flush-before", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    report = asyncio.run(run_replay(args))
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    tp = report["throughput"]
    lat = report["latency_ms"]
    cd = report["cache_delta"] or {}
    res = report["resources"]
    print(f"================ [{report['label']}] {report['trace_name']} (c={report['concurrency']}) ================")
    print(f"Turns: {report['ok_turns']}/{report['total_turns']} OK | Wall: {report['wall_time_s']:.2f}s")
    print(f"Throughput: Input={tp['input_tok_per_s']:.1f} tok/s | Output={tp['output_tok_per_s']:.1f} tok/s | Req/s={tp['req_per_s']:.2f}")
    print(f"TTFT (ms):   mean={lat['ttft']['mean']:.1f} | p50={lat['ttft']['median']:.1f} | p95={lat['ttft']['p95']:.1f}")
    print(f"TPOT (ms):   mean={lat['tpot']['mean']:.2f} | p50={lat['tpot']['median']:.2f} | p95={lat['tpot']['p95']:.2f}")
    print(f"Req E2E(ms): mean={lat['req_e2e']['mean']:.1f} | p50={lat['req_e2e']['median']:.1f} | p95={lat['req_e2e']['p95']:.1f}")
    print(f"Session(ms): total_p50={lat['session_total']['median']:.1f} = infer_p50={lat['session_inference']['median']:.1f} + tool_wait_p50={lat['session_tool_wait']['median']:.1f}")
    if cd:
        print(
            f"Cache: dev_hits={cd.get('device_prefix_hits',0)} ({cd.get('device_hit_tokens',0)}t), "
            f"host_hits={cd.get('host_prefix_hits',0)} ({cd.get('host_hit_tokens',0)}t), "
            f"misses={cd.get('prefix_misses',0)}, computed={cd.get('prefill_computed_tokens',0)}t, "
            f"offload={cd.get('offload_bytes',0)/1e6:.1f}MB, restore={cd.get('restore_bytes',0)/1e6:.1f}MB ({cd.get('restore_dma_ms',0):.1f}ms), "
            f"retract={cd.get('retraction_count',0)}"
        )
    print(f"Resources: CPU_mean={res['host_cpu_mean_pct']:.1f}%, RSS_peak={res['server_rss_peak_gb']:.2f}GB, NPU={res['npu_chips']}")


if __name__ == "__main__":
    main()
