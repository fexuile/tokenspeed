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

"""Microbenchmark and forward-step breakdown profiler for HW4 Baseline bottleneck analysis."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401
from tokenspeed_kernel_npu.ops.gemm import launch_ascend_mm


def bench_gemm_shapes(device: str = "npu:0") -> list[dict[str, Any]]:
    """Compare HW2 ascend_triton_mm vs native CANN torch.mm on real Qwen3.5-4B & 27B shapes."""
    shapes = [
        # (name, M, K, N) — real Qwen3.5-4B & 27B TP=2 projection shapes
        ("4B_decode_bs1_gate_up", 1, 2560, 9216),
        ("4B_decode_bs8_gate_up", 8, 2560, 9216),
        ("4B_decode_bs8_down_fullK", 8, 9216, 1280),
        ("4B_prefill_1024_gate_up", 1024, 2560, 9216),
        ("4B_prefill_1024_down_fullK", 1024, 9216, 1280),
        ("4B_prefill_2048_gate_up", 2048, 2560, 9216),
        ("27B_decode_bs1_gate_up", 1, 5120, 17408),
        ("27B_decode_bs8_gate_up", 8, 5120, 17408),
        ("27B_decode_bs8_down_fullK", 8, 17408, 2560),
        ("27B_prefill_1024_gate_up", 1024, 5120, 17408),
        ("27B_prefill_1024_down_fullK", 1024, 17408, 2560),
        ("27B_prefill_1536_gate_up", 1536, 5120, 17408),
    ]
    results: list[dict[str, Any]] = []
    for name, m, k, n in shapes:
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        w = torch.randn((n, k), device=device, dtype=torch.bfloat16)
        wt = w.t()  # non-contiguous view [K, N], zero copy

        # Warmup
        for _ in range(3):
            y_triton = launch_ascend_mm(x, w, bias=None, out=None)
            y_cann = torch.mm(x, wt)
        torch.npu.synchronize()

        # Max/mean diff check (verify BF16 numerical equivalence)
        diff = (y_triton.float() - y_cann.float()).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float(diff.norm().item() / (y_cann.float().norm().item() + 1e-8))

        iters = 30 if m <= 8 else 15
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            launch_ascend_mm(x, w, bias=None, out=None)
        torch.npu.synchronize()
        triton_ms = (time.perf_counter() - t0) * 1000.0 / iters

        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            torch.mm(x, wt)
        torch.npu.synchronize()
        cann_ms = (time.perf_counter() - t0) * 1000.0 / iters

        speedup = triton_ms / max(cann_ms, 1e-6)
        row = {
            "name": name,
            "M": m,
            "K": k,
            "N": n,
            "ascend_triton_mm_ms": round(triton_ms, 4),
            "cann_torch_mm_ms": round(cann_ms, 4),
            "speedup": round(speedup, 2),
            "max_abs_diff": round(max_abs, 5),
            "rel_l2_diff": round(rel_l2, 6),
        }
        results.append(row)
        print(
            f"{name:28s} [{m:4d}x{k:5d}x{n:5d}] | triton={triton_ms:7.3f}ms | cann={cann_ms:7.3f}ms | "
            f"speedup={speedup:5.2f}x | rel_l2={rel_l2:.5f}",
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", default="outputs/aics-hw4/baseline/profile_gemm_microbench.json")
    args = parser.parse_args()
    rows = bench_gemm_shapes()
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gemm_microbench": rows}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
