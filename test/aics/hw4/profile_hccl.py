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

"""Microbenchmark FullK (AllGather(K)+AllGather(H)) vs standard RowParallel (AllReduce(H)) on 2-chip HCCL."""
import json, os, time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

SHAPES = [
    ("4B_decode_bs1_mlp", 1, 2560, 9216),
    ("4B_decode_bs8_mlp", 8, 2560, 9216),
    ("4B_prefill_1024_mlp", 1024, 2560, 9216),
    ("27B_decode_bs1_mlp", 1, 5120, 17408),
    ("27B_decode_bs8_mlp", 8, 5120, 17408),
    ("27B_prefill_1024_mlp", 1024, 5120, 17408),
    ("27B_prefill_1536_mlp", 1536, 5120, 17408),
]

def worker(rank: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29641"
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=2)
    rows = []
    for name, m, h, k in SHAPES:
        dev = f"npu:{rank}"
        x_k_shard = torch.randn((m, k // 2), device=dev, dtype=torch.bfloat16)
        x_k_full = torch.empty((2, m, k // 2), device=dev, dtype=torch.bfloat16)
        x_h_shard = torch.randn((m, h // 2), device=dev, dtype=torch.bfloat16)
        x_h_full = torch.empty((2, m, h // 2), device=dev, dtype=torch.bfloat16)
        x_h_ar = torch.randn((m, h), device=dev, dtype=torch.bfloat16)

        for _ in range(5):
            dist.all_gather_into_tensor(x_k_full, x_k_shard)
            dist.all_gather_into_tensor(x_h_full, x_h_shard)
            dist.all_reduce(x_h_ar)
        torch.npu.synchronize()

        iters = 40 if m <= 8 else 20
        dist.barrier()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_gather_into_tensor(x_k_full, x_k_shard)
            dist.all_gather_into_tensor(x_h_full, x_h_shard)
        torch.npu.synchronize()
        fullk_ms = (time.perf_counter() - t0) * 1000.0 / iters

        dist.barrier()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x_h_ar)
        torch.npu.synchronize()
        ar_ms = (time.perf_counter() - t0) * 1000.0 / iters

        if rank == 0:
            sp = fullk_ms / max(ar_ms, 1e-6)
            rows.append({"name": name, "M": m, "H": h, "K": k, "fullk_2x_allgather_ms": round(fullk_ms, 4), "row_parallel_allreduce_ms": round(ar_ms, 4), "speedup": round(sp, 2)})
            print(f"{name:24s} [M={m:4d},H={h:4d},K={k:5d}] | FullK(2xAG)={fullk_ms:6.3f}ms | RowPar(1xAR)={ar_ms:6.3f}ms | speedup={sp:4.2f}x", flush=True)
    if rank == 0:
        out = Path("outputs/aics-hw4/baseline/profile_hccl_microbench.json")
        out.write_text(json.dumps({"hccl_microbench": rows}, indent=2), encoding="utf-8")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, nprocs=2)
