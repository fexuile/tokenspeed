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

"""Summarize HW3 JSON outputs into clean Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs-dir",
        default="outputs/aics-hw3",
        help="Directory containing HW3 JSON outputs.",
    )
    args = parser.parse_args()
    out_dir = Path(args.outputs_dir)

    for name in sorted(out_dir.glob("verify_*.json")):
        data = json.loads(name.read_text(encoding="utf-8"))
        print(f"=== {name.name} (tp={data['tp']}, all_passed={data['all_passed']}) ===")
        for cname, cval in data["cases"].items():
            print(f"  {cname}: {'PASS' if cval['pass'] else 'FAIL'} -> {cval}")

    for name in sorted(out_dir.glob("bench_*.json")):
        data = json.loads(name.read_text(encoding="utf-8"))
        print(
            f"\n=== {name.name} (tp={data['tp']}, max_tokens={data['max_total_tokens']}) ==="
        )
        for cfg_name, cfg in data["configs"].items():
            hr = cfg["high_reuse"]
            lr = cfg["low_reuse"]
            ov = cfg["concurrent_overload"]
            fr = cfg["fair_fitting"]
            print(
                f"  [{cfg_name}] host_lcm={cfg['host_total_lcm_blocks']} ({cfg['host_l2_mb']:.1f} MB) | "
                f"HBM peak={cfg['hbm_max_allocated_gib']:.2f}/{cfg['hbm_max_reserved_gib']:.2f} GiB"
            )
            print(
                f"    Fair-Fit:   TTFT med={fr['latency']['ttft_median_ms']:.1f} ms, "
                f"TPOT={fr['latency']['tpot_mean_ms']:.1f} ms"
            )
            print(
                f"    High-Reuse: TTFT mean/med={hr['latency']['ttft_mean_ms']:.1f}/{hr['latency']['ttft_median_ms']:.1f} ms, "
                f"TPOT={hr['latency']['tpot_mean_ms']:.1f} ms, E2E={hr['latency']['e2e_mean_ms']:.1f} ms, "
                f"tok/s={hr['latency']['output_tokens_per_s']:.2f}, req/s={hr['latency']['requests_per_s']:.3f}, "
                f"hits={hr['stats']['host_prefix_hits']}/{hr['stats']['prefix_admissions']} "
                f"(host_tok={hr['stats']['host_hit_tokens']}), host_ev={hr['stats']['host_evictions']}, "
                f"D2H/H2D={hr['stats']['offload_bytes'] / 1e6:.2f}/{hr['stats']['restore_bytes'] / 1e6:.2f} MB "
                f"({hr['stats']['offload_dma_ms']:.2f}/{hr['stats']['restore_dma_ms']:.2f} ms)"
            )
            print(
                f"    Low-Reuse:  TTFT mean={lr['latency']['ttft_mean_ms']:.1f} ms, "
                f"TPOT={lr['latency']['tpot_mean_ms']:.1f} ms, tok/s={lr['latency']['output_tokens_per_s']:.2f}, "
                f"D2H={lr['stats']['offload_bytes'] / 1e6:.2f} MB ({lr['stats']['offload_dma_ms']:.2f} ms)"
            )
            print(
                f"    Overload:   completed={ov['completed_full_160']}, wall={ov['wall_s']:.2f}s, "
                f"retract={ov['stats']['retraction_count']}, restore={ov['stats']['restore_count']}, "
                f"abort={ov['stats']['abort_count']}, each={ov['output_tokens_each']}"
            )


if __name__ == "__main__":
    main()
