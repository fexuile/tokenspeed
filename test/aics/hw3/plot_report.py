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

"""Render HW3 figures matching HW2 visual style (palette, font, and layout)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/u2601112155/.cache/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FONT = "/usr/share/fonts/google-droid-fonts/DroidSansFallback.ttf"
if Path(FONT).exists():
    font_manager.fontManager.addfont(FONT)
    font_families = [
        "DejaVu Sans",
        font_manager.FontProperties(fname=FONT).get_name(),
    ]
else:
    font_families = ["DejaVu Sans"]

plt.rcParams.update(
    {
        "font.family": font_families,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "path",
        "axes.unicode_minus": False,
    }
)

BLUE, ORANGE, GREY, PURPLE = "#31688e", "#e69a36", "#9aa4ad", "#8054a3"


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(
        out_dir / f"{name}.png", dpi=240, bbox_inches="tight", facecolor="white"
    )
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_architecture_diagram(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        fc: str,
        ec: str,
        lw: float = 1.2,
        ls: str = "-",
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
        )
        ax.add_patch(patch)

    # Outer containers with wide center corridor (38.0 -> 62.0)
    draw_box(1.2, 9.5, 36.8, 29.5, "#f7f9fb", "#cbd5e1", lw=1.1)
    ax.text(
        2.6,
        36.4,
        "Device HBM 一级缓存池（统一 LCMBlock）",
        fontsize=10.0,
        fontweight="bold",
        color="#1e293b",
    )

    draw_box(62.0, 9.5, 36.8, 29.5, "#f7f9fb", "#cbd5e1", lw=1.1)
    ax.text(
        63.4,
        36.4,
        "Host Pinned DRAM 二级内存池",
        fontsize=10.0,
        fontweight="bold",
        color="#1e293b",
    )

    # Device inner boxes
    draw_box(2.6, 24.0, 34.0, 9.8, "#e6f0f7", BLUE, lw=1.3)
    ax.text(
        3.9,
        30.9,
        "普通注意力 KV (full_attention)",
        fontsize=9.3,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        3.9,
        27.8,
        "BF16 K/V · 128 tok/页 · packing=8",
        fontsize=8.2,
        color="#334155",
    )
    ax.text(
        3.9,
        25.2,
        "位置可加：每个 chunk / 页边界均可发布",
        fontsize=8.1,
        color="#475569",
    )

    draw_box(2.6, 11.4, 34.0, 10.4, "#fdf3e3", ORANGE, lw=1.3)
    ax.text(
        3.9,
        18.9,
        "混合状态组 (linear_attention 0 / 1)",
        fontsize=9.3,
        fontweight="bold",
        color="#b86e0c",
    )
    ax.text(
        3.9,
        15.8,
        "FP32 SSM + BF16 Conv · 双槽 (packing=1)",
        fontsize=8.2,
        color="#334155",
    )
    ax.text(
        3.9,
        13.0,
        "递推状态：仅在提示词末尾 / 检查点发布",
        fontsize=8.1,
        color="#475569",
    )

    # Host inner boxes
    draw_box(63.4, 24.0, 34.0, 9.8, "#e6f0f7", BLUE, lw=1.3)
    ax.text(
        64.7,
        30.9,
        "Host L2 前缀缓存池 (--kvstore-size)",
        fontsize=9.3,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        64.7,
        27.8,
        "链式内容哈希索引 · 含非对齐尾表 TailTable",
        fontsize=8.2,
        color="#334155",
    )
    ax.text(
        64.7,
        25.2,
        "跨会话共享复用 · 超预算按 LRU 淘汰",
        fontsize=8.1,
        color="#475569",
    )

    draw_box(63.4, 11.4, 34.0, 10.4, "#f1ebf7", PURPLE, lw=1.3)
    ax.text(
        64.7,
        18.9,
        "Retraction 抢占快照池 (Snapshot Pool)",
        fontsize=9.3,
        fontweight="bold",
        color=PURPLE,
    )
    ax.text(
        64.7,
        15.8,
        "请求私有尾页 + GDN/Conv + 144B 槽位状态",
        fontsize=8.2,
        color="#334155",
    )
    ax.text(
        64.7,
        13.0,
        "HBM 耗尽时挂起让出块，空闲后原位续算",
        fontsize=8.1,
        color="#475569",
    )

    # Arrows in wide corridor (39.2 <-> 60.8)
    arr1 = FancyArrowPatch(
        (39.4, 30.6),
        (60.6, 30.6),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linewidth=1.5,
        color=BLUE,
    )
    ax.add_patch(arr1)
    ax.text(
        50.0,
        32.0,
        "WRITE_BACK (异步 D2H)",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=BLUE,
    )

    arr2 = FancyArrowPatch(
        (60.6, 26.8),
        (39.4, 26.8),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linewidth=1.5,
        color="#0f766e",
    )
    ax.add_patch(arr2)
    ax.text(
        50.0,
        24.6,
        "LOAD_BACK (按需 H2D)",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#0f766e",
    )

    arr3 = FancyArrowPatch(
        (39.4, 16.5),
        (60.6, 16.5),
        arrowstyle="<|-|>,head_length=6,head_width=3.5",
        linewidth=1.5,
        color=PURPLE,
    )
    ax.add_patch(arr3)
    ax.text(
        50.0,
        18.0,
        "Snapshot / Restore",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=PURPLE,
    )
    ax.text(
        50.0,
        14.1,
        "解码抢占挂起与断点恢复",
        ha="center",
        fontsize=7.9,
        color="#475569",
    )

    # Bottom summary banner
    draw_box(1.2, 1.4, 97.6, 5.8, "#f1f5f9", "#cbd5e1", lw=1.0)
    ax.text(
        2.6,
        4.4,
        "生命周期守卫：DMA 期间以 source_pinned / host_pinned_blocks 锁定源块，收到流事件确认后才允许淘汰复用；",
        fontsize=8.3,
        color="#1e293b",
    )
    ax.text(
        2.6,
        2.2,
        "混合恢复边界：取 KV 与 GDN/Conv 检查点共同覆盖的最长前缀；若仅命中中间 chunk 的 KV 而无状态检查点，则重算补齐状态。",
        fontsize=8.3,
        color="#334155",
    )

    _save(fig, out_dir, "hw3-architecture")


def plot_ttft_and_throughput(b08: dict, b4: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")

    models = [("Qwen3.5-0.8B\n(TP=1)", b08), ("Qwen3.5-4B\n(TP=2)", b4)]
    cfgs = [
        ("offload_off", "关闭 Offload", GREY, -0.26),
        ("offload_on_small_host", "开启（小 Host 预算）", ORANGE, 0.0),
        ("offload_on_large_host", "开启（充足 Host 预算）", BLUE, 0.26),
    ]
    x = np.arange(len(models))

    # (a) High-Reuse Median TTFT
    ax = axes[0]
    all_ttft = []
    for key, label, color, offset in cfgs:
        vals = [
            m[1]["configs"][key]["high_reuse"]["latency"]["ttft_median_ms"]
            for m in models
        ]
        all_ttft.extend(vals)
        bars = ax.bar(x + offset, vals, width=0.24, color=color, label=label, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], padding=3, fontsize=8.5)
    ax.set_xticks(x, [m[0] for m in models])
    ax.set_ylabel("高复用中位 TTFT / ms")
    ax.set_title("(a) 高复用多会话：中位首字延迟 (TTFT)", loc="left", fontweight="bold")
    ax.set_ylim(0, max(all_ttft) * 1.22)
    ax.grid(axis="y", alpha=0.2, zorder=0)

    # (b) High-Reuse Output Throughput
    ax = axes[1]
    all_tps = []
    for key, label, color, offset in cfgs:
        vals = [
            m[1]["configs"][key]["high_reuse"]["latency"]["output_tokens_per_s"]
            for m in models
        ]
        all_tps.extend(vals)
        bars = ax.bar(x + offset, vals, width=0.24, color=color, label=label, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=3, fontsize=8.5)
    ax.set_xticks(x, [m[0] for m in models])
    ax.set_ylabel("输出吞吐 / (token/s)")
    ax.set_title("(b) 高复用多会话：端到端输出吞吐", loc="left", fontweight="bold")
    ax.set_ylim(0, max(all_tps) * 1.22)
    ax.grid(axis="y", alpha=0.2, zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    _save(fig, out_dir, "hw3-high-reuse")


def plot_low_reuse_and_junction(
    b08: dict, b4: dict, v08: dict, v4: dict, out_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")

    # (a) Low-Reuse TTFT overhead check (median eliminates first-request NPU bucket compile)
    ax = axes[0]
    models = [("Qwen3.5-0.8B\n(TP=1)", b08), ("Qwen3.5-4B\n(TP=2)", b4)]
    x = np.arange(len(models))
    vals_off = [
        m[1]["configs"]["offload_off"]["low_reuse"]["latency"]["ttft_median_ms"]
        for m in models
    ]
    vals_on = [
        m[1]["configs"]["offload_on_large_host"]["low_reuse"]["latency"][
            "ttft_median_ms"
        ]
        for m in models
    ]
    b1 = ax.bar(
        x - 0.18, vals_off, width=0.33, color=GREY, label="关闭 Offload", zorder=3
    )
    b2 = ax.bar(
        x + 0.18,
        vals_on,
        width=0.33,
        color=BLUE,
        label="开启 Offload（后台 D2H）",
        zorder=3,
    )
    ax.bar_label(b1, labels=[f"{v:.0f}" for v in vals_off], padding=3, fontsize=8.5)
    ax.bar_label(b2, labels=[f"{v:.0f}" for v in vals_on], padding=3, fontsize=8.5)
    ax.set_xticks(x, [m[0] for m in models])
    ax.set_ylabel("低复用中位 TTFT / ms")
    ax.set_title(
        "(a) 零复用负载：后台卸载对 TTFT 的影响", loc="left", fontweight="bold"
    )
    ax.set_ylim(0, max(vals_off + vals_on) * 1.24)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.legend(frameon=False, fontsize=9)

    # (b) Hybrid State Boundary TTFT comparison: Host sub-prefix recompute vs Checkpoint hit
    ax = axes[1]
    j08 = v08["cases"]["case_2_hybrid_state_boundary"]["junction_1024"]
    j4 = v4["cases"]["case_2_hybrid_state_boundary"]["junction_1024"]
    recomp = [j08["host_subprefix_ttft_ms"], j4["host_subprefix_ttft_ms"]]
    hit = [j08["branch2_ttft_ms"], j4["branch2_ttft_ms"]]
    b3 = ax.bar(
        x - 0.18,
        recomp,
        width=0.33,
        color=ORANGE,
        label="缺状态检查点（重算 1024 状态）",
        zorder=3,
    )
    b4_bars = ax.bar(
        x + 0.18,
        hit,
        width=0.33,
        color=PURPLE,
        label="KV + GDN 检查点同时命中",
        zorder=3,
    )
    ax.bar_label(b3, labels=[f"{v:.0f}" for v in recomp], padding=3, fontsize=8.5)
    ax.bar_label(b4_bars, labels=[f"{v:.0f}" for v in hit], padding=3, fontsize=8.5)
    ax.set_xticks(x, ["Qwen3.5-0.8B\n(TP=1)", "Qwen3.5-4B\n(TP=2)"])
    ax.set_ylabel("首字延迟 TTFT / ms")
    ax.set_title(
        "(b) 混合状态边界：状态缺失重算 vs 检查点恢复", loc="left", fontweight="bold"
    )
    ax.set_ylim(0, max(recomp + hit) * 1.24)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.legend(frameon=False, fontsize=9)

    _save(fig, out_dir, "hw3-overhead-and-boundary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=Path("outputs/aics-hw3"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    in_dir = args.inputs_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    b08 = json.loads((in_dir / "bench_0.8b_tp1.json").read_text(encoding="utf-8"))
    b4 = json.loads((in_dir / "bench_4b_tp2.json").read_text(encoding="utf-8"))
    v08 = json.loads((in_dir / "verify_0.8b_tp1.json").read_text(encoding="utf-8"))
    v4 = json.loads((in_dir / "verify_4b_tp2.json").read_text(encoding="utf-8"))

    plot_architecture_diagram(out_dir)
    plot_ttft_and_throughput(b08, b4, out_dir)
    plot_low_reuse_and_junction(b08, b4, v08, v4, out_dir)
    print(f"Rendered figures to {out_dir}")


if __name__ == "__main__":
    main()
