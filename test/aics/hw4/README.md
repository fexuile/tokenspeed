# AICS HW4 — Step 1: Four-Model System Integration & Regression

Unified deployment and end-to-end regression suite for **Qwen3.5-0.8B, 4B, 9B, and 27B** on one Ascend 910C card (2 chips x 64 GB HBM) using the same TokenSpeed fork (`TP=2` + Host L2 hierarchical cache + Retraction Snapshot).

## Files

- `serve_hw4.sh`: Unified HTTP serving launcher supporting all four models (`0.8b | 4b | 9b | 27b`), `TP=1/2`, and `offload | no-offload` modes (exposes OpenAI/generate API on `<port>` and `/cache_stats` on `<port+1>`).
- `verify_hw4_offload.py`: Geometry-aware 6-case end-to-end verifier covering:
  - **C1**: Same-session L1->L2 offload, Device eviction, Host L2 restore & exact greedy parity
  - **C2**: Hybrid GDN/MHA non-LCM tail boundary + state-junction recompute & Host L2 checkpoint reuse
  - **C3**: Multi-session interleaved isolation across Host L2
  - **C4**: Host L2 budget eviction & miss recompute fallback
  - **C5a**: 4-cycle repeated offload/evict/restore lifecycle leak check (`host_pinned_blocks == 0`, `in_flight_transfers == 0`, `abort_count == 0`)
  - **C5b**: Forced `TP=2` Retraction Snapshot suspend & hybrid state restore across ranks
- `run_regression.sh`: Runs the full regression suite across all four models (`0.8b | 4b | 9b | 27b | all | summary`).
- `summarize_regression.py`: Summarizes `outputs/aics-hw4/regression/reg_*_tp2.json` into a Markdown table.

## Key Integration Finding: Qwen3.5-27B Hybrid LCM Geometry

In Qwen3.5's hybrid GDN + Full-Attention architecture:
- **0.8B / 4B / 9B** have an `8:1` Full-Attention KV to GDN state page packing ratio (`1 LCMBlock = 8 * 128 = 1024 tokens`), so `max_total_tokens=8192` allocates 8 LCM blocks.
- **27B** (64 layers, 48 GDN value heads / 4 KV heads) has a `12:1` packing ratio (`1 LCMBlock = 12 * 128 = 1536 tokens`, 48 MiB/block/rank). Reusing `max_total_tokens=8192` yields only 5 LCM blocks and clamps `max_req_input_len` to 1534 tokens despite ~30 GB free HBM. Aligning 27B to its native LCM geometry (`max_total_tokens=12288` for 8-block regression, `24576` default for serving) resolves this cleanly.

## Usage

```bash
# Deploy any of the four models with TP=2 and Host L2 offload
MODELS_DIR=/path/to/models bash test/aics/hw4/serve_hw4.sh 27b 0,1 31905 offload 32.0

# Run full four-model TP=2 + L2 offload regression
MODELS_DIR=/path/to/models HW4_CHIPS=0,1 bash test/aics/hw4/run_regression.sh all

# Print regression summary table
bash test/aics/hw4/run_regression.sh summary
```

## Verified Regression Results (Ascend 910C, TP=2 on Chips `0,1`)

| Model | TP | LCM Block | Overall | C1:Restore | C2:HybridState | C3:Isolation | C4:HostEvict | C5a:NoLeak | C5b:Retract | C1 Restore (MB / DMA) | C1 TTFT (Uncached -> Restored) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B | 2 | 1024t (8:1) | PASS | PASS | PASS | PASS (3 hits) | PASS (98 evict) | PASS | PASS (39/39) | 16.1 MB / 7.7 ms | 33937.8* -> 157.6 ms |
| Qwen3.5-4B | 2 | 1024t (8:1) | PASS | PASS | PASS | PASS (3 hits) | PASS (100 evict) | PASS | PASS (27/27) | 42.5 MB / 8.5 ms | 31369.6* -> 184.0 ms |
| Qwen3.5-9B | 2 | 1024t (8:1) | PASS | PASS | PASS | PASS (3 hits) | PASS (100 evict) | PASS | PASS (21/21) | 42.5 MB / 9.0 ms | 2916.1 -> 205.7 ms (14.2x) |
| Qwen3.5-27B | 2 | 1536t (12:1) | PASS | PASS | PASS | PASS (3 hits) | PASS (121 evict) | PASS | PASS (17/17) | 127.3 MB / 21.2 ms | 6007.0 -> 369.2 ms (16.3x) |

*Note: `0.8B` and `4B` uncached first runs included cold Triton-Ascend JIT compilation.*
