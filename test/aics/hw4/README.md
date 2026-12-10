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

---

## Step 2: Replayable Agent Workload & Baseline Profiling

Deterministic, multi-turn tool-calling Agent workload suite and Baseline profiling scripts.

### Additional Files

- `workload_gen.py`: Generates 5 seeded, deterministic replay traces under `test/aics/hw4/traces/` (fixed tool-wait durations and fixed tool returns so Baseline and optimized runs are strictly apples-to-apples):
  - `agent_low.json`: 5 sessions, `c=2`, 20 turns, growing context `1024 -> 1536 -> 2048 -> 2560`, output `64/64/64/128`, tool wait `0.4-0.8s`.
  - `agent_high.json`: 16 sessions, `c=8`, 64 turns, growing context `1024 -> 2560`, output `64/64/64/128`, tool wait `0.5-1.0s`.
  - `agent_ttft.json`: 10 sessions, `c=4`, 40 turns, long context `1536 -> 3072`, short output `48/48/48/96`, tool wait `0.3-0.6s`.
  - `agent_throughput.json`: 24 sessions, `c=12`, 96 turns, context `1024 -> 2560`, long output `96/96/96/192`, tool wait `0.5-1.2s`.
  - `boundary_noreuse.json`: 32 unique single-turn prompts (`256t` in, `48t` out, `c=8`), zero prefix reuse.
- `agent_replay.py`: Async SSE streaming client over `/generate` that records per-turn TTFT/TPOT/ITL/E2E, input/output throughput, strict breakdown of `session_inference_ms` vs `session_tool_wait_ms`, before/after `/cache_stats` deltas, and 1s `npu-smi` / Host CPU & RSS telemetry.
- `run_bench.sh`: One-command server launch, readiness wait, replay execution, and clean teardown.
- `profile_baseline.py` & `profile_hccl.py`: Operator-level microbenchmarks for `ascend_triton_mm` vs CANN `torch.mm` and `FullK` (2x AllGather) vs `RowParallel` (1x AllReduce).

### Usage

```bash
# 1. Generate all 5 deterministic traces
MODELS_DIR=/path/to/models python -B -m aics.hw4.workload_gen

# 2. Run Baseline Agent benchmarks (TP=2 + Host L2 offload)
MODELS_DIR=/path/to/models HW4_CHIPS=0,1 MAX_TOTAL_TOKENS=16384 \
  bash test/aics/hw4/run_bench.sh 4b offload baseline agent_low,agent_high

MODELS_DIR=/path/to/models HW4_CHIPS=0,1 MAX_TOTAL_TOKENS=24576 HW4_HOST_GB=32.0 \
  bash test/aics/hw4/run_bench.sh 27b offload baseline agent_low,agent_high

# 3. Optional microbenchmark profiling
ASCEND_RT_VISIBLE_DEVICES=1 python -B -m aics.hw4.profile_baseline
ASCEND_RT_VISIBLE_DEVICES=0,1 python -B test/aics/hw4/profile_hccl.py
```

### Measured Baseline Summary (TP=2, Host L2 Offload ON, 16 Device LCM Blocks)

| Model & Trace | Conc / Turns | Failure | Input / Output (tok/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Session P50 (Infer + Tool) | L1 / L2 Cache Hits | Retract |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| **4B · Low** | c=2 / 20 | 0% | 318.6 / 14.2 | 655.4 / 4,978.5 | 92.8 / 159.6 | 34.6s (32.7s + 1.7s) | L1: 13 (21.0Kt), L2: 5 (3.6Kt) | 0 |
| **4B · High** | c=8 / 64 | 0% | 569.2 / 25.4 | 14,002.9 / 24,296.6 | 104.7 / 282.2 | 87.7s (85.5s + 2.4s) | L1: 6 (3.1Kt), L2: 56 (77.8Kt) | 3 |
| **27B · Low** | c=2 / 20 | 0% | 164.1 / 7.3 | 2,081.1 / 7,048.8 | 181.6 / 244.7 | 70.9s (69.4s + 1.6s) | L1: 15 (23.0Kt), L2: 3 (1.5Kt) | 0 |
| **27B · High** | c=8 / 64 | 0% | 296.9 / 13.2 | 21,095.0 / 45,958.9 | 229.9 / 573.8 | 167.0s (164.7s + 2.4s) | L1: 6 (3.1Kt), L2: 56 (77.8Kt) | 3 |
