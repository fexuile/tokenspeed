#!/usr/bin/env bash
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

set -eo pipefail

if [[ $# -lt 4 ]]; then
    echo "Usage: bash test/aics/hw4/run_bench.sh <0.8b|4b|9b|27b> <offload|no-offload> <label> <trace1,trace2,...>" >&2
    exit 2
fi

MODEL_KEY="$1"
MODE="$2"
LABEL="$3"
TRACES_CSV="$4"

CHIPS="${HW4_CHIPS:-0,1}"
PORT="${HW4_PORT:-31955}"
CTRL_PORT=$((PORT + 1))
OUT_ROOT="${HW4_OUT_DIR:-outputs/aics-hw4/baseline}"

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p "$OUT_ROOT"

LOG_FILE="$OUT_ROOT/${LABEL}_${MODEL_KEY}_${MODE}_server.log"
bash test/aics/hw4/serve_hw4.sh "$MODEL_KEY" "$CHIPS" "$PORT" "$MODE" "${HW4_HOST_GB:-}" > "$LOG_FILE" 2>&1 &
SRV_PID=$!

cleanup() {
    kill -TERM "$SRV_PID" 2>/dev/null || true
    pkill -TERM -P "$SRV_PID" 2>/dev/null || true
    sleep 2
    kill -KILL "$SRV_PID" 2>/dev/null || true
    pkill -KILL -P "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for i in $(seq 1 180); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "[ERROR] Server exited prematurely. Last 40 lines of $LOG_FILE:" >&2
        tail -n 40 "$LOG_FILE" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "[run_bench] Server ready after ${i}s (label=$LABEL, model=$MODEL_KEY, mode=$MODE)"
        ready=1
        break
    fi
    sleep 1
done

if [[ "$ready" != 1 ]]; then
    echo "[ERROR] Server startup timed out. Last 40 lines of $LOG_FILE:" >&2
    tail -n 40 "$LOG_FILE" >&2
    exit 1
fi

sleep 2
source "$REPO_ROOT/.venv/bin/activate"
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u
export PYTHONPATH="$REPO_ROOT/test:$REPO_ROOT/python:$REPO_ROOT/tokenspeed-kernel/python:$REPO_ROOT/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"

IFS=, read -ra TRACE_ARR <<< "$TRACES_CSV"
for tname in "${TRACE_ARR[@]}"; do
    trace_path="test/aics/hw4/traces/${tname}.json"
    out_json="$OUT_ROOT/${LABEL}_${MODEL_KEY}_${MODE}_${tname}.json"
    python -B -m aics.hw4.agent_replay         --trace "$trace_path"         --server-url "http://127.0.0.1:${PORT}"         --control-url "http://127.0.0.1:${CTRL_PORT}"         --chips "$CHIPS"         --label "${LABEL}_${MODEL_KEY}_${MODE}"         --flush-before         --output-json "$out_json"
done
