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

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo "Usage: bash test/aics/hw3/serve_hw3.sh <offload|no-offload> <chip-ids> <port> [model-path] [host-gb]" >&2
    echo "Example (Offload ON):  bash test/aics/hw3/serve_hw3.sh offload 1 31905" >&2
    echo "Example (Offload OFF): bash test/aics/hw3/serve_hw3.sh no-offload 1 31915" >&2
    exit 2
fi

MODE="$1"
CHIPS="$2"
PORT="$3"
MODEL="${4:-$HOME/models/Qwen3.5-0.8B}"
HOST_GB="${5:-1.0}"
CONTROL_PORT=$((PORT + 1))

IFS=, read -ra CHIP_ARR <<< "$CHIPS"
TP="${#CHIP_ARR[@]}"

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/.venv/bin/activate"
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u

export PYTHONPATH="$REPO_ROOT/test:$REPO_ROOT/python:$REPO_ROOT/tokenspeed-kernel/python:$REPO_ROOT/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"
export TOKENSPEED_KERNEL_BACKEND=npu
export ASCEND_RT_VISIBLE_DEVICES="$CHIPS"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

cmd=(
    python -B -m tokenspeed.cli serve "$MODEL"
    --served-model-name qwen35-hw3
    --device npu
    --dtype bfloat16
    --world-size "$TP"
    --attn-tp-size "$TP"
    --dense-tp-size "$TP"
    --lm-head-tp-size "$TP"
    --data-parallel-size 1
    --language-model-only
    --kv-cache-dtype auto
    --attention-backend mha
    --sampling-backend greedy
    --mamba-ssm-dtype float32
    --enforce-eager
    --disable-prefill-graph
    --disable-pdl
    --disable-autotune
    --enable-prefix-caching
    --max-model-len 4096
    --max-num-seqs 4
    --max-total-tokens "${MAX_TOTAL_TOKENS:-8192}"
    --chunked-prefill-size 2048
    --prefix-granularity 128
    --host 127.0.0.1
    --port "$PORT"
    --control-port "$CONTROL_PORT"
)

if [[ "$MODE" == "offload" ]]; then
    cmd+=(--kvstore-size "$HOST_GB" --kvstore-io-backend kernel --retraction-snapshot-max-requests 4)
elif [[ "$MODE" == "no-offload" ]]; then
    cmd+=(--disable-kvstore --retraction-snapshot-ratio 0)
else
    echo "First argument must be 'offload' or 'no-offload', got: $MODE" >&2
    exit 2
fi

echo "=================================================================="
echo "Mode:          $MODE (TP=$TP on physical chip(s) $CHIPS)"
echo "Model:         $MODEL"
echo "OpenAI/Gen:    http://127.0.0.1:$PORT"
echo "Cache Stats:   http://127.0.0.1:$CONTROL_PORT/cache_stats"
echo "=================================================================="
exec "${cmd[@]}"
