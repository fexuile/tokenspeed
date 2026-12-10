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
    echo "Usage: bash test/aics/hw4/serve_hw4.sh <0.8b|4b|9b|27b> <chip-ids> <port> [offload|no-offload] [host-gb]" >&2
    echo "Example: bash test/aics/hw4/serve_hw4.sh 27b 0,1 31905 offload 16.0" >&2
    exit 2
fi

MODEL_KEY="$1"
CHIPS="$2"
PORT="$3"
MODE="${4:-offload}"
HOST_GB_OVERRIDE="${5:-}"
CONTROL_PORT=$((PORT + 1))

IFS=, read -ra CHIP_ARR <<< "$CHIPS"
TP="${#CHIP_ARR[@]}"

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"

case "$MODEL_KEY" in
    0.8b|0.8B)
        MODEL_PATH="${MODEL_08B:-$MODELS_DIR/Qwen3.5-0.8B}"
        SERVED_NAME="qwen35-0.8b"
        DEFAULT_HOST_GB="2.0"
        DEFAULT_MAX_TOTAL_TOKENS="24576"
        DEFAULT_MAX_NUM_SEQS="8"
        ;;
    4b|4B)
        MODEL_PATH="${MODEL_4B:-$MODELS_DIR/Qwen3.5-4B}"
        SERVED_NAME="qwen35-4b"
        DEFAULT_HOST_GB="8.0"
        DEFAULT_MAX_TOTAL_TOKENS="24576"
        DEFAULT_MAX_NUM_SEQS="8"
        ;;
    9b|9B)
        MODEL_PATH="${MODEL_9B:-$MODELS_DIR/Qwen3.5-9B}"
        SERVED_NAME="qwen35-9b"
        DEFAULT_HOST_GB="16.0"
        DEFAULT_MAX_TOTAL_TOKENS="24576"
        DEFAULT_MAX_NUM_SEQS="8"
        ;;
    27b|27B)
        MODEL_PATH="${MODEL_27B:-$MODELS_DIR/Qwen3.5-27B}"
        SERVED_NAME="qwen35-27b"
        DEFAULT_HOST_GB="32.0"
        DEFAULT_MAX_TOTAL_TOKENS="24576"
        DEFAULT_MAX_NUM_SEQS="8"
        ;;
    *)
        echo "Unsupported model key: $MODEL_KEY (expected 0.8b|4b|9b|27b)" >&2
        exit 2
        ;;
esac

HOST_GB="${HOST_GB_OVERRIDE:-$DEFAULT_HOST_GB}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-$DEFAULT_MAX_TOTAL_TOKENS}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$DEFAULT_MAX_NUM_SEQS}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-2048}"
PREFIX_GRANULARITY="${PREFIX_GRANULARITY:-128}"

source "$REPO_ROOT/.venv/bin/activate"
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u

export PYTHONPATH="$REPO_ROOT/test:$REPO_ROOT/python:$REPO_ROOT/tokenspeed-kernel/python:$REPO_ROOT/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"
export TOKENSPEED_KERNEL_BACKEND=npu
export ASCEND_RT_VISIBLE_DEVICES="$CHIPS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cmd=(
    python -B -m tokenspeed.cli serve "$MODEL_PATH"
    --served-model-name "$SERVED_NAME"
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
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --prefix-granularity "$PREFIX_GRANULARITY"
    --host 127.0.0.1
    --port "$PORT"
    --control-port "$CONTROL_PORT"
)

if [[ "$MODE" == "offload" ]]; then
    cmd+=(--kvstore-size "$HOST_GB" --kvstore-io-backend kernel --retraction-snapshot-max-requests "${RETRACTION_MAX_REQS:-4}")
elif [[ "$MODE" == "no-offload" ]]; then
    cmd+=(--disable-kvstore --retraction-snapshot-ratio 0)
else
    echo "Mode must be offload or no-offload, got: $MODE" >&2
    exit 2
fi

if [[ -n "${GPU_MEM_UTIL:-}" ]]; then
    cmd+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
fi

echo "=================================================================="
echo "HW4 Serve:     $SERVED_NAME (TP=$TP, chips=$CHIPS, mode=$MODE)"
echo "Model Path:    $MODEL_PATH"
echo "Host L2 Pool:  $HOST_GB GB | MaxTokens: $MAX_TOTAL_TOKENS | MaxSeqs: $MAX_NUM_SEQS"
echo "API Endpoint:  http://127.0.0.1:$PORT"
echo "Cache Stats:   http://127.0.0.1:$CONTROL_PORT/cache_stats"
echo "=================================================================="
exec "${cmd[@]}"
