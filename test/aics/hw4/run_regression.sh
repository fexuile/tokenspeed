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

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/.venv/bin/activate"
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u

export PYTHONPATH="$REPO_ROOT/test:$REPO_ROOT/python:$REPO_ROOT/tokenspeed-kernel/python:$REPO_ROOT/tokenspeed-kernel-npu/python${PYTHONPATH:+:$PYTHONPATH}"
export TOKENSPEED_KERNEL_BACKEND=npu
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CHIPS="${HW4_CHIPS:-0,1}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
OUT_DIR="$REPO_ROOT/outputs/aics-hw4/regression"
mkdir -p "$OUT_DIR"

run_one() {
    local key="$1"
    local model="$2"
    local lcm="$3"
    local small_gb="$4"
    local large_gb="$5"
    local out_json="$OUT_DIR/reg_${key}_tp2.json"
    echo "========== [HW4 Regression] $key (TP=2 on chips $CHIPS, lcm=${lcm}, small=${small_gb}GB, large=${large_gb}GB) =========="
    ASCEND_RT_VISIBLE_DEVICES="$CHIPS" python -B -m aics.hw4.verify_hw4_offload         --model "$model" --tp 2 --lcm-tokens "$lcm"         --small-host-gb "$small_gb" --large-host-gb "$large_gb"         --output-json "$out_json"
}

TARGET="${1:-help}"
case "$TARGET" in
    0.8b) run_one "0.8b" "$MODELS_DIR/Qwen3.5-0.8B" 1024 0.04 0.5 ;;
    4b)   run_one "4b"   "$MODELS_DIR/Qwen3.5-4B"   1024 0.08 2.0 ;;
    9b)   run_one "9b"   "$MODELS_DIR/Qwen3.5-9B"   1024 0.08 2.0 ;;
    27b)  run_one "27b"  "$MODELS_DIR/Qwen3.5-27B"  1536 0.15 4.0 ;;
    all)
        run_one "0.8b" "$MODELS_DIR/Qwen3.5-0.8B" 1024 0.04 0.5
        run_one "4b"   "$MODELS_DIR/Qwen3.5-4B"   1024 0.08 2.0
        run_one "9b"   "$MODELS_DIR/Qwen3.5-9B"   1024 0.08 2.0
        run_one "27b"  "$MODELS_DIR/Qwen3.5-27B"  1536 0.15 2.0
        python -B -m aics.hw4.summarize_regression --dir "$OUT_DIR"
        ;;
    summary)
        python -B -m aics.hw4.summarize_regression --dir "$OUT_DIR"
        ;;
    *)
        echo "Usage: HW4_CHIPS=0,1 bash test/aics/hw4/run_regression.sh <0.8b|4b|9b|27b|all|summary>" >&2
        exit 2
        ;;
esac
