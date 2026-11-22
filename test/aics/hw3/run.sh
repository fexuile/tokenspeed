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

CHIP_1="${HW3_CHIP_1:-1}"
CHIPS_2="${HW3_CHIPS_2:-6,7}"
MODEL_08B="${HW3_MODEL_08B:-$HOME/models/Qwen3.5-0.8B}"
MODEL_4B="${HW3_MODEL_4B:-$HOME/models/Qwen3.5-4B}"
OUT_DIR="$REPO_ROOT/outputs/aics-hw3"
mkdir -p "$OUT_DIR"

TARGET="${1:-help}"
case "$TARGET" in
    unit)
        pytest -q \
            test/aics/hw3/test_hw3_unit.py \
            test/runtime/test_host_executor.py \
            test/runtime/test_retraction_image_executor.py \
            test/runtime/test_cli_config_compat.py \
            test/test_host_cache_storage.py \
            test/test_cache_transfer_layout.py \
            tokenspeed-scheduler/python/tests/
        ;;
    verify-08b-tp1)
        ASCEND_RT_VISIBLE_DEVICES="$CHIP_1" python -B -m aics.hw3.verify_offload \
            --model "$MODEL_08B" --tp 1 --small-host-gb 0.06 --large-host-gb 1.0 \
            --output-json "$OUT_DIR/verify_0.8b_tp1.json"
        ;;
    verify-08b-tp2)
        ASCEND_RT_VISIBLE_DEVICES="$CHIPS_2" python -B -m aics.hw3.verify_offload \
            --model "$MODEL_08B" --tp 2 --small-host-gb 0.04 --large-host-gb 0.5 \
            --compare-ref-json "$OUT_DIR/verify_0.8b_tp1.json" \
            --output-json "$OUT_DIR/verify_0.8b_tp2.json"
        ;;
    verify-4b-tp2)
        ASCEND_RT_VISIBLE_DEVICES="$CHIPS_2" python -B -m aics.hw3.verify_offload \
            --model "$MODEL_4B" --tp 2 --small-host-gb 0.08 --large-host-gb 2.0 \
            --output-json "$OUT_DIR/verify_4b_tp2.json"
        ;;
    bench-08b-tp1)
        ASCEND_RT_VISIBLE_DEVICES="$CHIP_1" python -B -m aics.hw3.bench_offload \
            --model "$MODEL_08B" --tp 1 --max-total-tokens 8192 \
            --small-host-gb 0.10 --large-host-gb 1.0 \
            --output-json "$OUT_DIR/bench_0.8b_tp1.json"
        ;;
    bench-4b-tp2)
        ASCEND_RT_VISIBLE_DEVICES="$CHIPS_2" python -B -m aics.hw3.bench_offload \
            --model "$MODEL_4B" --tp 2 --max-total-tokens 8192 \
            --small-host-gb 0.12 --large-host-gb 2.0 \
            --output-json "$OUT_DIR/bench_4b_tp2.json"
        ;;
    overload)
        ASCEND_RT_VISIBLE_DEVICES="$CHIP_1" python -B -m aics.hw3.overload_compare \
            --model "$MODEL_08B" --tp 1 --host-gb 1.0 \
            --output-json "$OUT_DIR/overload_0.8b_tp1.json"
        ;;
    summary)
        python -B -m aics.hw3.summarize_hw3 --outputs-dir "$OUT_DIR"
        ;;
    *)
        echo "Usage: bash test/aics/hw3/run.sh <unit|verify-08b-tp1|verify-08b-tp2|verify-4b-tp2|bench-08b-tp1|bench-4b-tp2|overload|summary>"
        exit 2
        ;;
esac
