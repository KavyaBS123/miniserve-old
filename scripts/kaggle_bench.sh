#!/usr/bin/env bash
# Full M6 benchmark on a Kaggle T4. Run from the repo root in a notebook cell:
#   !cd /kaggle/working/miniserve && bash scripts/kaggle_bench.sh            # full (~3-4 h)
#   !cd /kaggle/working/miniserve && QUICK=1 bash scripts/kaggle_bench.sh    # smoke test (~20 min)
#   ONLY_VLLM=1 skips the MiniServe runs (keeps existing results) and runs just the vLLM baseline.
# Results: bench/results/*.json, bench/results/summary.csv, docs/figures/*.png, docs/RESULTS.md
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DRAFT=${DRAFT:-Qwen/Qwen2.5-0.5B-Instruct}
if [[ "${QUICK:-0}" == "1" ]]; then
  COMMON="--runs 1 --concurrency 1 16 --requests-per-level 16 --warmup 2"
  SPEC_CC="1 16"
else
  COMMON="--runs 3 --concurrency 1 4 16 64 --warmup 4"
  SPEC_CC="1 4 16 64"
fi
B="python -m bench.run_bench --model $MODEL --max-out 512"

echo "== install =="
pip install -q -e ".[dev,bench]" --no-deps
pip install -q safetensors huggingface_hub tokenizers "transformers>=4.40" fastapi "uvicorn[standard]" \
    pydantic pytest pytest-asyncio httpx matplotlib pandas
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

run() { echo "== $* =="; "$@" || echo "!! FAILED: $*"; }

if [[ "${ONLY_VLLM:-0}" != "1" ]]; then
# --- MiniServe main config + ablations (runs before vLLM is installed, on Kaggle's stock torch)
run $B --server miniserve --tag miniserve --workloads fixed sharegpt $COMMON --poisson-rates 1 4
run $B --server miniserve --tag mini_reference_attn --workloads fixed $COMMON --server-args="--attn-backend reference"
run $B --server miniserve --tag mini_contiguous     --workloads fixed $COMMON --server-args="--reserve-full-context"
run $B --server miniserve --tag mini_static         --workloads fixed $COMMON --server-args="--static-batching"
# Speculative decoding: chat prompts (natural text), spec off is the baseline at the same settings.
run $B --server miniserve --tag miniserve --workloads chat --runs ${RUNS:-3} --concurrency $SPEC_CC --warmup 2
for K in 2 4 6; do
  run $B --server miniserve --tag spec_k$K --workloads chat --runs ${RUNS:-3} --concurrency $SPEC_CC --warmup 2 \
      --server-args="--draft-model $DRAFT --num-speculative-tokens $K"
done
run python -m bench.spec_check --model $MODEL --draft $DRAFT --ks 2 4 6
run python -m bench.profile_engine --model $MODEL
fi

# --- vLLM baseline, in its own Python 3.12 venv: vLLM 0.9.2 (last release with the V0 path
# for the T4's sm75) requires Python < 3.13, and Kaggle ships 3.13. A separate venv also
# keeps vLLM's pinned torch away from the one MiniServe ran on.
echo "== install vLLM (separate venv) =="
pip install -q uv
VLLM_VENV=${VLLM_VENV:-/kaggle/working/vllm-venv}
[[ -d /kaggle/working ]] || VLLM_VENV=.vllm-venv
uv venv -q -p 3.12 "$VLLM_VENV"
uv pip install -q -p "$VLLM_VENV/bin/python" -r bench/requirements-vllm.txt
export VLLM_PYTHON="$VLLM_VENV/bin/python"
"$VLLM_PYTHON" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
run $B --server vllm --tag vllm --workloads fixed sharegpt $COMMON --poisson-rates 1 4
run $B --server vllm --tag vllm_eager --workloads fixed $COMMON --server-args="--enforce-eager"

echo "== report =="
python -m bench.plot
python -m bench.report
ls -la bench/results docs/figures
echo "Download bench/results, docs/figures and docs/RESULTS.md from the Output panel."
