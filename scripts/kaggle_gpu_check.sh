#!/usr/bin/env bash
# Run every GPU-only test (Triton kernels + fp16 HF parity) and save the log.
# Usage on Kaggle (GPU T4, Internet ON), from a notebook cell:
#   !cp -r /kaggle/input/<your-dataset>/miniserve /kaggle/working/miniserve   # or git clone
#   !cd /kaggle/working/miniserve && bash scripts/kaggle_gpu_check.sh
set -uo pipefail
cd "$(dirname "$0")/.."

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
HASH=$(git rev-parse --short HEAD 2>/dev/null || cat GIT_HASH 2>/dev/null || echo unknown)
OUT=bench/results/gpu_check_${STAMP}_${HASH}
mkdir -p bench/results

# Kaggle images already ship CUDA torch + triton; don't let pip replace them.
pip install -q -e ".[dev]" --no-deps
pip install -q safetensors huggingface_hub tokenizers "transformers>=4.40" fastapi \
    "uvicorn[standard]" pydantic pytest pytest-asyncio httpx

{
  echo "== env =="; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  python -c "import json; from miniserve.utils import env_info; print(json.dumps(env_info(), indent=1))"
} 2>&1 | tee "${OUT}.log"

status=0
echo "== kernels + CPU suite on GPU box ==" | tee -a "${OUT}.log"
python -m pytest -q -rs -m "not slow" --junitxml="${OUT}_unit.xml" 2>&1 | tee -a "${OUT}.log" || status=1

for M in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
  echo "== HF parity (fp16, CUDA): $M ==" | tee -a "${OUT}.log"
  MINISERVE_PARITY_MODEL=$M python -m pytest -q -s -m slow tests/test_model_parity.py \
      --junitxml="${OUT}_parity_$(basename $M).xml" 2>&1 | tee -a "${OUT}.log" || status=1
done

echo "== done (status=$status) -> ${OUT}.log ==" | tee -a "${OUT}.log"
exit $status
