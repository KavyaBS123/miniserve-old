PY ?= .venv/bin/python
MODEL ?= Qwen/Qwen2.5-1.5B-Instruct
PORT ?= 8000

.PHONY: kaggle-zip install install-gpu test test-gpu lint typecheck check serve bench docker-build docker-run clean

install:            ## CPU dev install (macOS / CI)
	$(PY) -m pip install -e ".[dev]"

install-gpu:        ## Linux + CUDA install (adds Triton + bench deps)
	$(PY) -m pip install -e ".[dev,gpu,bench]"

test:               ## CPU-safe tests (GPU tests auto-skip)
	$(PY) -m pytest -q -m "not slow"

test-gpu:           ## Full suite incl. GPU kernels and HF parity (needs CUDA)
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check miniserve tests bench
	$(PY) -m ruff format --check miniserve tests bench

typecheck:
	$(PY) -m mypy miniserve

check: lint typecheck test

serve:              ## One-command OpenAI-compatible server
	$(PY) -m miniserve.server.api --model $(MODEL) --port $(PORT)

bench:              ## MiniServe vs vLLM benchmark sweep (GPU)
	$(PY) -m bench.run_bench --model $(MODEL)

docker-build:
	docker build -t miniserve:latest .

docker-run:
	docker run --gpus all -p $(PORT):8000 -v $$HOME/.cache/huggingface:/root/.cache/huggingface miniserve:latest

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info

kaggle-zip:         ## Zip the committed tree for upload as a Kaggle Dataset
	mkdir -p dist && rm -f dist/miniserve.zip
	git rev-parse --short HEAD > GIT_HASH
	git archive --prefix=miniserve/ --add-file=GIT_HASH -o dist/miniserve.zip HEAD
	rm -f GIT_HASH
