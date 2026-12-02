# GPU image: Triton kernels require Linux + CUDA.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/root/.cache/huggingface

COPY pyproject.toml README.md ./
COPY miniserve ./miniserve
RUN pip install --no-cache-dir -e ".[gpu]"

EXPOSE 8000
ENV MODEL=Qwen/Qwen2.5-1.5B-Instruct
CMD ["sh", "-c", "python -m miniserve.server.api --model $MODEL --host 0.0.0.0 --port 8000"]
