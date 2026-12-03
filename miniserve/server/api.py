"""OpenAI-compatible HTTP server.

Endpoints:
  POST /v1/completions        (stream and non-stream)
  POST /v1/chat/completions   (stream and non-stream, model's chat template applied)
  GET  /v1/models
  GET  /health
  GET  /metrics               (Prometheus text: queue depth, running seqs, KV usage,
                               tokens/s, preemptions, spec-decode acceptance rate)

Run:  python -m miniserve.server.api --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from miniserve.engine.engine import AsyncLLMEngine, RequestOutput
from miniserve.engine.sequence import SamplingParams

# ----------------------------------------------------------------------------- schemas


class _SamplingFields(BaseModel):
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = -1  # extension (vLLM-compatible)
    repetition_penalty: float = Field(default=1.0, gt=0)  # extension
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    ignore_eos: bool = False  # extension, used by benchmarks to fix output length
    n: int = 1

    def sampling_params(self, default_max_tokens: int) -> SamplingParams:
        if self.n != 1:
            raise HTTPException(400, "only n=1 is supported")
        stop = [self.stop] if isinstance(self.stop, str) else list(self.stop or [])
        try:
            return SamplingParams(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                max_tokens=self.max_tokens or default_max_tokens,
                stop=stop,
                ignore_eos=self.ignore_eos,
                seed=self.seed,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e


class CompletionRequest(_SamplingFields):
    prompt: str | list[int]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(_SamplingFields):
    messages: list[ChatMessage]
    max_completion_tokens: int | None = Field(default=None, ge=1)


# ----------------------------------------------------------------------------- app


def _sse(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _usage(out: RequestOutput) -> dict[str, int]:
    c = len(out.output_token_ids)
    return {
        "prompt_tokens": out.prompt_len,
        "completion_tokens": c,
        "total_tokens": out.prompt_len + c,
    }


def create_app(engine: AsyncLLMEngine, model_name: str) -> FastAPI:
    app = FastAPI(title="MiniServe", version="0.1.0")
    tokenizer = engine.engine.tokenizer
    default_max_tokens = 16

    async def _collect(
        request: Request, gen: AsyncIterator[RequestOutput], rid: str
    ) -> RequestOutput:
        last: RequestOutput | None = None
        async for out in gen:
            last = out
            if await request.is_disconnected():
                await engine.abort(rid)
                raise HTTPException(499, "client disconnected")
        assert last is not None
        return last

    def _start(
        prompt: str | list[int], params: SamplingParams, rid: str
    ) -> AsyncIterator[RequestOutput]:
        return engine.generate(prompt, params, request_id=rid)

    async def _first(
        gen: AsyncIterator[RequestOutput],
    ) -> tuple[RequestOutput | None, Exception | None]:
        """Pull the first output eagerly so request errors become HTTP 400, not a broken stream."""
        try:
            return await gen.__anext__(), None
        except StopAsyncIteration:
            return None, None
        except ValueError as e:
            return None, e

    # ---------------------------------------------------------------- completions
    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request) -> Any:
        params = body.sampling_params(default_max_tokens)
        rid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        gen = _start(body.prompt, params, rid)
        first, err = await _first(gen)
        if err is not None:
            raise HTTPException(400, str(err))
        assert first is not None

        def chunk(out: RequestOutput) -> dict[str, Any]:
            return {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": out.new_text,
                        "logprobs": None,
                        "finish_reason": out.finish_reason.openai if out.finish_reason else None,
                    }
                ],
            }

        if body.stream:

            async def stream() -> AsyncIterator[str]:
                try:
                    yield _sse(chunk(first))
                    last = first
                    async for out in gen:
                        last = out
                        yield _sse(chunk(out))
                finally:
                    # On client disconnect Starlette cancels this generator; closing the
                    # engine stream immediately aborts the request and frees its blocks.
                    await gen.aclose()  # type: ignore[attr-defined]
                final = chunk(last)
                final["choices"] = []
                final["usage"] = _usage(last)
                yield _sse(final)
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        last = first if first.finished else await _collect(request, gen, rid)
        resp = chunk(last)
        resp["choices"][0]["text"] = last.output_text
        resp["usage"] = _usage(last)
        return JSONResponse(resp)

    # ---------------------------------------------------------------- chat
    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Any:
        if body.max_completion_tokens and not body.max_tokens:
            body.max_tokens = body.max_completion_tokens
        params = body.sampling_params(default_max_tokens)
        if not hasattr(tokenizer, "apply_chat_template"):
            raise HTTPException(400, "tokenizer has no chat template")
        prompt = tokenizer.apply_chat_template([m.model_dump() for m in body.messages])
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        gen = _start(prompt, params, rid)
        first, err = await _first(gen)
        if err is not None:
            raise HTTPException(400, str(err))
        assert first is not None

        def chunk(delta: dict[str, Any], finish: str | None) -> dict[str, Any]:
            return {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        def fin(out: RequestOutput) -> str | None:
            return out.finish_reason.openai if out.finish_reason else None

        if body.stream:

            async def stream() -> AsyncIterator[str]:
                try:
                    yield _sse(chunk({"role": "assistant", "content": ""}, None))
                    yield _sse(chunk({"content": first.new_text}, fin(first)))
                    last = first
                    async for out in gen:
                        last = out
                        yield _sse(chunk({"content": out.new_text}, fin(out)))
                finally:
                    await gen.aclose()  # type: ignore[attr-defined]
                final = chunk({}, None)
                final["choices"] = []
                final["usage"] = _usage(last)
                yield _sse(final)
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        last = first if first.finished else await _collect(request, gen, rid)
        return JSONResponse(
            {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": last.output_text},
                        "finish_reason": fin(last),
                    }
                ],
                "usage": _usage(last),
            }
        )

    # ---------------------------------------------------------------- misc
    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "miniserve"}],
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        st = engine.stats()
        lines = []
        for key, help_ in [
            ("num_waiting", "Requests waiting to be scheduled"),
            ("num_running", "Sequences currently running"),
            ("kv_blocks_used", "KV-cache blocks in use"),
            ("kv_blocks_total", "KV-cache blocks allocated"),
            ("kv_utilization", "Fraction of KV-cache blocks in use"),
            ("num_preemptions", "Total preemptions (recompute)"),
            ("total_generated_tokens", "Total output tokens generated"),
            ("total_prompt_tokens", "Total prompt tokens prefilled"),
            ("generation_tokens_per_s", "Output tokens/s over the last 10s"),
            ("spec_proposed_tokens", "Speculative decoding: draft tokens proposed"),
            ("spec_accepted_tokens", "Speculative decoding: draft tokens accepted"),
            ("spec_acceptance_rate", "Speculative decoding: accepted / proposed draft tokens"),
        ]:
            val = st.get(key)
            if val is None:
                continue
            lines += [f"# HELP miniserve_{key} {help_}", f"miniserve_{key} {float(val)}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniServe OpenAI-compatible server")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--served-model-name", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default=None, help="cuda | cpu | mps (default: cuda if available)")
    p.add_argument("--dtype", default=None, help="float16 | bfloat16 | float32")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-num-batched-tokens", type=int, default=4096)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--num-blocks", type=int, default=None, help="override memory profiling")
    p.add_argument("--draft-model", default=None, help="enable speculative decoding")
    p.add_argument("--num-speculative-tokens", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    # Ablation switches (see bench/)
    p.add_argument(
        "--static-batching", action="store_true", help="ablation: no continuous batching"
    )
    p.add_argument(
        "--reserve-full-context", action="store_true", help="ablation: contiguous-style reservation"
    )
    p.add_argument(
        "--attn-backend",
        choices=["auto", "reference"],
        default="auto",
        help="ablation: 'reference' forces the PyTorch gather attention instead of Triton",
    )
    return p


def engine_config_from_args(args: argparse.Namespace):  # -> EngineConfig
    import torch

    from miniserve.config import CacheConfig, EngineConfig, SchedulerConfig, SpecDecodeConfig

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = args.dtype or ("float16" if device == "cuda" else "float32")
    return EngineConfig(
        model=args.model,
        dtype=dtype,
        device=device,
        seed=args.seed,
        cache=CacheConfig(
            block_size=args.block_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            num_blocks=args.num_blocks,
        ),
        scheduler=SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_model_len=args.max_model_len,
            static_batching=args.static_batching,
            reserve_full_context=args.reserve_full_context,
        ),
        spec=SpecDecodeConfig(
            draft_model=args.draft_model, num_speculative_tokens=args.num_speculative_tokens
        ),
    )


def main(argv: list[str] | None = None) -> None:
    import os

    import uvicorn

    from miniserve.engine.engine import LLMEngine

    args = build_parser().parse_args(argv)
    os.environ["MINISERVE_ATTN_BACKEND"] = args.attn_backend
    cfg = engine_config_from_args(args)
    engine = AsyncLLMEngine(LLMEngine.from_config(cfg))
    app = create_app(engine, args.served_model_name or args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
