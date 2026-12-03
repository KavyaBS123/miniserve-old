"""M4 (CPU): OpenAI-compatible server on the tiny model."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest

from miniserve.engine.engine import AsyncLLMEngine
from miniserve.engine.sequence import SamplingParams
from miniserve.server.api import build_parser, create_app, engine_config_from_args
from tests.test_engine import _engine

MODEL = "tiny-test"


@pytest.fixture
def client_and_engine():
    eng = AsyncLLMEngine(_engine())
    transport = httpx.ASGITransport(app=create_app(eng, MODEL))
    return httpx.AsyncClient(transport=transport, base_url="http://t"), eng


def _sse_events(text: str) -> list:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


async def test_health_models_metrics(client_and_engine):
    client, _ = client_and_engine
    assert (await client.get("/health")).json() == {"status": "ok"}
    models = (await client.get("/v1/models")).json()
    assert models["data"][0]["id"] == MODEL
    m = (await client.get("/metrics")).text
    for key in ("num_waiting", "num_running", "kv_utilization", "generation_tokens_per_s"):
        assert f"miniserve_{key} " in m


async def test_completion_non_stream_matches_engine(client_and_engine):
    client, _ = client_and_engine
    body = {"model": MODEL, "prompt": "hello", "max_tokens": 12, "temperature": 0}
    r = (await client.post("/v1/completions", json=body)).json()
    ref = _engine().generate(["hello"], SamplingParams(temperature=0, max_tokens=12))[0]
    assert r["object"] == "text_completion"
    assert r["choices"][0]["text"] == ref.output_text
    assert r["choices"][0]["finish_reason"] == "length"
    assert r["usage"] == {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}


async def test_completion_stream_sse(client_and_engine):
    client, _ = client_and_engine
    body = {"prompt": "hello", "max_tokens": 12, "temperature": 0, "stream": True}
    r = await client.post("/v1/completions", json=body)
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = _sse_events(r.text)
    assert ev[-1] == "[DONE]"
    chunks = [e for e in ev[:-1] if e["choices"]]
    assert len(chunks) == 12  # one event per generated token
    text = "".join(c["choices"][0]["text"] for c in chunks)
    ref = _engine().generate(["hello"], SamplingParams(temperature=0, max_tokens=12))[0]
    assert text == ref.output_text
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert ev[-2]["usage"]["completion_tokens"] == 12


async def test_chat_stream_and_non_stream(client_and_engine):
    client, _ = client_and_engine
    msgs = [{"role": "user", "content": "hi"}]
    r = (
        await client.post(
            "/v1/chat/completions", json={"messages": msgs, "max_tokens": 8, "temperature": 0}
        )
    ).json()
    assert r["object"] == "chat.completion" and r["choices"][0]["message"]["role"] == "assistant"
    content = r["choices"][0]["message"]["content"]
    s = await client.post(
        "/v1/chat/completions",
        json={"messages": msgs, "max_tokens": 8, "temperature": 0, "stream": True},
    )
    ev = [e for e in _sse_events(s.text) if e != "[DONE]" and e["choices"]]
    assert ev[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in ev) == content


async def test_seeded_sampling_reproducible(client_and_engine):
    client, _ = client_and_engine
    body = {"prompt": "abc", "max_tokens": 10, "temperature": 1.0, "seed": 123}
    a = (await client.post("/v1/completions", json=body)).json()["choices"][0]["text"]
    b = (await client.post("/v1/completions", json=body)).json()["choices"][0]["text"]
    assert a == b


async def test_bad_requests(client_and_engine):
    client, _ = client_and_engine
    assert (await client.post("/v1/completions", json={"prompt": "x" * 300})).status_code == 400
    assert (await client.post("/v1/completions", json={"prompt": "x", "n": 2})).status_code == 400
    assert (
        await client.post("/v1/completions", json={"prompt": "x", "temperature": -1})
    ).status_code == 422


def test_cli_parses_and_builds_config():
    args = build_parser().parse_args(["--model", "m", "--max-model-len", "512", "--device", "cpu"])
    cfg = engine_config_from_args(args)
    assert cfg.scheduler.max_model_len == 512 and cfg.dtype == "float32"


def test_real_server_client_disconnect_aborts_request():
    """Start uvicorn for real, open a long stream, hang up after 3 events, and check the
    engine aborted the request and freed every KV block."""
    import uvicorn

    eng = AsyncLLMEngine(_engine())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(eng, MODEL), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        body = {
            "prompt": "abc",
            "max_tokens": 120,
            "ignore_eos": True,
            "stream": True,
            "temperature": 0,
        }
        with httpx.stream(
            "POST", f"http://127.0.0.1:{port}/v1/completions", json=body, timeout=30
        ) as r:
            seen = 0
            for line in r.iter_lines():
                if line.startswith("data: "):
                    seen += 1
                if seen >= 3:
                    break  # hang up mid-generation
        for _ in range(100):
            if not eng.engine.has_unfinished():
                break
            time.sleep(0.05)
        st = eng.stats()
        assert st["num_running"] == 0 and st["num_waiting"] == 0
        assert st["kv_blocks_used"] == 0
        assert st["total_generated_tokens"] < 120  # stopped early
    finally:
        server.should_exit = True
        thread.join(timeout=5)


async def test_concurrent_requests_all_complete(client_and_engine):
    client, eng = client_and_engine
    bodies = [{"prompt": f"p{i}", "max_tokens": 10 + i, "temperature": 0} for i in range(8)]
    rs = await asyncio.gather(*[client.post("/v1/completions", json=b) for b in bodies])
    assert [r.json()["usage"]["completion_tokens"] for r in rs] == [10 + i for i in range(8)]
    assert eng.stats()["kv_blocks_used"] == 0
