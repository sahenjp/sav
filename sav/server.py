"""FastAPI serving layer for /v1/systemone."""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .engine.base import DecisionEngine
from .runtime import detect_torch_device
from .schema import SystemOneRequest, SystemOneResponse
from .ui import PLAYGROUND_HTML


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _redact_url(url: str) -> str:
    """Strip username, password, query, and fragment from a service URL.

    Preserves ``scheme://hostname[:port]/path`` (IPv6 hosts keep their
    brackets) so ``/health`` can report the endpoint it talks to without
    leaking credentials embedded in the URL.
    """
    url = (url or "").strip()
    if not url:
        return ""
    try:
        if "://" not in url:
            parts = urlsplit("//" + url)
            clean_netloc = parts.netloc.rsplit("@", 1)[-1]
            return f"{clean_netloc}{parts.path}"
        parts = urlsplit(url)
        hostport = parts.netloc.rsplit("@", 1)[-1]
        return urlunsplit((parts.scheme, hostport, parts.path, "", ""))
    except ValueError:
        return "<redacted>"


def create_app(engine: DecisionEngine) -> FastAPI:
    app = FastAPI(title="Sav /v1/systemone")
    app.state.engine = engine
    app.state.request_count = 0
    app.state.error_count = 0
    app.state.latencies_ms = []

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        started = time.perf_counter()
        app.state.request_count += 1
        try:
            response = await call_next(request)
        except Exception:
            app.state.error_count += 1
            app.state.latencies_ms.append((time.perf_counter() - started) * 1000.0)
            raise
        if response.status_code >= 400:
            app.state.error_count += 1
        app.state.latencies_ms.append((time.perf_counter() - started) * 1000.0)
        return response

    @app.get("/", response_class=HTMLResponse)
    async def playground() -> HTMLResponse:
        return HTMLResponse(content=PLAYGROUND_HTML)

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    async def systemone(request: SystemOneRequest) -> SystemOneResponse:
        try:
            return engine.decide(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    async def health() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "ok",
            "model": getattr(engine, "model_name_or_path", "sav-0.8b"),
            "attention_mode": engine.attention_mode,
            "backend": engine.backend,
        }
        config_engine = getattr(engine, "heavy_engine", engine)
        twice_max_tokens = getattr(config_engine, "twice_max_tokens", None)
        if twice_max_tokens is None:
            twice_max_tokens = getattr(getattr(config_engine, "layout", None), "twice_max_tokens", None)
        tta_rotations = getattr(config_engine, "tta_rotations", None)
        if twice_max_tokens is not None:
            payload["twice_max_tokens"] = twice_max_tokens
        if tta_rotations is not None:
            payload["tta_rotations"] = tta_rotations
        echo_long_questions = getattr(config_engine, "echo_long_questions", None)
        if echo_long_questions:
            payload["echo_long_questions"] = bool(echo_long_questions)
        if engine.backend == "cascade":
            payload["cascade_threshold"] = getattr(engine, "threshold", None)
            payload["cascade_max_fast_tokens"] = getattr(engine, "max_fast_tokens", None)
            if getattr(engine, "min_margin", None) is not None:
                payload["cascade_min_margin"] = engine.min_margin
        if engine.backend == "openai":
            openai_url = getattr(engine, "base_url", None)
            payload["openai_url"] = _redact_url(openai_url) if openai_url else openai_url
        if engine.backend == "llamacpp":
            llama_url = getattr(engine, "base_url", None)
            if llama_url:
                payload["llama_url"] = _redact_url(llama_url)
        if getattr(engine, "load_in_4bit", False):
            payload["load_in_4bit"] = True
        return payload

    @app.get("/v1/metrics")
    async def metrics() -> dict[str, float | int]:
        latencies = list(app.state.latencies_ms)
        return {
            "request_count": int(app.state.request_count),
            "error_count": int(app.state.error_count),
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
            "latency_mean_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        }

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the Sav System-1 /v1/systemone API")
    parser.add_argument(
        "--backend", choices=["mock", "torch", "llamacpp", "loop", "cascade", "openai"], default="mock"
    )
    parser.add_argument("--model", default="sav-0.8b")
    parser.add_argument("--attention-mode", choices=["causal", "bidirectional_prompt"], default="causal")
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device for torch/loop backends; 'auto' detects cuda/mps/cpu",
    )
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--num-loops", type=int, default=None, help="Override loop depth for loop backend")
    parser.add_argument("--adaptive-threshold", type=float, default=None, help="Adaptive stopper threshold for loop backend")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8081")
    parser.add_argument("--tokenizer", default=None, help="HF tokenizer path for llamacpp/openai backends")
    parser.add_argument("--openai-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument(
        "--openai-api-key",
        default=None,
        help="API key for the openai backend (falls back to SAV_OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--openai-text-prompt",
        action="store_true",
        help="Send decoded text instead of token ids for the openai backend",
    )
    parser.add_argument("--fast-llama-url", default="http://127.0.0.1:8081")
    parser.add_argument("--fast-tokenizer", default=None, help="HF tokenizer path for the cascade fast model")
    parser.add_argument("--heavy-llama-url", default="http://127.0.0.1:8082")
    parser.add_argument("--heavy-tokenizer", default=None, help="HF tokenizer path for the cascade heavy model")
    parser.add_argument("--cascade-threshold", type=float, default=0.80)
    parser.add_argument("--cascade-max-fast-tokens", type=int, default=None)
    parser.add_argument(
        "--cascade-min-margin",
        type=float,
        default=None,
        help="Escalate to the heavy engine when the top-2 probability margin falls below this value",
    )
    parser.add_argument(
        "--echo-long-questions",
        action="store_true",
        default=False,
        help="Echo question/options (not the state) once for long prompts that skip a full repeat",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--twice-max-tokens", type=int, default=2048)
    parser.add_argument("--tta-rotations", type=int, default=0)
    parser.add_argument("--tta-gate-confidence", type=float, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.device == "auto":
        args.device = detect_torch_device()

    if not 0.0 <= args.cascade_threshold <= 1.0:
        parser.error("--cascade-threshold must be between 0.0 and 1.0")
    if args.cascade_min_margin is not None and (
        not math.isfinite(args.cascade_min_margin) or not 0.0 <= args.cascade_min_margin <= 1.0
    ):
        parser.error("--cascade-min-margin must be between 0.0 and 1.0")
    if args.cascade_max_fast_tokens is not None:
        if args.backend != "cascade":
            parser.error("--cascade-max-fast-tokens is only supported with --backend cascade")
        if args.cascade_max_fast_tokens < 1:
            parser.error("--cascade-max-fast-tokens must be greater than or equal to 1")
    if args.load_in_4bit:
        if args.backend != "torch":
            parser.error("--load-in-4bit is only supported with --backend torch")
        if args.device is None or args.device.split(":", 1)[0].lower() == "cpu":
            parser.error("--load-in-4bit requires a non-CPU --device")
    if args.twice_max_tokens <= 0:
        parser.error("--twice-max-tokens must be greater than 0")
    if args.tta_rotations < 0:
        parser.error("--tta-rotations must be greater than or equal to 0")
    if args.tta_gate_confidence is not None and (
        not math.isfinite(args.tta_gate_confidence)
        or not 0.0 <= args.tta_gate_confidence <= 1.0
    ):
        parser.error("--tta-gate-confidence must be between 0.0 and 1.0")

    if args.backend == "mock":
        from .engine.mock_engine import MockDecisionEngine

        engine = MockDecisionEngine(
            attention_mode=args.attention_mode,
            echo_long_questions=args.echo_long_questions,
        )
    elif args.backend == "torch":
        from .engine.torch_engine import TorchDecisionEngine

        engine = TorchDecisionEngine(
            args.model,
            attention_mode=args.attention_mode,
            device=args.device,
            dtype=args.dtype,
            twice_max_tokens=args.twice_max_tokens,
            tta_rotations=args.tta_rotations,
            tta_gate_confidence=args.tta_gate_confidence,
            load_in_4bit=args.load_in_4bit,
            echo_long_questions=args.echo_long_questions,
        )
    elif args.backend == "loop":
        from .engine.loop_engine import SavLoopDecisionEngine

        engine = SavLoopDecisionEngine(
            args.model,
            attention_mode=args.attention_mode,
            device=args.device,
            dtype=args.dtype,
            num_loops=args.num_loops,
            adaptive_threshold=args.adaptive_threshold,
        )
    elif args.backend == "openai":
        from .engine.openai_engine import OpenAIDecisionEngine

        engine = OpenAIDecisionEngine(
            args.openai_url,
            model=args.model,
            tokenizer_path=args.tokenizer,
            api_key=args.openai_api_key or os.environ.get("SAV_OPENAI_API_KEY"),
            attention_mode=args.attention_mode,
            twice_max_tokens=args.twice_max_tokens,
            tta_rotations=args.tta_rotations,
            tta_gate_confidence=args.tta_gate_confidence,
            send_token_ids=not args.openai_text_prompt,
            echo_long_questions=args.echo_long_questions,
        )
    elif args.backend == "cascade":
        from .engine.cascade_engine import CascadeDecisionEngine
        from .engine.llamacpp_engine import LlamaCppDecisionEngine

        fast_engine = LlamaCppDecisionEngine(
            args.fast_llama_url,
            tokenizer_path=args.fast_tokenizer,
            attention_mode=args.attention_mode,
            twice_max_tokens=2048,
            tta_rotations=0,
            tta_gate_confidence=None,
            echo_long_questions=args.echo_long_questions,
        )
        heavy_engine: LlamaCppDecisionEngine | None = None
        try:
            heavy_engine = LlamaCppDecisionEngine(
                args.heavy_llama_url,
                tokenizer_path=args.heavy_tokenizer,
                attention_mode=args.attention_mode,
                twice_max_tokens=args.twice_max_tokens,
                tta_rotations=args.tta_rotations,
                tta_gate_confidence=args.tta_gate_confidence,
                echo_long_questions=args.echo_long_questions,
            )
            engine = CascadeDecisionEngine(
                fast_engine,
                heavy_engine,
                threshold=args.cascade_threshold,
                max_fast_tokens=args.cascade_max_fast_tokens,
                min_margin=args.cascade_min_margin,
                model_name=args.model,
            )
        except Exception:
            if heavy_engine is not None:
                heavy_engine.close()
            fast_engine.close()
            raise
    else:
        from pathlib import Path

        from .engine.llamacpp_engine import LlamaCppDecisionEngine

        tok_path = args.tokenizer or (args.model if Path(args.model).exists() else None)
        engine = LlamaCppDecisionEngine(
            args.llama_url,
            tokenizer_path=tok_path,
            attention_mode=args.attention_mode,
            twice_max_tokens=args.twice_max_tokens,
            tta_rotations=args.tta_rotations,
            tta_gate_confidence=args.tta_gate_confidence,
            echo_long_questions=args.echo_long_questions,
        )

    import uvicorn

    try:
        uvicorn.run(create_app(engine), host=args.host, port=args.port)
    finally:
        if hasattr(engine, "close"):
            engine.close()
