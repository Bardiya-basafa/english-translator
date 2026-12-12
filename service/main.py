"""FastAPI service exposing POST /translate.

Run from the repository root:
    MODEL_DIR=export QUANTIZED=1 uvicorn service.main:app --host 0.0.0.0 --port 8000
or load from the Hub instead of a local directory:
    HF_REPO=<hf-username>/en-fa-compact-mt QUANTIZED=1 uvicorn service.main:app

Example:
    curl -s localhost:8000/translate -H 'content-type: application/json' \
         -d '{"text": "Where is the train station?", "target_lang": "fa"}'
"""
from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.translator import Translator, detect_lang  # noqa: E402

MAX_CHARS = 5000


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    source_lang: Literal["auto", "en", "fa"] = "auto"
    target_lang: Optional[Literal["en", "fa"]] = None
    beam_size: int = Field(4, ge=1, le=8)


class TranslateResponse(BaseModel):
    translation: str
    source_lang: str
    target_lang: str
    beam_size: int
    latency_ms: float


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def load_translator_from_env() -> Translator:
    quantized = _env_flag("QUANTIZED", "1")
    model_dir = os.environ.get("MODEL_DIR", "")
    repo = os.environ.get("HF_REPO", "")
    if model_dir:
        return Translator.from_dir(model_dir, "cpu", quantized=quantized)
    if repo:
        return Translator.from_hub(repo, "cpu", quantized=quantized)
    raise RuntimeError("set MODEL_DIR (local export directory) or HF_REPO (Hub repo id)")


def create_app(translator: Optional[Translator] = None, num_threads: int = 0) -> FastAPI:
    """Build the app. Pass a Translator directly (tests) or rely on env vars."""
    state = {"translator": translator}
    lock = threading.Lock()  # one decode at a time; PyTorch uses intra-op threads

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        import torch

        threads = num_threads or int(os.environ.get("NUM_THREADS", "0"))
        if threads:
            torch.set_num_threads(threads)
        if state["translator"] is None:
            state["translator"] = load_translator_from_env()
        yield

    app = FastAPI(title="Offline English-Persian Translator", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        tr = state["translator"]
        return {"status": "ok" if tr is not None else "loading", "langs": ["en", "fa"]}

    @app.post("/translate", response_model=TranslateResponse)
    def translate(req: TranslateRequest) -> TranslateResponse:
        tr = state["translator"]
        if tr is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        src = detect_lang(req.text) if req.source_lang == "auto" else req.source_lang
        tgt = req.target_lang or ("en" if src == "fa" else "fa")
        if src == tgt:
            raise HTTPException(status_code=422, detail="source_lang and target_lang must differ")
        start = time.perf_counter()
        with lock:
            out = tr.translate_text(req.text, src, tgt, beam_size=req.beam_size)
        return TranslateResponse(
            translation=out,
            source_lang=src,
            target_lang=tgt,
            beam_size=req.beam_size,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 1),
        )

    return app


# Module-level app for `uvicorn service.main:app`; the model loads at startup.
app = create_app()
