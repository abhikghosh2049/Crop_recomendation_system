# backend/main.py
"""
FastAPI backend — Crop AI Decision Support System v2
Includes full agentic RAG endpoints with proper async SSE streaming.
"""
import sys, os, base64, json, asyncio

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

from utils.config import N_SIMULATIONS
from backend.model_loader import get_artifacts
from backend.predictor import predict_yield
from backend.climate_simulation import run_climate_simulation
from backend.optimizer import run_optimization

app = FastAPI(
    title="Crop AI Decision Support API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── ML Schemas ─────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    N:             float = Field(..., ge=0,   le=140)
    P:             float = Field(..., ge=5,   le=145)
    K:             float = Field(..., ge=5,   le=205)
    temperature:   float = Field(..., ge=8,   le=44)
    humidity:      float = Field(..., ge=14,  le=100)
    ph:            float = Field(..., ge=3.5, le=10)
    rainfall:      float = Field(..., ge=20,  le=300)
    crop:          str
    n_simulations: int = Field(N_SIMULATIONS, ge=10, le=2000)

class PredictResponse(BaseModel):
    yield_:        float = Field(..., alias="yield")
    risk_score:    float
    mean_yield:    float
    std_yield:     float
    percentile_5:  float
    percentile_95: float
    class Config:
        populate_by_name = True

class OptimizeRequest(BaseModel):
    crop:       str
    preference: str = "balanced"
    pop_size:   int = Field(50,  ge=10, le=200)
    n_gen:      int = Field(30,  ge=5,  le=200)
    n_sim:      int = Field(30,  ge=10, le=200)

# ── Agent Schemas ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query:        str
    language:     str           = "English"
    model:        str           = "llama3.2"
    history:      list          = Field(default_factory=list)
    audio_base64: Optional[str] = None
    audio_ext:    Optional[str] = "webm"

class TranscribeRequest(BaseModel):
    audio_base64: str
    audio_ext:    str = "webm"

# ── ML endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "Crop AI API v2 running"}

@app.get("/crops")
def list_crops():
    return {"crops": get_artifacts().classes}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    arts = get_artifacts()
    if req.crop not in arts.classes:
        raise HTTPException(422, f"Unknown crop '{req.crop}'")
    base_yield = predict_yield(req.N, req.P, req.K, req.temperature,
                               req.humidity, req.ph, req.rainfall, req.crop)
    sim = run_climate_simulation(req.N, req.P, req.K, req.temperature,
                                 req.humidity, req.ph, req.rainfall, req.crop,
                                 n_simulations=req.n_simulations)
    return {"yield": base_yield, "risk_score": sim["risk_score"],
            "mean_yield": sim["mean_yield"], "std_yield": sim["std_yield"],
            "percentile_5": sim["percentile_5"], "percentile_95": sim["percentile_95"]}

@app.post("/optimize")
def optimize(req: OptimizeRequest):
    arts = get_artifacts()
    if req.crop not in arts.classes:
        raise HTTPException(422, f"Unknown crop '{req.crop}'")
    if req.preference not in ("max_yield", "max_profit", "balanced"):
        raise HTTPException(422, "preference must be max_yield|max_profit|balanced")
    return run_optimization(crop=req.crop, preference=req.preference,
                            pop_size=req.pop_size, n_gen=req.n_gen, n_sim=req.n_sim)

# ── Async Ollama caller ────────────────────────────────────────────────────────
# Uses httpx for non-blocking async streaming.
# Falls back to urllib if httpx not installed.

OLLAMA_URL = "http://localhost:11434/api/chat"

async def stream_ollama_async(query: str, language: str, history: list, model: str):
    """
    Async generator that streams tokens from Ollama.
    Uses httpx if available, otherwise runs urllib in a thread.
    """
    from agent.agent_core import detect_intent, run_tools, build_prompt
    from agent.rag.retriever import get_retriever

    # Build prompt (sync, fast)
    intent  = detect_intent(query)
    tools   = await asyncio.to_thread(run_tools, query, intent)
    rag_ctx = await asyncio.to_thread(get_retriever().build_context, query, 4)
    msgs    = build_prompt(query, tools, rag_ctx, language, history)

    payload = json.dumps({
        "model":    model,
        "messages": msgs,
        "stream":   True,
        "options":  {"temperature": 0.25, "top_p": 0.9, "num_ctx": 4096},
    }).encode()

    # Try httpx first (proper async), fall back to thread
    try:
        import httpx
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", OLLAMA_URL,
                                     content=payload,
                                     headers={"Content-Type": "application/json"}) as resp:
                if resp.status_code != 200:
                    yield f"⚠️ Ollama error {resp.status_code}"
                    return
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj   = json.loads(line)
                        token = obj.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if obj.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue

    except ImportError:
        # httpx not installed — run blocking urllib in thread pool
        def _blocking_ollama():
            import urllib.request
            tokens = []
            try:
                req = urllib.request.Request(
                    OLLAMA_URL, data=payload,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for line in resp:
                        line = line.decode("utf-8").strip()
                        if not line:
                            continue
                        try:
                            obj   = json.loads(line)
                            token = obj.get("message", {}).get("content", "")
                            if token:
                                tokens.append(token)
                            if obj.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                tokens.append(f"⚠️ {e}")
            return tokens

        # Run in thread, yield all tokens (not streaming but works)
        tokens = await asyncio.to_thread(_blocking_ollama)
        for token in tokens:
            yield token

    except Exception as e:
        err = str(e)
        if "Connection refused" in err or "11434" in err or "ConnectError" in err:
            yield ("⚠️ Ollama is not running.\n\n"
                   "Start it with:\n  ollama serve\n\n"
                   "Then pull the model:\n  ollama pull llama3.2")
        else:
            yield f"⚠️ Error: {err}"


# ── /agent/stream — proper async SSE ──────────────────────────────────────────

@app.post("/agent/stream")
async def agent_stream(req: ChatRequest):
    """
    Streaming RAG response via Server-Sent Events.
    Fully async — does NOT block the event loop.
    """
    query = req.query

    # Transcribe audio if present
    if req.audio_base64:
        try:
            from agent.tools.audio_tool import transcribe_audio
            audio_bytes = base64.b64decode(req.audio_base64)
            result      = await asyncio.to_thread(
                transcribe_audio, audio_bytes, req.audio_ext or "webm")
            query = result.get("text", "").strip()
            if not query or "unavailable" in query.lower():
                async def _err():
                    yield "data: ⚠️ Transcription unavailable. Install: pip install faster-whisper\n\n"
                    yield "data: [DONE]\n\n"
                return StreamingResponse(_err(), media_type="text/event-stream")
        except Exception as e:
            async def _err2():
                yield f"data: ⚠️ Transcription error: {e}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(_err2(), media_type="text/event-stream")

    if not query:
        async def _noq():
            yield "data: Please type a question!\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(_noq(), media_type="text/event-stream")

    # Get RAG sources for display
    try:
        from agent.rag.retriever import get_retriever
        hits    = await asyncio.to_thread(get_retriever().retrieve, query, 4)
        sources = list(dict.fromkeys(
            h["source"] for h in hits if h["score"] > 0.04))
    except Exception:
        sources = []

    async def event_generator():
        try:
            async for token in stream_ollama_async(
                    query, req.language, req.history, req.model):
                # Escape newlines for SSE
                safe = token.replace("\n", "\\n")
                yield f"data: {safe}\n\n"
        except Exception as e:
            yield f"data: ⚠️ Stream error: {e}\n\n"
        finally:
            yield "data: [DONE]\n\n"
            if sources:
                yield f"data: [SOURCES]:{','.join(sources)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


# ── /agent/chat — non-streaming fallback ──────────────────────────────────────

@app.post("/agent/chat")
async def agent_chat(req: ChatRequest):
    query = req.query
    if req.audio_base64:
        try:
            from agent.tools.audio_tool import transcribe_audio
            audio_bytes = base64.b64decode(req.audio_base64)
            result      = await asyncio.to_thread(
                transcribe_audio, audio_bytes, req.audio_ext or "webm")
            query = result.get("text", "").strip()
        except Exception as e:
            raise HTTPException(422, f"Transcription error: {e}")

    if not query:
        raise HTTPException(422, "No query provided")

    full = ""
    async for token in stream_ollama_async(query, req.language, req.history, req.model):
        full += token

    try:
        from agent.rag.retriever import get_retriever
        hits    = get_retriever().retrieve(query, top_k=4)
        sources = list(dict.fromkeys(
            h["source"] for h in hits if h["score"] > 0.04))
    except Exception:
        sources = []

    return {"answer": full, "sources": sources, "language": req.language, "model": req.model}


# ── Tool endpoints ─────────────────────────────────────────────────────────────

@app.post("/agent/transcribe")
async def agent_transcribe(req: TranscribeRequest):
    try:
        from agent.tools.audio_tool import transcribe_audio
        audio_bytes = base64.b64decode(req.audio_base64)
        return await asyncio.to_thread(transcribe_audio, audio_bytes, req.audio_ext)
    except Exception as e:
        raise HTTPException(500, f"Transcription error: {e}")

@app.get("/agent/weather/{city}")
async def agent_weather(city: str):
    try:
        from agent.tools.weather_tool import get_weather_forecast, get_crop_suitability_from_weather
        forecast    = await asyncio.to_thread(get_weather_forecast, city)
        suitability = await asyncio.to_thread(get_crop_suitability_from_weather, city)
        return {"forecast": forecast, "suitability": suitability}
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f"Weather error: {e}")

@app.get("/agent/market/{crop}")
async def agent_market(crop: str):
    try:
        from agent.tools.market_tool import get_crop_market_info
        return await asyncio.to_thread(get_crop_market_info, crop)
    except Exception as e:
        raise HTTPException(500, f"Market error: {e}")

@app.get("/agent/market/top")
async def agent_market_top():
    try:
        from agent.tools.market_tool import get_top_market_crops, get_rising_demand_crops
        return {
            "top_crops":    await asyncio.to_thread(get_top_market_crops, 5),
            "rising_crops": await asyncio.to_thread(get_rising_demand_crops),
        }
    except Exception as e:
        raise HTTPException(500, f"Market error: {e}")

@app.get("/agent/rag/search")
async def agent_rag_search(q: str, top_k: int = 4):
    try:
        from agent.rag.retriever import get_retriever
        hits = await asyncio.to_thread(get_retriever().retrieve, q, top_k)
        return {"query": q, "hits": hits, "count": len(hits)}
    except Exception as e:
        raise HTTPException(500, f"RAG error: {e}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    from utils.config import API_HOST, API_PORT
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT, reload=True)