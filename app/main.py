from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from app.intent_memory import build_memory
from app.sfi import run_sfi
from app.intent_intelligence import run_intent_intelligence
from app.tts_engine import synthesize_tts_audio

load_dotenv()

app = FastAPI(title="Safety-First Intelligence")
intent_memory = build_memory()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SFIRequest(BaseModel):
    raw_text: str = Field(..., min_length=1, max_length=1000)
    confidence_threshold: float | None = Field(None, ge=0.0, le=1.0)


class SFIResponse(BaseModel):
    raw_text: str
    confidence: float
    clean_text: str
    raw_like_text: str
    final_text: str
    used_threshold: float
    decision: str
    model_name: str
    guard_passed: bool
    guard_reason: str
    gemini_valid: bool
    retries: int
    hard_fail: bool
    hard_min_confidence: float
    audit_written: bool
    local_confidence: float | None
    local_gate_passed: bool


class IntentRequest(BaseModel):
    raw_text: str = Field(..., min_length=1, max_length=1000)
    intent_threshold: float | None = Field(None, ge=0.0, le=1.0)
    context_tone: str | None = Field(None, min_length=2, max_length=32)
    naturalness_mode: str | None = Field(None, min_length=4, max_length=16)


class IntentResponse(BaseModel):
    raw_speech: str
    raw_text: str
    normalized_text: str
    semantic_goal: str
    goal_type: str
    goal_confidence: float
    semantic_confidence: float
    intent: str
    intent_confidence: float
    emotion: str
    emotion_confidence: float
    final_intent: str
    final_speech: str
    speech_alternatives: list[str]
    context_tone: str
    context_tone_confidence: float
    context_tone_source: str
    tts_tone: str
    naturalness_mode: str
    voice_parameters: dict
    tts_ssml: str
    used_threshold: float
    decision: str
    model_name: str
    safety_reason: str
    intent_priority: int
    context_used: bool
    context_window: list[str]


class SessionIntentRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    raw_text: str = Field(..., min_length=1, max_length=1000)
    intent_threshold: float | None = Field(None, ge=0.0, le=1.0)
    context_tone: str | None = Field(None, min_length=2, max_length=32)
    naturalness_mode: str | None = Field(None, min_length=4, max_length=16)


class SessionIntentResponse(IntentResponse):
    session_id: str


class IntentTTSRequest(BaseModel):
    raw_text: str = Field(..., min_length=1, max_length=1000)
    intent_threshold: float | None = Field(None, ge=0.0, le=1.0)
    context_tone: str | None = Field(None, min_length=2, max_length=32)
    naturalness_mode: str | None = Field(None, min_length=4, max_length=16)
    accent: str | None = Field(None, min_length=2, max_length=16)
    speaker_gender: str | None = Field(None, min_length=4, max_length=8)


class IntentTTSResponse(IntentResponse):
    audio_generated: bool
    audio_path: str | None
    audio_error: str | None
    audio_backend: str | None = None
    audio_naturalness_mode: str | None = None
    audio_accent: str | None = None
    audio_speaker_gender: str | None = None
    audio_voice_id: str | None = None
    audio_voice_name: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.post("/api/sfi", response_model=SFIResponse)
def sfi_endpoint(payload: SFIRequest) -> SFIResponse:
    try:
        result = run_sfi(payload.raw_text, payload.confidence_threshold)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return SFIResponse(**result)


@app.post("/api/intent", response_model=IntentResponse)
def intent_endpoint(payload: IntentRequest) -> IntentResponse:
    try:
        result = run_intent_intelligence(
            payload.raw_text,
            payload.intent_threshold,
            context_tone_override=payload.context_tone,
            naturalness_mode=payload.naturalness_mode,
            trace_metadata={"transport": "http", "endpoint": "/api/intent"},
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IntentResponse(**result)


@app.post("/api/intent/tts", response_model=IntentTTSResponse)
def intent_tts_endpoint(payload: IntentTTSRequest) -> IntentTTSResponse:
    try:
        result = run_intent_intelligence(
            payload.raw_text,
            payload.intent_threshold,
            context_tone_override=payload.context_tone,
            include_tts_preview=True,
            naturalness_mode=payload.naturalness_mode,
            trace_metadata={"transport": "http", "endpoint": "/api/intent/tts"},
        )
        tts_result = synthesize_tts_audio(
            text=result["final_speech"],
            voice_params=result.get("voice_parameters", {}),
            naturalness_mode=payload.naturalness_mode,
            accent_preference=payload.accent,
            speaker_gender=payload.speaker_gender,
        )
        result.update(tts_result)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IntentTTSResponse(**result)


@app.post("/api/intent/session", response_model=SessionIntentResponse)
def intent_session_endpoint(payload: SessionIntentRequest) -> SessionIntentResponse:
    try:
        context_messages = intent_memory.get_messages(payload.session_id, query_text=payload.raw_text)
        result = run_intent_intelligence(
            payload.raw_text,
            payload.intent_threshold,
            context_messages=context_messages,
            context_tone_override=payload.context_tone,
            naturalness_mode=payload.naturalness_mode,
            trace_metadata={
                "transport": "http",
                "endpoint": "/api/intent/session",
                "session_id": payload.session_id,
            },
        )
        intent_memory.add_message(payload.session_id, payload.raw_text)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result["session_id"] = payload.session_id
    return SessionIntentResponse(**result)


@app.websocket("/ws/intent")
async def intent_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            session_id = str(payload.get("session_id", "default")).strip() or "default"
            raw_text = str(payload.get("raw_text", "")).strip()
            context_tone = payload.get("context_tone")
            threshold_raw = payload.get("intent_threshold")
            threshold: float | None = None
            if threshold_raw is not None:
                try:
                    threshold = float(threshold_raw)
                except (TypeError, ValueError):
                    threshold = None

            if not raw_text:
                await websocket.send_json(
                    {
                        "error": "raw_text is required",
                        "session_id": session_id,
                    }
                )
                continue

            context_messages = intent_memory.get_messages(session_id, query_text=raw_text)
            result = run_intent_intelligence(
                raw_text,
                threshold,
                context_messages=context_messages,
                context_tone_override=str(context_tone) if context_tone is not None else None,
                naturalness_mode=str(payload.get("naturalness_mode", "")).strip() or None,
                trace_metadata={
                    "transport": "ws",
                    "endpoint": "/ws/intent",
                    "session_id": session_id,
                },
            )
            intent_memory.add_message(session_id, raw_text)
            result["session_id"] = session_id
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return
