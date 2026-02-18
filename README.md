# Safety-First Intelligence (SFI)

This project implements:
- Sign → Text → Speech safety gate (SFI)
- Intent Intelligence with safety-first confidence gating

## What it does
- Accepts raw sign text.
- Uses Gemini to produce a clean version and a raw-like version with a confidence score.
- If confidence is high, outputs the clean version.
- If confidence is low, outputs the raw-like version.

## Setup
1) Create a virtual environment and install deps:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

2) Set your Gemini API key:

```bash
setx GEMINI_API_KEY "YOUR_KEY"
```

3) Run the server:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in Chrome.

On Windows, you can run commands with local venv python directly:

```bash
.venv\Scripts\python -m app.evaluate_intent
.venv\Scripts\python -m app.evaluate_intent_multiturn
```

## Offline evaluation
Run a basic safety evaluation against sample cases:

```bash
python -m app.evaluate_sfi
```

## API key health check
Validate the Gemini key and API access:

```bash
python -m app.health_check
```

If you have no network access, enable offline mode:

```bash
set SFI_OFFLINE=1
python -m app.evaluate_sfi
```

## Proxy support
If your network requires a proxy, set one of:

- `SFI_PROXY` (single proxy for HTTP/HTTPS)
- `SFI_HTTP_PROXY` / `SFI_HTTPS_PROXY`

## Rate-limit handling
Set these to reduce 429 errors from Gemini:

- `SFI_RATE_LIMIT_RETRIES=2` retries after 429 responses.
- `SFI_RATE_LIMIT_SLEEP=60` wait time (seconds) between 429 retries.
- `SFI_EVAL_SLEEP=1` throttle evaluation (seconds per case).

## Debugging Gemini responses
If Gemini returns invalid JSON, enable debug logging:

- `SFI_DEBUG=1`
- `SFI_DEBUG_PATH=logs/sfi_last_response.txt`

## Ollama (local LLM)
To replace Gemini with Ollama:

1) Install and run Ollama.
2) Pull the model:

```bash
ollama pull llama3:8b
```

3) Set environment:

```bash
set SFI_PROVIDER=ollama
set OLLAMA_MODEL=llama3:8b
```

## Local confidence gate (MiniLM)
Enable a local MiniLM-based confidence score to decide whether to call Gemini:

- `SFI_LOCAL_CONFIDENCE=1`
- `SFI_LOCAL_CONFIDENCE_THRESHOLD=0.5`

## Safety controls
Environment variables:

- `SFI_HARD_FAIL=1` forces raw output if confidence is below the hard minimum.
- `SFI_HARD_FAIL_MIN_CONFIDENCE=0.9` sets the hard minimum confidence.
- `SFI_AUDIT_LOG=1` enables JSONL audit logging.
- `SFI_AUDIT_PATH=logs/sfi_audit.jsonl` sets the audit log path.
- `SFI_OFFLINE=1` disables network calls and uses mock SFI output.

## API
`POST /api/sfi`

```json
{
  "raw_text": "me doubt exam tomorrow time",
  "confidence_threshold": 0.75
}
```

`POST /api/intent`

```json
{
  "raw_text": "Maybe... I mean... I don't know, this is kind of tricky.",
  "intent_threshold": 0.75
}
```

Intent API response highlights:
- `semantic_goal` (what is being attempted)
- `intent` and `intent_confidence` (communicative intention)
- `emotion` and `emotion_confidence` (separate from intent)
- `final_intent` and `final_speech` after safety gate
- `speech_alternatives` for controlled phrasing variants

If confidence is below threshold, output is safety-fallback and stays close to raw meaning (no over-interpretation).

Example:

```text
Raw: Close the door now!
Intent: urgency | Final: urgency | Decision: intent_high_confidence
Final speech: Close the door now!
```

`POST /api/intent/session`

```json
{
  "session_id": "meeting-123",
  "raw_text": "close it now",
  "intent_threshold": 0.75
}
```

This endpoint uses in-memory context per `session_id`.

`POST /api/intent/tts`

```json
{
  "raw_text": "close the door",
  "intent_threshold": 0.7,
  "context_tone": "angry",
  "naturalness_mode": "high",
  "accent": "indian"
}
```

Returns full intent output plus local audio generation status:
- `audio_generated`
- `audio_path`
- `audio_error`

Generated WAV files are written to `logs/tts_audio` by default.

Cloud/backend controls for TTS:
- `INTEL_TTS_BACKEND=local|azure|elevenlabs|gtts_in|edge`
- `INTEL_TTS_FALLBACK_LOCAL=1` falls back to local voice if cloud config is missing/fails
- `INTEL_TTS_GENDER=male|female` for backends that support gender defaults
- `INTEL_TTS_NATURALNESS=standard|high` (or per request with `naturalness_mode`)
- `INTEL_TTS_ACCENT=auto|indian`
- `INTEL_TTS_STRICT_ACCENT=1` prevents fallback to non-Indian local voice when Indian accent is requested

High-naturalness mode strengthens emotional delivery with backend-specific prosody tuning while keeping the intent safety gate unchanged.

No-key Indian accent route (internet required):

```bash
set INTEL_TTS_BACKEND=gtts_in
python -m app.evaluate_intent_tts_audio
```

No-key Indian neural voice with male/female selection (internet required):

```bash
set INTEL_TTS_BACKEND=edge
set INTEL_TTS_GENDER=male
python -m app.evaluate_intent_tts_audio
```

Default Edge voices:
- male: `en-IN-PrabhatNeural`
- female: `en-IN-NeerjaNeural`

For guaranteed Indian accent (Azure):

```bash
set INTEL_TTS_BACKEND=azure
set AZURE_SPEECH_KEY=YOUR_KEY
set AZURE_SPEECH_REGION=centralindia
set AZURE_SPEECH_VOICE=en-IN-NeerjaNeural
```

For ElevenLabs (Indian voice depends on selected voice ID):

```bash
set INTEL_TTS_BACKEND=elevenlabs
set ELEVENLABS_API_KEY=YOUR_KEY
set ELEVENLABS_VOICE_ID=YOUR_INDIAN_VOICE_ID
```

`WS /ws/intent`

Send JSON messages:

```json
{
  "session_id": "meeting-123",
  "raw_text": "Could you please close the door?",
  "intent_threshold": 0.75
}
```

It returns full intent analysis JSON per message and keeps context by `session_id`.

## Intent evaluation
Run sample intent classification cases:

```bash
python -m app.evaluate_intent
```

Run multi-turn session context cases:

```bash
python -m app.evaluate_intent_multiturn
```

Run bidirectional round-trip evaluation (Intent → Speech → Intent):

```bash
python -m app.evaluate_intent_bidirectional
```

Run context-tone and emotion-based TTS preview evaluation:

```bash
python -m app.evaluate_emotion_context_tts
```

Run intent-to-audio generation evaluation:

```bash
python -m app.evaluate_intent_tts_audio
```

The TTS response includes:
- `audio_backend` (`local`, `azure`, `elevenlabs`, or `local-fallback`)
- `audio_naturalness_mode` (`standard` or `high`)
- `audio_voice_id`
- `audio_voice_name`

This evaluates the same raw text under different context tones (`crying`, `angry`, `sad`, `happy`, `neutral`) and prints:
- inferred/fixed context tone
- final intent and final speech
- TTS tone, voice parameters, and generated SSML preview

## Intent Intelligence design used here
- Fixed taxonomy (`request`, `command`, `suggestion`, `complaint`, `passive_hint`, `frustration`, `sarcasm`, `urgency`, `authority`, `inquiry`, `confirmation`, `uncertainty`, `statement`)
- Priority ranking (`urgency > authority > command > request > suggestion > ...`)
- Intent and emotion are separated in output
- Confidence-gated safety fallback prevents strong misclassification when uncertain

## Provider for intent engine
- Default: `INTEL_PROVIDER=heuristic` (offline-safe deterministic baseline)
- Optional: `INTEL_PROVIDER=ollama` (local LLM)
- Optional: `INTEL_PROVIDER=gemini` (cloud LLM)

## Context memory controls
- `INTEL_MEMORY_MAX_MESSAGES=8` controls retained messages per session.
- `INTEL_MEMORY_BACKEND=memory|postgres` selects memory backend.
- `INTEL_POSTGRES_DSN=postgresql://postgres:postgres@localhost:5432/sfi` sets DB connection for postgres backend.
- `INTEL_MEMORY_TABLE=intent_memory` sets the table name for session memory.
- `INTEL_MEMORY_STRICT=1` fails startup if postgres backend cannot initialize (default `0` falls back to memory).
- `INTEL_MEMORY_SEMANTIC_RATIO=0.5` controls semantic retrieval share when using postgres backend.
- `INTEL_EMBED_MODEL=all-MiniLM-L6-v2` sets embedding model used for pgvector similarity.

## PostgreSQL + pgvector (persistent context)
Start local database:

```bash
docker compose up -d postgres
```

Enable persistent backend:

```bash
set INTEL_MEMORY_BACKEND=postgres
set INTEL_POSTGRES_DSN=postgresql://postgres:postgres@localhost:5432/sfi
```

To switch back to in-memory mode:

```bash
set INTEL_MEMORY_BACKEND=memory
```

Then run the app:

```bash
uvicorn app.main:app --reload
```

With this mode, session context for `/api/intent/session` and `/ws/intent` persists across app restarts.

Postgres memory backend behavior:
- Stores each session message with optional vector embedding.
- Retrieves context using hybrid strategy: recent turns + semantic nearest turns via pgvector.

## Emotion backend options
- `INTEL_EMOTION_BACKEND=heuristic` (default, low-latency rules)
- `INTEL_EMOTION_BACKEND=hf` (Hugging Face text-classification model)
- `INTEL_EMOTION_MODEL=j-hartmann/emotion-english-distilroberta-base`

## Observability / tracing
- `INTEL_TRACE_ENABLED=1` enables trace logging.
- `INTEL_TRACE_PATH=logs/intent_trace.jsonl` writes structured local traces.
- Optional Langfuse integration:
  - `LANGFUSE_PUBLIC_KEY`
  - `LANGFUSE_SECRET_KEY`
  - `LANGFUSE_HOST`

## Recommended production stack (for your target architecture)
- Backend: FastAPI + WebSocket
- Context memory: PostgreSQL + pgvector
- Local reasoning: Ollama (Llama 3.2 / Gemma 2)
- Output validation: Pydantic + strict JSON
- Safety gate: hard threshold rules in Python
- Emotion model: DistilBERT/GoEmotions model as a separate component
- Observability: Langfuse
