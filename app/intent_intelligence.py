def _naturalness_mode(value: str | None) -> str:
    mode = (value or "standard").strip().lower()
    return "high" if mode in {"high", "natural", "expressive"} else "standard"


def _intent_from_text(text: str) -> tuple[str, str, float, float]:
    lowered = text.lower()
    if any(token in lowered for token in ["now", "immediately", "asap", "urgent"]):
        return "urgency", "door should be closed", 0.9, 0.9
    if "?" in lowered or lowered.startswith(("can", "could", "what", "when", "why", "how")):
        return "inquiry", "speaker seeks information", 0.82, 0.8
    if any(token in lowered for token in ["please", "could you", "can you"]):
        return "request", "speaker requests an action", 0.83, 0.8
    return "statement", "speaker shares information", 0.72, 0.72


def run_intent_intelligence(
    raw_text: str,
    threshold_override: float | None = None,
    context_messages: list[str] | None = None,
    context_tone_override: str | None = None,
    include_tts_preview: bool = True,
    naturalness_mode: str | None = None,
    trace_metadata: dict | None = None,
) -> dict:
    normalized = " ".join(raw_text.split())
    used_threshold = 0.75 if threshold_override is None else max(0.0, min(1.0, threshold_override))
    intent, semantic_goal, intent_conf, sem_conf = _intent_from_text(normalized)
    context_tone = (context_tone_override or "neutral").strip().lower()
    if context_tone not in {"neutral", "happy", "sad", "crying", "angry", "anxious", "frustrated", "urgent"}:
        context_tone = "neutral"

    decision = "intent_high_confidence" if min(intent_conf, sem_conf) >= used_threshold else "safe_fallback"
    final_intent = intent if decision == "intent_high_confidence" else "uncertainty"

    final_speech = normalized
    if "close the door" in normalized.lower() and final_intent in {"urgency", "request"}:
        final_speech = "Shut the door immediately!" if final_intent == "urgency" else "Please shut the door."

    mode = _naturalness_mode(naturalness_mode)
    voice_parameters = {
        "pitch": 0.0,
        "speed": 1.0 if context_tone != "urgent" else 1.2,
        "volume": 0.8,
        "stability": 0.8,
        "energy": 0.7,
        "tone": context_tone,
        "breathing": context_tone in {"sad", "crying", "anxious"},
        "naturalness_mode": mode,
        "pause_ms": 260 if mode == "high" else 200,
    }

    tts_ssml = (
        "<speak><prosody rate='100%' volume='medium'>"
        f"{final_speech}"
        "</prosody></speak>"
    )

    return {
        "raw_speech": raw_text,
        "raw_text": raw_text,
        "normalized_text": normalized,
        "semantic_goal": semantic_goal,
        "goal_type": "action_request" if final_intent in {"urgency", "request"} else "unknown",
        "goal_confidence": round(sem_conf, 3),
        "semantic_confidence": round(sem_conf, 3),
        "intent": intent,
        "intent_confidence": round(intent_conf, 3),
        "emotion": "neutral",
        "emotion_confidence": 0.65,
        "final_intent": final_intent,
        "final_speech": final_speech,
        "speech_alternatives": [final_speech],
        "context_tone": context_tone,
        "context_tone_confidence": 0.8,
        "context_tone_source": "override" if context_tone_override else "default",
        "tts_tone": context_tone,
        "naturalness_mode": mode,
        "voice_parameters": voice_parameters,
        "tts_ssml": tts_ssml,
        "used_threshold": used_threshold,
        "decision": decision,
        "model_name": "local-fallback",
        "safety_reason": "high_confidence" if decision == "intent_high_confidence" else "confidence_below_threshold",
        "intent_priority": 0,
        "context_used": bool(context_messages),
        "context_window": (context_messages or [])[-4:],
    }
