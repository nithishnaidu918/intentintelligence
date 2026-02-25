import math
import os
import re
from functools import lru_cache

import numpy as np


def _naturalness_mode(value: str | None) -> str:
    mode = (value or "standard").strip().lower()
    return "high" if mode in {"high", "natural", "expressive"} else "standard"


INTENT_PROTOTYPES: dict[str, list[str]] = {
    "request": [
        "Could you do this for me",
        "Please help with this task",
        "Can you close the door",
        "Please send the file",
    ],
    "urgency": [
        "Do this immediately",
        "This is urgent and needs action now",
        "Please act right now",
        "Fix this ASAP",
    ],
    "inquiry": [
        "What is the update",
        "Can you explain this",
        "When is the meeting",
        "How does this work",
    ],
    "confirmation": [
        "Is this correct",
        "Can you confirm",
        "Right?",
        "Is this done",
    ],
    "suggestion": [
        "Maybe we should try this",
        "I suggest we do this",
        "It might be better to",
    ],
    "complaint": [
        "This is not working properly",
        "I am unhappy with this",
        "This keeps failing",
    ],
    "statement": [
        "I am sharing an update",
        "This is the current status",
        "I have completed the task",
    ],
    "uncertainty": [
        "I am not sure",
        "Maybe this is wrong",
        "I do not know what to do",
    ],
}


EMOTION_PROTOTYPES: dict[str, list[str]] = {
    "neutral": [
        "calm and neutral",
        "normal tone",
        "emotionally steady",
    ],
    "happy": [
        "I am happy about this",
        "this is great",
        "wonderful news",
    ],
    "sad": [
        "I feel sad",
        "this is disappointing",
        "I am feeling low",
    ],
    "angry": [
        "I am angry",
        "this is unacceptable",
        "I am upset",
    ],
    "anxious": [
        "I am worried",
        "I feel anxious",
        "this makes me nervous",
    ],
    "frustrated": [
        "I am frustrated",
        "this is annoying",
        "this keeps going wrong",
    ],
    "urgent": [
        "we need this quickly",
        "this is urgent",
        "time critical issue",
    ],
    "confused": [
        "I am confused",
        "I do not understand",
        "this is unclear",
    ],
}


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    return vectors / norms


@lru_cache(maxsize=1)
def _load_embedding_model():
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv("INTEL_EMBED_MODEL", "all-MiniLM-L6-v2")
    return SentenceTransformer(model_name), model_name


@lru_cache(maxsize=1)
def _load_emotion_classifier():
    model_name = os.getenv("INTEL_EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base")
    try:
        from transformers import pipeline

        classifier = pipeline(
            "text-classification",
            model=model_name,
            top_k=5,
            truncation=True,
        )
        return classifier, model_name
    except Exception:
        return None, model_name


@lru_cache(maxsize=1)
def _prototype_bank() -> dict[str, tuple[np.ndarray, np.ndarray, list[str], list[str], str]]:
    model, model_name = _load_embedding_model()

    intent_labels: list[str] = []
    intent_texts: list[str] = []
    for label, examples in INTENT_PROTOTYPES.items():
        for example in examples:
            intent_labels.append(label)
            intent_texts.append(example)

    emotion_labels: list[str] = []
    emotion_texts: list[str] = []
    for label, examples in EMOTION_PROTOTYPES.items():
        for example in examples:
            emotion_labels.append(label)
            emotion_texts.append(example)

    intent_vecs = model.encode(intent_texts, convert_to_numpy=True)
    emotion_vecs = model.encode(emotion_texts, convert_to_numpy=True)
    return {
        "intent": (_normalize(intent_vecs), np.array(intent_labels), intent_texts, intent_labels, model_name),
        "emotion": (
            _normalize(emotion_vecs),
            np.array(emotion_labels),
            emotion_texts,
            emotion_labels,
            model_name,
        ),
    }


def _aggregate_scores(similarities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for sim, label in zip(similarities, labels):
        grouped.setdefault(str(label), []).append(float(sim))

    return {label: float(np.mean(scores)) for label, scores in grouped.items()}


def _confidence_from_scores(scores: dict[str, float]) -> tuple[str, float]:
    sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_label, best_score = sorted_items[0]
    second_score = sorted_items[1][1] if len(sorted_items) > 1 else -1.0

    margin = best_score - second_score
    margin_component = 1.0 / (1.0 + math.exp(-6.0 * margin))
    absolute_component = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
    confidence = max(0.0, min(1.0, 0.45 * absolute_component + 0.55 * margin_component))
    return best_label, confidence


def _extract_semantic_goal(text: str, intent: str) -> tuple[str, str, float]:
    lowered = text.lower().strip()
    if "door" in lowered and re.search(r"\b(close|shut)\b", lowered):
        return "door should be closed", "action_request", 0.88
    if re.search(r"\b(send|share|submit|open|close|start|stop|join|deploy|fix|mute)\b", lowered):
        return "speaker requests an action", "action_request", 0.8
    if "?" in lowered or intent in {"inquiry", "confirmation"}:
        return "speaker seeks information or confirmation", "information_request", 0.78
    if intent == "suggestion":
        return "speaker proposes an option", "clarification", 0.74
    if intent == "complaint":
        return "speaker reports dissatisfaction", "status_update", 0.74
    return "speaker shares information", "unknown", 0.7


def _map_emotion_label(label: str) -> str:
    normalized = label.strip().lower()
    mapping = {
        "joy": "happy",
        "happiness": "happy",
        "happy": "happy",
        "sadness": "sad",
        "sad": "sad",
        "anger": "angry",
        "angry": "angry",
        "fear": "anxious",
        "anxiety": "anxious",
        "anxious": "anxious",
        "surprise": "confused",
        "confusion": "confused",
        "confused": "confused",
        "disgust": "frustrated",
        "frustration": "frustrated",
        "frustrated": "frustrated",
        "neutral": "neutral",
    }
    return mapping.get(normalized, "neutral")


def _infer_emotion_neural(text: str) -> tuple[str, float, str]:
    classifier, model_name = _load_emotion_classifier()
    if classifier is None:
        return "neutral", 0.5, "emotion-model-unavailable"

    try:
        outputs = classifier(text)
        candidates = outputs[0] if isinstance(outputs, list) and outputs and isinstance(outputs[0], list) else outputs
        if not candidates:
            return "neutral", 0.5, model_name

        best = max(candidates, key=lambda item: float(item.get("score", 0.0)))
        emotion = _map_emotion_label(str(best.get("label", "neutral")))
        score = max(0.0, min(1.0, float(best.get("score", 0.5))))
        return emotion, score, model_name
    except Exception:
        return "neutral", 0.5, model_name


def _model_based_inference(text: str) -> tuple[str, str, float, float, str, float, str, str, float]:
    try:
        model, model_name = _load_embedding_model()
        bank = _prototype_bank()

        query_vec = model.encode([text], convert_to_numpy=True)
        query_vec = _normalize(query_vec)[0]

        intent_vecs, intent_labels, _intent_texts, _intent_label_list, _ = bank["intent"]

        intent_sims = intent_vecs @ query_vec
        intent_scores = _aggregate_scores(intent_sims, intent_labels)
        intent, intent_conf = _confidence_from_scores(intent_scores)
        emotion, emotion_conf, emotion_model_name = _infer_emotion_neural(text)

        semantic_goal, goal_type, goal_conf = _extract_semantic_goal(text, intent)
        semantic_conf = max(0.0, min(1.0, 0.55 * goal_conf + 0.45 * intent_conf))
        return (
            intent,
            semantic_goal,
            intent_conf,
            semantic_conf,
            emotion,
            emotion_conf,
            f"intent:{model_name}|emotion:{emotion_model_name}",
            goal_type,
            goal_conf,
        )
    except Exception:
        intent = "uncertainty"
        intent_conf = 0.45
        semantic_goal = "goal unclear"
        goal_type = "unknown"
        goal_conf = 0.45
        semantic_conf = 0.45
        emotion, emotion_conf, emotion_model_name = _infer_emotion_neural(text)
        return (
            intent,
            semantic_goal,
            intent_conf,
            semantic_conf,
            emotion,
            emotion_conf,
            f"intent:unavailable|emotion:{emotion_model_name}",
            goal_type,
            goal_conf,
        )


def _tone_from_emotion_and_intent(emotion: str, intent: str) -> str:
    if intent == "urgency":
        return "urgent"
    mapping = {
        "neutral": "neutral",
        "happy": "happy",
        "sad": "sad",
        "angry": "angry",
        "anxious": "anxious",
        "frustrated": "frustrated",
        "urgent": "urgent",
        "confused": "neutral",
    }
    return mapping.get(emotion, "neutral")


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
    (
        intent,
        semantic_goal,
        intent_conf,
        sem_conf,
        emotion,
        emotion_conf,
        model_name,
        goal_type,
        goal_conf,
    ) = _model_based_inference(normalized)

    inferred_tone = _tone_from_emotion_and_intent(emotion, intent)
    context_tone = (context_tone_override or inferred_tone).strip().lower()
    if context_tone not in {"neutral", "happy", "sad", "crying", "angry", "anxious", "frustrated", "urgent"}:
        context_tone = inferred_tone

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
        "goal_type": goal_type,
        "goal_confidence": round(goal_conf, 3),
        "semantic_confidence": round(sem_conf, 3),
        "intent": intent,
        "intent_confidence": round(intent_conf, 3),
        "emotion": emotion,
        "emotion_confidence": round(emotion_conf, 3),
        "final_intent": final_intent,
        "final_speech": final_speech,
        "speech_alternatives": [final_speech],
        "context_tone": context_tone,
        "context_tone_confidence": 0.8,
        "context_tone_source": "override" if context_tone_override else "inferred",
        "tts_tone": context_tone,
        "naturalness_mode": mode,
        "voice_parameters": voice_parameters,
        "tts_ssml": tts_ssml,
        "used_threshold": used_threshold,
        "decision": decision,
        "model_name": model_name,
        "safety_reason": "high_confidence" if decision == "intent_high_confidence" else "confidence_below_threshold",
        "intent_priority": 0,
        "context_used": bool(context_messages),
        "context_window": (context_messages or [])[-4:],
    }
