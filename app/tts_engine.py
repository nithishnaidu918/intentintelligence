import hashlib
import os
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


def _safe_slug(text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return digest


def _audio_dir() -> Path:
    base = Path(os.getenv("INTEL_TTS_OUTPUT_DIR", "logs/tts_audio"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _tts_backend() -> str:
    return os.getenv("INTEL_TTS_BACKEND", "local").strip().lower()


def _tts_gender() -> str:
    return os.getenv("INTEL_TTS_GENDER", "male").strip().lower()


def _normalize_gender(gender: str | None) -> str | None:
    if gender is None:
        return None
    value = gender.strip().lower()
    if value in {"male", "man", "m"}:
        return "male"
    if value in {"female", "woman", "f"}:
        return "female"
    return None


def _tts_accent() -> str:
    accent = os.getenv("INTEL_TTS_ACCENT", "indian").strip().lower()
    if accent in {"indian", "india", "en-in", "in"}:
        return "indian"
    return "auto"


def _strict_accent_mode() -> bool:
    return os.getenv("INTEL_TTS_STRICT_ACCENT", "1") == "1"


def _naturalness_mode(override: str | None = None) -> str:
    if override is not None:
        mode = override.strip().lower()
    else:
        mode = os.getenv("INTEL_TTS_NATURALNESS", "standard").strip().lower()
    return "high" if mode in {"high", "natural", "expressive"} else "standard"


def _is_high_naturalness(override: str | None = None) -> bool:
    return _naturalness_mode(override) == "high"


def _prepare_text_for_naturalness(text: str, high_mode: bool) -> str:
    if not high_mode:
        return text
    refined = " ".join(text.split())
    refined = refined.replace(". ", "... ").replace("? ", "? ... ").replace("! ", "! ... ")
    return refined


def _local_fallback_enabled() -> bool:
    return os.getenv("INTEL_TTS_FALLBACK_LOCAL", "1") == "1"


def _timestamped_name(prefix: str, text: str, ext: str) -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}_{_safe_slug(text)}.{ext}"
    return _audio_dir() / filename


def _select_voice(
    engine: Any,
    enforce_hint_only: bool = False,
    gender_override: str | None = None,
) -> tuple[str | None, str | None]:
    try:
        voices = engine.getProperty("voices") or []
    except Exception:
        return None, None

    if not voices:
        return None, None

    hint_raw = os.getenv("INTEL_TTS_VOICE_HINT", "india,indian,heera,ravi")
    hint_tokens = [token.strip().lower() for token in hint_raw.split(",") if token.strip()]

    for voice in voices:
        name = str(getattr(voice, "name", "")).lower()
        voice_id = str(getattr(voice, "id", "")).lower()
        combined = f"{name} {voice_id}"
        if any(token in combined for token in hint_tokens):
            try:
                engine.setProperty("voice", getattr(voice, "id", None))
                return getattr(voice, "id", None), getattr(voice, "name", None)
            except Exception:
                continue

    if enforce_hint_only:
        return None, None

    gender = _normalize_gender(gender_override) or _tts_gender()
    male_tokens = ["david", "male", "guy", "ravi", "prabhat"]
    female_tokens = ["zira", "female", "jenny", "neerja", "heera", "aria"]
    target_tokens = male_tokens if gender == "male" else female_tokens

    for voice in voices:
        name = str(getattr(voice, "name", "")).lower()
        voice_id = str(getattr(voice, "id", "")).lower()
        combined = f"{name} {voice_id}"
        if any(token in combined for token in target_tokens):
            try:
                engine.setProperty("voice", getattr(voice, "id", None))
                return getattr(voice, "id", None), getattr(voice, "name", None)
            except Exception:
                continue

    return None, None


def synthesize_local_wav(
    text: str,
    voice_params: dict[str, Any],
    naturalness_mode: str | None = None,
    enforce_indian_voice: bool = False,
    gender_override: str | None = None,
) -> dict[str, Any]:
    try:
        import pyttsx3
    except Exception:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": "pyttsx3_not_installed",
        }

    path = _timestamped_name("tts", text, "wav")

    try:
        engine = pyttsx3.init()
        selected_voice_id, selected_voice_name = _select_voice(
            engine,
            enforce_hint_only=enforce_indian_voice,
            gender_override=gender_override,
        )
        if enforce_indian_voice and not selected_voice_id:
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": "local_indian_voice_not_found",
                "audio_voice_id": None,
                "audio_voice_name": None,
                "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
            }
        high_mode = _is_high_naturalness(naturalness_mode)
        base_rate = 180
        rate_scale = float(voice_params.get("speed", 1.0))
        if high_mode:
            rate_scale = max(0.78, min(1.32, rate_scale * 0.96))
        rate = max(110, min(320, int(base_rate * rate_scale)))
        volume = float(voice_params.get("volume", 0.8))
        volume = max(0.0, min(1.0, volume))
        if high_mode:
            volume = max(0.45, min(0.95, volume * 0.96))

        processed_text = _prepare_text_for_naturalness(text, high_mode)

        engine.setProperty("rate", rate)
        engine.setProperty("volume", volume)
        engine.save_to_file(processed_text, str(path))
        engine.runAndWait()

        if not path.exists():
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": "wav_not_written",
                "audio_voice_id": selected_voice_id,
                "audio_voice_name": selected_voice_name,
            }

        return {
            "audio_generated": True,
            "audio_path": str(path).replace("\\", "/"),
            "audio_error": None,
            "audio_voice_id": selected_voice_id,
            "audio_voice_name": selected_voice_name,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }
    except Exception as exc:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": str(exc),
            "audio_voice_id": None,
            "audio_voice_name": None,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }


def _azure_style_for_tone(tone: str) -> str:
    mapping = {
        "happy": "cheerful",
        "sad": "sad",
        "crying": "sad",
        "anxious": "fearful",
        "frustrated": "angry",
        "angry": "angry",
        "urgent": "customerservice",
        "neutral": "general",
    }
    return mapping.get(tone, "general")


def _synthesize_azure(text: str, voice_params: dict[str, Any], naturalness_mode: str | None = None) -> dict[str, Any]:
    key = os.getenv("AZURE_SPEECH_KEY")
    region = os.getenv("AZURE_SPEECH_REGION")
    voice = os.getenv("AZURE_SPEECH_VOICE", "en-IN-NeerjaNeural")
    if not key or not region:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": "azure_credentials_missing",
            "audio_voice_id": voice,
            "audio_voice_name": voice,
        }

    high_mode = _is_high_naturalness(naturalness_mode)
    speed = max(0.6, min(1.8, float(voice_params.get("speed", 1.0))))
    pitch = max(-0.5, min(0.5, float(voice_params.get("pitch", 0.0))))
    volume = max(0.0, min(1.0, float(voice_params.get("volume", 0.8))))
    if high_mode:
        speed = max(0.75, min(1.4, speed * 0.97))
    rate_pct = int(speed * 100)
    pitch_pct = int(pitch * 50)
    volume_label = "medium"
    if volume <= 0.35:
        volume_label = "x-soft"
    elif volume <= 0.6:
        volume_label = "soft"
    elif volume >= 0.9:
        volume_label = "loud"

    if high_mode:
        style = _azure_style_for_tone(str(voice_params.get("tone", "neutral")))
        style_degree = max(0.3, min(2.0, float(voice_params.get("energy", 0.6)) + 0.6))
        ssml = (
            "<speak version='1.0' xml:lang='en-IN' xmlns:mstts='https://www.w3.org/2001/mstts'>"
            f"<voice xml:lang='en-IN' name='{voice}'>"
            f"<mstts:express-as style='{style}' styledegree='{style_degree:.2f}'>"
            f"<prosody rate='{rate_pct}%' pitch='{pitch_pct:+d}%' volume='{volume_label}'>"
            f"{_prepare_text_for_naturalness(text, True)}"
            "</prosody></mstts:express-as></voice></speak>"
        )
    else:
        ssml = (
            "<speak version='1.0' xml:lang='en-IN'>"
            f"<voice xml:lang='en-IN' name='{voice}'>"
            f"<prosody rate='{rate_pct}%' pitch='{pitch_pct:+d}%' volume='{volume_label}'>"
            f"{text}"
            "</prosody></voice></speak>"
        )

    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "audio-16khz-32kbitrate-mono-mp3",
        "User-Agent": "connectvee-intent-intelligence",
    }

    try:
        response = requests.post(url, data=ssml.encode("utf-8"), headers=headers, timeout=30)
        if response.status_code != 200:
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": f"azure_tts_error_{response.status_code}",
                "audio_voice_id": voice,
                "audio_voice_name": voice,
            }

        path = _timestamped_name("tts_azure", text, "mp3")
        path.write_bytes(response.content)
        return {
            "audio_generated": True,
            "audio_path": str(path).replace("\\", "/"),
            "audio_error": None,
            "audio_voice_id": voice,
            "audio_voice_name": voice,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }
    except requests.RequestException as exc:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": str(exc),
            "audio_voice_id": voice,
            "audio_voice_name": voice,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }


def _synthesize_elevenlabs(text: str, voice_params: dict[str, Any], naturalness_mode: str | None = None) -> dict[str, Any]:
    api_key = os.getenv("ELEVENLABS_API_KEY")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "")
    if not api_key or not voice_id:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": "elevenlabs_credentials_missing",
            "audio_voice_id": voice_id or None,
            "audio_voice_name": None,
        }

    high_mode = _is_high_naturalness(naturalness_mode)
    speed = max(0.6, min(1.5, float(voice_params.get("speed", 1.0))))
    stability = max(0.0, min(1.0, float(voice_params.get("stability", 0.6))))
    if high_mode:
        speed = max(0.78, min(1.3, speed * 0.96))
        stability = max(0.25, min(0.92, stability - 0.08))

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "text": _prepare_text_for_naturalness(text, high_mode),
        "model_id": os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
        "voice_settings": {
            "stability": stability,
            "similarity_boost": 0.88 if high_mode else 0.8,
            "style": 0.72 if high_mode else 0.35,
            "use_speaker_boost": True,
            "speed": speed,
        },
    }

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=45)
        if response.status_code != 200:
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": f"elevenlabs_tts_error_{response.status_code}",
                "audio_voice_id": voice_id,
                "audio_voice_name": None,
            }
        path = _timestamped_name("tts_elevenlabs", text, "mp3")
        path.write_bytes(response.content)
        return {
            "audio_generated": True,
            "audio_path": str(path).replace("\\", "/"),
            "audio_error": None,
            "audio_voice_id": voice_id,
            "audio_voice_name": None,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }
    except requests.RequestException as exc:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": str(exc),
            "audio_voice_id": voice_id,
            "audio_voice_name": None,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }


def _synthesize_gtts_indian(text: str, voice_params: dict[str, Any], naturalness_mode: str | None = None) -> dict[str, Any]:
    try:
        from gtts import gTTS
    except Exception:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": "gtts_not_installed",
            "audio_voice_id": "gtts-en-co.in",
            "audio_voice_name": "Google TTS English (India route)",
        }

    try:
        high_mode = _is_high_naturalness(naturalness_mode)
        tone = str(voice_params.get("tone", "neutral"))
        slow = high_mode and tone in {"sad", "crying", "anxious", "neutral"}
        path = _timestamped_name("tts_gtts_in", text, "mp3")
        tts = gTTS(
            text=_prepare_text_for_naturalness(text, high_mode),
            lang="en",
            tld="co.in",
            slow=slow,
        )
        tts.save(str(path))
        if not path.exists():
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": "gtts_file_not_written",
                "audio_voice_id": "gtts-en-co.in",
                "audio_voice_name": "Google TTS English (India route)",
            }
        return {
            "audio_generated": True,
            "audio_path": str(path).replace("\\", "/"),
            "audio_error": None,
            "audio_voice_id": "gtts-en-co.in",
            "audio_voice_name": "Google TTS English (India route)",
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }
    except Exception as exc:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": str(exc),
            "audio_voice_id": "gtts-en-co.in",
            "audio_voice_name": "Google TTS English (India route)",
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }


def _edge_voice(gender_override: str | None = None) -> str:
    configured = os.getenv("EDGE_TTS_VOICE")
    if configured:
        return configured
    gender = _normalize_gender(gender_override) or _tts_gender()
    if gender == "female":
        return "en-IN-NeerjaNeural"
    return "en-IN-PrabhatNeural"


def _synthesize_edge_indian(
    text: str,
    voice_params: dict[str, Any],
    naturalness_mode: str | None = None,
    gender_override: str | None = None,
) -> dict[str, Any]:
    try:
        import edge_tts
    except Exception:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": "edge_tts_not_installed",
            "audio_voice_id": _edge_voice(gender_override),
            "audio_voice_name": _edge_voice(gender_override),
        }

    voice = _edge_voice(gender_override)
    high_mode = _is_high_naturalness(naturalness_mode)
    speed = max(0.6, min(1.8, float(voice_params.get("speed", 1.0))))
    if high_mode:
        speed = max(0.78, min(1.45, speed * 0.96))
    rate_pct = int((speed - 1.0) * 100)
    rate = f"{rate_pct:+d}%"
    pitch_value = max(-0.5, min(0.5, float(voice_params.get("pitch", 0.0))))
    pitch = f"{int(pitch_value * 50):+d}Hz"
    volume_value = max(0.2, min(1.2, float(voice_params.get("volume", 0.8))))
    if high_mode:
        volume_value = max(0.35, min(1.1, volume_value * 0.97))
    volume = f"{int(volume_value * 100):+d}%"

    path = _timestamped_name("tts_edge_in", text, "mp3")

    async def _run() -> None:
        communicator = edge_tts.Communicate(
            text=_prepare_text_for_naturalness(text, high_mode),
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
        )
        await communicator.save(str(path))

    try:
        asyncio.run(_run())
        if not path.exists():
            return {
                "audio_generated": False,
                "audio_path": None,
                "audio_error": "edge_file_not_written",
                "audio_voice_id": voice,
                "audio_voice_name": voice,
            }
        return {
            "audio_generated": True,
            "audio_path": str(path).replace("\\", "/"),
            "audio_error": None,
            "audio_voice_id": voice,
            "audio_voice_name": voice,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }
    except Exception as exc:
        return {
            "audio_generated": False,
            "audio_path": None,
            "audio_error": str(exc),
            "audio_voice_id": voice,
            "audio_voice_name": voice,
            "audio_naturalness_mode": _naturalness_mode(naturalness_mode),
        }


def _accent_aware_fallback(
    text: str,
    voice_params: dict[str, Any],
    naturalness_mode: str | None,
    indian_required: bool,
    speaker_gender: str | None = None,
    upstream_error: str | None = None,
) -> dict[str, Any]:
    mode = _naturalness_mode(naturalness_mode)

    if indian_required:
        local_indian = synthesize_local_wav(
            text,
            voice_params,
            naturalness_mode,
            enforce_indian_voice=True,
            gender_override=speaker_gender,
        )
        if local_indian.get("audio_generated"):
            local_indian["audio_backend"] = "local"
            local_indian["audio_naturalness_mode"] = mode
            local_indian["audio_accent"] = "indian"
            local_indian["audio_speaker_gender"] = _normalize_gender(speaker_gender) or _tts_gender()
            return local_indian

        gtts = _synthesize_gtts_indian(text, voice_params, naturalness_mode)
        if gtts.get("audio_generated"):
            gtts["audio_backend"] = "gtts_in"
            gtts["audio_naturalness_mode"] = mode
            gtts["audio_accent"] = "indian"
            gtts["audio_speaker_gender"] = _normalize_gender(speaker_gender) or _tts_gender()
            return gtts

        if _strict_accent_mode():
            gtts["audio_generated"] = False
            gtts["audio_backend"] = "none"
            gtts["audio_naturalness_mode"] = mode
            gtts["audio_accent"] = "indian"
            gtts["audio_speaker_gender"] = _normalize_gender(speaker_gender) or _tts_gender()
            if upstream_error:
                gtts["audio_error"] = f"{upstream_error}; {gtts.get('audio_error', 'indian_accent_unavailable')}"
            elif not gtts.get("audio_error"):
                gtts["audio_error"] = "indian_accent_unavailable"
            return gtts

    local = synthesize_local_wav(
        text,
        voice_params,
        naturalness_mode,
        gender_override=speaker_gender,
    )
    local["audio_backend"] = "local-fallback"
    local["audio_naturalness_mode"] = mode
    local["audio_accent"] = "indian" if indian_required else "auto"
    local["audio_speaker_gender"] = _normalize_gender(speaker_gender) or _tts_gender()
    if upstream_error:
        local["audio_error"] = upstream_error
    return local


def synthesize_tts_audio(
    text: str,
    voice_params: dict[str, Any],
    naturalness_mode: str | None = None,
    accent_preference: str | None = None,
    speaker_gender: str | None = None,
) -> dict[str, Any]:
    backend = _tts_backend()
    accent = (accent_preference or _tts_accent()).strip().lower()
    indian_required = accent in {"indian", "india", "en-in", "in"}
    normalized_gender = _normalize_gender(speaker_gender) or _tts_gender()

    if backend == "azure":
        result = _synthesize_azure(text, voice_params, naturalness_mode)
        if result.get("audio_generated") or not _local_fallback_enabled():
            result["audio_backend"] = "azure"
            result["audio_naturalness_mode"] = _naturalness_mode(naturalness_mode)
            result["audio_accent"] = "indian" if indian_required else "auto"
            result["audio_speaker_gender"] = normalized_gender
            return result
        return _accent_aware_fallback(
            text,
            voice_params,
            naturalness_mode,
            indian_required,
            speaker_gender=normalized_gender,
            upstream_error=result.get("audio_error"),
        )

    if backend == "elevenlabs":
        result = _synthesize_elevenlabs(text, voice_params, naturalness_mode)
        if result.get("audio_generated") or not _local_fallback_enabled():
            result["audio_backend"] = "elevenlabs"
            result["audio_naturalness_mode"] = _naturalness_mode(naturalness_mode)
            result["audio_accent"] = "indian" if indian_required else "auto"
            result["audio_speaker_gender"] = normalized_gender
            return result
        return _accent_aware_fallback(
            text,
            voice_params,
            naturalness_mode,
            indian_required,
            speaker_gender=normalized_gender,
            upstream_error=result.get("audio_error"),
        )

    if backend == "gtts_in":
        result = _synthesize_gtts_indian(text, voice_params, naturalness_mode)
        if result.get("audio_generated") or not _local_fallback_enabled():
            result["audio_backend"] = "gtts_in"
            result["audio_naturalness_mode"] = _naturalness_mode(naturalness_mode)
            result["audio_accent"] = "indian"
            result["audio_speaker_gender"] = normalized_gender
            return result
        return _accent_aware_fallback(
            text,
            voice_params,
            naturalness_mode,
            indian_required=True,
            speaker_gender=normalized_gender,
            upstream_error=result.get("audio_error"),
        )

    if backend == "edge":
        result = _synthesize_edge_indian(text, voice_params, naturalness_mode, normalized_gender)
        if result.get("audio_generated") or not _local_fallback_enabled():
            result["audio_backend"] = "edge"
            result["audio_naturalness_mode"] = _naturalness_mode(naturalness_mode)
            result["audio_accent"] = "indian"
            result["audio_speaker_gender"] = normalized_gender
            return result
        return _accent_aware_fallback(
            text,
            voice_params,
            naturalness_mode,
            indian_required=True,
            speaker_gender=normalized_gender,
            upstream_error=result.get("audio_error"),
        )

    if indian_required:
        return _accent_aware_fallback(
            text,
            voice_params,
            naturalness_mode,
            indian_required=True,
            speaker_gender=normalized_gender,
        )

    result = synthesize_local_wav(
        text,
        voice_params,
        naturalness_mode,
        gender_override=normalized_gender,
    )
    result["audio_backend"] = "local"
    result["audio_naturalness_mode"] = _naturalness_mode(naturalness_mode)
    result["audio_accent"] = "indian" if indian_required else "auto"
    result["audio_speaker_gender"] = normalized_gender
    return result
