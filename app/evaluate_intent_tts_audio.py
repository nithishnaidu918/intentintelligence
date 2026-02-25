from fastapi.testclient import TestClient

from app.main import app


def main() -> None:
    client = TestClient(app)

    payloads = [
        {
            "name": "angry tts",
            "body": {
                "raw_text": "close the door",
                "intent_threshold": 0.7,
                "context_tone": "angry",
            },
        },
        {
            "name": "crying tts",
            "body": {
                "raw_text": "close the door",
                "intent_threshold": 0.7,
                "context_tone": "crying",
            },
        },
        {
            "name": "neutral tts",
            "body": {
                "raw_text": "close the door",
                "intent_threshold": 0.7,
                "context_tone": "neutral",
            },
        },
        {
            "name": "high naturalness angry tts",
            "body": {
                "raw_text": "close the door now",
                "intent_threshold": 0.7,
                "context_tone": "angry",
                "naturalness_mode": "high",
                "accent": "indian",
            },
        },
        {
            "name": "female signer indian voice",
            "body": {
                "raw_text": "please close the door now",
                "intent_threshold": 0.7,
                "naturalness_mode": "high",
                "accent": "indian",
                "speaker_gender": "female",
            },
        },
        {
            "name": "male signer indian voice",
            "body": {
                "raw_text": "please close the door now",
                "intent_threshold": 0.7,
                "naturalness_mode": "high",
                "accent": "indian",
                "speaker_gender": "male",
            },
        },
    ]

    print("Intent TTS Audio Evaluation")
    print("-")

    for item in payloads:
        res = client.post("/api/intent/tts", json=item["body"])
        data = res.json()
        print("Case:", item["name"])
        print("Status:", res.status_code)
        print("Final speech:", data.get("final_speech"))
        print("TTS tone:", data.get("tts_tone"))
        print("Naturalness mode:", data.get("naturalness_mode"))
        print("Audio generated:", data.get("audio_generated"))
        print("Audio backend:", data.get("audio_backend"))
        print("Audio naturalness mode:", data.get("audio_naturalness_mode"))
        print("Audio accent:", data.get("audio_accent"))
        print("Audio speaker gender:", data.get("audio_speaker_gender"))
        print("Audio path:", data.get("audio_path"))
        print("Audio error:", data.get("audio_error"))
        print("Audio voice name:", data.get("audio_voice_name"))
        print("Audio voice id:", data.get("audio_voice_id"))
        print("-")


if __name__ == "__main__":
    main()
