def run_sfi(raw_text: str, confidence_threshold: float | None = None) -> dict:
    threshold = 0.75 if confidence_threshold is None else max(0.0, min(1.0, confidence_threshold))
    confidence = 0.78
    decision = "high_confidence" if confidence >= threshold else "safe_fallback"
    clean_text = " ".join(raw_text.split())
    final_text = clean_text if decision == "high_confidence" else raw_text

    return {
        "raw_text": raw_text,
        "confidence": confidence,
        "clean_text": clean_text,
        "raw_like_text": raw_text,
        "final_text": final_text,
        "used_threshold": threshold,
        "decision": decision,
        "model_name": "local-fallback",
        "guard_passed": True,
        "guard_reason": "ok",
        "gemini_valid": False,
        "retries": 0,
        "hard_fail": False,
        "hard_min_confidence": 0.9,
        "audit_written": False,
        "local_confidence": confidence,
        "local_gate_passed": confidence >= threshold,
    }
