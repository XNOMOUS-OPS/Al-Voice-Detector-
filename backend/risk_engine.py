from __future__ import annotations

from backend.config import UNCERTAINTY_BAND


def assess_risk(score: float, quality_flags: list[str] | None = None, *, uncertainty_band: float = UNCERTAINTY_BAND) -> dict:
    flags = quality_flags or []
    if flags:
        return {
            "risk_state": "inconclusive",
            "display_label": "Uncertain — additional verification required",
            "reason": "Audio quality or duration warning: " + ", ".join(flags),
        }
    if score < -uncertainty_band:
        return {
            "risk_state": "suspicious",
            "display_label": "Potential spoof detected",
            "reason": "AASIST-L raw score margin is below the provisional demonstration band.",
        }
    if score > uncertainty_band:
        return {
            "risk_state": "low_risk",
            "display_label": "Potentially genuine speech",
            "reason": "AASIST-L raw score margin is above the provisional demonstration band.",
        }
    return {
        "risk_state": "inconclusive",
        "display_label": "Uncertain — additional verification required",
        "reason": "Score is inside the provisional uncertainty band.",
    }
