"""Rule-based source scoring and recommendation logic."""

from __future__ import annotations

from typing import Any

import pandas as pd


def apply_recommendations(
    source_metrics: pd.DataFrame,
    overall_metrics: dict[str, Any],
    rules: dict[str, Any],
    source_info: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Attach quality score, decision, confidence, risk flags, and reasons to each source."""
    if source_metrics is None or source_metrics.empty:
        return pd.DataFrame()

    source_info = source_info or {}
    output = source_metrics.copy()
    recommendations: list[dict[str, Any]] = []
    overall_acceptance = float(overall_metrics.get("acceptance_rate", 0.0) or 0.0)

    for _, row in output.iterrows():
        risk_flags = identify_risk_flags(row, overall_acceptance, rules, source_info)
        quality_score = calculate_quality_score(row, rules)
        confidence = calculate_confidence(int(row["lead_count"]), rules)
        decision = decide_source(row, quality_score, confidence, risk_flags, rules)
        decision_reason = build_decision_reason(row, decision, confidence, risk_flags, overall_acceptance)
        recommendations.append(
            {
                "quality_score": round(quality_score, 2),
                "decision": decision,
                "confidence": confidence,
                "risk_flags": ", ".join(risk_flags) if risk_flags else "None",
                "decision_reason": decision_reason,
            }
        )

    recommendation_df = pd.concat([output.reset_index(drop=True), pd.DataFrame(recommendations)], axis=1)
    decision_order = {"Scale": 0, "Optimize": 1, "Watchlist": 2, "Pause": 3}
    recommendation_df["decision_sort"] = recommendation_df["decision"].map(decision_order).fillna(9)
    recommendation_df = recommendation_df.sort_values(
        ["decision_sort", "quality_score", "lead_count"],
        ascending=[True, False, False],
    ).drop(columns=["decision_sort"])
    return recommendation_df.reset_index(drop=True)


def calculate_quality_score(row: pd.Series, rules: dict[str, Any]) -> float:
    """Lead Quality Score out of 100 using the assignment weights."""
    acceptance_rate = _as_float(row.get("acceptance_rate"))
    valid_phone_rate = _as_float(row.get("valid_phone_rate"))
    median_completion = _as_float(row.get("median_completion_time"))
    lead_count = int(_as_float(row.get("lead_count")))

    completion_quality = _completion_quality(median_completion, rules)
    geography_quality = _geography_quality(row, rules)
    volume_quality = _volume_quality(lead_count, rules)

    score = (
        acceptance_rate * 40.0
        + valid_phone_rate * 25.0
        + completion_quality * 15.0
        + geography_quality * 10.0
        + volume_quality * 10.0
    )
    return max(0.0, min(100.0, score))


def identify_risk_flags(
    row: pd.Series,
    overall_acceptance: float,
    rules: dict[str, Any],
    source_info: dict[str, Any],
) -> list[str]:
    """Create business-readable source risk flags."""
    flags: list[str] = []
    lead_count = int(_as_float(row.get("lead_count")))
    acceptance_rate = _as_float(row.get("acceptance_rate"))
    valid_phone_rate = _as_float(row.get("valid_phone_rate"))
    rejection_rate = _as_float(row.get("rejection_rate"))
    median_completion = _as_float(row.get("median_completion_time"))
    state_concentration = _as_float(row.get("state_concentration"))
    pincode_concentration = _as_float(row.get("pincode_concentration"))
    duplicate_lead_id_count = int(_as_float(row.get("duplicate_lead_id_count")))

    if lead_count < int(rules.get("medium_volume_threshold", 10)):
        flags.append("Low sample size")
    if valid_phone_rate < float(rules.get("low_phone_validity_threshold", 0.60)):
        flags.append("Low phone validity")
    if rejection_rate > (1.0 - float(rules.get("low_acceptance_threshold", 0.35))):
        flags.append("High rejection rate")
    if median_completion < float(rules.get("suspicious_fast_completion_seconds", 5)):
        flags.append("Suspiciously fast form completion")
    if median_completion > float(rules.get("slow_completion_seconds", 300)):
        flags.append("Very slow form completion")
    if state_concentration > float(rules.get("state_concentration_threshold", 0.75)):
        flags.append("State concentration risk")
    if pincode_concentration > float(rules.get("pincode_concentration_threshold", 0.60)):
        flags.append("Pincode concentration risk")
    if acceptance_rate < overall_acceptance:
        flags.append("Below-average acceptance")
    if duplicate_lead_id_count > 0:
        flags.append("Duplicate lead IDs detected")
    if source_info.get("risk_flag"):
        flags.append("Missing source confidence")

    return flags


def calculate_confidence(lead_count: int, rules: dict[str, Any]) -> str:
    """Classify decision confidence from volume."""
    if lead_count >= int(rules.get("minimum_volume_for_decision", 20)):
        return "High"
    if lead_count >= int(rules.get("medium_volume_threshold", 10)):
        return "Medium"
    return "Low"


def decide_source(
    row: pd.Series,
    quality_score: float,
    confidence: str,
    risk_flags: list[str],
    rules: dict[str, Any],
) -> str:
    """Convert metrics and risk flags into Scale / Optimize / Watchlist / Pause."""
    lead_count = int(_as_float(row.get("lead_count")))
    acceptance_rate = _as_float(row.get("acceptance_rate"))
    valid_phone_rate = _as_float(row.get("valid_phone_rate"))
    rejection_rate = _as_float(row.get("rejection_rate"))

    minimum_volume = int(rules.get("minimum_volume_for_decision", 20))
    medium_volume = int(rules.get("medium_volume_threshold", 10))
    high_acceptance = float(rules.get("high_acceptance_threshold", 0.65))
    low_acceptance = float(rules.get("low_acceptance_threshold", 0.35))
    high_phone_validity = float(rules.get("high_phone_validity_threshold", 0.85))
    low_phone_validity = float(rules.get("low_phone_validity_threshold", 0.60))

    major_quality_flags = {
        "Low phone validity",
        "High rejection rate",
        "Suspiciously fast form completion",
        "Very slow form completion",
    }
    has_major_quality_flag = any(flag in major_quality_flags for flag in risk_flags)

    if (
        lead_count >= minimum_volume
        and acceptance_rate >= high_acceptance
        and valid_phone_rate >= high_phone_validity
        and not has_major_quality_flag
        and quality_score >= 70
    ):
        return "Scale"

    if lead_count >= minimum_volume and (
        acceptance_rate <= low_acceptance
        or valid_phone_rate <= low_phone_validity
        or rejection_rate >= (1.0 - low_acceptance)
        or quality_score < 45
    ):
        return "Pause"

    if lead_count < medium_volume or confidence == "Low":
        return "Watchlist"

    return "Optimize"


def build_decision_reason(
    row: pd.Series,
    decision: str,
    confidence: str,
    risk_flags: list[str],
    overall_acceptance: float,
) -> str:
    """Create plain-English source recommendation rationale."""
    source = str(row.get("source", "Unknown Source"))
    lead_count = int(_as_float(row.get("lead_count")))
    acceptance_rate = _as_float(row.get("acceptance_rate"))
    valid_phone_rate = _as_float(row.get("valid_phone_rate"))
    median_completion = _as_float(row.get("median_completion_time"))

    acceptance_position = "above" if acceptance_rate >= overall_acceptance else "below"
    common_tail = (
        f"{source} has {lead_count} leads, {acceptance_rate:.1%} carrier acceptance "
        f"({acceptance_position} the overall average of {overall_acceptance:.1%}), "
        f"{valid_phone_rate:.1%} valid phones, and a median completion time of "
        f"{median_completion:.1f} seconds. Confidence is {confidence.lower()}."
    )

    if decision == "Scale":
        return (
            f"Scale because {source} combines strong carrier acceptance, strong phone validity, "
            f"and enough volume. {common_tail}"
        )

    if decision == "Pause":
        risk_text = _top_risk_text(risk_flags)
        return f"Pause because this source has meaningful volume but quality risk is material: {risk_text}. {common_tail}"

    if decision == "Watchlist":
        risk_text = _top_risk_text(risk_flags)
        return f"Watchlist because the signal is not yet stable enough for a confident scale or pause call: {risk_text}. {common_tail}"

    risk_text = _top_risk_text(risk_flags)
    return f"Optimize because this source has usable volume but clear improvement opportunities: {risk_text}. {common_tail}"


def _completion_quality(median_completion: float, rules: dict[str, Any]) -> float:
    fast_threshold = float(rules.get("suspicious_fast_completion_seconds", 5))
    slow_threshold = float(rules.get("slow_completion_seconds", 300))
    if median_completion <= 0:
        return 0.50
    if median_completion < fast_threshold:
        return 0.20
    if median_completion > slow_threshold:
        overage = median_completion - slow_threshold
        return max(0.20, 1.0 - (overage / max(slow_threshold, 1.0)))
    return 1.0


def _geography_quality(row: pd.Series, rules: dict[str, Any]) -> float:
    state_concentration = _as_float(row.get("state_concentration"))
    pincode_concentration = _as_float(row.get("pincode_concentration"))
    valid_pincode_rate = _as_float(row.get("valid_pincode_rate", 1.0))
    state_threshold = float(rules.get("state_concentration_threshold", 0.75))
    pincode_threshold = float(rules.get("pincode_concentration_threshold", 0.60))

    state_penalty = _threshold_penalty(state_concentration, state_threshold)
    pincode_penalty = _threshold_penalty(pincode_concentration, pincode_threshold)
    pincode_quality_penalty = 1.0 - valid_pincode_rate
    quality = 1.0 - (0.35 * state_penalty) - (0.35 * pincode_penalty) - (0.30 * pincode_quality_penalty)
    return max(0.0, min(1.0, quality))


def _volume_quality(lead_count: int, rules: dict[str, Any]) -> float:
    if lead_count >= int(rules.get("minimum_volume_for_decision", 20)):
        return 1.0
    if lead_count >= int(rules.get("medium_volume_threshold", 10)):
        return 0.65
    return 0.30


def _threshold_penalty(value: float, threshold: float) -> float:
    if value <= threshold:
        return 0.0
    return min(1.0, (value - threshold) / max(1.0 - threshold, 0.0001))


def _top_risk_text(risk_flags: list[str]) -> str:
    if not risk_flags:
        return "no major risk flags"
    return ", ".join(risk_flags[:3])


def _as_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0
