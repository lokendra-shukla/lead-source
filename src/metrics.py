"""Metric calculations for the dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def safe_rate(numerator: float | int, denominator: float | int) -> float:
    """Return numerator / denominator, protecting against divide-by-zero."""
    try:
        denominator = float(denominator)
        if denominator == 0:
            return 0.0
        return float(numerator) / denominator
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def compute_overall_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level lead quality metrics."""
    if df is None or df.empty:
        return {
            "total_leads": 0,
            "accepted_leads": 0,
            "acceptance_rate": 0.0,
            "valid_phone_count": 0,
            "valid_phone_rate": 0.0,
            "valid_pincode_rate": 0.0,
            "median_completion_time": 0.0,
        }

    total = int(len(df))
    accepted = int(pd.to_numeric(df.get("carrier_accepted", 0), errors="coerce").fillna(0).sum())
    valid_phone = int(df.get("phone_validity_flag", pd.Series(False, index=df.index)).fillna(False).astype(bool).sum())
    valid_pincode = int(df.get("pincode_validity_flag", pd.Series(False, index=df.index)).fillna(False).astype(bool).sum())
    completion = pd.to_numeric(df.get("form_completion_time_sec", pd.Series(dtype=float)), errors="coerce")

    return {
        "total_leads": total,
        "accepted_leads": accepted,
        "acceptance_rate": safe_rate(accepted, total),
        "valid_phone_count": valid_phone,
        "valid_phone_rate": safe_rate(valid_phone, total),
        "valid_pincode_rate": safe_rate(valid_pincode, total),
        "median_completion_time": float(completion.median()) if not completion.dropna().empty else 0.0,
    }


def compute_source_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate source-level metrics required by the decision console."""
    if df is None or df.empty or "source" not in df.columns:
        return pd.DataFrame()

    source_df = df.copy()
    source_df["source"] = source_df["source"].fillna("").astype(str).str.strip()
    source_df = source_df[source_df["source"] != ""]
    if source_df.empty:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for source, group in source_df.groupby("source", dropna=False):
        lead_count = int(len(group))
        accepted_count = int(pd.to_numeric(group["carrier_accepted"], errors="coerce").fillna(0).sum())
        valid_phone_count = int(group["phone_validity_flag"].fillna(False).astype(bool).sum())
        valid_pincode_count = int(group.get("pincode_validity_flag", pd.Series(False, index=group.index)).fillna(False).astype(bool).sum())
        median_completion = pd.to_numeric(group["form_completion_time_sec"], errors="coerce").median()
        top_state, state_concentration = _top_value_and_concentration(group["state"], lead_count)
        pincode_values = group["pincode"].fillna("").astype(str).str.strip()
        top_pincode, pincode_concentration = _top_value_and_concentration(
            pincode_values[pincode_values != ""],
            lead_count,
        )
        duplicated_ids = group["lead_id"].fillna("").astype(str).str.strip()
        duplicate_lead_ids = int((duplicated_ids != "").mul(duplicated_ids.duplicated(keep=False)).sum())

        records.append(
            {
                "source": str(source),
                "lead_count": lead_count,
                "accepted_count": accepted_count,
                "acceptance_rate": safe_rate(accepted_count, lead_count),
                "valid_phone_count": valid_phone_count,
                "valid_phone_rate": safe_rate(valid_phone_count, lead_count),
                "valid_pincode_count": valid_pincode_count,
                "valid_pincode_rate": safe_rate(valid_pincode_count, lead_count),
                "median_completion_time": float(median_completion) if pd.notna(median_completion) else 0.0,
                "rejection_rate": 1.0 - safe_rate(accepted_count, lead_count),
                "top_state": top_state,
                "top_pincode": top_pincode,
                "state_concentration": state_concentration,
                "pincode_concentration": pincode_concentration,
                "duplicate_lead_id_count": duplicate_lead_ids,
            }
        )

    output = pd.DataFrame(records)
    if not output.empty:
        output = output.sort_values(["lead_count", "quality_sort_placeholder" if False else "acceptance_rate"], ascending=[False, False])
    return output.reset_index(drop=True)


def compute_state_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate state-level quality and waste metrics."""
    if df is None or df.empty or "state" not in df.columns:
        return pd.DataFrame()
    records = []
    for state, group in df.groupby("state"):
        lead_count = int(len(group))
        accepted_count = int(pd.to_numeric(group["carrier_accepted"], errors="coerce").fillna(0).sum())
        valid_phone_count = int(group["phone_validity_flag"].fillna(False).astype(bool).sum())
        records.append(
            {
                "state": state,
                "lead_count": lead_count,
                "accepted_count": accepted_count,
                "acceptance_rate": safe_rate(accepted_count, lead_count),
                "valid_phone_count": valid_phone_count,
                "valid_phone_rate": safe_rate(valid_phone_count, lead_count),
                "rejection_rate": 1.0 - safe_rate(accepted_count, lead_count),
            }
        )
    return pd.DataFrame(records).sort_values("lead_count", ascending=False).reset_index(drop=True)


def compute_pincode_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate pincode-level quality metrics."""
    if df is None or df.empty or "pincode" not in df.columns:
        return pd.DataFrame()
    pincode_df = df.copy()
    pincode_df["pincode"] = pincode_df["pincode"].fillna("").astype(str).str.strip()
    pincode_df = pincode_df[pincode_df["pincode"] != ""]
    if pincode_df.empty:
        return pd.DataFrame()
    records = []
    for pincode, group in pincode_df.groupby("pincode"):
        lead_count = int(len(group))
        accepted_count = int(pd.to_numeric(group["carrier_accepted"], errors="coerce").fillna(0).sum())
        valid_phone_count = int(group["phone_validity_flag"].fillna(False).astype(bool).sum())
        top_state = _top_value(group["state"])
        records.append(
            {
                "pincode": pincode,
                "state": top_state,
                "lead_count": lead_count,
                "accepted_count": accepted_count,
                "acceptance_rate": safe_rate(accepted_count, lead_count),
                "valid_phone_rate": safe_rate(valid_phone_count, lead_count),
                "rejection_rate": 1.0 - safe_rate(accepted_count, lead_count),
            }
        )
    return pd.DataFrame(records).sort_values(["lead_count", "acceptance_rate"], ascending=[False, False]).reset_index(drop=True)


def compute_source_state_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate source + state combination quality."""
    if df is None or df.empty or "source" not in df.columns:
        return pd.DataFrame()
    combo_df = df.copy()
    combo_df["source"] = combo_df["source"].fillna("").astype(str).str.strip()
    combo_df = combo_df[combo_df["source"] != ""]
    if combo_df.empty:
        return pd.DataFrame()

    records = []
    for (source, state), group in combo_df.groupby(["source", "state"]):
        lead_count = int(len(group))
        accepted_count = int(pd.to_numeric(group["carrier_accepted"], errors="coerce").fillna(0).sum())
        valid_phone_count = int(group["phone_validity_flag"].fillna(False).astype(bool).sum())
        records.append(
            {
                "source": source,
                "state": state,
                "lead_count": lead_count,
                "accepted_count": accepted_count,
                "acceptance_rate": safe_rate(accepted_count, lead_count),
                "valid_phone_rate": safe_rate(valid_phone_count, lead_count),
                "rejection_rate": 1.0 - safe_rate(accepted_count, lead_count),
            }
        )
    return pd.DataFrame(records).sort_values(["acceptance_rate", "lead_count"], ascending=[False, False]).reset_index(drop=True)


def compute_time_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Group lead volume and acceptance by date or hour depending on dataset span."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(), "date"
    time_df = df.copy()
    time_df["timestamp"] = pd.to_datetime(time_df["timestamp"], errors="coerce")
    time_df = time_df.dropna(subset=["timestamp"])
    if time_df.empty:
        return pd.DataFrame(), "date"

    min_time = time_df["timestamp"].min()
    max_time = time_df["timestamp"].max()
    group_level = "hour" if min_time.date() == max_time.date() else "date"
    if group_level == "hour":
        time_df["time_bucket"] = time_df["timestamp"].dt.floor("h")
    else:
        time_df["time_bucket"] = time_df["timestamp"].dt.date

    grouped = (
        time_df.groupby("time_bucket")
        .agg(
            lead_count=("lead_id", "count"),
            accepted_count=("carrier_accepted", "sum"),
            median_completion_time=("form_completion_time_sec", "median"),
        )
        .reset_index()
    )
    grouped["acceptance_rate"] = grouped.apply(lambda row: safe_rate(row["accepted_count"], row["lead_count"]), axis=1)
    return grouped, group_level


def compute_completion_patterns(
    df: pd.DataFrame,
    rules: dict[str, Any],
    source_available: bool,
) -> pd.DataFrame:
    """Summarize suspicious completion-time patterns by source or state."""
    if df is None or df.empty:
        return pd.DataFrame()
    fast_threshold = float(rules.get("suspicious_fast_completion_seconds", 5))
    slow_threshold = float(rules.get("slow_completion_seconds", 300))
    segment_col = "source" if source_available and "source" in df.columns else "state"
    pattern_df = df.copy()
    pattern_df[segment_col] = pattern_df[segment_col].fillna("").astype(str).str.strip().replace("", "Unknown")
    pattern_df["form_completion_time_sec"] = pd.to_numeric(pattern_df["form_completion_time_sec"], errors="coerce")

    records: list[dict[str, Any]] = []
    for segment, group in pattern_df.groupby(segment_col):
        lead_count = int(len(group))
        if lead_count == 0:
            continue
        fast_count = int((group["form_completion_time_sec"] < fast_threshold).sum())
        slow_count = int((group["form_completion_time_sec"] > slow_threshold).sum())
        median_completion = float(group["form_completion_time_sec"].median()) if not group["form_completion_time_sec"].dropna().empty else 0.0
        if fast_count > 0:
            records.append(
                {
                    "segment_type": segment_col,
                    "segment": segment,
                    "pattern": "Suspiciously fast completion",
                    "affected_leads": fast_count,
                    "segment_leads": lead_count,
                    "share_of_segment": safe_rate(fast_count, lead_count),
                    "median_completion_time": median_completion,
                    "risk_note": "Very fast submissions can indicate low-intent or bot-like form behavior.",
                }
            )
        if slow_count > 0:
            records.append(
                {
                    "segment_type": segment_col,
                    "segment": segment,
                    "pattern": "Very slow completion",
                    "affected_leads": slow_count,
                    "segment_leads": lead_count,
                    "share_of_segment": safe_rate(slow_count, lead_count),
                    "median_completion_time": median_completion,
                    "risk_note": "Very slow submissions can signal user friction or lead handoff delay.",
                }
            )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(["share_of_segment", "affected_leads"], ascending=[False, False]).reset_index(drop=True)


def _top_value(series: pd.Series) -> str:
    cleaned = series.fillna("").astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return "Unknown"
    return str(cleaned.value_counts().idxmax())


def _top_value_and_concentration(series: pd.Series, denominator: int) -> tuple[str, float]:
    cleaned = series.fillna("").astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty or denominator <= 0:
        return "Unknown", 0.0
    counts = cleaned.value_counts()
    top_value = str(counts.idxmax())
    concentration = safe_rate(int(counts.iloc[0]), denominator)
    return top_value, concentration
