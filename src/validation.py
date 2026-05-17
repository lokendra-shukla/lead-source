"""CSV intake, source detection, and field-level validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.utils import make_unique_column_names, mask_phone_number, normalize_column_name


SOURCE_ALIASES = [
    "source",
    "lead_source",
    "traffic_source",
    "campaign_source",
    "partner_source",
    "publisher",
    "vendor",
    "affiliate",
    "channel",
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "lead_id": ["lead_id", "id", "leadid"],
    "lead_name": ["lead_name", "name", "customer_name", "prospect_name"],
    "timestamp": ["timestamp", "created_at", "lead_timestamp", "submitted_at", "submission_time"],
    "form_completion_time_sec": [
        "form_completion_time_sec",
        "form_completion_time",
        "completion_time",
        "completion_time_sec",
        "form_time_seconds",
        "form_completion_seconds",
    ],
    "state": ["state", "geography", "region", "location"],
    "pincode": ["pincode", "pin_code", "postal_code", "zipcode", "zip"],
    "phone_number": ["phone_number", "phone", "mobile", "mobile_number", "contact_number"],
    "carrier_acceptance_status": [
        "carrier_acceptance_status",
        "carrier_status",
        "accepted_by_carrier",
        "acceptance_status",
        "status",
    ],
    "source": SOURCE_ALIASES,
}

REQUIRED_FIELDS = [
    "lead_id",
    "lead_name",
    "timestamp",
    "form_completion_time_sec",
    "state",
    "pincode",
    "phone_number",
    "carrier_acceptance_status",
]

ACCEPTED_VALUES = {"accepted", "yes", "true", "1", "approved"}
REJECTED_VALUES = {"reject", "rejected", "no", "false", "0", "declined"}

# Invalid phone and pincode values are intentionally kept in the analysis dataset
# as quality signals. Rows with fatal fields missing or unparseable cannot be used
# for reliable aggregation and are excluded from dashboard calculations.
FATAL_FIELDS = {
    "lead_id",
    "lead_name",
    "timestamp",
    "form_completion_time_sec",
    "state",
    "carrier_acceptance_status",
}


@dataclass
class ValidationResult:
    original_columns: list[str]
    normalized_columns: list[str]
    dataframe: pd.DataFrame
    column_mapping: dict[str, str]
    source_info: dict[str, Any]
    selected_source_column: str | None
    errors_df: pd.DataFrame
    summary: dict[str, Any]
    valid_rows_df: pd.DataFrame
    analysis_df: pd.DataFrame


def prepare_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a copy of the dataframe with normalized, unique column names."""
    prepared = df.copy()
    normalized_columns = make_unique_column_names(prepared.columns)
    original_map = {normalized: str(original) for normalized, original in zip(normalized_columns, df.columns)}
    prepared.columns = normalized_columns
    return prepared, original_map


def map_canonical_columns(columns: list[str]) -> dict[str, str]:
    """Map normalized CSV columns to canonical assignment fields."""
    column_set = set(columns)
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_column_name(alias)
            if normalized_alias in column_set:
                mapping[canonical] = normalized_alias
                break
    return mapping


def detect_source_column(df: pd.DataFrame) -> dict[str, Any]:
    """Detect or suggest a source column without inventing one."""
    prepared, _ = prepare_dataframe(df)
    columns = list(prepared.columns)
    mapping = map_canonical_columns(columns)

    for alias in SOURCE_ALIASES:
        normalized_alias = normalize_column_name(alias)
        if normalized_alias in columns:
            return {
                "status": "detected",
                "method": "explicit_source_alias",
                "detected_column": normalized_alias,
                "candidate_column": None,
                "confidence": "high",
                "message": f"Detected source column '{normalized_alias}' from expected source aliases.",
                "candidate_reason": "Column name matched a known source/channel/vendor alias.",
            }

    duplicate_lead_name_candidates: list[tuple[float, str, str]] = []
    canonical_lead_name = mapping.get("lead_name")
    for column in columns:
        if column == canonical_lead_name:
            continue
        if re.match(r"^lead_name[._]\d+$", column) or column.startswith("lead_name_"):
            score, reason = score_source_like_series(prepared[column])
            if score >= 0.65:
                duplicate_lead_name_candidates.append((score, column, reason))

    if duplicate_lead_name_candidates:
        duplicate_lead_name_candidates.sort(reverse=True, key=lambda item: item[0])
        score, column, reason = duplicate_lead_name_candidates[0]
        return {
            "status": "candidate_requires_confirmation",
            "method": "duplicate_lead_name_candidate",
            "detected_column": None,
            "candidate_column": column,
            "confidence": "medium",
            "message": (
                f"Column '{column}' looks like a repeated categorical source/channel field, "
                "but it must be confirmed before source-level recommendations are generated."
            ),
            "candidate_reason": reason,
            "score": round(score, 2),
        }

    return {
        "status": "missing",
        "method": "no_source_detected",
        "detected_column": None,
        "candidate_column": None,
        "confidence": "none",
        "message": "No clear source column was detected.",
        "candidate_reason": "No expected source alias or source-like duplicate lead_name column was found.",
    }


def score_source_like_series(series: pd.Series) -> tuple[float, str]:
    """Score whether a duplicate lead_name column behaves like source/channel/vendor data."""
    cleaned = _clean_text_series(series)
    non_empty = cleaned[cleaned != ""]
    count = int(non_empty.shape[0])
    if count < 5:
        return 0.0, "Too few non-empty values to infer a categorical source field."

    unique_count = int(non_empty.nunique(dropna=True))
    if unique_count <= 1:
        return 0.0, "The column does not contain enough distinct categories."

    unique_ratio = unique_count / max(count, 1)
    value_counts = non_empty.value_counts()
    top_count = int(value_counts.iloc[0]) if not value_counts.empty else 0
    repeated_rows = count - unique_count
    median_length = float(non_empty.str.len().median()) if count else 0.0
    mostly_not_numeric = float(non_empty.str.fullmatch(r"\d+").mean()) < 0.3

    score = 0.0
    reasons: list[str] = []

    if unique_count <= max(15, int(count * 0.20)):
        score += 0.30
        reasons.append(f"low cardinality ({unique_count} distinct values across {count} non-empty rows)")
    if unique_ratio <= 0.35:
        score += 0.25
        reasons.append(f"repeated values (unique ratio {unique_ratio:.0%})")
    if top_count >= 2:
        score += 0.15
        reasons.append(f"top value repeats {top_count} times")
    if repeated_rows >= max(3, int(count * 0.30)):
        score += 0.15
        reasons.append("many rows share the same categories")
    if median_length <= 40:
        score += 0.05
        reasons.append("values are short enough for channel/vendor labels")
    if mostly_not_numeric:
        score += 0.10
        reasons.append("values are mostly non-numeric")

    if not reasons:
        reasons.append("The values do not strongly resemble a repeated source field.")

    return min(score, 1.0), "; ".join(reasons)


def validate_dataframe(
    df: pd.DataFrame,
    selected_source_column: str | None = None,
    rules: dict[str, Any] | None = None,
) -> ValidationResult:
    """Validate the uploaded leads dataframe and build analysis-ready rows."""
    prepared, original_map = prepare_dataframe(df)
    original_columns = [str(col) for col in df.columns]
    normalized_columns = list(prepared.columns)
    column_mapping = map_canonical_columns(normalized_columns)
    source_detection = detect_source_column(df)
    selected_source = _resolve_selected_source(
        selected_source_column=selected_source_column,
        normalized_columns=normalized_columns,
        source_detection=source_detection,
    )
    source_info = _build_source_info(selected_source, source_detection)

    errors: list[dict[str, Any]] = []
    error_rows: set[int] = set()
    fatal_rows: set[int] = set()
    row_count = int(prepared.shape[0])
    all_indices = set(range(row_count))

    def add_issue(
        row_index: int | None,
        field_name: str,
        invalid_value: Any,
        error_message: str,
        severity: str = "ERROR",
        fatal: bool = False,
    ) -> None:
        display_value = _display_invalid_value(field_name, invalid_value)
        errors.append(
            {
                "row_number": None if row_index is None else int(row_index) + 2,
                "field_name": field_name,
                "invalid_value": display_value,
                "error_message": error_message,
                "severity": severity,
            }
        )
        if severity.upper() == "ERROR" and row_index is not None:
            error_rows.add(int(row_index))
            if fatal:
                fatal_rows.add(int(row_index))

    missing_columns = [field for field in REQUIRED_FIELDS if field not in column_mapping]
    if missing_columns:
        for field in missing_columns:
            add_issue(
                None,
                field,
                "",
                f"Required column '{field}' is missing from the uploaded CSV.",
                "ERROR",
            )
        fatal_rows.update(all_indices)

    derived = pd.DataFrame(index=prepared.index)
    duplicate_lead_id_count = 0
    invalid_timestamp_count = 0
    invalid_pincode_count = 0
    invalid_phone_count = 0
    invalid_carrier_status_count = 0
    invalid_completion_time_count = 0

    if not missing_columns:
        lead_id = _clean_text_series(prepared[column_mapping["lead_id"]])
        derived["lead_id"] = lead_id
        missing_lead_id = lead_id == ""
        for idx in prepared.index[missing_lead_id]:
            add_issue(idx, "lead_id", lead_id.loc[idx], "lead_id is required and cannot be empty.", "ERROR", True)

        non_empty_ids = lead_id[lead_id != ""]
        duplicated_mask = lead_id.isin(non_empty_ids[non_empty_ids.duplicated(keep=False)]) & (lead_id != "")
        duplicate_lead_id_count = int(duplicated_mask.sum())
        for idx in prepared.index[duplicated_mask]:
            add_issue(
                idx,
                "lead_id",
                lead_id.loc[idx],
                "Duplicate lead_id found. Treat as a validation warning and review deduplication before production use.",
                "WARNING",
            )

        lead_name = _clean_text_series(prepared[column_mapping["lead_name"]])
        derived["lead_name"] = lead_name
        missing_lead_name = lead_name == ""
        for idx in prepared.index[missing_lead_name]:
            add_issue(idx, "lead_name", lead_name.loc[idx], "lead_name is required and cannot be empty.", "ERROR", True)

        timestamp_raw = _clean_text_series(prepared[column_mapping["timestamp"]])
        parsed_timestamp = pd.to_datetime(timestamp_raw.replace("", np.nan), errors="coerce")
        derived["timestamp"] = parsed_timestamp
        invalid_timestamp = parsed_timestamp.isna()
        invalid_timestamp_count = int(invalid_timestamp.sum())
        for idx in prepared.index[invalid_timestamp]:
            add_issue(idx, "timestamp", timestamp_raw.loc[idx], "timestamp must be parseable as a datetime.", "ERROR", True)

        completion_raw = _clean_text_series(prepared[column_mapping["form_completion_time_sec"]])
        completion_numeric = pd.to_numeric(completion_raw.replace("", np.nan), errors="coerce")
        invalid_completion = completion_numeric.isna() | (completion_numeric < 0)
        invalid_completion_time_count = int(invalid_completion.sum())
        derived["form_completion_time_sec"] = completion_numeric
        for idx in prepared.index[invalid_completion]:
            add_issue(
                idx,
                "form_completion_time_sec",
                completion_raw.loc[idx],
                "form_completion_time_sec must be numeric and greater than or equal to 0.",
                "ERROR",
                True,
            )

        state = _clean_text_series(prepared[column_mapping["state"]]).str.replace(r"\s+", " ", regex=True).str.upper()
        derived["state"] = state
        missing_state = state == ""
        for idx in prepared.index[missing_state]:
            add_issue(idx, "state", state.loc[idx], "state is required and cannot be empty.", "ERROR", True)

        pincode = _clean_text_series(prepared[column_mapping["pincode"]])
        pincode_validity = pincode.str.fullmatch(r"\d{6}").fillna(False)
        invalid_pincode = ~pincode_validity
        invalid_pincode_count = int(invalid_pincode.sum())
        derived["pincode"] = pincode.where(pincode_validity, "")
        derived["pincode_validity_flag"] = pincode_validity.astype(bool)
        for idx in prepared.index[invalid_pincode]:
            add_issue(
                idx,
                "pincode",
                pincode.loc[idx],
                "pincode must be a non-empty 6-digit Indian pincode stored as text.",
                "ERROR",
                False,
            )

        phone_raw = _clean_text_series(prepared[column_mapping["phone_number"]])
        normalized_phone = phone_raw.apply(normalize_indian_phone)
        phone_validity = normalized_phone.notna()
        invalid_phone = ~phone_validity
        invalid_phone_count = int(invalid_phone.sum())
        derived["normalized_phone_number"] = normalized_phone.fillna("")
        derived["masked_phone_number"] = normalized_phone.apply(lambda value: mask_phone_number(value) if pd.notna(value) else "Invalid")
        derived["phone_validity_flag"] = phone_validity.astype(bool)
        for idx in prepared.index[invalid_phone]:
            add_issue(
                idx,
                "phone_number",
                phone_raw.loc[idx],
                "phone_number must normalize to a valid 10-digit Indian mobile number, +91 plus 10 digits, or 91 plus 10 digits.",
                "ERROR",
                False,
            )

        status_raw = _clean_text_series(prepared[column_mapping["carrier_acceptance_status"]])
        carrier_accepted = status_raw.apply(normalize_acceptance_status)
        invalid_status = carrier_accepted.isna()
        invalid_carrier_status_count = int(invalid_status.sum())
        derived["carrier_acceptance_status"] = status_raw
        derived["carrier_accepted"] = carrier_accepted
        for idx in prepared.index[invalid_status]:
            add_issue(
                idx,
                "carrier_acceptance_status",
                status_raw.loc[idx],
                "carrier_acceptance_status must be one of accepted/rejected, yes/no, true/false, 1/0, approved/declined.",
                "ERROR",
                True,
            )

        if selected_source:
            source_values = _clean_text_series(prepared[selected_source])
            derived["source"] = source_values.replace("", "Unknown Source")
            missing_source_values = source_values == ""
            for idx in prepared.index[missing_source_values]:
                add_issue(
                    idx,
                    "source",
                    source_values.loc[idx],
                    "Selected source column is empty for this row; source-level rollups will label it as Unknown Source.",
                    "WARNING",
                )
        else:
            derived["source"] = ""
            add_issue(
                None,
                "source",
                "",
                "Source-level scale/pause recommendations require a source column.",
                "WARNING",
            )

    errors_df = pd.DataFrame(errors, columns=["row_number", "field_name", "invalid_value", "error_message", "severity"])

    strict_valid_indices = sorted(all_indices - error_rows)
    analysis_indices = sorted(all_indices - fatal_rows)
    if missing_columns:
        strict_valid_indices = []
        analysis_indices = []

    valid_rows_df = _build_output_frame(derived, strict_valid_indices, selected_source)
    analysis_df = _build_output_frame(derived, analysis_indices, selected_source)

    if not analysis_df.empty:
        analysis_df["row_number"] = [idx + 2 for idx in analysis_indices]
    if not valid_rows_df.empty:
        valid_rows_df["row_number"] = [idx + 2 for idx in strict_valid_indices]

    validation_status = _validation_status(
        invalid_row_count=len(error_rows) if not missing_columns else row_count,
        warning_count=int((errors_df["severity"] == "WARNING").sum()) if not errors_df.empty else 0,
        analysis_row_count=len(analysis_df),
        minimum_rows=int((rules or {}).get("minimum_valid_rows_for_dashboard", 10)),
    )

    summary = {
        "total_rows": row_count,
        "valid_rows": int(len(valid_rows_df)),
        "invalid_rows": int(len(error_rows) if not missing_columns else row_count),
        "analysis_eligible_rows": int(len(analysis_df)),
        "missing_columns": missing_columns,
        "duplicate_lead_id_count": duplicate_lead_id_count,
        "invalid_timestamp_count": invalid_timestamp_count,
        "invalid_pincode_count": invalid_pincode_count,
        "invalid_phone_number_count": invalid_phone_count,
        "invalid_carrier_status_count": invalid_carrier_status_count,
        "invalid_completion_time_count": invalid_completion_time_count,
        "source_column_detection_status": source_info["status"],
        "source_column_detection_message": source_info["message"],
        "selected_source_column": selected_source,
        "validation_status": validation_status,
        "error_count": int((errors_df["severity"] == "ERROR").sum()) if not errors_df.empty else 0,
        "warning_count": int((errors_df["severity"] == "WARNING").sum()) if not errors_df.empty else 0,
    }

    return ValidationResult(
        original_columns=original_columns,
        normalized_columns=normalized_columns,
        dataframe=prepared,
        column_mapping=column_mapping,
        source_info=source_info,
        selected_source_column=selected_source,
        errors_df=errors_df,
        summary=summary,
        valid_rows_df=valid_rows_df,
        analysis_df=analysis_df,
    )


def normalize_indian_phone(value: Any) -> str | None:
    """Normalize an Indian phone number to 10 digits when it matches assignment rules."""
    if _is_missing(value):
        return None
    digits = re.sub(r"\D", "", str(value).strip())
    if len(digits) == 10:
        return digits
    if len(digits) == 12 and digits.startswith("91"):
        return digits[-10:]
    return None


def normalize_acceptance_status(value: Any) -> int | None:
    """Map supported carrier acceptance status values to 1 or 0."""
    if _is_missing(value):
        return None
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "_", text)
    if text in ACCEPTED_VALUES:
        return 1
    if text in REJECTED_VALUES:
        return 0
    return None


def _resolve_selected_source(
    selected_source_column: str | None,
    normalized_columns: list[str],
    source_detection: dict[str, Any],
) -> str | None:
    if selected_source_column and selected_source_column != "__NO_SOURCE__":
        normalized = normalize_column_name(selected_source_column)
        if normalized in normalized_columns:
            return normalized
        # If Streamlit passed an already-normalized column containing a dot suffix, preserve it.
        if selected_source_column in normalized_columns:
            return selected_source_column
    if not selected_source_column and source_detection.get("method") == "explicit_source_alias":
        return source_detection.get("detected_column")
    return None


def _build_source_info(selected_source: str | None, detection: dict[str, Any]) -> dict[str, Any]:
    if selected_source:
        if selected_source == detection.get("detected_column"):
            return {
                "status": "detected",
                "method": detection.get("method"),
                "selected_column": selected_source,
                "confidence": "high",
                "message": f"Using detected source column '{selected_source}'.",
                "risk_flag": False,
            }
        if selected_source == detection.get("candidate_column"):
            return {
                "status": "selected_candidate",
                "method": "duplicate_lead_name_confirmed_by_user",
                "selected_column": selected_source,
                "confidence": "medium",
                "message": f"Using user-confirmed source candidate '{selected_source}'.",
                "risk_flag": True,
            }
        return {
            "status": "manual_selection",
            "method": "user_selected_column",
            "selected_column": selected_source,
            "confidence": "user_selected",
            "message": f"Using user-selected source column '{selected_source}'.",
            "risk_flag": selected_source not in SOURCE_ALIASES,
        }
    return {
        "status": "missing",
        "method": detection.get("method", "no_source_detected"),
        "selected_column": None,
        "confidence": "none",
        "message": "Source-level recommendations are unavailable because no source column is selected.",
        "risk_flag": True,
    }


def _validation_status(
    invalid_row_count: int,
    warning_count: int,
    analysis_row_count: int,
    minimum_rows: int,
) -> str:
    if analysis_row_count < minimum_rows:
        return "FAILED"
    if invalid_row_count > 0:
        return "USABLE_WITH_ERRORS"
    if warning_count > 0:
        return "PASSED_WITH_WARNINGS"
    return "PASSED"


def _build_output_frame(derived: pd.DataFrame, indices: list[int], selected_source: str | None) -> pd.DataFrame:
    if derived.empty or not indices:
        return pd.DataFrame()
    columns = [
        "lead_id",
        "lead_name",
        "timestamp",
        "form_completion_time_sec",
        "state",
        "pincode",
        "pincode_validity_flag",
        "masked_phone_number",
        "phone_validity_flag",
        "carrier_acceptance_status",
        "carrier_accepted",
    ]
    if "normalized_phone_number" in derived.columns:
        columns.append("normalized_phone_number")
    if selected_source and "source" in derived.columns:
        columns.append("source")
    elif "source" in derived.columns:
        columns.append("source")

    available_columns = [column for column in columns if column in derived.columns]
    output = derived.loc[indices, available_columns].copy()
    if "carrier_accepted" in output.columns:
        output["carrier_accepted"] = pd.to_numeric(output["carrier_accepted"], errors="coerce")
    if "phone_validity_flag" in output.columns:
        output["phone_validity_flag"] = output["phone_validity_flag"].astype(bool)
    if "pincode_validity_flag" in output.columns:
        output["pincode_validity_flag"] = output["pincode_validity_flag"].astype(bool)
    return output.reset_index(drop=True)


def _clean_text_series(series: pd.Series) -> pd.Series:
    return series.apply(lambda value: "" if _is_missing(value) else str(value).strip())


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        return False
    return str(value).strip() == ""


def _display_invalid_value(field_name: str, value: Any) -> str:
    if value is None:
        return ""
    if field_name == "phone_number":
        return mask_phone_number(value)
    text = str(value)
    return text[:500]
