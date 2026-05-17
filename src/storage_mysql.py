"""Safe MySQL persistence functions."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.logging_config import get_logger
from src.utils import compact_json


def _none_if_nan(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _string_or_none(value: Any) -> str | None:
    value = _none_if_nan(value)
    if value is None:
        return None
    return str(value)


def create_upload_record(
    engine: Engine,
    *,
    filename: str,
    stored_filename: str,
    file_hash: str,
    uploaded_at: datetime,
    row_count: int = 0,
    validation_status: str = "VALIDATING",
    invalid_row_count: int = 0,
    selected_source_column: str | None = None,
) -> int:
    """Insert an upload row and return its id."""
    statement = text(
        """
        INSERT INTO uploads
            (filename, stored_filename, file_hash, uploaded_at, row_count,
             validation_status, invalid_row_count, selected_source_column)
        VALUES
            (:filename, :stored_filename, :file_hash, :uploaded_at, :row_count,
             :validation_status, :invalid_row_count, :selected_source_column)
        """
    )
    with engine.begin() as connection:
        result = connection.execute(
            statement,
            {
                "filename": filename,
                "stored_filename": stored_filename,
                "file_hash": file_hash,
                "uploaded_at": uploaded_at,
                "row_count": row_count,
                "validation_status": validation_status,
                "invalid_row_count": invalid_row_count,
                "selected_source_column": selected_source_column,
            },
        )
        return int(result.lastrowid)


def update_upload_record(engine: Engine, upload_id: int, **fields: Any) -> None:
    """Update selected upload metadata fields using bound parameters."""
    allowed_fields = {
        "stored_filename",
        "file_hash",
        "row_count",
        "validation_status",
        "invalid_row_count",
        "selected_source_column",
    }
    updates = {key: value for key, value in fields.items() if key in allowed_fields}
    if not updates:
        return
    set_clause = ", ".join(f"{key} = :{key}" for key in updates)
    updates["upload_id"] = upload_id
    with engine.begin() as connection:
        connection.execute(text(f"UPDATE uploads SET {set_clause} WHERE id = :upload_id"), updates)


def save_validation_errors(engine: Engine, upload_id: int, errors_df: pd.DataFrame) -> int:
    """Persist validation errors and warnings for an upload."""
    if errors_df is None or errors_df.empty:
        return 0

    records: list[dict[str, Any]] = []
    for _, row in errors_df.iterrows():
        row_number = _none_if_nan(row.get("row_number"))
        try:
            row_number = int(row_number) if row_number is not None else None
        except (TypeError, ValueError):
            row_number = None
        records.append(
            {
                "upload_id": upload_id,
                "row_number": row_number,
                "field_name": _string_or_none(row.get("field_name")),
                "invalid_value": _string_or_none(row.get("invalid_value")),
                "error_message": _string_or_none(
                    f"[{row.get('severity', 'ERROR')}] {row.get('error_message', '')}"
                ),
            }
        )

    statement = text(
        """
        INSERT INTO validation_errors
            (upload_id, `row_number`, field_name, invalid_value, error_message)
        VALUES
            (:upload_id, :row_number, :field_name, :invalid_value, :error_message)
        """
    )
    with engine.begin() as connection:
        connection.execute(statement, records)
    return len(records)




def clear_validation_errors(engine: Engine, upload_id: int) -> None:
    """Remove prior validation errors for an upload before reprocessing a saved file."""
    with engine.begin() as connection:
        connection.execute(
            text("DELETE FROM validation_errors WHERE upload_id = :upload_id"),
            {"upload_id": upload_id},
        )


def clear_recommendation_snapshots(engine: Engine, upload_id: int) -> None:
    """Remove recommendation snapshots when source-level analysis is unavailable."""
    with engine.begin() as connection:
        connection.execute(
            text("DELETE FROM recommendation_snapshots WHERE upload_id = :upload_id"),
            {"upload_id": upload_id},
        )

def save_recommendation_snapshots(engine: Engine, upload_id: int, recommendations_df: pd.DataFrame) -> int:
    """Persist one recommendation snapshot row per source."""
    logger = get_logger()
    if recommendations_df is None or recommendations_df.empty:
        return 0

    records: list[dict[str, Any]] = []
    for _, row in recommendations_df.iterrows():
        records.append(
            {
                "upload_id": upload_id,
                "source": _string_or_none(row.get("source")),
                "lead_count": int(_none_if_nan(row.get("lead_count")) or 0),
                "accepted_count": int(_none_if_nan(row.get("accepted_count")) or 0),
                "acceptance_rate": float(_none_if_nan(row.get("acceptance_rate")) or 0),
                "valid_phone_count": int(_none_if_nan(row.get("valid_phone_count")) or 0),
                "valid_phone_rate": float(_none_if_nan(row.get("valid_phone_rate")) or 0),
                "median_completion_time": float(_none_if_nan(row.get("median_completion_time")) or 0),
                "rejection_rate": float(_none_if_nan(row.get("rejection_rate")) or 0),
                "quality_score": float(_none_if_nan(row.get("quality_score")) or 0),
                "decision": _string_or_none(row.get("decision")),
                "confidence": _string_or_none(row.get("confidence")),
                "risk_flags": _string_or_none(row.get("risk_flags")),
                "reason": _string_or_none(row.get("decision_reason")),
            }
        )

    statement = text(
        """
        INSERT INTO recommendation_snapshots
            (upload_id, source, lead_count, accepted_count, acceptance_rate,
             valid_phone_count, valid_phone_rate, median_completion_time,
             rejection_rate, quality_score, decision, confidence, risk_flags, reason)
        VALUES
            (:upload_id, :source, :lead_count, :accepted_count, :acceptance_rate,
             :valid_phone_count, :valid_phone_rate, :median_completion_time,
             :rejection_rate, :quality_score, :decision, :confidence, :risk_flags, :reason)
        """
    )
    with engine.begin() as connection:
        connection.execute(
            text("DELETE FROM recommendation_snapshots WHERE upload_id = :upload_id"),
            {"upload_id": upload_id},
        )
        connection.execute(statement, records)
    logger.info("recommendation snapshot saved", extra={"upload_id": upload_id})
    return len(records)


def log_app_event(
    engine: Engine | None,
    event_type: str,
    event_message: str,
    event_payload: dict[str, Any] | None = None,
) -> None:
    """Write important operational events to MySQL app_events."""
    if engine is None:
        return
    try:
        payload = compact_json(event_payload)
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO app_events (event_type, event_message, event_payload)
                    VALUES (:event_type, :event_message, :event_payload)
                    """
                ),
                {
                    "event_type": event_type,
                    "event_message": event_message,
                    "event_payload": payload,
                },
            )
    except SQLAlchemyError:
        get_logger().exception("failed to write app event to MySQL")


def get_upload_history(engine: Engine, limit: int = 50) -> pd.DataFrame:
    """Return recent uploads for the audit tab."""
    query = text(
        """
        SELECT
            id,
            uploaded_at,
            filename,
            stored_filename,
            row_count,
            validation_status,
            invalid_row_count,
            selected_source_column,
            file_hash
        FROM uploads
        ORDER BY uploaded_at DESC, id DESC
        LIMIT :limit
        """
    )
    with engine.connect() as connection:
        return pd.read_sql(query, connection, params={"limit": limit})



def get_recent_uploads_for_selection(engine: Engine, limit: int = 25) -> pd.DataFrame:
    """Return recent uploads with ids so the UI can reload a stored CSV for analysis."""
    query = text(
        """
        SELECT
            id,
            uploaded_at,
            filename,
            stored_filename,
            row_count,
            validation_status,
            invalid_row_count,
            selected_source_column,
            file_hash
        FROM uploads
        WHERE stored_filename IS NOT NULL AND stored_filename <> ''
        ORDER BY uploaded_at DESC, id DESC
        LIMIT :limit
        """
    )
    with engine.connect() as connection:
        return pd.read_sql(query, connection, params={"limit": limit})



def get_stored_upload_records_for_retention(engine: Engine, limit: int = 500) -> pd.DataFrame:
    """Return stored uploads ordered newest first for local file retention cleanup."""
    query = text(
        """
        SELECT
            id,
            uploaded_at,
            filename,
            stored_filename,
            file_hash
        FROM uploads
        WHERE stored_filename IS NOT NULL AND stored_filename <> ''
        ORDER BY uploaded_at DESC, id DESC
        LIMIT :limit
        """
    )
    with engine.connect() as connection:
        return pd.read_sql(query, connection, params={"limit": limit})


def get_upload_record(engine: Engine, upload_id: int) -> dict[str, Any] | None:
    """Return one upload metadata record by id."""
    query = text(
        """
        SELECT
            id,
            uploaded_at,
            filename,
            stored_filename,
            row_count,
            validation_status,
            invalid_row_count,
            selected_source_column,
            file_hash
        FROM uploads
        WHERE id = :upload_id
        LIMIT 1
        """
    )
    with engine.connect() as connection:
        row = connection.execute(query, {"upload_id": upload_id}).mappings().first()
    return dict(row) if row is not None else None


def get_latest_upload_record(engine: Engine) -> dict[str, Any] | None:
    """Return the most recent upload with a stored file name, if one exists."""
    query = text(
        """
        SELECT
            id,
            uploaded_at,
            filename,
            stored_filename,
            row_count,
            validation_status,
            invalid_row_count,
            selected_source_column,
            file_hash
        FROM uploads
        WHERE stored_filename IS NOT NULL AND stored_filename <> ''
        ORDER BY uploaded_at DESC, id DESC
        LIMIT 1
        """
    )
    with engine.connect() as connection:
        row = connection.execute(query).mappings().first()
    return dict(row) if row is not None else None


def get_recent_app_events(engine: Engine, limit: int = 50) -> pd.DataFrame:
    """Return recent app events without exposing raw log files."""
    query = text(
        """
        SELECT
            created_at,
            event_type,
            event_message,
            event_payload
        FROM app_events
        ORDER BY created_at DESC, id DESC
        LIMIT :limit
        """
    )
    with engine.connect() as connection:
        df = pd.read_sql(query, connection, params={"limit": limit})
    if not df.empty:
        df["event_payload"] = df["event_payload"].apply(_format_payload)
    return df


def _format_payload(payload: Any) -> str:
    if payload in (None, ""):
        return ""
    try:
        if isinstance(payload, str):
            parsed = json.loads(payload)
        else:
            parsed = payload
        return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        return str(payload)
