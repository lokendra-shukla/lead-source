from __future__ import annotations

import csv
import io
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.db import (
    create_mysql_engine,
    database_identity,
    get_db_error_help,
    init_db,
    load_database_config,
    test_connection,
)
from src.logging_config import setup_logging
from src.metrics import (
    compute_completion_patterns,
    compute_overall_metrics,
    compute_pincode_metrics,
    compute_source_metrics,
    compute_source_state_metrics,
    compute_state_metrics,
    compute_time_metrics,
)
from src.recommendations import apply_recommendations
from src.storage_mysql import (
    clear_recommendation_snapshots,
    clear_validation_errors,
    create_upload_record,
    get_latest_upload_record,
    get_recent_app_events,
    get_recent_uploads_for_selection,
    get_stored_upload_records_for_retention,
    get_upload_history,
    get_upload_record,
    log_app_event,
    save_recommendation_snapshots,
    save_validation_errors,
    update_upload_record,
)
from src.utils import (
    PROCESSED_DIR,
    UPLOAD_DIR,
    VALIDATION_REPORT_DIR,
    as_int,
    ensure_directories,
    file_hash_from_bytes,
    load_quality_rules,
    percent,
    sanitize_filename,
)
from src.validation import ValidationResult, detect_source_column, prepare_dataframe, validate_dataframe


logger = setup_logging()


@st.cache_resource(show_spinner=False)
def get_engine_cached() -> Engine:
    """Create, test, and initialize the MySQL engine once per Streamlit session."""
    config = load_database_config()
    engine = create_mysql_engine(config)
    test_connection(engine)
    init_db(engine)
    return engine


def main() -> None:
    st.set_page_config(
        page_title="Lead Quality Dashboard",
        page_icon="LQ",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    ensure_directories()

    if "app_started_logged" not in st.session_state:
        logger.info("app started")
        st.session_state["app_started_logged"] = True

    rules = load_quality_rules()
    engine, db_error = connect_database()

    if db_error is None and engine is not None:
        if "db_event_logged" not in st.session_state:
            log_app_event(engine, "app_started", "Streamlit app started and connected to MySQL.", database_identity())
            st.session_state["db_event_logged"] = True
        hydrate_latest_upload_if_needed(engine, rules)

    render_sidebar(engine, db_error, rules)
    render_header()
    render_persistence_notice()

    if db_error is not None or engine is None:
        render_database_error(db_error)
        return

    tabs = st.tabs(
        [
            "Executive Summary",
            "CSV Upload & Validation",
            "Source Decision Console",
            "Source Opportunity Matrix",
            "Geography Insights",
            "Time & Completion Behavior",
            "Upload History & Audit",
        ]
    )

    with tabs[0]:
        render_executive_summary(rules)
    with tabs[1]:
        render_upload_validation(engine, rules)
    with tabs[2]:
        render_source_decision_console()
    with tabs[3]:
        render_source_opportunity_matrix()
    with tabs[4]:
        render_geography_insights()
    with tabs[5]:
        render_time_completion_behavior(rules)
    with tabs[6]:
        render_upload_history_audit(engine)


def connect_database() -> tuple[Engine | None, Exception | None]:
    """Connect to MySQL and return a friendly error instead of crashing Streamlit."""
    try:
        engine = get_engine_cached()
        if "mysql_connection_logged" not in st.session_state:
            logger.info("MySQL connection success")
            st.session_state["mysql_connection_logged"] = True
        return engine, None
    except Exception as exc:
        logger.exception("MySQL connection failed")
        return None, exc


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <div>
                <h1>Lead Quality Dashboard</h1>
                <p class="hero-subtitle">
                    A decision console for scaling, optimizing, watchlisting, or pausing lead sources based on validation,
                    carrier acceptance, contactability, geography, and completion behavior.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(engine: Engine | None, db_error: Exception | None, rules: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("### Control Room")
        if engine is not None and db_error is None:
            st.success("MySQL connected")
            st.caption("Tables are created automatically if missing.")
        else:
            st.error("MySQL setup required")
        st.markdown("### Decision Thresholds")
        st.caption(
            f"Scale volume: {rules.get('minimum_volume_for_decision', 20)}+ leads | "
            f"High acceptance: {percent(rules.get('high_acceptance_threshold', 0.65), 0)} | "
            f"High phone validity: {percent(rules.get('high_phone_validity_threshold', 0.85), 0)}"
        )
        st.markdown("### Upload Retention")
        st.caption(
            f"Max CSV size: {get_max_upload_file_size_mb(rules):.1f} MB | "
            f"Stored CSV files: latest {get_max_stored_uploads(rules)}"
        )
        if "upload_id" in st.session_state:
            st.markdown("### Current Upload")
            st.write(f"Upload ID: `{st.session_state.get('upload_id')}`")
            st.write(f"File: `{st.session_state.get('uploaded_filename', '')}`")
            if st.session_state.get("active_upload_loaded_from") == "latest_upload_on_reload":
                st.caption("Automatically restored from latest saved upload after page reload.")
            elif st.session_state.get("active_upload_loaded_from") == "selected_existing_upload":
                st.caption("Loaded from saved upload history.")


def render_database_error(db_error: Exception | None) -> None:
    st.error("The dashboard needs MySQL before uploads and audit logging can run.")
    if db_error is not None:
        st.info(get_db_error_help(db_error))
    st.markdown(
        """
        #### Mac MySQL bootstrap
        ```bash
        brew install mysql
        brew services start mysql
        mysql -u root
        ```

        Inside MySQL:
        ```sql
        CREATE DATABASE lead_quality_dashboard;
        ```

        Then copy `.env.example` to `.env`, update credentials if needed, and restart Streamlit.
        """
    )


def render_executive_summary(rules: dict[str, Any]) -> None:
    st.markdown("## Account Manager Summary")
    validation_result = get_validation_result()
    outputs = get_outputs()

    if validation_result is None or outputs is None:
        st.info("Upload `leads_dataset.csv` in the Data Intake & Quality Gate tab to generate the account manager summary.")
        render_empty_state_steps()
        return

    if not outputs.get("usable"):
        st.warning(
            f"The upload has only {outputs.get('analysis_row_count', 0)} analysis-eligible rows. "
            f"At least {rules.get('minimum_valid_rows_for_dashboard', 10)} are required for dashboard generation."
        )
        render_validation_snapshot(validation_result)
        return

    overall = outputs["overall_metrics"]
    recs = outputs.get("recommendations_df", pd.DataFrame())
    source_available = outputs.get("source_available", False)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total leads analyzed", f"{overall['total_leads']:,}")
    col2.metric("Accepted leads", f"{overall['accepted_leads']:,}")
    col3.metric("Acceptance rate", percent(overall["acceptance_rate"]))
    col4.metric("Derived valid phone rate", percent(overall["valid_phone_rate"]))

    if source_available and not recs.empty:
        best_source = recs.sort_values(["quality_score", "acceptance_rate", "lead_count"], ascending=[False, False, False]).iloc[0]
        risk_source = recs.sort_values(["quality_score", "acceptance_rate"], ascending=[True, True]).iloc[0]
        col5, col6 = st.columns(2)
        col5.metric("Best source", f"{best_source['source']}", f"Score {best_source['quality_score']:.1f}")
        col6.metric("Highest risk source", f"{risk_source['source']}", f"{risk_source['decision']}")
        render_decision_count_cards(recs)
        st.markdown(build_account_manager_summary(validation_result, outputs))
    else:
        st.warning(
            "Source-level recommendations are unavailable because the uploaded CSV does not contain a clear source column. "
            "Please select a source-like column in the upload screen."
        )
        st.markdown(build_account_manager_summary(validation_result, outputs))

    if validation_result.summary.get("invalid_rows", 0) > 0:
        st.warning(
            f"{validation_result.summary['invalid_rows']:,} row(s) contain field-level validation errors. "
            "Rows with fatal aggregation errors were excluded; phone and pincode errors remain visible as quality signals where possible."
        )


def render_upload_validation(engine: Engine, rules: dict[str, Any]) -> None:
    st.markdown("## Data Intake & Quality Gate")
    st.write(
        "Upload a new lead CSV or reload a previously uploaded dataset. Previously uploaded files are stored locally "
        "and can be selected again after a page refresh."
    )

    render_existing_upload_selector(engine, rules)
    st.divider()

    st.markdown("### Upload a new CSV")
    max_upload_mb = get_max_upload_file_size_mb(rules)
    max_upload_bytes = get_max_upload_bytes(rules)
    st.caption(
        f"Upload limit: {max_upload_mb:.1f} MB. "
        "Change `max_upload_file_size_mb` in `config/quality_rules.yml` and restart Streamlit to adjust it."
    )
    # Streamlit's drop-zone text is driven by the widget/global upload limit, not by our manual validation.
    # Setting max_upload_size here keeps the visible UI aligned with config/quality_rules.yml.
    # Streamlit expects a positive integer number of MB for the widget limit; the app-level byte check below
    # remains the source of truth for exact limits if a fractional value is ever configured.
    widget_upload_limit_mb = max(1, int(math.ceil(max_upload_mb)))
    uploaded_file = st.file_uploader(
        "Upload leads_dataset.csv",
        type=["csv"],
        help=f"CSV files up to {max_upload_mb:.1f} MB are accepted. Larger files are rejected before validation.",
        max_upload_size=widget_upload_limit_mb,
    )

    if uploaded_file is None:
        render_upload_instructions(rules)
        if get_validation_result() is not None:
            st.divider()
            st.markdown("### Active analysis dataset")
            render_active_upload_badge()
            render_validation_snapshot(get_validation_result())
        return

    file_bytes = uploaded_file.getvalue()
    file_size = len(file_bytes)
    st.caption(f"Selected file size: {format_bytes(file_size)}")
    if file_size > max_upload_bytes:
        logger.warning("upload rejected because file exceeded configured size limit")
        log_app_event(
            engine,
            "upload_rejected_file_too_large",
            "CSV upload rejected because file exceeded configured size limit.",
            {
                "filename": uploaded_file.name,
                "file_size_bytes": file_size,
                "max_size_bytes": max_upload_bytes,
                "max_size_mb": max_upload_mb,
            },
        )
        st.error(
            f"This CSV is {format_bytes(file_size)}, which is larger than the configured "
            f"limit of {max_upload_mb:.1f} MB. Reduce the file size or change "
            "`max_upload_file_size_mb` in `config/quality_rules.yml` and restart Streamlit."
        )
        return

    header_columns = extract_csv_header(file_bytes)

    try:
        raw_df = read_csv_bytes(file_bytes)
    except Exception as exc:
        logger.exception("upload failed")
        log_app_event(engine, "upload_failed", "CSV could not be read by pandas.", {"filename": uploaded_file.name})
        st.error(f"The CSV could not be read: {exc}")
        return

    prepared_df, _ = prepare_dataframe(raw_df)
    source_detection = detect_source_column(raw_df)

    render_uploaded_columns(header_columns, raw_df, prepared_df)
    selected_source_column = render_source_column_picker(
        prepared_df,
        source_detection,
        key="new_upload_source_column",
    )

    st.caption(f"File hash preview: `{file_hash_from_bytes(file_bytes)[:16]}...`")

    if st.button("Validate CSV and build dashboard", type="primary", use_container_width=True):
        process_upload(engine, rules, uploaded_file.name, file_bytes, raw_df, selected_source_column)

    validation_result = get_validation_result()
    if validation_result is not None:
        st.divider()
        render_active_upload_badge()
        render_validation_snapshot(validation_result)



def render_existing_upload_selector(engine: Engine, rules: dict[str, Any]) -> None:
    """Let the user load a previously uploaded CSV/sheet without re-uploading it."""
    st.markdown("### Use an already uploaded sheet")
    max_stored_uploads = get_max_stored_uploads(rules)
    st.caption(
        f"Saved uploads are read from MySQL and `data/uploads/`. The server keeps the latest "
        f"{max_stored_uploads} uploaded CSV file(s) for re-analysis. Older local CSV files are removed automatically."
    )
    try:
        history = get_recent_uploads_for_selection(engine, limit=max_stored_uploads)
    except Exception as exc:
        logger.exception("failed to load upload selector history")
        st.warning(f"Could not load previously uploaded files from MySQL: {exc}")
        return

    if history.empty:
        st.info("No previously uploaded CSVs are available yet. Upload a file below to start.")
        return

    records = history.to_dict("records")
    upload_ids = [int(record["id"]) for record in records]
    record_by_id = {int(record["id"]): record for record in records}

    options: list[str | int] = ["__CHOOSE_UPLOAD__"] + upload_ids
    current_upload_id = st.session_state.get("upload_id")
    default_index = options.index(current_upload_id) if current_upload_id in options else 0

    selected_upload_id = st.selectbox(
        "Select a previously uploaded dataset for analysis",
        options=options,
        index=default_index,
        format_func=lambda value: "Choose a saved upload..." if value == "__CHOOSE_UPLOAD__" else format_upload_option(record_by_id[int(value)]),
        help="This reloads a CSV already saved in data/uploads/ and rebuilds the dashboard from that file.",
        key="existing_upload_selector",
    )

    if selected_upload_id == "__CHOOSE_UPLOAD__":
        render_active_upload_badge()
        return

    record = get_upload_record(engine, int(selected_upload_id)) or record_by_id[int(selected_upload_id)]
    stored_filename = clean_optional_text(record.get("stored_filename"))
    if not stored_filename:
        st.warning("This upload record does not have a stored file name. Please upload the CSV again.")
        return

    stored_path = UPLOAD_DIR / stored_filename
    if not stored_path.exists():
        st.warning(
            f"Upload #{selected_upload_id} exists in MySQL, but the stored CSV file was not found at "
            f"`{stored_path}`. Re-upload the CSV if this project folder was moved or cleaned."
        )
        return

    try:
        file_bytes = stored_path.read_bytes()
        raw_df = read_csv_bytes(file_bytes)
    except Exception as exc:
        logger.exception("failed to read stored upload")
        st.error(f"Could not read the stored CSV for upload #{selected_upload_id}: {exc}")
        return

    stored_source_column = clean_optional_text(record.get("selected_source_column"))
    prepared_df, _ = prepare_dataframe(raw_df)
    source_detection = detect_source_column(raw_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Selected upload ID", f"{selected_upload_id}")
    col2.metric("Rows in saved CSV", f"{raw_df.shape[0]:,}")
    col3.metric("Saved source column", stored_source_column or "Not selected")

    with st.expander("Review saved upload columns", expanded=False):
        render_uploaded_columns(extract_csv_header(file_bytes), raw_df, prepared_df)

    selected_source_column = render_source_column_picker(
        prepared_df,
        source_detection,
        key=f"existing_upload_{selected_upload_id}_source_column",
        stored_source_column=stored_source_column,
    )

    if st.button("Load selected upload for analysis", type="secondary", use_container_width=True):
        process_existing_upload(engine, rules, record, file_bytes, raw_df, selected_source_column)


def render_source_column_picker(
    prepared_df: pd.DataFrame,
    source_detection: dict[str, Any],
    *,
    key: str,
    stored_source_column: str | None = None,
) -> str | None:
    """Render a source selector and return the selected normalized source column, if any."""
    render_source_selector_help(source_detection)
    source_options = ["__NO_SOURCE__"] + list(prepared_df.columns)
    saved_source = clean_optional_text(stored_source_column)
    if saved_source and saved_source in source_options:
        default_source = saved_source
    else:
        default_source = default_source_option(source_detection, source_options)
    if default_source not in source_options:
        default_source = "__NO_SOURCE__"

    selected_option = st.selectbox(
        "Treat this column as source for source-level scale/pause recommendations",
        options=source_options,
        index=source_options.index(default_source),
        format_func=lambda value: "No source column selected" if value == "__NO_SOURCE__" else value,
        help=(
            "Use a real source/channel/vendor/publisher field. Do not select a customer name field unless it is a "
            "duplicated lead_name column that actually contains source labels."
        ),
        key=key,
    )
    return None if selected_option == "__NO_SOURCE__" else selected_option


def process_existing_upload(
    engine: Engine,
    rules: dict[str, Any],
    record: dict[str, Any],
    file_bytes: bytes,
    raw_df: pd.DataFrame,
    selected_source_column: str | None,
) -> None:
    """Re-validate and load an already stored upload without creating a new upload row."""
    upload_id = int(record["id"])
    safe_filename = sanitize_filename(clean_optional_text(record.get("filename")) or "stored_upload.csv")
    stored_filename = clean_optional_text(record.get("stored_filename")) or ""
    stored_path = UPLOAD_DIR / stored_filename
    digest = file_hash_from_bytes(file_bytes)

    try:
        logger.info("validation started for existing upload: %s", upload_id)
        log_app_event(
            engine,
            "existing_upload_selected",
            "Existing upload selected for analysis.",
            {"upload_id": upload_id, "filename": safe_filename},
        )
        validation_result = validate_dataframe(raw_df, selected_source_column=selected_source_column, rules=rules)
        log_source_detection_event(engine, upload_id, validation_result)

        report_path, processed_path = write_analysis_artifacts(upload_id, digest, validation_result)

        clear_validation_errors(engine, upload_id)
        save_validation_errors(engine, upload_id, validation_result.errors_df)
        update_upload_record(
            engine,
            upload_id,
            file_hash=digest,
            row_count=validation_result.summary["total_rows"],
            validation_status=validation_result.summary["validation_status"],
            invalid_row_count=validation_result.summary["invalid_rows"],
            selected_source_column=validation_result.selected_source_column,
        )

        log_validation_completion_event(engine, upload_id, validation_result)
        outputs = build_dashboard_outputs(validation_result, rules)
        if outputs.get("usable"):
            logger.info("dashboard generated")
            log_app_event(engine, "dashboard_generated", "Dashboard metrics generated from existing upload.", {"upload_id": upload_id})

        save_or_clear_snapshots(engine, upload_id, outputs)
        set_active_upload_session(
            upload_id=upload_id,
            filename=safe_filename,
            stored_path=stored_path,
            validation_result=validation_result,
            outputs=outputs,
            report_path=report_path,
            processed_path=processed_path,
            restored_from="selected_existing_upload",
        )
        st.session_state["persistence_notice"] = f"Loaded saved upload #{upload_id} ({safe_filename}) for analysis."
        st.session_state["latest_upload_hydration_attempted"] = True
        st.rerun()
    except SQLAlchemyError as exc:
        logger.exception("upload failed")
        update_upload_record(engine, upload_id, validation_status="FAILED")
        log_app_event(engine, "upload_failed", "Database operation failed while loading existing upload.", {"upload_id": upload_id})
        st.error(f"Existing upload could not be saved to MySQL: {exc}")
    except Exception as exc:
        logger.exception("unexpected exception")
        try:
            update_upload_record(engine, upload_id, validation_status="FAILED")
        except Exception:
            logger.exception("failed to mark existing upload as failed")
        log_app_event(engine, "unexpected_exception", "Unexpected exception while loading existing upload.", {"upload_id": upload_id})
        st.error(f"Unexpected error while loading the existing upload: {exc}")


def hydrate_latest_upload_if_needed(engine: Engine, rules: dict[str, Any]) -> None:
    """Restore the latest persisted upload after browser reload or Streamlit rerun."""
    if get_validation_result() is not None or st.session_state.get("latest_upload_hydration_attempted"):
        return
    st.session_state["latest_upload_hydration_attempted"] = True

    try:
        record = get_latest_upload_record(engine)
        if not record:
            return
        stored_filename = clean_optional_text(record.get("stored_filename"))
        if not stored_filename:
            return
        stored_path = UPLOAD_DIR / stored_filename
        if not stored_path.exists():
            logger.warning("latest stored upload file missing: %s", stored_path)
            st.session_state["persistence_warning"] = (
                "A previous upload exists in MySQL, but its local CSV was not found in data/uploads/. "
                "Use Upload History & Audit to confirm the stored file."
            )
            return

        file_bytes = stored_path.read_bytes()
        raw_df = read_csv_bytes(file_bytes)
        selected_source_column = clean_optional_text(record.get("selected_source_column"))
        validation_result = validate_dataframe(raw_df, selected_source_column=selected_source_column, rules=rules)
        outputs = build_dashboard_outputs(validation_result, rules)
        digest = file_hash_from_bytes(file_bytes)
        report_path = validation_artifact_path("validation_report", int(record["id"]), digest)
        processed_path = validation_artifact_path("processed", int(record["id"]), digest)
        write_analysis_artifacts(int(record["id"]), digest, validation_result)
        set_active_upload_session(
            upload_id=int(record["id"]),
            filename=clean_optional_text(record.get("filename")) or stored_filename,
            stored_path=stored_path,
            validation_result=validation_result,
            outputs=outputs,
            report_path=report_path,
            processed_path=processed_path,
            restored_from="latest_upload_on_reload",
        )
        st.session_state["persistence_notice"] = (
            f"Loaded the most recent saved upload #{record.get('id')} "
            f"({record.get('filename', stored_filename)}) for analysis."
        )
        log_app_event(
            engine,
            "upload_restored",
            "Most recent upload restored into the Streamlit session after page reload.",
            {"upload_id": record.get("id"), "filename": record.get("filename")},
        )
        logger.info("restored latest upload into session: %s", record["id"])
    except Exception as exc:
        logger.exception("failed to restore latest upload")
        st.session_state["persistence_warning"] = (
            "A previous upload exists in MySQL, but the app could not reload its stored CSV. "
            "Open Upload History & Audit to confirm the stored file name."
        )
        log_app_event(engine, "upload_restore_failed", "Failed to restore most recent upload after page reload.", {"error": str(exc)[:500]})


def write_analysis_artifacts(upload_id: int, digest: str, validation_result: ValidationResult) -> tuple[Path, Path]:
    """Write validation report and processed analysis CSV for a processed upload."""
    report_path = validation_artifact_path("validation_report", upload_id, digest)
    validation_result.errors_df.to_csv(report_path, index=False)

    processed_path = validation_artifact_path("processed", upload_id, digest)
    processed_export = validation_result.analysis_df.copy()
    if "normalized_phone_number" in processed_export.columns:
        processed_export = processed_export.drop(columns=["normalized_phone_number"])
    processed_export.to_csv(processed_path, index=False)
    return report_path, processed_path


def validation_artifact_path(kind: str, upload_id: int, digest: str) -> Path:
    """Return the conventional local artifact path for a validation report or processed CSV."""
    if kind == "validation_report":
        return VALIDATION_REPORT_DIR / f"validation_report_upload_{upload_id}_{digest[:12]}.csv"
    if kind == "processed":
        return PROCESSED_DIR / f"processed_upload_{upload_id}_{digest[:12]}.csv"
    raise ValueError(f"Unsupported artifact kind: {kind}")


def log_source_detection_event(engine: Engine, upload_id: int, validation_result: ValidationResult) -> None:
    if validation_result.selected_source_column:
        logger.info("source column detected: %s", validation_result.selected_source_column)
        log_app_event(
            engine,
            "source_column_detected",
            "Source column selected for recommendation rollups.",
            {"upload_id": upload_id, "source_column": validation_result.selected_source_column},
        )
    else:
        logger.info("source column missing")
        log_app_event(
            engine,
            "source_column_missing",
            "No source column selected; source-level recommendations disabled.",
            {"upload_id": upload_id},
        )


def log_validation_completion_event(engine: Engine, upload_id: int, validation_result: ValidationResult) -> None:
    if validation_result.summary["validation_status"] == "FAILED":
        logger.info("validation failed")
        log_app_event(
            engine,
            "validation_failed",
            "Validation completed but not enough usable rows were available for dashboard generation.",
            {"upload_id": upload_id, "summary": validation_result.summary},
        )
    else:
        logger.info("validation passed")
        log_app_event(
            engine,
            "validation_passed",
            "Validation completed with enough usable rows for dashboard generation.",
            {"upload_id": upload_id, "summary": validation_result.summary},
        )


def save_or_clear_snapshots(engine: Engine, upload_id: int, outputs: dict[str, Any]) -> None:
    recommendations_df = outputs.get("recommendations_df", pd.DataFrame())
    if outputs.get("source_available") and not recommendations_df.empty:
        saved_count = save_recommendation_snapshots(engine, upload_id, recommendations_df)
        logger.info("recommendation snapshot saved")
        log_app_event(
            engine,
            "recommendation_snapshot_saved",
            "Source recommendation snapshot saved.",
            {"upload_id": upload_id, "source_count": saved_count},
        )
    else:
        clear_recommendation_snapshots(engine, upload_id)


def set_active_upload_session(
    *,
    upload_id: int,
    filename: str,
    stored_path: Path,
    validation_result: ValidationResult,
    outputs: dict[str, Any],
    report_path: Path,
    processed_path: Path,
    restored_from: str,
) -> None:
    """Set the Streamlit session state used by all dashboard tabs."""
    st.session_state["validation_result"] = validation_result
    st.session_state["dashboard_outputs"] = outputs
    st.session_state["upload_id"] = upload_id
    st.session_state["uploaded_filename"] = filename
    st.session_state["stored_file_path"] = str(stored_path)
    st.session_state["validation_report_path"] = str(report_path)
    st.session_state["processed_file_path"] = str(processed_path)
    st.session_state["active_upload_loaded_from"] = restored_from


def render_active_upload_badge() -> None:
    upload_id = st.session_state.get("upload_id")
    filename = st.session_state.get("uploaded_filename")
    loaded_from = st.session_state.get("active_upload_loaded_from")
    if not upload_id:
        return
    source_text = {
        "new_upload": "new upload",
        "selected_existing_upload": "selected existing upload",
        "latest_upload_on_reload": "latest saved upload after reload",
    }.get(loaded_from, "active upload")
    st.info(f"Active dataset: upload #{upload_id} · `{filename}` · loaded from {source_text}.")


def render_persistence_notice() -> None:
    notice = st.session_state.get("persistence_notice")
    warning = st.session_state.get("persistence_warning")
    if notice:
        st.info(notice)
    if warning:
        st.warning(warning)


def clean_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text_value = str(value).strip()
    if text_value.lower() in {"none", "nan", "null", "__no_source__"}:
        return None
    return text_value if text_value else None


def format_upload_option(record: dict[str, Any]) -> str:
    upload_id = clean_optional_text(record.get("id")) or "?"
    uploaded_at = record.get("uploaded_at")
    if hasattr(uploaded_at, "strftime"):
        uploaded_at_text = uploaded_at.strftime("%Y-%m-%d %H:%M")
    else:
        uploaded_at_text = clean_optional_text(uploaded_at) or "unknown time"
    filename = clean_optional_text(record.get("filename")) or "unknown file"
    row_count = clean_optional_text(record.get("row_count")) or "0"
    status = clean_optional_text(record.get("validation_status")) or "unknown"
    source = clean_optional_text(record.get("selected_source_column")) or "not selected"
    return f"#{upload_id} · {uploaded_at_text} · {filename} · {row_count} rows · {status} · source: {source}"


def get_max_upload_file_size_mb(rules: dict[str, Any]) -> float:
    """Return configured upload limit in MB; default to 1 MB for production safety."""
    try:
        value = float(rules.get("max_upload_file_size_mb", 1))
    except (TypeError, ValueError):
        value = 1.0
    return max(value, 0.1)


def get_max_upload_bytes(rules: dict[str, Any]) -> int:
    """Return configured upload limit in bytes."""
    return int(get_max_upload_file_size_mb(rules) * 1024 * 1024)


def get_max_stored_uploads(rules: dict[str, Any]) -> int:
    """Return how many uploaded CSV files should remain on disk for re-analysis."""
    try:
        value = int(rules.get("max_stored_uploads", 5))
    except (TypeError, ValueError):
        value = 5
    return max(value, 1)


def format_bytes(size_bytes: int) -> str:
    """Format a byte count for UI messages."""
    if size_bytes < 1024:
        return f"{size_bytes} bytes"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def cleanup_stored_upload_files(engine: Engine, rules: dict[str, Any], *, protect_upload_id: int | None = None) -> None:
    """Keep only the configured number of most recent uploaded CSV files on disk.

    The MySQL audit row is preserved, but `stored_filename` is cleared for records whose local CSV
    was removed. This keeps audit history intact while preventing the server from accumulating files.
    """
    max_stored_uploads = get_max_stored_uploads(rules)
    try:
        retention_df = get_stored_upload_records_for_retention(engine, limit=500)
    except Exception:
        logger.exception("failed to load upload retention records")
        return

    if retention_df.empty or len(retention_df) <= max_stored_uploads:
        return

    removed_records: list[dict[str, Any]] = []
    old_records = retention_df.iloc[max_stored_uploads:].to_dict("records")
    for record in old_records:
        upload_id = as_int(record.get("id"))
        if protect_upload_id is not None and upload_id == protect_upload_id:
            continue

        stored_filename = clean_optional_text(record.get("stored_filename"))
        removed_files: list[str] = []
        if stored_filename:
            upload_path = UPLOAD_DIR / stored_filename
            if safe_unlink(upload_path):
                removed_files.append(str(upload_path))

        for artifact_path in PROCESSED_DIR.glob(f"processed_upload_{upload_id}_*.csv"):
            if safe_unlink(artifact_path):
                removed_files.append(str(artifact_path))
        for artifact_path in VALIDATION_REPORT_DIR.glob(f"validation_report_upload_{upload_id}_*.csv"):
            if safe_unlink(artifact_path):
                removed_files.append(str(artifact_path))

        try:
            update_upload_record(engine, upload_id, stored_filename=None)
        except Exception:
            logger.exception("failed to clear stored filename during upload retention cleanup")

        if removed_files:
            removed_records.append({"upload_id": upload_id, "removed_files": removed_files})

    if removed_records:
        logger.info("upload retention cleanup removed old local CSV/artifact files")
        log_app_event(
            engine,
            "upload_retention_cleanup",
            "Old uploaded CSV files were removed after exceeding the configured retention count.",
            {"max_stored_uploads": max_stored_uploads, "removed_uploads": [r["upload_id"] for r in removed_records]},
        )


def safe_unlink(path: Path) -> bool:
    """Delete a file if it exists and return whether it was removed."""
    try:
        if path.exists() and path.is_file():
            path.unlink()
            return True
    except Exception:
        logger.exception("failed to delete retained upload artifact: %s", path)
    return False

def process_upload(
    engine: Engine,
    rules: dict[str, Any],
    original_filename: str,
    file_bytes: bytes,
    raw_df: pd.DataFrame,
    selected_source_column: str | None,
) -> None:
    """Persist upload, run validation, save reports, compute metrics, and persist snapshots."""
    upload_id: int | None = None
    safe_filename = sanitize_filename(original_filename)
    digest = file_hash_from_bytes(file_bytes)
    timestamp = datetime.now()
    stored_filename = f"{timestamp.strftime('%Y%m%d_%H%M%S')}_{digest[:12]}_{safe_filename}"
    stored_path = UPLOAD_DIR / stored_filename

    try:
        stored_path.write_bytes(file_bytes)
        logger.info("CSV uploaded: %s", safe_filename)
        upload_id = create_upload_record(
            engine,
            filename=safe_filename,
            stored_filename=stored_filename,
            file_hash=digest,
            uploaded_at=timestamp,
            row_count=int(raw_df.shape[0]),
            validation_status="VALIDATING",
            invalid_row_count=0,
            selected_source_column=selected_source_column,
        )
        log_app_event(
            engine,
            "csv_uploaded",
            "CSV uploaded and stored locally.",
            {"upload_id": upload_id, "filename": safe_filename, "row_count": int(raw_df.shape[0])},
        )

        logger.info("validation started")
        log_app_event(engine, "validation_started", "Validation started.", {"upload_id": upload_id})
        validation_result = validate_dataframe(raw_df, selected_source_column=selected_source_column, rules=rules)

        if validation_result.selected_source_column:
            logger.info("source column detected: %s", validation_result.selected_source_column)
            log_app_event(
                engine,
                "source_column_detected",
                "Source column selected for recommendation rollups.",
                {"upload_id": upload_id, "source_column": validation_result.selected_source_column},
            )
        else:
            logger.info("source column missing")
            log_app_event(
                engine,
                "source_column_missing",
                "No source column selected; source-level recommendations disabled.",
                {"upload_id": upload_id},
            )

        report_filename = f"validation_report_upload_{upload_id}_{digest[:12]}.csv"
        report_path = VALIDATION_REPORT_DIR / report_filename
        validation_result.errors_df.to_csv(report_path, index=False)

        processed_filename = f"processed_upload_{upload_id}_{digest[:12]}.csv"
        processed_path = PROCESSED_DIR / processed_filename
        processed_export = validation_result.analysis_df.copy()
        if "normalized_phone_number" in processed_export.columns:
            processed_export = processed_export.drop(columns=["normalized_phone_number"])
        processed_export.to_csv(processed_path, index=False)

        save_validation_errors(engine, upload_id, validation_result.errors_df)
        update_upload_record(
            engine,
            upload_id,
            row_count=validation_result.summary["total_rows"],
            validation_status=validation_result.summary["validation_status"],
            invalid_row_count=validation_result.summary["invalid_rows"],
            selected_source_column=validation_result.selected_source_column,
        )

        if validation_result.summary["validation_status"] == "FAILED":
            logger.info("validation failed")
            log_app_event(
                engine,
                "validation_failed",
                "Validation completed but not enough usable rows were available for dashboard generation.",
                {"upload_id": upload_id, "summary": validation_result.summary},
            )
        else:
            logger.info("validation passed")
            log_app_event(
                engine,
                "validation_passed",
                "Validation completed with enough usable rows for dashboard generation.",
                {"upload_id": upload_id, "summary": validation_result.summary},
            )

        outputs = build_dashboard_outputs(validation_result, rules)
        if outputs.get("usable"):
            logger.info("dashboard generated")
            log_app_event(engine, "dashboard_generated", "Dashboard metrics generated.", {"upload_id": upload_id})

        recommendations_df = outputs.get("recommendations_df", pd.DataFrame())
        if outputs.get("source_available") and not recommendations_df.empty:
            saved_count = save_recommendation_snapshots(engine, upload_id, recommendations_df)
            logger.info("recommendation snapshot saved")
            log_app_event(
                engine,
                "recommendation_snapshot_saved",
                "Source recommendation snapshot saved.",
                {"upload_id": upload_id, "source_count": saved_count},
            )

        st.session_state["validation_result"] = validation_result
        st.session_state["dashboard_outputs"] = outputs
        st.session_state["upload_id"] = upload_id
        st.session_state["uploaded_filename"] = safe_filename
        st.session_state["stored_file_path"] = str(stored_path)
        st.session_state["validation_report_path"] = str(report_path)
        st.session_state["processed_file_path"] = str(processed_path)
        st.session_state["active_upload_loaded_from"] = "new_upload"
        st.session_state["latest_upload_hydration_attempted"] = True
        st.session_state["persistence_notice"] = (
            f"Loaded new upload #{upload_id} ({safe_filename}) for analysis. "
            "Executive Summary has been refreshed."
        )

        cleanup_stored_upload_files(engine, rules, protect_upload_id=upload_id)
        st.rerun()

    except SQLAlchemyError as exc:
        logger.exception("upload failed")
        if upload_id:
            update_upload_record(engine, upload_id, validation_status="FAILED")
        log_app_event(engine, "upload_failed", "Database operation failed during upload processing.", {"filename": safe_filename})
        st.error(f"Upload processing could not be saved to MySQL: {exc}")
    except Exception as exc:
        logger.exception("unexpected exception")
        if upload_id:
            try:
                update_upload_record(engine, upload_id, validation_status="FAILED")
            except Exception:
                logger.exception("failed to mark upload as failed")
        log_app_event(engine, "unexpected_exception", "Unexpected exception during upload processing.", {"filename": safe_filename})
        st.error(f"Unexpected error while processing the upload: {exc}")


def build_dashboard_outputs(validation_result: ValidationResult, rules: dict[str, Any]) -> dict[str, Any]:
    analysis_df = validation_result.analysis_df.copy()
    minimum_rows = int(rules.get("minimum_valid_rows_for_dashboard", 10))
    if analysis_df.empty or len(analysis_df) < minimum_rows:
        return {
            "usable": False,
            "analysis_row_count": int(len(analysis_df)),
            "minimum_rows": minimum_rows,
            "source_available": False,
        }

    overall_metrics = compute_overall_metrics(analysis_df)
    source_metrics = compute_source_metrics(analysis_df) if validation_result.selected_source_column else pd.DataFrame()
    source_available = validation_result.selected_source_column is not None and not source_metrics.empty
    recommendations_df = (
        apply_recommendations(source_metrics, overall_metrics, rules, validation_result.source_info)
        if source_available
        else pd.DataFrame()
    )

    state_metrics = compute_state_metrics(analysis_df)
    pincode_metrics = compute_pincode_metrics(analysis_df)
    source_state_metrics = compute_source_state_metrics(analysis_df) if source_available else pd.DataFrame()
    time_metrics, time_grouping = compute_time_metrics(analysis_df)
    completion_patterns = compute_completion_patterns(analysis_df, rules, source_available)

    return {
        "usable": True,
        "analysis_row_count": int(len(analysis_df)),
        "overall_metrics": overall_metrics,
        "source_metrics_df": source_metrics,
        "recommendations_df": recommendations_df,
        "source_available": source_available,
        "state_metrics_df": state_metrics,
        "pincode_metrics_df": pincode_metrics,
        "source_state_metrics_df": source_state_metrics,
        "time_metrics_df": time_metrics,
        "time_grouping": time_grouping,
        "completion_patterns_df": completion_patterns,
    }


def render_source_decision_console() -> None:
    st.markdown("## Which sources should we scale?")
    validation_result = get_validation_result()
    outputs = get_outputs()
    if validation_result is None or outputs is None:
        st.info("Upload and validate a CSV before reviewing source decisions.")
        return
    if not outputs.get("usable"):
        st.warning("The dashboard does not have enough analysis-eligible rows for source decisions.")
        return
    if not outputs.get("source_available"):
        st.warning("Source-level scale/pause recommendations require a source column.")
        st.caption("Return to the upload screen and select a source-like field if one exists in the CSV.")
        return

    recs = outputs["recommendations_df"]
    render_decision_count_cards(recs)

    st.markdown("### Source decision table")
    display_cols = [
        "source",
        "decision",
        "confidence",
        "lead_count",
        "accepted_count",
        "acceptance_rate",
        "valid_phone_rate",
        "median_completion_time",
        "rejection_rate",
        "top_state",
        "top_pincode",
        "quality_score",
        "risk_flags",
        "decision_reason",
    ]
    st.dataframe(format_rates_for_display(recs[display_cols]), use_container_width=True, hide_index=True)

    st.download_button(
        "Download source recommendations CSV",
        data=recs.drop(columns=[col for col in ["normalized_phone_number"] if col in recs.columns]).to_csv(index=False),
        file_name="source_recommendations.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_source_opportunity_matrix() -> None:
    st.markdown("## Source Opportunity Matrix")
    outputs = get_outputs()
    if outputs is None or not outputs.get("usable"):
        st.info("Upload and validate a CSV to view the opportunity matrix.")
        return
    if not outputs.get("source_available"):
        st.warning("The Source Opportunity Matrix requires a source column.")
        st.write("Select a source-like column in the upload screen to unlock source-level scale, optimize, watchlist, and pause views.")
        return

    recs = outputs["recommendations_df"].copy()
    if recs.empty:
        st.warning("No source-level records are available for the matrix.")
        return

    recs["valid_phone_rate_pct"] = recs["valid_phone_rate"] * 100
    fig = px.scatter(
        recs,
        x="lead_count",
        y="acceptance_rate",
        size="valid_phone_rate_pct",
        color="decision",
        hover_name="source",
        hover_data={
            "source": True,
            "lead_count": True,
            "acceptance_rate": ":.1%",
            "valid_phone_rate": ":.1%",
            "quality_score": ":.1f",
            "confidence": True,
            "risk_flags": True,
            "decision_reason": True,
            "valid_phone_rate_pct": False,
        },
        size_max=55,
        title="Lead volume vs carrier acceptance, sized by valid phone rate",
    )
    fig.update_layout(xaxis_title="Lead count", yaxis_title="Carrier acceptance rate", yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)


def render_geography_insights() -> None:
    st.markdown("## State-Level Quality View")
    outputs = get_outputs()
    if outputs is None or not outputs.get("usable"):
        st.info("Upload and validate a CSV to view geography insights.")
        return

    state_metrics = outputs.get("state_metrics_df", pd.DataFrame())
    pincode_metrics = outputs.get("pincode_metrics_df", pd.DataFrame())
    source_state_metrics = outputs.get("source_state_metrics_df", pd.DataFrame())

    if state_metrics.empty:
        st.warning("No state-level data is available after validation.")
        return

    st.markdown("### Which states produce the strongest carrier acceptance?")
    state_acceptance = state_metrics.sort_values(["acceptance_rate", "lead_count"], ascending=[False, False]).head(15)
    fig_state_acceptance = px.bar(
        state_acceptance,
        x="state",
        y="acceptance_rate",
        hover_data={"lead_count": True, "valid_phone_rate": ":.1%", "acceptance_rate": ":.1%"},
    )
    fig_state_acceptance.update_layout(yaxis_tickformat=".0%", xaxis_title="State", yaxis_title="Acceptance rate")
    st.plotly_chart(fig_state_acceptance, use_container_width=True)
    st.dataframe(format_rates_for_display(state_acceptance), use_container_width=True, hide_index=True)

    st.markdown("### Where are we losing lead quality?")
    waste_table = state_metrics.sort_values(["rejection_rate", "lead_count"], ascending=[False, False])
    st.dataframe(
        format_rates_for_display(waste_table[["state", "lead_count", "acceptance_rate", "valid_phone_rate", "rejection_rate"]]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Pincode-level quality pockets")
    if pincode_metrics.empty:
        st.info("No valid 6-digit pincode records are available for pincode-level analysis.")
    else:
        st.dataframe(format_rates_for_display(pincode_metrics.head(25)), use_container_width=True, hide_index=True)

    st.markdown("### Best source + state combinations")
    if outputs.get("source_available") and not source_state_metrics.empty:
        best_combos = source_state_metrics.sort_values(["acceptance_rate", "valid_phone_rate", "lead_count"], ascending=[False, False, False]).head(25)
        st.dataframe(format_rates_for_display(best_combos), use_container_width=True, hide_index=True)
    else:
        st.info("Source + state combinations require a selected source column.")


def render_time_completion_behavior(rules: dict[str, Any]) -> None:
    st.markdown("## Time & Completion Behavior")
    outputs = get_outputs()
    validation_result = get_validation_result()
    if outputs is None or validation_result is None or not outputs.get("usable"):
        st.info("Upload and validate a CSV to view time and completion behavior.")
        return

    analysis_df = validation_result.analysis_df.copy()
    time_metrics = outputs.get("time_metrics_df", pd.DataFrame())
    time_grouping = outputs.get("time_grouping", "date")

    if time_metrics.empty:
        st.warning("No parseable timestamps are available for time-based analysis.")
    else:
        st.caption(f"Date grouping selected automatically: {time_grouping}.")
        fig_volume = px.bar(time_metrics, x="time_bucket", y="lead_count", title="Lead volume over time")
        fig_volume.update_layout(xaxis_title="Time bucket", yaxis_title="Lead count")
        st.plotly_chart(fig_volume, use_container_width=True)

        fig_acceptance = px.line(time_metrics, x="time_bucket", y="acceptance_rate", markers=True, title="Acceptance rate over time")
        fig_acceptance.update_layout(xaxis_title="Time bucket", yaxis_title="Acceptance rate", yaxis_tickformat=".0%")
        st.plotly_chart(fig_acceptance, use_container_width=True)

    st.markdown("### Form completion time distribution")
    fig_completion = px.histogram(
        analysis_df,
        x="form_completion_time_sec",
        nbins=30,
        title="Distribution of form completion time",
    )
    fig_completion.update_layout(xaxis_title="Completion time (seconds)", yaxis_title="Lead count")
    st.plotly_chart(fig_completion, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Median completion time by state")
        by_state = (
            analysis_df.groupby("state", dropna=False)["form_completion_time_sec"]
            .median()
            .reset_index()
            .rename(columns={"form_completion_time_sec": "median_completion_time"})
            .sort_values("median_completion_time", ascending=False)
            .head(20)
        )
        st.dataframe(by_state, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("### Median completion time by source")
        if outputs.get("source_available") and "source" in analysis_df.columns:
            by_source = (
                analysis_df.groupby("source", dropna=False)["form_completion_time_sec"]
                .median()
                .reset_index()
                .rename(columns={"form_completion_time_sec": "median_completion_time"})
                .sort_values("median_completion_time", ascending=False)
                .head(20)
            )
            st.dataframe(by_source, use_container_width=True, hide_index=True)
        else:
            st.info("Source-level completion behavior requires a selected source column.")

    st.markdown("### Suspicious completion time patterns")
    patterns = outputs.get("completion_patterns_df", pd.DataFrame())
    if patterns.empty:
        st.success(
            f"No segments crossed the configured fast (<{rules.get('suspicious_fast_completion_seconds', 5)} sec) "
            f"or slow (>{rules.get('slow_completion_seconds', 300)} sec) completion thresholds."
        )
    else:
        st.dataframe(format_rates_for_display(patterns), use_container_width=True, hide_index=True)


def render_upload_history_audit(engine: Engine) -> None:
    st.markdown("## Upload History & Audit")
    st.write("Recent persisted uploads and operational events from MySQL. Raw log files are intentionally not shown in the UI. Older local CSV files may show a blank stored filename after retention cleanup.")

    try:
        history = get_upload_history(engine, limit=50)
        events = get_recent_app_events(engine, limit=50)
    except Exception as exc:
        logger.exception("failed to load audit history")
        st.error(f"Could not load audit history from MySQL: {exc}")
        return

    st.markdown("### Upload history")
    if history.empty:
        st.info("No uploads have been saved yet.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)

    st.markdown("### Recent app events")
    if events.empty:
        st.info("No app events have been saved yet.")
    else:
        st.dataframe(events, use_container_width=True, hide_index=True)


def render_upload_instructions(rules: dict[str, Any]) -> None:
    st.markdown(
        """
        #### Expected CSV shape
        Required fields are `lead_id`, `lead_name`, `timestamp`, `form_completion_time_sec`, `state`,
        `pincode`, `phone_number`, and `carrier_acceptance_status`.

        Source is optional for validation but required for source-level recommendations. The app detects fields named
        `source`, `lead_source`, `traffic_source`, `campaign_source`, `partner_source`, `publisher`, `vendor`,
        `affiliate`, or `channel`. If no clear source exists, select a source-like column manually.
        """
    )
    st.caption(
        f"Current upload policy: CSV files up to {get_max_upload_file_size_mb(rules):.1f} MB are accepted; "
        f"the server keeps the latest {get_max_stored_uploads(rules)} uploaded CSV file(s) for saved re-analysis."
    )


def render_empty_state_steps() -> None:
    st.markdown(
        """
        <div class="callout">
            <b>Recommended flow:</b> start with CSV Upload & Validation, confirm the source field, review validation errors,
            then use the Source Decision Console for scale / optimize / watchlist / pause calls.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_uploaded_columns(header_columns: list[str], raw_df: pd.DataFrame, prepared_df: pd.DataFrame) -> None:
    st.markdown("### Uploaded columns")
    max_len = max(len(header_columns), len(raw_df.columns), len(prepared_df.columns))
    table = pd.DataFrame(
        {
            "position": list(range(1, max_len + 1)),
            "header_from_file": _pad(header_columns, max_len),
            "pandas_loaded_column": _pad([str(col) for col in raw_df.columns], max_len),
            "normalized_column_used_by_app": _pad(list(prepared_df.columns), max_len),
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
    duplicates = sorted({col for col in header_columns if header_columns.count(col) > 1 and col})
    if duplicates:
        st.warning(
            "Duplicate header names detected: " + ", ".join(f"`{col}`" for col in duplicates) +
            ". Pandas may load later copies with suffixes such as `.1`."
        )


def render_source_selector_help(source_detection: dict[str, Any]) -> None:
    status = source_detection.get("status")
    if status == "detected":
        st.success(source_detection.get("message"))
    elif status == "candidate_requires_confirmation":
        st.warning(source_detection.get("message"))
        st.caption(f"Why it looks source-like: {source_detection.get('candidate_reason')}")
    else:
        st.info("No clear source column was detected. You can still validate the CSV and view geography/time analysis.")


def default_source_option(source_detection: dict[str, Any], options: list[str]) -> str:
    if source_detection.get("status") == "detected" and source_detection.get("detected_column") in options:
        return source_detection["detected_column"]
    # Duplicate lead_name candidates require confirmation, so the safe default is no source.
    return "__NO_SOURCE__"


def render_validation_snapshot(validation_result: ValidationResult | None) -> None:
    if validation_result is None:
        return
    summary = validation_result.summary
    st.markdown("### Validation report")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Uploaded rows", f"{summary['total_rows']:,}")
    col2.metric("Strict valid rows", f"{summary['valid_rows']:,}")
    col3.metric("Invalid rows", f"{summary['invalid_rows']:,}")
    col4.metric("Analysis-eligible rows", f"{summary['analysis_eligible_rows']:,}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Invalid phone", f"{summary['invalid_phone_number_count']:,}")
    col6.metric("Invalid pincode", f"{summary['invalid_pincode_count']:,}")
    col7.metric("Invalid status", f"{summary['invalid_carrier_status_count']:,}")
    col8.metric("Duplicate lead IDs", f"{summary['duplicate_lead_id_count']:,}")

    st.write(f"Validation status: `{summary['validation_status']}`")
    st.write(f"Source detection: `{summary['source_column_detection_status']}` - {summary['source_column_detection_message']}")
    if summary["missing_columns"]:
        st.error("Missing required columns: " + ", ".join(f"`{col}`" for col in summary["missing_columns"]))

    errors_df = validation_result.errors_df
    if errors_df.empty:
        st.success("No validation errors or warnings were found.")
    else:
        st.dataframe(errors_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download validation errors CSV",
            data=errors_df.to_csv(index=False),
            file_name="validation_errors.csv",
            mime="text/csv",
            use_container_width=True,
        )

    report_path = st.session_state.get("validation_report_path")
    processed_path = st.session_state.get("processed_file_path")
    if report_path or processed_path:
        st.caption(f"Validation report saved to: `{report_path}`")
        st.caption(f"Processed analysis CSV saved to: `{processed_path}`")


def build_account_manager_summary(validation_result: ValidationResult, outputs: dict[str, Any]) -> str:
    summary = validation_result.summary
    if not outputs.get("usable"):
        return "Dashboard generation is blocked because the file does not have enough usable rows after validation."

    overall = outputs["overall_metrics"]
    recs = outputs.get("recommendations_df", pd.DataFrame())
    total_uploaded = summary["total_rows"]
    analyzed = overall["total_leads"]
    accepted = overall["accepted_leads"]
    acceptance = percent(overall["acceptance_rate"], 1)
    phone_rate = percent(overall["valid_phone_rate"], 1)

    if outputs.get("source_available") and not recs.empty:
        counts = recs["decision"].value_counts().to_dict()
        scale_count = as_int(counts.get("Scale"))
        optimize_count = as_int(counts.get("Optimize"))
        watchlist_count = as_int(counts.get("Watchlist"))
        pause_count = as_int(counts.get("Pause"))
        best_source = recs.sort_values(["quality_score", "lead_count"], ascending=[False, False]).iloc[0]
        risk_source = recs.sort_values(["quality_score", "acceptance_rate"], ascending=[True, True]).iloc[0]
        return (
            f"Based on **{total_uploaded:,} uploaded leads** and **{analyzed:,} analysis-eligible leads**, "
            f"the overall carrier acceptance rate is **{acceptance}** ({accepted:,} accepted) and the derived valid phone rate is "
            f"**{phone_rate}**. **{scale_count}** source(s) are recommended for **Scale**, **{optimize_count}** for "
            f"**Optimize**, **{watchlist_count}** for **Watchlist**, and **{pause_count}** for **Pause**. "
            f"The strongest current source is **{best_source['source']}** with a quality score of **{best_source['quality_score']:.1f}**, "
            f"while **{risk_source['source']}** needs the closest review because it is currently marked **{risk_source['decision']}**. "
            "Sources marked Scale combine above-threshold carrier acceptance, strong phone validity, and enough sample size."
        )

    return (
        f"Based on **{total_uploaded:,} uploaded leads** and **{analyzed:,} analysis-eligible leads**, the overall carrier "
        f"acceptance rate is **{acceptance}** ({accepted:,} accepted) and the derived valid phone rate is **{phone_rate}**. "
        "Source-level recommendations are unavailable because the uploaded CSV does not contain a clear source column. "
        "Please select a source-like column in the upload screen."
    )


def render_decision_count_cards(recs: pd.DataFrame) -> None:
    counts = recs["decision"].value_counts().to_dict() if recs is not None and not recs.empty else {}
    columns = st.columns(4)
    labels = ["Scale", "Optimize", "Watchlist", "Pause"]
    for column, label in zip(columns, labels):
        column.metric(label, f"{as_int(counts.get(label)):,}")


def format_rates_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    output = df.copy()
    rate_columns = [column for column in output.columns if column.endswith("_rate") or column in {"acceptance_rate", "rejection_rate", "share_of_segment"}]
    for column in rate_columns:
        output[column] = pd.to_numeric(output[column], errors="coerce").apply(lambda value: percent(value, 1))
    return output


def extract_csv_header(file_bytes: bytes) -> list[str]:
    try:
        text = file_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(text))
        return next(reader, [])
    except Exception:
        return []


def read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes), dtype=str, keep_default_na=False)


def get_validation_result() -> ValidationResult | None:
    return st.session_state.get("validation_result")


def get_outputs() -> dict[str, Any] | None:
    return st.session_state.get("dashboard_outputs")


def _pad(values: list[str], length: int) -> list[str]:
    padded = list(values)
    while len(padded) < length:
        padded.append("")
    return padded[:length]


def inject_css() -> None:
    """Apply a readable light-blue theme regardless of the user's Streamlit/browser theme."""
    st.markdown(
        """
        <style>
        :root {
            --lq-bg: #f4f9ff;
            --lq-panel: #ffffff;
            --lq-panel-soft: #eaf5ff;
            --lq-panel-blue: #dff0ff;
            --lq-border: #bfdbfe;
            --lq-border-strong: #7dd3fc;
            --lq-text: #0f172a;
            --lq-muted: #475569;
            --lq-primary: #0369a1;
            --lq-primary-bright: #0ea5e9;
            --lq-success: #047857;
            --lq-warning: #b45309;
            --lq-danger: #b91c1c;
        }

        /* Force a readable light workspace even when Streamlit is opened in dark mode. */
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #f7fbff 0%, #eef7ff 42%, #f8fbff 100%) !important;
            color: var(--lq-text) !important;
        }
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }
        [data-testid="stHeader"] {
            background: rgba(244, 249, 255, 0.92) !important;
            backdrop-filter: blur(8px);
        }
        [data-testid="stToolbar"] { color: var(--lq-text) !important; }

        /* Global typography and copy contrast. */
        h1, h2, h3, h4, h5, h6,
        p, li, label,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] * {
            color: var(--lq-text) !important;
        }
        .stCaption, small, caption {
            color: var(--lq-muted) !important;
        }
        a { color: var(--lq-primary) !important; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #e0f2fe 0%, #eef8ff 100%) !important;
            border-right: 1px solid var(--lq-border);
        }
        section[data-testid="stSidebar"] * {
            color: var(--lq-text) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stAlert"] {
            background: #ffffff !important;
            border: 1px solid var(--lq-border) !important;
        }

        /* Hero */
        .hero {
            border: 1px solid var(--lq-border);
            border-radius: 24px;
            padding: 1.5rem 1.7rem;
            margin-bottom: 1rem;
            background:
                radial-gradient(circle at 16% 12%, rgba(14, 165, 233, 0.18), transparent 30%),
                linear-gradient(135deg, #ffffff 0%, #eaf5ff 55%, #dff0ff 100%);
            box-shadow: 0 16px 36px rgba(2, 132, 199, 0.12);
        }
        .hero h1 {
            margin: 0;
            font-size: 2.3rem;
            letter-spacing: -0.04em;
            color: #082f49 !important;
        }
        .hero-subtitle {
            margin: 0.45rem 0 0 0;
            color: #334155 !important;
            max-width: 1040px;
            line-height: 1.55;
        }
        .eyebrow {
            margin: 0 0 0.25rem 0;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 0.78rem;
            color: var(--lq-primary) !important;
            font-weight: 800;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.25rem;
            border-bottom: 1px solid var(--lq-border);
        }
        .stTabs [data-baseweb="tab"] {
            color: #334155 !important;
            background: transparent !important;
            border-radius: 12px 12px 0 0;
            padding: 0.75rem 0.9rem;
            font-weight: 700;
        }
        .stTabs [data-baseweb="tab"] p {
            color: #334155 !important;
            font-weight: 700;
        }
        .stTabs [aria-selected="true"] {
            color: var(--lq-primary) !important;
            background: rgba(224, 242, 254, 0.85) !important;
            border-bottom: 3px solid var(--lq-primary-bright) !important;
        }
        .stTabs [aria-selected="true"] p {
            color: var(--lq-primary) !important;
        }

        /* Metric cards: this fixes the white-on-light issue shown in the screenshot. */
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #ffffff 0%, #edf7ff 100%) !important;
            border: 1px solid var(--lq-border) !important;
            padding: 1rem 1.05rem;
            border-radius: 18px;
            box-shadow: 0 12px 28px rgba(2, 132, 199, 0.10);
        }
        div[data-testid="stMetric"] * {
            color: var(--lq-text) !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
            color: #475569 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
            color: #075985 !important;
            font-weight: 800 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
            color: var(--lq-success) !important;
            font-weight: 700 !important;
        }

        /* Dataframes, forms, upload widgets, buttons. */
        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        [data-testid="stForm"],
        [data-testid="stFileUploader"],
        [data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.94) !important;
            border-radius: 16px !important;
        }
        [data-testid="stFileUploader"] section {
            background: #f8fcff !important;
            border: 1px dashed var(--lq-primary-bright) !important;
        }
        input, textarea, select,
        [data-baseweb="select"],
        [data-baseweb="input"] {
            color: var(--lq-text) !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        textarea {
            background: #ffffff !important;
            border-color: var(--lq-border) !important;
        }
        .stButton > button,
        .stDownloadButton > button {
            background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
            color: #ffffff !important;
            border: 1px solid #0369a1 !important;
            border-radius: 12px !important;
            font-weight: 800 !important;
            box-shadow: 0 8px 18px rgba(2, 132, 199, 0.24);
        }
        .stButton > button *,
        .stDownloadButton > button * {
            color: #ffffff !important;
        }

        /* Streamlit status boxes: preserve meaning but keep readable contrast. */
        [data-testid="stAlert"] {
            color: var(--lq-text) !important;
            border-radius: 14px !important;
            border: 1px solid var(--lq-border) !important;
        }
        [data-testid="stAlert"] * {
            color: var(--lq-text) !important;
        }
        .callout {
            border-left: 5px solid var(--lq-primary-bright);
            background: #ffffff;
            padding: 1rem 1.2rem;
            border-radius: 14px;
            margin-top: 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
        }

        /* Plot containers should sit on the same light dashboard surface. */
        [data-testid="stPlotlyChart"] {
            background: #ffffff !important;
            border: 1px solid rgba(191, 219, 254, 0.7);
            border-radius: 18px;
            padding: 0.5rem;
            box-shadow: 0 10px 24px rgba(2, 132, 199, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("unexpected exception")
        st.error(f"Unexpected application error: {exc}")
