"""Shared utilities for the Lead Quality Dashboard."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
VALIDATION_REPORT_DIR = DATA_DIR / "validation_reports"
LOG_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"
SQL_DIR = PROJECT_ROOT / "sql"


def ensure_directories(paths: Iterable[Path] | None = None) -> None:
    """Create required local runtime directories."""
    required_paths = paths or [UPLOAD_DIR, PROCESSED_DIR, VALIDATION_REPORT_DIR, LOG_DIR]
    for path in required_paths:
        path.mkdir(parents=True, exist_ok=True)


def load_quality_rules(path: Path | None = None) -> dict[str, Any]:
    """Load rule thresholds from YAML."""
    rules_path = path or CONFIG_DIR / "quality_rules.yml"
    with rules_path.open("r", encoding="utf-8") as file:
        rules = yaml.safe_load(file) or {}
    return rules


def normalize_column_name(column_name: Any) -> str:
    """Normalize a CSV header while preserving pandas duplicate suffixes such as .1."""
    text = str(column_name).strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[-/]+", "_", text)
    text = re.sub(r"[^a-z0-9_.]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def make_unique_column_names(columns: Iterable[Any]) -> list[str]:
    """Return normalized column names, adding a numeric suffix when normalization collides."""
    seen: dict[str, int] = {}
    output: list[str] = []
    for col in columns:
        normalized = normalize_column_name(col)
        if normalized in seen:
            seen[normalized] += 1
            normalized = f"{normalized}.{seen[normalized]}"
        else:
            seen[normalized] = 0
        output.append(normalized)
    return output


def sanitize_filename(filename: str) -> str:
    """Keep local filenames safe and readable."""
    name = Path(filename).name.strip() or "uploaded_leads.csv"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name[:180]


def file_hash_from_bytes(data: bytes) -> str:
    """Calculate a SHA-256 hash for uploaded file bytes."""
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    """Calculate a SHA-256 hash for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_phone_number(value: Any) -> str:
    """Mask a phone number for dashboard display."""
    if value is None:
        return ""
    text = str(value).strip()
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 4:
        return f"******{digits[-4:]}"
    if not text:
        return ""
    return "******"


def compact_json(value: Any) -> str | None:
    """Serialize values for JSON columns without exposing credentials."""
    if value is None:
        return None
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except TypeError:
        return json.dumps({"value": str(value)}, ensure_ascii=False)


def percent(value: float | int | None, digits: int = 1) -> str:
    """Format a numeric rate as a percent string."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "N/A"


def as_int(value: Any, default: int = 0) -> int:
    """Safely cast to int."""
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default
