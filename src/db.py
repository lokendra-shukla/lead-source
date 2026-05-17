"""MySQL connection helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from src.logging_config import get_logger
from src.utils import PROJECT_ROOT, SQL_DIR


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    user: str
    password: str
    database: str


def load_database_config() -> DatabaseConfig:
    """Load MySQL settings from .env with assignment defaults."""
    load_dotenv(PROJECT_ROOT / ".env")
    return DatabaseConfig(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "lead_quality_dashboard"),
    )


def create_mysql_engine(config: DatabaseConfig | None = None) -> Engine:
    """Create a SQLAlchemy engine for MySQL using PyMySQL."""
    cfg = config or load_database_config()
    url = URL.create(
        drivername="mysql+pymysql",
        username=cfg.user,
        password=cfg.password,
        host=cfg.host,
        port=cfg.port,
        database=cfg.database,
        query={"charset": "utf8mb4"},
    )
    return create_engine(url, pool_pre_ping=True, future=True)


def test_connection(engine: Engine) -> None:
    """Raise if the database cannot be reached."""
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def init_db(engine: Engine, schema_path: Path | None = None) -> None:
    """Create the required tables if they do not exist."""
    logger = get_logger()
    path = schema_path or SQL_DIR / "schema.sql"
    schema_sql = path.read_text(encoding="utf-8")
    statements = [statement.strip() for statement in schema_sql.split(";") if statement.strip()]
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))
    logger.info("MySQL schema initialized")


def get_db_error_help(error: Exception) -> str:
    """Return a friendly, password-safe database troubleshooting message."""
    if isinstance(error, OperationalError):
        return (
            "The app could not connect to MySQL. Confirm MySQL is running, the database "
            "lead_quality_dashboard exists, and .env contains the right host, port, user, "
            "and password. On Mac you can run: brew services start mysql, then mysql -u root."
        )
    if isinstance(error, SQLAlchemyError):
        return (
            "The app reached SQLAlchemy but MySQL returned an error. Check that the database "
            "exists and that the configured user has permission to create and insert into tables."
        )
    return "Unexpected database error. Check logs/app.log for details."


def database_identity(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Return non-sensitive connection details for display/debugging."""
    cfg = config or load_database_config()
    return {
        "host": cfg.host,
        "port": cfg.port,
        "user": cfg.user,
        "database": cfg.database,
    }
