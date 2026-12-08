"""Database connection pool and idempotent SQL migrations for Ceivi Studio.

Production uses PostgreSQL 17 (`postgresql://...`) via `psycopg_pool.ConnectionPool`.
Automated tests may pass `sqlite:///...` or `sqlite:///:memory:` to run fast, isolated
in-process tests against the exact same SQL schema and repository layer.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from core.env import ceivi_env_str

logger = logging.getLogger("ceivi.db")

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
_PG_MIGRATION_LOCK_ID = 782461903  # stable advisory lock key for Ceivi migrations


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(val)


def parse_utc(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    text = str(val).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _adapt_param(value: Any, is_postgres: bool) -> Any:
    if is_postgres:
        return value
    if isinstance(value, datetime):
        return iso_utc(value)
    if isinstance(value, bool):
        return 1 if value else 0
    return value


def _translate_sql_for_sqlite(sql: str) -> str:
    # Convert %s placeholders to ? and strip PG-only clauses when running SQLite tests
    out = re.sub(r"\s+FOR\s+UPDATE\s+SKIP\s+LOCKED", "", sql, flags=re.IGNORECASE)
    out = out.replace("%s", "?")
    return out


def _translate_ddl_for_sqlite(ddl: str) -> str:
    out = re.sub(r"'\{\}'::jsonb", "'{}'", ddl, flags=re.IGNORECASE)
    out = re.sub(r"\bJSONB\b", "TEXT", out, flags=re.IGNORECASE)
    out = re.sub(r"\bTIMESTAMPTZ\b", "TEXT", out, flags=re.IGNORECASE)
    out = re.sub(r"\bDOUBLE PRECISION\b", "REAL", out, flags=re.IGNORECASE)
    out = re.sub(r"\bNOW\(\)", "CURRENT_TIMESTAMP", out, flags=re.IGNORECASE)
    return out


class CursorAdapter:
    """Uniform dict-row cursor interface across PostgreSQL (psycopg) and SQLite."""

    def __init__(self, raw_cursor: Any, is_postgres: bool) -> None:
        self._cur = raw_cursor
        self.is_postgres = is_postgres

    def execute(self, sql: str, params: Sequence[Any] = ()) -> "CursorAdapter":
        if self.is_postgres:
            self._cur.execute(sql, tuple(params))
        else:
            q = _translate_sql_for_sqlite(sql)
            p = tuple(_adapt_param(v, False) for v in params)
            self._cur.execute(q, p)
        return self

    def fetchone(self) -> Optional[Dict[str, Any]]:
        row = self._cur.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._cur.fetchall()]

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount or 0)


class Database:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._dsn: str = ""
        self._is_postgres: bool = False
        self._pg_pool: Any = None
        self._sqlite_conn: Optional[sqlite3.Connection] = None
        self._initialized: bool = False

    @property
    def is_postgres(self) -> bool:
        return self._is_postgres

    @property
    def is_configured(self) -> bool:
        return bool((self._dsn or ceivi_env_str("DATABASE_URL", "")).strip())

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def configure(self, dsn: Optional[str] = None) -> None:
        target = (dsn if dsn is not None else ceivi_env_str("DATABASE_URL", "")).strip()
        with self._lock:
            self.close()
            if not target:
                self._dsn = ""
                self._initialized = False
                return
            self._dsn = target
            if target.startswith(("postgres://", "postgresql://")):
                self._init_postgres(target)
            elif target.startswith("sqlite:///"):
                self._init_sqlite(target[len("sqlite:///"):])
            elif target == ":memory:":
                self._init_sqlite(":memory:")
            else:
                raise ValueError(f"Unsupported CEIVI_DATABASE_URL scheme: {target.split(':', 1)[0]}")
            self._run_migrations()
            self._initialized = True
            logger.info(
                "Database initialized (%s)",
                "PostgreSQL" if self._is_postgres else "SQLite",
            )

    def _init_postgres(self, dsn: str) -> None:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._is_postgres = True
        self._pg_pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=8,
            open=True,
            kwargs={"row_factory": dict_row, "autocommit": False},
        )
        self._pg_pool.wait(timeout=15.0)

    def _init_sqlite(self, path: str) -> None:
        self._is_postgres = False
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        self._sqlite_conn = conn

    @contextmanager
    def transaction(self) -> Iterator[CursorAdapter]:
        if not self._initialized and not self._pg_pool and self._sqlite_conn is None:
            raise RuntimeError("Database is not configured")
        if self._is_postgres:
            with self._pg_pool.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        yield CursorAdapter(cur, True)
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        else:
            with self._lock:
                assert self._sqlite_conn is not None
                cur = self._sqlite_conn.cursor()
                cur.execute("BEGIN IMMEDIATE")
                try:
                    yield CursorAdapter(cur, False)
                    cur.execute("COMMIT")
                except Exception:
                    try:
                        cur.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
                finally:
                    cur.close()

    def _run_migrations(self) -> None:
        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        if self._is_postgres:
            with self._pg_pool.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("SELECT pg_advisory_lock(%s)", (_PG_MIGRATION_LOCK_ID,))
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS schema_migrations (
                                version TEXT PRIMARY KEY,
                                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                            )
                            """
                        )
                        cur.execute("SELECT version FROM schema_migrations")
                        applied = {row["version"] for row in cur.fetchall()}
                        for path in migration_files:
                            ver = path.name
                            if ver in applied:
                                continue
                            sql_text = path.read_text(encoding="utf-8")
                            cur.execute(sql_text)
                            cur.execute(
                                "INSERT INTO schema_migrations (version) VALUES (%s)",
                                (ver,),
                            )
                            logger.info("Applied PostgreSQL migration %s", ver)
                        cur.execute("SELECT pg_advisory_unlock(%s)", (_PG_MIGRATION_LOCK_ID,))
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        else:
            with self._lock:
                assert self._sqlite_conn is not None
                self._sqlite_conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version TEXT PRIMARY KEY,
                        applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                rows = self._sqlite_conn.execute("SELECT version FROM schema_migrations").fetchall()
                applied = {row["version"] for row in rows}
                for path in migration_files:
                    ver = path.name
                    if ver in applied:
                        continue
                    ddl = _translate_ddl_for_sqlite(path.read_text(encoding="utf-8"))
                    self._sqlite_conn.executescript(ddl)
                    self._sqlite_conn.execute(
                        "INSERT INTO schema_migrations (version) VALUES (?)",
                        (ver,),
                    )
                    logger.info("Applied SQLite migration %s", ver)

    def ping(self) -> bool:
        if not self._initialized:
            return False
        try:
            with self.transaction() as cur:
                cur.execute("SELECT 1 AS ok")
                row = cur.fetchone()
                return bool(row and row.get("ok") == 1)
        except Exception as exc:
            logger.warning("Database ping failed: %s", exc)
            return False

    def close(self) -> None:
        with self._lock:
            self._initialized = False
            if self._pg_pool is not None:
                try:
                    self._pg_pool.close()
                except Exception:
                    pass
                self._pg_pool = None
            if self._sqlite_conn is not None:
                try:
                    self._sqlite_conn.close()
                except Exception:
                    pass
                self._sqlite_conn = None


db = Database()
