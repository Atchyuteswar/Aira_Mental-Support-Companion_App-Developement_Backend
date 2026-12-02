import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable, List, Optional, Tuple

import httpx


def _load_dotenv_file():
    if os.getenv("DISABLE_DOTENV") == "1":
        return
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv_file()

TURSO_DATABASE_URL = os.getenv("TURSO_DATABASE_URL", "").strip()
TURSO_AUTH_TOKEN = os.getenv("TURSO_AUTH_TOKEN", "").strip()

RAW_DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DATABASE_URL = (
    RAW_DATABASE_URL.replace("postgres://", "postgresql://", 1)
    if RAW_DATABASE_URL.startswith("postgres://")
    else RAW_DATABASE_URL
)
DB_PATH = os.getenv("DB_PATH", "companion.db")

IS_TURSO = bool(TURSO_DATABASE_URL)
IS_POSTGRES = (not IS_TURSO) and DATABASE_URL.startswith("postgresql://")
IS_REMOTE_DB = IS_TURSO or IS_POSTGRES

if IS_POSTGRES:
    try:
        import psycopg  # type: ignore
    except ImportError:
        psycopg = None
    try:
        import psycopg2  # type: ignore
    except ImportError:
        psycopg2 = None
else:
    psycopg = None
    psycopg2 = None


def _turso_pipeline_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.startswith("libsql://"):
        url = "https://" + url[len("libsql://"):]
    return f"{url}/v2/pipeline"


def _encode_turso_arg(val: Any) -> dict:
    if val is None:
        return {"type": "null"}
    if isinstance(val, bool):
        return {"type": "integer", "value": "1" if val else "0"}
    if isinstance(val, int):
        return {"type": "integer", "value": str(val)}
    if isinstance(val, float):
        return {"type": "float", "value": val}
    return {"type": "text", "value": str(val)}


def _decode_turso_cell(cell: dict) -> Any:
    t = cell.get("type")
    if t == "null":
        return None
    if t == "integer":
        return int(cell["value"])
    if t == "float":
        return float(cell["value"])
    return cell.get("value")


class TursoCursor:
    def __init__(self, rows: List[Tuple[Any, ...]], rowcount: int, lastrowid: Optional[int]):
        self._rows = rows
        self._idx = 0
        self.rowcount = rowcount
        self.lastrowid = lastrowid

    def fetchone(self) -> Optional[Tuple[Any, ...]]:
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchall(self) -> List[Tuple[Any, ...]]:
        rest = self._rows[self._idx:]
        self._idx = len(self._rows)
        return rest


class TursoConnection:
    """Turso libSQL client using the official Hrana v2 HTTP pipeline API."""

    def __init__(self, pipeline_url: str, auth_token: str):
        self._url = pipeline_url
        self._headers = {"Content-Type": "application/json"}
        if auth_token:
            self._headers["Authorization"] = f"Bearer {auth_token}"
        self._client = httpx.Client(timeout=20.0, headers=self._headers)

    def _run_pipeline(self, stmts: List[Tuple[str, Iterable[Any]]]) -> List[TursoCursor]:
        if not stmts:
            return []
        requests = [
            {
                "type": "execute",
                "stmt": {
                    "sql": sql,
                    "args": [_encode_turso_arg(p) for p in params],
                },
            }
            for sql, params in stmts
        ]
        requests.append({"type": "close"})

        resp = self._client.post(self._url, json={"requests": requests})
        if resp.status_code >= 400:
            raise RuntimeError(f"Turso HTTP {resp.status_code}: {resp.text}")

        payload = resp.json()
        cursors: List[TursoCursor] = []
        for item in payload.get("results", [])[: len(stmts)]:
            if item.get("type") == "error":
                msg = item.get("error", {}).get("message", "Unknown Turso error")
                raise RuntimeError(f"Turso SQL error: {msg}")
            res = item.get("response", {}).get("result", {})
            raw_rows = res.get("rows", [])
            rows = [tuple(_decode_turso_cell(c) for c in r) for r in raw_rows]
            rowcount = int(res.get("affected_row_count", 0) or 0)
            lid = res.get("last_insert_rowid")
            lastrowid = int(lid) if lid is not None else None
            cursors.append(TursoCursor(rows, rowcount, lastrowid))
        return cursors

    def execute(self, sql: str, params: Iterable[Any] = ()) -> TursoCursor:
        return self._run_pipeline([(sql, params)])[0]

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]) -> TursoCursor:
        batch = [(sql, row) for row in seq]
        if not batch:
            return TursoCursor([], 0, None)
        cursors = self._run_pipeline(batch)
        total = sum(c.rowcount for c in cursors)
        return TursoCursor([], total, cursors[-1].lastrowid)

    def insert_returning_id(self, sql: str, params: Iterable[Any] = ()) -> int:
        cur = self.execute(sql, params)
        return int(cur.lastrowid or 0)

    def close(self):
        self._client.close()


def _adapt_sql(sql: str) -> str:
    if not IS_POSTGRES:
        return sql
    return sql.replace("?", "%s")


class DBConnection:
    """Thin wrapper unifying sqlite3 and PostgreSQL."""

    def __init__(self, raw: Any):
        self._raw = raw

    def execute(self, sql: str, params: Iterable[Any] = ()):
        q = _adapt_sql(sql)
        if IS_POSTGRES:
            cur = self._raw.cursor()
            cur.execute(q, tuple(params))
            return cur
        return self._raw.execute(q, tuple(params))

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]):
        q = _adapt_sql(sql)
        if IS_POSTGRES:
            cur = self._raw.cursor()
            cur.executemany(q, [tuple(row) for row in seq])
            return cur
        return self._raw.executemany(q, seq)

    def insert_returning_id(self, sql: str, params: Iterable[Any] = ()) -> int:
        if IS_POSTGRES:
            cur = self.execute(f"{sql} RETURNING id", params)
            row = cur.fetchone()
            return int(row[0])
        cur = self.execute(sql, params)
        return int(cur.lastrowid)


@contextmanager
def get_db():
    if IS_TURSO:
        conn = TursoConnection(_turso_pipeline_url(TURSO_DATABASE_URL), TURSO_AUTH_TOKEN)
        try:
            yield conn
        finally:
            conn.close()
    elif IS_POSTGRES:
        if psycopg is not None:
            conn = psycopg.connect(DATABASE_URL)
        elif psycopg2 is not None:
            conn = psycopg2.connect(DATABASE_URL)
        else:
            raise RuntimeError(
                "DATABASE_URL is set to PostgreSQL, but neither psycopg nor psycopg2 is installed. "
                "Install with: pip install psycopg[binary]"
            )
        try:
            yield DBConnection(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        conn = sqlite3.connect(DB_PATH)
        try:
            yield DBConnection(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db():
    pk = "SERIAL PRIMARY KEY" if IS_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS messages (
                id {pk},
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS moods (
                id {pk},
                user_id TEXT NOT NULL,
                client_id TEXT NOT NULL,
                mood TEXT NOT NULL,
                note TEXT,
                timestamp TEXT NOT NULL,
                UNIQUE(user_id, client_id)
            )
        """)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS memories (
                id {pk},
                user_id TEXT NOT NULL,
                category TEXT NOT NULL,
                fact TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS journal (
                id {pk},
                user_id TEXT NOT NULL,
                client_id TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, client_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS models (
                version TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                url TEXT NOT NULL,
                size_mb INTEGER NOT NULL,
                release_notes TEXT NOT NULL DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                preferred_name TEXT NOT NULL DEFAULT '',
                pronouns TEXT NOT NULL DEFAULT '',
                focus_areas TEXT NOT NULL DEFAULT '[]',
                support_style TEXT NOT NULL DEFAULT 'warm',
                triggers_to_avoid TEXT NOT NULL DEFAULT '',
                coping_preferences TEXT NOT NULL DEFAULT '',
                about_me TEXT NOT NULL DEFAULT '',
                onboarding_completed INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS safety_plans (
                user_id TEXT PRIMARY KEY,
                warning_signs TEXT NOT NULL DEFAULT '',
                coping_steps TEXT NOT NULL DEFAULT '',
                trusted_contacts TEXT NOT NULL DEFAULT '',
                safe_places TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS push_tokens (
                token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                platform TEXT NOT NULL DEFAULT 'unknown',
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS announcements (
                id TEXT PRIMARY KEY,
                target_user_id TEXT NOT NULL DEFAULT 'all',
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        # Safe additive column migrations for existing databases
        for alter_sql in (
            "ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE moods ADD COLUMN tags TEXT NOT NULL DEFAULT '[]'",
        ):
            try:
                conn.execute(alter_sql)
            except Exception:
                pass


def db_backend_name() -> str:
    if IS_TURSO:
        return "turso"
    return "postgresql" if IS_POSTGRES else "sqlite"
