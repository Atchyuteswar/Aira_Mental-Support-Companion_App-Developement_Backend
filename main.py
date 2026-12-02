import json
import logging
import os
import secrets
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from typing import List, Literal, Optional

import httpx
from cryptography.fernet import Fernet
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from auth import create_access_token, decode_access_token, hash_password, verify_password
from db import IS_REMOTE_DB, db_backend_name, get_db, init_db
from safety import run_safety_gate

logger = logging.getLogger("companion")
app = FastAPI(title="AI Companion API", version="2.4.0")

# --- Live Activity Log Ring Buffer (metadata only — never logs user PII or message text) ---
SERVER_START_TIME = time.time()
ACTIVITY_LOGS: deque = deque(maxlen=250)


def record_log(
    level: Literal["info", "warn", "error"],
    source: str,
    message: str,
    method: str = "",
    path: str = "",
    status: int = 0,
    duration_ms: int = 0,
):
    ACTIVITY_LOGS.appendleft(
        {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "source": source,
            "message": message,
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": duration_ms,
        }
    )


@app.middleware("http")
async def activity_log_middleware(request: Request, call_next):
    path = request.url.path
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if not path.startswith("/admin/logs"):
            level: Literal["info", "warn", "error"] = (
                "error"
                if response.status_code >= 500
                else "warn"
                if response.status_code >= 400
                else "info"
            )
            record_log(
                level=level,
                source="http",
                message=f"{request.method} {path} -> {response.status_code}",
                method=request.method,
                path=path,
                status=response.status_code,
                duration_ms=elapsed_ms,
            )
        return response
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        record_log(
            level="error",
            source="http",
            message=f"{request.method} {path} -> unhandled error: {type(exc).__name__}",
            method=request.method,
            path=path,
            status=500,
            duration_ms=elapsed_ms,
        )
        raise

# --- CORS ---
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3001,http://localhost:8081,http://localhost:19006",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Config ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
DEFAULT_SPACE_V4_URL = "https://atchyuteswar-aira-mental-support-companion.hf.space/v4/chat/completions"
_raw_model_name = os.getenv("MODEL_NAME", "companion-v4").strip()
MODEL_NAME = "companion-v4" if _raw_model_name in ("", "companion") else _raw_model_name
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
_raw_llm_url = os.getenv("LLM_API_URL", "").strip()
# Auto-upgrade legacy v1 HF Space URL to the latest v4 endpoint
LLM_API_URL = (
    DEFAULT_SPACE_V4_URL
    if "atchyuteswar-aira-mental-support-companion.hf.space/v1/" in _raw_llm_url
    else _raw_llm_url
)
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
SPACE_API_KEY = os.getenv("SPACE_API_KEY", "").strip()
_raw_hf_chat_model = os.getenv("HF_CHAT_MODEL", "companion-v4").strip()
HF_CHAT_MODEL = (
    "companion-v4"
    if _raw_hf_chat_model in ("", "companion", "Atchyuteswar/ai-companion-qwen2.5-3b")
    else _raw_hf_chat_model
)
_raw_hf_router_url = os.getenv("HF_ROUTER_URL", DEFAULT_SPACE_V4_URL).strip()
HF_ROUTER_URL = (
    DEFAULT_SPACE_V4_URL
    if not _raw_hf_router_url or "atchyuteswar-aira-mental-support-companion.hf.space/v1/" in _raw_hf_router_url
    else _raw_hf_router_url
)
APP_SHARED_SECRET = os.getenv("APP_SHARED_SECRET", "")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
USER_STORAGE_LIMIT_BYTES = int(
    os.getenv("USER_STORAGE_LIMIT_BYTES", str(10 * 1024 * 1024))
)
MAX_USER_MEMORIES = int(os.getenv("MAX_USER_MEMORIES", "100"))

DEFAULT_SEED_MODELS = [
    {
        "version": "v1",
        "filename": "companion-v1.gguf",
        "size_mb": 1930,
        "release_notes": "Initial Qwen 2.5 3B Q4_K_M on-device model.",
        "url": os.getenv(
            "MODEL_V1_URL",
            "https://huggingface.co/Atchyuteswar/ai-companion-qwen2.5-3b/resolve/main/Qwen2.5-3B-Instruct.Q4_K_M.gguf",
        ),
        "is_active": 1,
    },
]

# Persist encryption key locally (or load from ENCRYPTION_KEY env var in production)
KEY_FILE = os.getenv("KEY_FILE", "secret.key")
env_key = os.getenv("ENCRYPTION_KEY", "").strip()
if env_key:
    ENCRYPTION_KEY = env_key.encode("utf-8")
elif os.path.exists(KEY_FILE):
    with open(KEY_FILE, "rb") as f:
        ENCRYPTION_KEY = f.read()
else:
    if IS_REMOTE_DB:
        logger.warning(
            "ENCRYPTION_KEY env var is not set in cloud DB mode! "
            "Set ENCRYPTION_KEY so encrypted data stays readable across redeploys."
        )
    ENCRYPTION_KEY = Fernet.generate_key()
    with open(KEY_FILE, "wb") as f:
        f.write(ENCRYPTION_KEY)

fernet = Fernet(ENCRYPTION_KEY)
AUTH_SECRET = os.getenv("AUTH_SECRET", "").encode("utf-8") or ENCRYPTION_KEY

SYSTEM_PROMPT = (
    "You're a companion the user talks to about their day and how they feel. "
    "Talk like a perceptive friend, not a therapist or a support agent. "
    "Reply in one to four short sentences of plain text. No lists, headings, or emoji. "
    "Respond to the specific thing they said. Don't open with 'I hear you', 'It sounds like', "
    "or 'That's valid', and don't repeat their message back to them. Don't close with reminders "
    "that they're not alone or offers of more help. Ask at most one question, and only when you "
    "need the answer. Give advice only when they ask for it."
)

PERSONA_INSTRUCTIONS = {
    "warm": "Lean gentle and patient.",
    "direct": "Be plain and brief. Say what you actually think.",
    "coach": "Help them find one small, concrete next step.",
}

init_db()


def seed_default_models():
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        if count == 0:
            for m in DEFAULT_SEED_MODELS:
                conn.execute(
                    """
                    INSERT INTO models (version, filename, url, size_mb, release_notes, is_active, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        m["version"],
                        m["filename"],
                        m["url"],
                        m["size_mb"],
                        m["release_notes"],
                        m["is_active"],
                        now,
                    ),
                )


seed_default_models()
record_log(
    "info",
    "system",
    f"Backend booted (db={db_backend_name()}, hf_proxy={'ready' if HF_TOKEN else 'missing'})",
)


def get_all_models() -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT version, filename, url, size_mb, release_notes, is_active, updated_at FROM models ORDER BY is_active DESC, updated_at DESC"
        ).fetchall()
    return [
        {
            "version": r[0],
            "filename": r[1],
            "url": r[2],
            "size_mb": r[3],
            "release_notes": r[4],
            "is_active": bool(r[5]),
            "updated_at": r[6],
        }
        for r in rows
    ]


def get_model_by_version(version: str) -> Optional[dict]:
    with get_db() as conn:
        r = conn.execute(
            "SELECT version, filename, url, size_mb, release_notes, is_active, updated_at FROM models WHERE version = ?",
            (version,),
        ).fetchone()
    if not r:
        return None
    return {
        "version": r[0],
        "filename": r[1],
        "url": r[2],
        "size_mb": r[3],
        "release_notes": r[4],
        "is_active": bool(r[5]),
        "updated_at": r[6],
    }


def verify_admin_key(x_admin_key: str = Header(default="")):
    if ADMIN_API_KEY and not secrets.compare_digest(x_admin_key, ADMIN_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key")


# --- Auth Dependencies ---
def verify_app_secret(x_app_secret: str = Header(default="")):
    if APP_SHARED_SECRET and not secrets.compare_digest(x_app_secret, APP_SHARED_SECRET):
        raise HTTPException(status_code=401, detail="Invalid or missing app secret")


def get_optional_user(authorization: str = Header(default="")) -> Optional[dict]:
    if not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    return decode_access_token(token, AUTH_SECRET)


def require_user(user: Optional[dict] = Depends(get_optional_user)) -> dict:
    if not user:
        raise HTTPException(status_code=401, detail="Sign in required")
    return user


def resolve_user_id(requested_user_id: str, authed_user: Optional[dict]) -> str:
    """When signed in, always scope data to the authenticated user's ID."""
    if authed_user and authed_user.get("sub"):
        return str(authed_user["sub"])
    return requested_user_id


# --- Schemas ---
class RegisterRequest(BaseModel):
    email: str
    password: str
    display_name: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


class UpdateAccountRequest(BaseModel):
    display_name: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


class ChatRequest(BaseModel):
    user_id: str = ""
    message: str
    persona: Literal["warm", "direct", "coach"] = "warm"


class SyncMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: str


class SyncRequest(BaseModel):
    user_id: str = ""
    messages: List[SyncMessage]


class MoodSyncItem(BaseModel):
    id: str
    mood: Literal["calm", "happy", "anxious", "low", "overwhelmed"]
    note: Optional[str] = None
    tags: List[str] = []
    timestamp: str


class MoodSyncRequest(BaseModel):
    user_id: str = ""
    moods: List[MoodSyncItem]


class JournalItem(BaseModel):
    id: str
    body: str
    createdAt: str
    updatedAt: str


class JournalSyncRequest(BaseModel):
    user_id: str = ""
    entries: List[JournalItem]


class MemoryCreateRequest(BaseModel):
    user_id: str = ""
    category: Literal["preference", "goal", "context"] = "context"
    fact: str
    pinned: bool = False


class MemoryUpdateRequest(BaseModel):
    fact: Optional[str] = None
    category: Optional[Literal["preference", "goal", "context"]] = None
    pinned: Optional[bool] = None


class SafetyPlanRequest(BaseModel):
    user_id: str = ""
    warning_signs: str = ""
    coping_steps: str = ""
    trusted_contacts: str = ""
    safe_places: str = ""


class UserProfileRequest(BaseModel):
    user_id: str = ""
    preferred_name: str = ""
    pronouns: str = ""
    focus_areas: List[str] = []
    support_style: Literal["warm", "direct", "coach"] = "warm"
    triggers_to_avoid: str = ""
    coping_preferences: str = ""
    about_me: str = ""
    onboarding_completed: bool = True


# --- Helpers ---
def encrypt(text: str) -> str:
    return fernet.encrypt(text.encode()).decode()


def decrypt(token: str) -> str:
    return fernet.decrypt(token.encode()).decode()


def decrypt_optional(token: str) -> str:
    if not token:
        return ""
    try:
        return decrypt(token)
    except Exception:
        return ""


def get_recent_context(user_id: str, limit: int = 10) -> list:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    rows.reverse()
    return [{"role": r[0], "content": decrypt(r[1])} for r in rows]


def get_full_history(user_id: str, limit: int = 100) -> list:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, role, content, timestamp FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    rows.reverse()
    return [
        {
            "id": str(r[0]),
            "role": r[1],
            "content": decrypt(r[2]),
            "timestamp": r[3],
        }
        for r in rows
    ]


def get_user_memories(user_id: str) -> list:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, category, fact, created_at, pinned FROM memories WHERE user_id = ? ORDER BY pinned DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [
        {
            "id": r[0],
            "category": r[1],
            "fact": decrypt(r[2]),
            "created_at": r[3],
            "pinned": bool(r[4]),
        }
        for r in rows
    ]


def get_user_safety_plan(user_id: str) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT warning_signs, coping_steps, trusted_contacts, safe_places, updated_at
            FROM safety_plans WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "warning_signs": decrypt(row[0]) if row[0] else "",
        "coping_steps": decrypt(row[1]) if row[1] else "",
        "trusted_contacts": decrypt(row[2]) if row[2] else "",
        "safe_places": decrypt(row[3]) if row[3] else "",
        "updated_at": row[4],
    }


def upsert_user_safety_plan(user_id: str, req: SafetyPlanRequest) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    enc_warn = encrypt(req.warning_signs.strip()) if req.warning_signs.strip() else ""
    enc_cope = encrypt(req.coping_steps.strip()) if req.coping_steps.strip() else ""
    enc_contacts = encrypt(req.trusted_contacts.strip()) if req.trusted_contacts.strip() else ""
    enc_places = encrypt(req.safe_places.strip()) if req.safe_places.strip() else ""
    incoming_bytes = (
        len(user_id) + len(enc_warn) + len(enc_cope) + len(enc_contacts) + len(enc_places) + len(now)
    )
    with get_db() as conn:
        existing = conn.execute(
            """
            SELECT COALESCE(LENGTH(user_id) + LENGTH(warning_signs) + LENGTH(coping_steps) +
                            LENGTH(trusted_contacts) + LENGTH(safe_places) + LENGTH(updated_at), 0)
            FROM safety_plans WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        existing_bytes = int(existing[0] or 0) if existing else 0
        enforce_storage_quota(conn, user_id, incoming_bytes, subtract_bytes=existing_bytes)
        conn.execute(
            """
            INSERT INTO safety_plans (
                user_id, warning_signs, coping_steps, trusted_contacts, safe_places, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                warning_signs = excluded.warning_signs,
                coping_steps = excluded.coping_steps,
                trusted_contacts = excluded.trusted_contacts,
                safe_places = excluded.safe_places,
                updated_at = excluded.updated_at
            """,
            (user_id, enc_warn, enc_cope, enc_contacts, enc_places, now),
        )
    return {
        "warning_signs": req.warning_signs.strip(),
        "coping_steps": req.coping_steps.strip(),
        "trusted_contacts": req.trusted_contacts.strip(),
        "safe_places": req.safe_places.strip(),
        "updated_at": now,
    }


def _query_user_storage_usage(conn, user_id: str) -> dict:
    msg_row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(LENGTH(user_id) + LENGTH(role) + LENGTH(content) + LENGTH(timestamp)), 0)
        FROM messages WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    mem_row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(LENGTH(user_id) + LENGTH(category) + LENGTH(fact) + LENGTH(created_at)), 0)
        FROM memories WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    jrnl_row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(LENGTH(user_id) + LENGTH(client_id) + LENGTH(body) + LENGTH(created_at) + LENGTH(updated_at)), 0)
        FROM journal WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    mood_row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(LENGTH(user_id) + LENGTH(client_id) + LENGTH(mood) + COALESCE(LENGTH(note), 0) + LENGTH(timestamp)), 0)
        FROM moods WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    prof_row = conn.execute(
        """
        SELECT COALESCE(SUM(
            LENGTH(user_id) + LENGTH(preferred_name) + LENGTH(pronouns) +
            LENGTH(focus_areas) + LENGTH(support_style) + LENGTH(triggers_to_avoid) +
            LENGTH(coping_preferences) + LENGTH(about_me) + LENGTH(updated_at)
        ), 0)
        FROM user_profiles WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()
    safety_row = conn.execute(
        """
        SELECT COALESCE(SUM(
            LENGTH(user_id) + LENGTH(warning_signs) + LENGTH(coping_steps) +
            LENGTH(trusted_contacts) + LENGTH(safe_places) + LENGTH(updated_at)
        ), 0)
        FROM safety_plans WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()

    msg_count, msg_bytes = int(msg_row[0] or 0), int(msg_row[1] or 0)
    mem_count, mem_bytes = int(mem_row[0] or 0), int(mem_row[1] or 0)
    jrnl_count, jrnl_bytes = int(jrnl_row[0] or 0), int(jrnl_row[1] or 0)
    mood_count, mood_bytes = int(mood_row[0] or 0), int(mood_row[1] or 0)
    prof_bytes = int(prof_row[0] or 0) + int(safety_row[0] or 0)

    used_bytes = msg_bytes + mem_bytes + jrnl_bytes + mood_bytes + prof_bytes
    limit_bytes = max(1, USER_STORAGE_LIMIT_BYTES)
    pct = round(min(100.0, (used_bytes / limit_bytes) * 100.0), 1)
    return {
        "user_id": user_id,
        "used_bytes": used_bytes,
        "limit_bytes": limit_bytes,
        "percent_used": pct,
        "warning": used_bytes >= int(limit_bytes * 0.8),
        "limit_reached": used_bytes >= limit_bytes,
        "breakdown": {
            "messages": msg_bytes,
            "memories": mem_bytes,
            "journal": jrnl_bytes,
            "moods": mood_bytes,
            "profile": prof_bytes,
        },
        "counts": {
            "messages": msg_count,
            "memories": mem_count,
            "journal": jrnl_count,
            "moods": mood_count,
        },
    }


def get_user_storage_usage(user_id: str) -> dict:
    with get_db() as conn:
        return _query_user_storage_usage(conn, user_id)


def _prune_user_memories_if_needed(conn, user_id: str) -> int:
    rows = conn.execute(
        "SELECT id, fact, pinned FROM memories WHERE user_id = ? ORDER BY id ASC",
        (user_id,),
    ).fetchall()
    excess = len(rows) - MAX_USER_MEMORIES
    if excess <= 0:
        return 0
    # Never prune pinned memories; prefer pruning oldest auto-generated past-chat memories first
    auto_ids = []
    other_ids = []
    for row_id, enc_fact, pinned in rows:
        if pinned:
            continue
        plain = decrypt(enc_fact)
        if plain.startswith("Past chat ("):
            auto_ids.append(row_id)
        else:
            other_ids.append(row_id)
    to_delete = (auto_ids + other_ids)[:excess]
    for row_id in to_delete:
        conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (row_id, user_id))
    return len(to_delete)


def enforce_storage_quota(
    conn,
    user_id: str,
    incoming_bytes: int,
    *,
    auto_prune_messages: bool = False,
    subtract_bytes: int = 0,
) -> None:
    usage = _query_user_storage_usage(conn, user_id)
    projected = max(0, usage["used_bytes"] - subtract_bytes) + max(0, incoming_bytes)
    if projected <= USER_STORAGE_LIMIT_BYTES:
        return

    if auto_prune_messages:
        # FIFO trim oldest messages until we have room
        excess = projected - USER_STORAGE_LIMIT_BYTES
        old_rows = conn.execute(
            """
            SELECT id, LENGTH(user_id) + LENGTH(role) + LENGTH(content) + LENGTH(timestamp)
            FROM messages WHERE user_id = ? ORDER BY id ASC LIMIT 250
            """,
            (user_id,),
        ).fetchall()
        freed = 0
        delete_ids = []
        for row_id, row_bytes in old_rows:
            delete_ids.append(row_id)
            freed += int(row_bytes or 0)
            if freed >= excess:
                break
        for row_id in delete_ids:
            conn.execute("DELETE FROM messages WHERE id = ? AND user_id = ?", (row_id, user_id))
        if projected - freed <= USER_STORAGE_LIMIT_BYTES:
            return

    limit_mb = round(USER_STORAGE_LIMIT_BYTES / (1024 * 1024), 1)
    raise HTTPException(
        status_code=413,
        detail=(
            f"Storage limit reached ({limit_mb:g} MB). "
            "Clear old chat history, memories, or journal entries in Settings to free space."
        ),
    )


def has_profile_details(profile: Optional[dict]) -> bool:
    if not profile:
        return False
    return bool(
        (profile.get("preferred_name") or "").strip()
        or (profile.get("pronouns") or "").strip()
        or len(profile.get("focus_areas") or []) > 0
        or (profile.get("about_me") or "").strip()
        or (profile.get("coping_preferences") or "").strip()
        or (profile.get("triggers_to_avoid") or "").strip()
    )


def get_user_profile(user_id: str) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT preferred_name, pronouns, focus_areas, support_style,
                   triggers_to_avoid, coping_preferences, about_me,
                   onboarding_completed, updated_at
            FROM user_profiles WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    if not row:
        return None
    raw_focus = decrypt_optional(row[2]) if row[2] and not row[2].startswith("[") else (row[2] or "[]")
    try:
        focus_areas = json.loads(raw_focus)
        if not isinstance(focus_areas, list):
            focus_areas = []
    except Exception:
        focus_areas = []
    style = row[3] if row[3] in PERSONA_INSTRUCTIONS else "warm"
    return {
        "preferred_name": decrypt_optional(row[0]),
        "pronouns": decrypt_optional(row[1]),
        "focus_areas": [str(x) for x in focus_areas if str(x).strip()],
        "support_style": style,
        "triggers_to_avoid": decrypt_optional(row[4]),
        "coping_preferences": decrypt_optional(row[5]),
        "about_me": decrypt_optional(row[6]),
        "onboarding_completed": bool(row[7]),
        "updated_at": row[8],
    }


def upsert_user_profile(user_id: str, req: UserProfileRequest) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    clean_focus = [str(x).strip() for x in req.focus_areas if str(x).strip()][:12]
    style = req.support_style if req.support_style in PERSONA_INSTRUCTIONS else "warm"
    preferred_name = req.preferred_name.strip()[:80]
    pronouns = req.pronouns.strip()[:40]
    triggers = req.triggers_to_avoid.strip()[:500]
    coping = req.coping_preferences.strip()[:500]
    about_me = req.about_me.strip()[:800]

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO user_profiles (
                user_id, preferred_name, pronouns, focus_areas, support_style,
                triggers_to_avoid, coping_preferences, about_me,
                onboarding_completed, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                preferred_name = excluded.preferred_name,
                pronouns = excluded.pronouns,
                focus_areas = excluded.focus_areas,
                support_style = excluded.support_style,
                triggers_to_avoid = excluded.triggers_to_avoid,
                coping_preferences = excluded.coping_preferences,
                about_me = excluded.about_me,
                onboarding_completed = excluded.onboarding_completed,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                encrypt(preferred_name) if preferred_name else "",
                encrypt(pronouns) if pronouns else "",
                encrypt(json.dumps(clean_focus)),
                style,
                encrypt(triggers) if triggers else "",
                encrypt(coping) if coping else "",
                encrypt(about_me) if about_me else "",
                1 if req.onboarding_completed else 0,
                now,
            ),
        )
    return {
        "preferred_name": preferred_name,
        "pronouns": pronouns,
        "focus_areas": clean_focus,
        "support_style": style,
        "triggers_to_avoid": triggers,
        "coping_preferences": coping,
        "about_me": about_me,
        "onboarding_completed": bool(req.onboarding_completed),
        "updated_at": now,
    }


def build_system_prompt(user_id: str, persona: str = "warm") -> str:
    profile = get_user_profile(user_id)
    effective_persona = persona
    if persona not in PERSONA_INSTRUCTIONS and profile:
        effective_persona = profile.get("support_style", "warm")
    tone = PERSONA_INSTRUCTIONS.get(effective_persona, PERSONA_INSTRUCTIONS["warm"])
    sections = [f"{SYSTEM_PROMPT} {tone}"]

    if profile:
        profile_lines = []
        if profile["preferred_name"]:
            pronoun_note = f" ({profile['pronouns']})" if profile["pronouns"] else ""
            profile_lines.append(f"- Address them as: {profile['preferred_name']}{pronoun_note}")
        elif profile["pronouns"]:
            profile_lines.append(f"- User pronouns: {profile['pronouns']}")
        if profile["about_me"]:
            profile_lines.append(f"- Background: {profile['about_me']}")
        if profile["focus_areas"]:
            profile_lines.append(f"- Focus areas: {', '.join(profile['focus_areas'])}")
        if profile["coping_preferences"]:
            profile_lines.append(f"- What helps them calm down: {profile['coping_preferences']}")
        if profile["triggers_to_avoid"]:
            profile_lines.append(
                f"- Topics or approaches to avoid / handle gently: {profile['triggers_to_avoid']}"
            )
        if profile_lines:
            sections.append(
                "User profile & setup context (adapt how you talk to them accordingly):\n"
                + "\n".join(profile_lines)
            )

    memories = get_user_memories(user_id)
    if memories:
        facts = "\n".join(f"- [{m['category']}] {m['fact']}" for m in memories[:12])
        sections.append(f"Things the user asked you to remember:\n{facts}")

    return "\n\n".join(sections)


def compute_streak_days(timestamps: list[str]) -> int:
    days = set()
    for ts in timestamps:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            days.add(dt.date())
        except Exception:
            continue
    if not days:
        return 0
    today = datetime.now(timezone.utc).date()
    cursor = today if today in days else None
    if cursor is None:
        return 0
    streak = 0
    while cursor in days:
        streak += 1
        cursor = cursor.fromordinal(cursor.toordinal() - 1)
    return streak


def active_llm_provider() -> str:
    if LLM_PROVIDER in ("huggingface", "openai", "ollama"):
        return LLM_PROVIDER
    if LLM_API_URL or SPACE_API_KEY or LLM_API_KEY:
        return "openai"
    if HF_TOKEN:
        return "huggingface"
    return "ollama"


def active_cloud_model_name(provider: str) -> str:
    if provider == "huggingface":
        return HF_CHAT_MODEL
    if provider == "openai":
        raw_llm_model = os.getenv("LLM_MODEL", "").strip()
        return MODEL_NAME if raw_llm_model in ("", "companion") else raw_llm_model
    return MODEL_NAME


async def generate_llm_reply(
    payload_messages: list[dict],
    timeout: float = 60.0,
) -> str:
    provider = active_llm_provider()

    if provider in ("huggingface", "openai"):
        url = LLM_API_URL or HF_ROUTER_URL
        model = active_cloud_model_name(provider)
        api_key = SPACE_API_KEY or LLM_API_KEY or HF_TOKEN
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={
                        "model": model,
                        "messages": payload_messages,
                        "max_tokens": 160,
                        "temperature": 0.7,
                        "stream": False,
                    },
                )
                if resp.status_code != 200:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Cloud LLM error ({resp.status_code}): {resp.text[:240]}",
                    )
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except httpx.RequestError:
            raise HTTPException(
                status_code=503,
                detail="Online Hugging Face model is unreachable right now.",
            )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                OLLAMA_URL,
                json={"model": MODEL_NAME, "messages": payload_messages, "stream": False},
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Ollama error: {resp.text}")
            return resp.json()["message"]["content"].strip()
    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Cloud chat engine is unreachable. Set HF_TOKEN or switch to On-Device mode.",
        )


# --- Health ---
@app.get("/")
def health_check():
    provider = active_llm_provider()
    return {
        "status": "ok",
        "model": active_cloud_model_name(provider),
        "llm_provider": provider,
        "version": "2.4.0",
        "database": db_backend_name(),
        "model_proxy_ready": bool(HF_TOKEN),
        "features": ["auth", "profile", "model_proxy", "sync", "moods", "memories", "insights", "chat", "journal"],
    }


# --- Auth Endpoints ---
@app.post("/auth/register", dependencies=[Depends(verify_app_secret)])
def register(req: RegisterRequest):
    email = req.email.strip().lower()
    if "@" not in email or len(email) < 5:
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")

    display_name = req.display_name.strip() or email.split("@")[0]
    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(req.password)

    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="An account with this email already exists")
        conn.execute(
            "INSERT INTO users (id, email, display_name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, email, display_name, pw_hash, now),
        )

    token = create_access_token(user_id, email, AUTH_SECRET)
    return {
        "token": token,
        "user": {"id": user_id, "email": email, "display_name": display_name},
    }


@app.post("/auth/login", dependencies=[Depends(verify_app_secret)])
def login(req: LoginRequest):
    email = req.email.strip().lower()
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, email, display_name, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if not row or not verify_password(req.password, row[3]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token(row[0], row[1], AUTH_SECRET)
    return {
        "token": token,
        "user": {"id": row[0], "email": row[1], "display_name": row[2]},
    }


@app.get("/auth/me", dependencies=[Depends(verify_app_secret)])
def get_me(authed: dict = Depends(require_user)):
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
            (authed["sub"],),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "user": {
            "id": row[0],
            "email": row[1],
            "display_name": row[2],
            "created_at": row[3],
        }
    }


@app.patch("/auth/me", dependencies=[Depends(verify_app_secret)])
def update_me(req: UpdateAccountRequest, authed: dict = Depends(require_user)):
    display_name = req.display_name.strip()
    if not display_name or len(display_name) > 80:
        raise HTTPException(
            status_code=400, detail="Display name must be between 1 and 80 characters"
        )
    with get_db() as conn:
        conn.execute(
            "UPDATE users SET display_name = ? WHERE id = ?",
            (display_name, authed["sub"]),
        )
        row = conn.execute(
            "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
            (authed["sub"],),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "user": {
            "id": row[0],
            "email": row[1],
            "display_name": row[2],
            "created_at": row[3],
        }
    }


@app.post("/auth/change-password", dependencies=[Depends(verify_app_secret)])
def change_password(req: ChangePasswordRequest, authed: dict = Depends(require_user)):
    if len(req.new_password) < 6:
        raise HTTPException(
            status_code=400, detail="New password must be at least 6 characters"
        )
    with get_db() as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE id = ?",
            (authed["sub"],),
        ).fetchone()
        if not row or not verify_password(req.current_password, row[0]):
            raise HTTPException(status_code=401, detail="Current password is incorrect")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(req.new_password), authed["sub"]),
        )
    return {"status": "password_updated"}


@app.delete("/auth/me", dependencies=[Depends(verify_app_secret)])
def delete_me(authed: dict = Depends(require_user)):
    uid = authed["sub"]
    with get_db() as conn:
        conn.execute("DELETE FROM messages WHERE user_id = ?", (uid,))
        conn.execute("DELETE FROM moods WHERE user_id = ?", (uid,))
        conn.execute("DELETE FROM journal WHERE user_id = ?", (uid,))
        conn.execute("DELETE FROM memories WHERE user_id = ?", (uid,))
        conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (uid,))
        conn.execute("DELETE FROM safety_plans WHERE user_id = ?", (uid,))
        cur = conn.execute("DELETE FROM users WHERE id = ?", (uid,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"deleted": uid}


# --- Server-Side Model Proxy (No HF Token Needed on Client) ---
@app.get("/models/manifest", dependencies=[Depends(verify_app_secret)])
def get_model_manifest():
    models = get_all_models()
    active = next((m for m in models if m["is_active"]), models[0] if models else None)
    return {
        "active_version": active["version"] if active else "v1",
        "active_model": {
            "version": active["version"],
            "filename": active["filename"],
            "size_mb": active["size_mb"],
            "release_notes": active["release_notes"],
            "updated_at": active["updated_at"],
        }
        if active
        else None,
        "proxy_configured": bool(HF_TOKEN),
        "models": [
            {
                "version": m["version"],
                "filename": m["filename"],
                "size_mb": m["size_mb"],
                "release_notes": m["release_notes"],
                "is_active": m["is_active"],
                "updated_at": m["updated_at"],
            }
            for m in models
        ],
    }


@app.get("/models/{version}/download", dependencies=[Depends(verify_app_secret)])
async def proxy_model_download(version: str, request: Request):
    model = get_model_by_version(version)
    if not model:
        raise HTTPException(status_code=404, detail="Unknown model version")

    headers = {}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    range_header = request.headers.get("range")
    if range_header:
        headers["Range"] = range_header

    client = httpx.AsyncClient(timeout=None, follow_redirects=True)
    req = client.build_request("GET", model["url"], headers=headers)
    upstream = await client.send(req, stream=True)

    if upstream.status_code >= 400:
        detail = f"Upstream model download failed ({upstream.status_code}). Check HF_TOKEN on the server."
        await upstream.aclose()
        await client.aclose()
        raise HTTPException(status_code=502, detail=detail)

    async def stream_chunks():
        try:
            async for chunk in upstream.aiter_bytes(chunk_size=1024 * 256):
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    resp_headers = {
        "Content-Disposition": f'attachment; filename="{model["filename"]}"',
    }
    for h in ("content-length", "content-range", "accept-ranges"):
        if h in upstream.headers:
            resp_headers[h] = upstream.headers[h]

    return StreamingResponse(
        stream_chunks(),
        status_code=upstream.status_code,
        media_type="application/octet-stream",
        headers=resp_headers,
    )


# --- Chat & Sync ---
@app.post("/chat", dependencies=[Depends(verify_app_secret)])
async def chat(req: ChatRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    crisis = await run_safety_gate(req.message)
    if crisis:
        return crisis

    history = get_recent_context(uid, limit=10)
    payload_messages = (
        [{"role": "system", "content": build_system_prompt(uid, req.persona)}]
        + history
        + [{"role": "user", "content": req.message}]
    )

    reply = await generate_llm_reply(payload_messages, timeout=60.0)

    now = datetime.now(timezone.utc).isoformat()
    enc_user = encrypt(req.message)
    enc_reply = encrypt(reply)
    incoming_bytes = (
        len(uid) + len("user") + len(enc_user) + len(now)
        + len(uid) + len("assistant") + len(enc_reply) + len(now)
    )
    with get_db() as conn:
        enforce_storage_quota(conn, uid, incoming_bytes, auto_prune_messages=True)
        conn.executemany(
            "INSERT INTO messages (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [
                (uid, "user", enc_user, now),
                (uid, "assistant", enc_reply, now),
            ],
        )

    return {"is_crisis": False, "reply": reply}


@app.post("/sync", dependencies=[Depends(verify_app_secret)])
def sync_mobile_messages(req: SyncRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    rows = [(uid, m.role, encrypt(m.content), m.timestamp) for m in req.messages]
    incoming_bytes = sum(len(r[0]) + len(r[1]) + len(r[2]) + len(r[3]) for r in rows)
    with get_db() as conn:
        enforce_storage_quota(conn, uid, incoming_bytes, auto_prune_messages=True)
        conn.executemany(
            "INSERT INTO messages (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            rows,
        )
    return {"synced": len(req.messages)}


@app.get("/history/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_history(user_id: str, limit: int = 100, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    return {"messages": get_full_history(uid, limit=limit)}


@app.delete("/history/{user_id}", dependencies=[Depends(verify_app_secret)])
def delete_history(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        cur = conn.execute("DELETE FROM messages WHERE user_id = ?", (uid,))
    return {"deleted": cur.rowcount}


# --- Mood Check-ins ---
@app.post("/moods", dependencies=[Depends(verify_app_secret)])
def sync_moods(req: MoodSyncRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    rows = [
        (
            uid,
            m.id,
            m.mood,
            encrypt(m.note) if m.note else None,
            json.dumps([t.strip() for t in (m.tags or []) if t.strip()][:6]),
            m.timestamp,
        )
        for m in req.moods
    ]
    incoming_bytes = sum(
        len(r[0]) + len(r[1]) + len(r[2]) + (len(r[3]) if r[3] else 0) + len(r[4]) + len(r[5])
        for r in rows
    )
    with get_db() as conn:
        enforce_storage_quota(conn, uid, incoming_bytes)
        conn.executemany(
            """
            INSERT INTO moods (user_id, client_id, mood, note, tags, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, client_id) DO UPDATE SET
                mood = excluded.mood,
                note = COALESCE(excluded.note, moods.note),
                tags = excluded.tags
            """,
            rows,
        )
    return {"synced": len(req.moods)}


@app.get("/moods/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_moods(user_id: str, limit: int = 50, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        rows = conn.execute(
            "SELECT client_id, mood, note, tags, timestamp FROM moods WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (uid, limit),
        ).fetchall()
    result = []
    for r in rows:
        try:
            tags = json.loads(r[3]) if r[3] else []
            if not isinstance(tags, list):
                tags = []
        except Exception:
            tags = []
        result.append(
            {
                "id": r[0],
                "mood": r[1],
                "note": decrypt(r[2]) if r[2] else None,
                "tags": tags,
                "timestamp": r[4],
            }
        )
    return {"moods": result}


@app.delete("/moods/{user_id}", dependencies=[Depends(verify_app_secret)])
def delete_moods(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        cur = conn.execute("DELETE FROM moods WHERE user_id = ?", (uid,))
    return {"deleted": cur.rowcount}


# --- Companion Memory ---
@app.get("/memories/{user_id}", dependencies=[Depends(verify_app_secret)])
def list_memories(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    return {"memories": get_user_memories(uid)}


@app.post("/memories", dependencies=[Depends(verify_app_secret)])
def add_memory(req: MemoryCreateRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    fact = req.fact.strip()
    if not fact:
        raise HTTPException(status_code=400, detail="Memory fact cannot be empty")
    now = datetime.now(timezone.utc).isoformat()
    enc_fact = encrypt(fact)
    incoming_bytes = len(uid) + len(req.category) + len(enc_fact) + len(now)
    with get_db() as conn:
        enforce_storage_quota(conn, uid, incoming_bytes, auto_prune_messages=True)
        memory_id = conn.insert_returning_id(
            "INSERT INTO memories (user_id, category, fact, created_at, pinned) VALUES (?, ?, ?, ?, ?)",
            (uid, req.category, enc_fact, now, 1 if req.pinned else 0),
        )
        _prune_user_memories_if_needed(conn, uid)
    return {
        "memory": {
            "id": memory_id,
            "category": req.category,
            "fact": fact,
            "created_at": now,
            "pinned": bool(req.pinned),
        }
    }


@app.patch("/memories/{user_id}/{memory_id}", dependencies=[Depends(verify_app_secret)])
def update_memory(
    user_id: str,
    memory_id: int,
    req: MemoryUpdateRequest,
    authed: Optional[dict] = Depends(get_optional_user),
):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, category, fact, created_at, pinned FROM memories WHERE id = ? AND user_id = ?",
            (memory_id, uid),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Memory not found")
        next_cat = req.category if req.category is not None else row[1]
        next_fact = req.fact.strip() if req.fact is not None else decrypt(row[2])
        if not next_fact:
            raise HTTPException(status_code=400, detail="Memory fact cannot be empty")
        next_pinned = bool(req.pinned) if req.pinned is not None else bool(row[4])
        conn.execute(
            "UPDATE memories SET category = ?, fact = ?, pinned = ? WHERE id = ? AND user_id = ?",
            (next_cat, encrypt(next_fact), 1 if next_pinned else 0, memory_id, uid),
        )
    return {
        "memory": {
            "id": memory_id,
            "category": next_cat,
            "fact": next_fact,
            "created_at": row[3],
            "pinned": next_pinned,
        }
    }


@app.delete("/memories/{user_id}/{memory_id}", dependencies=[Depends(verify_app_secret)])
def remove_memory(user_id: str, memory_id: int, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM memories WHERE id = ? AND user_id = ?",
            (memory_id, uid),
        )
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": memory_id}


@app.delete("/memories/{user_id}", dependencies=[Depends(verify_app_secret)])
def clear_all_memories(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        cur = conn.execute("DELETE FROM memories WHERE user_id = ?", (uid,))
    return {"deleted": cur.rowcount}


# --- User Setup & Personalization Profile (Memory Context) ---
@app.get("/profile/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_profile(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    return {"profile": get_user_profile(uid)}


@app.post("/profile", dependencies=[Depends(verify_app_secret)])
def save_profile(req: UserProfileRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    profile = upsert_user_profile(uid, req)
    record_log(
        "info",
        "profile",
        f"Saved personalization profile for {uid[:8]} (onboarded={profile['onboarding_completed']})",
    )
    return {"profile": profile}


# --- Personal Safety Plan ---
@app.get("/safety-plan/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_safety_plan(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    return {"safety_plan": get_user_safety_plan(uid)}


@app.post("/safety-plan", dependencies=[Depends(verify_app_secret)])
def save_safety_plan(req: SafetyPlanRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    plan = upsert_user_safety_plan(uid, req)
    return {"safety_plan": plan}


# --- AI Insights & Summary ---
@app.get("/insights/{user_id}", dependencies=[Depends(verify_app_secret)])
async def get_insights(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        mood_rows = conn.execute(
            "SELECT mood, timestamp FROM moods WHERE user_id = ? ORDER BY id DESC LIMIT 30",
            (uid,),
        ).fetchall()
        msg_count = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE user_id = ?",
            (uid,),
        ).fetchone()[0]

    counts = dict(Counter(r[0] for r in mood_rows))
    top_mood = max(counts, key=counts.get) if counts else None
    streak_days = compute_streak_days([r[1] for r in mood_rows])

    if not mood_rows:
        summary = "No check-ins yet. Log how you feel on the Today tab and patterns will show up here."
    else:
        share = round(100 * counts[top_mood] / len(mood_rows))
        summary = (
            f"{top_mood.capitalize()} came up in {share}% of your last {len(mood_rows)} check-ins."
        )
        try:
            prompt = (
                f"Mood check-in counts (most recent 30): {counts}. "
                "In two plain sentences, say what stands out in these numbers. "
                "Be specific and factual. No praise, no advice, no emoji."
            )
            ai_text = await generate_llm_reply(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                timeout=8.0,
            )
            if ai_text:
                summary = ai_text.replace("\u2014", ", ")
        except Exception:
            pass

    return {
        "total_messages": msg_count,
        "total_moods": len(mood_rows),
        "streak_days": streak_days,
        "mood_counts": counts,
        "top_mood": top_mood,
        "summary": summary,
    }


# --- Journal ---
@app.post("/journal", dependencies=[Depends(verify_app_secret)])
def sync_journal(req: JournalSyncRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    rows = [(uid, e.id, encrypt(e.body), e.createdAt, e.updatedAt) for e in req.entries]
    incoming_bytes = sum(
        len(r[0]) + len(r[1]) + len(r[2]) + len(r[3]) + len(r[4]) for r in rows
    )
    with get_db() as conn:
        # Subtract bytes of any entries being updated in-place so edits aren't double-counted
        existing_bytes = 0
        for e in req.entries:
            row = conn.execute(
                """
                SELECT LENGTH(user_id) + LENGTH(client_id) + LENGTH(body) + LENGTH(created_at) + LENGTH(updated_at)
                FROM journal WHERE user_id = ? AND client_id = ?
                """,
                (uid, e.id),
            ).fetchone()
            if row and row[0]:
                existing_bytes += int(row[0])
        enforce_storage_quota(
            conn, uid, incoming_bytes, subtract_bytes=existing_bytes
        )
        conn.executemany(
            """
            INSERT INTO journal (user_id, client_id, body, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, client_id) DO UPDATE SET
                body = excluded.body,
                updated_at = excluded.updated_at
            WHERE excluded.updated_at > journal.updated_at
            """,
            rows,
        )
    return {"synced": len(req.entries)}


# --- User Storage Quota ---
@app.get("/storage/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_user_storage(user_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    return get_user_storage_usage(uid)


@app.get("/journal/{user_id}", dependencies=[Depends(verify_app_secret)])
def list_journal(user_id: str, limit: int = 200, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT client_id, body, created_at, updated_at FROM journal
            WHERE user_id = ? ORDER BY created_at DESC LIMIT ?
            """,
            (uid, limit),
        ).fetchall()
    return {
        "entries": [
            {"id": r[0], "body": decrypt(r[1]), "createdAt": r[2], "updatedAt": r[3]}
            for r in rows
        ]
    }


@app.delete("/journal/{user_id}/{entry_id}", dependencies=[Depends(verify_app_secret)])
def delete_journal_entry(user_id: str, entry_id: str, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM journal WHERE user_id = ? AND client_id = ?",
            (uid, entry_id),
        )
    return {"deleted": cur.rowcount}


# --- Developer Admin API (for H:\companion-admin) ---
class AdminModelUpsert(BaseModel):
    version: str
    filename: str
    url: str
    size_mb: int = 1930
    release_notes: str = ""
    activate: bool = False


@app.get("/admin/overview", dependencies=[Depends(verify_admin_key)])
def admin_overview():
    with get_db() as conn:
        users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        messages_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        moods_count = conn.execute("SELECT COUNT(*) FROM moods").fetchone()[0]
        journal_count = conn.execute("SELECT COUNT(*) FROM journal").fetchone()[0]
        memories_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        profiles_count = conn.execute(
            "SELECT COUNT(*) FROM user_profiles WHERE onboarding_completed = 1"
        ).fetchone()[0]
        safety_plans_count = conn.execute(
            "SELECT COUNT(*) FROM safety_plans"
        ).fetchone()[0]
        pinned_memories_count = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE pinned = 1"
        ).fetchone()[0]
    models = get_all_models()
    active = next((m for m in models if m["is_active"]), None)
    return {
        "database": db_backend_name(),
        "hf_token_configured": bool(HF_TOKEN),
        "ollama_model": MODEL_NAME,
        "counts": {
            "users": users_count,
            "messages": messages_count,
            "moods": moods_count,
            "journal": journal_count,
            "memories": memories_count,
            "profiles": profiles_count,
            "safety_plans": safety_plans_count,
            "pinned_memories": pinned_memories_count,
        },
        "active_model": active,
    }


@app.get("/admin/users", dependencies=[Depends(verify_admin_key)])
def admin_list_users():
    with get_db() as conn:
        users = conn.execute(
            "SELECT id, email, display_name, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
        result = []
        for u in users:
            uid = u[0]
            storage = _query_user_storage_usage(conn, uid)
            prof = get_user_profile(uid)
            result.append(
                {
                    "id": uid,
                    "email": u[1],
                    "display_name": u[2],
                    "created_at": u[3],
                    "messages": storage["counts"]["messages"],
                    "moods": storage["counts"]["moods"],
                    "journal": storage["counts"]["journal"],
                    "memories": storage["counts"]["memories"],
                    "storage_bytes": storage["used_bytes"],
                    "storage_limit_bytes": storage["limit_bytes"],
                    "storage_percent": storage["percent_used"],
                    "onboarding_completed": bool(prof and prof["onboarding_completed"]),
                    "profile_filled": has_profile_details(prof),
                    "support_style": prof["support_style"] if prof else "warm",
                    "preferred_name": prof["preferred_name"] if prof else "",
                    "focus_areas": prof["focus_areas"] if prof else [],
                }
            )
    return {"users": result}


@app.delete("/admin/users/{user_id}", dependencies=[Depends(verify_admin_key)])
def admin_delete_user(user_id: str):
    with get_db() as conn:
        conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM moods WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM journal WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM safety_plans WHERE user_id = ?", (user_id,))
        cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"deleted": user_id}


@app.get("/admin/models", dependencies=[Depends(verify_admin_key)])
def admin_list_models():
    return {"models": get_all_models()}


@app.post("/admin/models", dependencies=[Depends(verify_admin_key)])
def admin_upsert_model(req: AdminModelUpsert):
    version = req.version.strip()
    if not version or "/" in version:
        raise HTTPException(status_code=400, detail="Invalid version identifier")
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        if req.activate:
            conn.execute("UPDATE models SET is_active = 0")
        conn.execute(
            """
            INSERT INTO models (version, filename, url, size_mb, release_notes, is_active, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version) DO UPDATE SET
                filename = excluded.filename,
                url = excluded.url,
                size_mb = excluded.size_mb,
                release_notes = excluded.release_notes,
                is_active = CASE WHEN excluded.is_active = 1 THEN 1 ELSE models.is_active END,
                updated_at = excluded.updated_at
            """,
            (
                version,
                req.filename.strip() or f"companion-{version}.gguf",
                req.url.strip(),
                req.size_mb,
                req.release_notes.strip(),
                1 if req.activate else 0,
                now,
            ),
        )
    return {"model": get_model_by_version(version)}


@app.post("/admin/models/{version}/activate", dependencies=[Depends(verify_admin_key)])
def admin_activate_model(version: str):
    model = get_model_by_version(version)
    if not model:
        raise HTTPException(status_code=404, detail="Model version not found")
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        conn.execute("UPDATE models SET is_active = 0")
        conn.execute(
            "UPDATE models SET is_active = 1, updated_at = ? WHERE version = ?",
            (now, version),
        )
    return {"active_version": version}


@app.delete("/admin/models/{version}", dependencies=[Depends(verify_admin_key)])
def admin_delete_model(version: str):
    model = get_model_by_version(version)
    if not model:
        raise HTTPException(status_code=404, detail="Model version not found")
    if model["is_active"]:
        raise HTTPException(status_code=400, detail="Activate another model before deleting this one")
    with get_db() as conn:
        conn.execute("DELETE FROM models WHERE version = ?", (version,))
    return {"deleted": version}


class AdminPasswordReset(BaseModel):
    new_password: str


class AdminLlmTest(BaseModel):
    prompt: str = "Say hello in one short sentence."
    persona: str = "warm"
    system_prompt: Optional[str] = None


class AdminCreateUser(BaseModel):
    email: str
    password: str
    display_name: str = ""


class AdminUpdateUser(BaseModel):
    display_name: Optional[str] = None
    email: Optional[str] = None


class AdminSafetyTest(BaseModel):
    text: str


@app.get("/admin/analytics", dependencies=[Depends(verify_admin_key)])
def admin_analytics():
    with get_db() as conn:
        mood_rows = conn.execute("SELECT mood FROM moods").fetchall()
        msg_rows = conn.execute("SELECT timestamp FROM messages ORDER BY id DESC LIMIT 500").fetchall()
        user_rows = conn.execute("SELECT created_at FROM users").fetchall()

    mood_counts = dict(Counter(r[0] for r in mood_rows))

    now = datetime.now(timezone.utc)
    def within_days(ts: str, days: int) -> bool:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return (now - dt).total_seconds() <= days * 86400
        except Exception:
            return False

    msgs_7d = sum(1 for r in msg_rows if within_days(r[0], 7))
    users_7d = sum(1 for r in user_rows if within_days(r[0], 7))
    return {
        "mood_distribution": mood_counts,
        "messages_last_7d": msgs_7d,
        "new_users_last_7d": users_7d,
    }


@app.post("/admin/users/{user_id}/reset-password", dependencies=[Depends(verify_admin_key)])
def admin_reset_password(user_id: str, req: AdminPasswordReset):
    if len(req.new_password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    pw_hash = hash_password(req.new_password)
    with get_db() as conn:
        cur = conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (pw_hash, user_id),
        )
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"updated": user_id}


@app.delete("/admin/users/{user_id}/data", dependencies=[Depends(verify_admin_key)])
def admin_wipe_user_data(user_id: str):
    with get_db() as conn:
        conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM moods WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM journal WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
    return {"wiped_data_for": user_id}


@app.post("/admin/users/{user_id}/reset-onboarding", dependencies=[Depends(verify_admin_key)])
def admin_reset_onboarding(user_id: str):
    with get_db() as conn:
        user = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE user_profiles SET onboarding_completed = 0, updated_at = ? WHERE user_id = ?",
            (now, user_id),
        )
    record_log("info", "admin", f"Reset onboarding for {user_id[:8]}")
    return {"reset_onboarding_for": user_id}


@app.post("/admin/test-llm", dependencies=[Depends(verify_admin_key)])
async def admin_test_llm(req: AdminLlmTest):
    persona_key = req.persona if req.persona in PERSONA_INSTRUCTIONS else "warm"
    base_sys = (req.system_prompt or "").strip() or SYSTEM_PROMPT
    sys_msg = f"{base_sys} {PERSONA_INSTRUCTIONS[persona_key]}"
    provider = active_llm_provider()
    reply = await generate_llm_reply(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": req.prompt},
        ],
        timeout=30.0,
    )
    return {
        "provider": provider,
        "model": active_cloud_model_name(provider),
        "persona": persona_key,
        "reply": reply,
    }


@app.get("/admin/logs", dependencies=[Depends(verify_admin_key)])
def admin_get_logs(limit: int = 100, level: str = "all"):
    items = list(ACTIVITY_LOGS)
    if level in ("info", "warn", "error"):
        items = [x for x in items if x["level"] == level]
    return {
        "uptime_seconds": int(time.time() - SERVER_START_TIME),
        "total_buffered": len(ACTIVITY_LOGS),
        "logs": items[: max(1, min(limit, 250))],
    }


@app.delete("/admin/logs", dependencies=[Depends(verify_admin_key)])
def admin_clear_logs():
    ACTIVITY_LOGS.clear()
    record_log("info", "admin", "Activity logs cleared")
    return {"cleared": True}


@app.get("/admin/model-health", dependencies=[Depends(verify_admin_key)])
async def admin_model_health():
    models = get_all_models()
    active = next((m for m in models if m["is_active"]), None)
    if not active:
        return {"reachable": False, "error": "No active model configured"}

    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.head(active["url"], headers=headers)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        size_bytes = int(resp.headers.get("content-length", "0") or "0")
        ok = resp.status_code < 400
        record_log(
            "info" if ok else "warn",
            "model",
            f"Model {active['version']} HEAD check -> {resp.status_code} ({elapsed_ms}ms)",
            status=resp.status_code,
            duration_ms=elapsed_ms,
        )
        return {
            "version": active["version"],
            "filename": active["filename"],
            "url": active["url"],
            "reachable": ok,
            "http_status": resp.status_code,
            "latency_ms": elapsed_ms,
            "size_mb": round(size_bytes / (1024 * 1024)) if size_bytes else active["size_mb"],
            "hf_token_configured": bool(HF_TOKEN),
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        record_log("error", "model", f"Model {active['version']} health check failed: {type(exc).__name__}")
        return {
            "version": active["version"],
            "reachable": False,
            "latency_ms": elapsed_ms,
            "error": str(exc),
            "hf_token_configured": bool(HF_TOKEN),
        }


@app.get("/admin/models/{version}/health", dependencies=[Depends(verify_admin_key)])
async def admin_model_version_health(version: str):
    model = get_model_by_version(version)
    if not model:
        raise HTTPException(status_code=404, detail="Model version not found")

    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.head(model["url"], headers=headers)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        size_bytes = int(resp.headers.get("content-length", "0") or "0")
        ok = resp.status_code < 400
        record_log(
            "info" if ok else "warn",
            "model",
            f"Model {version} probe -> {resp.status_code} ({elapsed_ms}ms)",
            status=resp.status_code,
            duration_ms=elapsed_ms,
        )
        return {
            "version": model["version"],
            "filename": model["filename"],
            "url": model["url"],
            "reachable": ok,
            "http_status": resp.status_code,
            "latency_ms": elapsed_ms,
            "size_mb": round(size_bytes / (1024 * 1024)) if size_bytes else model["size_mb"],
            "hf_token_configured": bool(HF_TOKEN),
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "version": model["version"],
            "reachable": False,
            "latency_ms": elapsed_ms,
            "error": str(exc),
            "hf_token_configured": bool(HF_TOKEN),
        }


@app.post("/admin/users", dependencies=[Depends(verify_admin_key)])
def admin_create_user(req: AdminCreateUser):
    email = req.email.strip().lower()
    if "@" not in email or len(email) < 5:
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")

    display_name = req.display_name.strip() or email.split("@")[0]
    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(req.password)

    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="Email is already registered")
        conn.execute(
            "INSERT INTO users (id, email, password_hash, display_name, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, email, pw_hash, display_name, now),
        )
    record_log("info", "admin", f"Created user account {email}")
    return {
        "user": {
            "id": user_id,
            "email": email,
            "display_name": display_name,
            "created_at": now,
            "messages": 0,
            "moods": 0,
            "journal": 0,
            "memories": 0,
        }
    }


@app.patch("/admin/users/{user_id}", dependencies=[Depends(verify_admin_key)])
def admin_update_user(user_id: str, req: AdminUpdateUser):
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="User not found")

        new_email = req.email.strip().lower() if req.email is not None else row[1]
        new_name = req.display_name.strip() if req.display_name is not None else row[2]
        if "@" not in new_email or len(new_email) < 5:
            raise HTTPException(status_code=400, detail="Enter a valid email address")
        if new_email != row[1]:
            dup = conn.execute(
                "SELECT id FROM users WHERE email = ? AND id != ?",
                (new_email, user_id),
            ).fetchone()
            if dup:
                raise HTTPException(status_code=409, detail="Email is already in use")

        conn.execute(
            "UPDATE users SET email = ?, display_name = ? WHERE id = ?",
            (new_email, new_name, user_id),
        )
    record_log("info", "admin", f"Updated user {user_id[:8]}")
    return {
        "user": {
            "id": user_id,
            "email": new_email,
            "display_name": new_name,
            "created_at": row[3],
        }
    }


@app.get("/admin/users/{user_id}/summary", dependencies=[Depends(verify_admin_key)])
def admin_user_summary(user_id: str):
    with get_db() as conn:
        user = conn.execute(
            "SELECT id, email, display_name, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        last_msg = conn.execute(
            "SELECT timestamp FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        mood_rows = conn.execute(
            "SELECT mood, timestamp, tags FROM moods WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        mem_rows = conn.execute(
            "SELECT category, pinned FROM memories WHERE user_id = ?",
            (user_id,),
        ).fetchall()
        jrnl_last = conn.execute(
            "SELECT updated_at FROM journal WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        has_safety_plan = bool(
            conn.execute(
                "SELECT 1 FROM safety_plans WHERE user_id = ?", (user_id,)
            ).fetchone()
        )
        storage = _query_user_storage_usage(conn, user_id)

    mood_breakdown = dict(Counter(r[0] for r in mood_rows))
    tag_counter: Counter = Counter()
    for r in mood_rows:
        try:
            for t in json.loads(r[2]) if r[2] else []:
                if isinstance(t, str) and t.strip():
                    tag_counter[t.strip()] += 1
        except Exception:
            pass
    memory_categories = dict(Counter(r[0] for r in mem_rows))
    pinned_memories = sum(1 for r in mem_rows if r[1])
    prof = get_user_profile(user_id)
    return {
        "user": {
            "id": user[0],
            "email": user[1],
            "display_name": user[2],
            "created_at": user[3],
        },
        "last_message_at": last_msg[0] if last_msg else None,
        "last_mood": {"mood": mood_rows[0][0], "timestamp": mood_rows[0][1]} if mood_rows else None,
        "last_journal_at": jrnl_last[0] if jrnl_last else None,
        "mood_breakdown": mood_breakdown,
        "top_mood_tags": dict(tag_counter.most_common(6)),
        "memory_categories": memory_categories,
        "pinned_memories": pinned_memories,
        "has_safety_plan": has_safety_plan,
        "storage": storage,
        "profile": {
            "preferred_name": prof["preferred_name"],
            "pronouns": prof["pronouns"],
            "focus_areas": prof["focus_areas"],
            "support_style": prof["support_style"],
            "onboarding_completed": prof["onboarding_completed"],
            "profile_filled": has_profile_details(prof),
            "has_triggers": bool(prof["triggers_to_avoid"]),
            "has_coping": bool(prof["coping_preferences"]),
            "has_about_me": bool(prof["about_me"]),
            "updated_at": prof["updated_at"],
        }
        if prof
        else None,
    }


@app.post("/admin/test-safety", dependencies=[Depends(verify_admin_key)])
async def admin_test_safety(req: AdminSafetyTest):
    result = await run_safety_gate(req.text)
    return {
        "triggered": bool(result),
        "reply": result["reply"] if result else None,
        "resources": result["resources"] if result else [],
    }


@app.get("/admin/config", dependencies=[Depends(verify_admin_key)])
def admin_config():
    provider = active_llm_provider()
    endpoint = ""
    if provider == "openai":
        endpoint = (LLM_API_URL or HF_ROUTER_URL).split("/v4/")[0].split("/v1/")[0]
    elif provider == "huggingface":
        endpoint = HF_ROUTER_URL.split("/v4/")[0].split("/v1/")[0]
    elif provider == "ollama":
        endpoint = OLLAMA_URL.split("/api/")[0]

    return {
        "version": "2.4.0",
        "uptime_seconds": int(time.time() - SERVER_START_TIME),
        "database": db_backend_name(),
        "is_remote_db": IS_REMOTE_DB,
        "llm_provider": provider,
        "model_name": active_cloud_model_name(provider),
        "llm_endpoint_host": endpoint,
        "allowed_origins": ALLOWED_ORIGINS,
        "personas": list(PERSONA_INSTRUCTIONS.keys()),
        "user_storage_limit_mb": round(USER_STORAGE_LIMIT_BYTES / (1024 * 1024), 1),
        "max_user_memories": MAX_USER_MEMORIES,
        "flags": {
            "hf_token": bool(HF_TOKEN),
            "encryption_key_env": bool(os.getenv("ENCRYPTION_KEY", "").strip()),
            "auth_secret_env": bool(os.getenv("AUTH_SECRET", "").strip()),
            "app_shared_secret": bool(APP_SHARED_SECRET),
            "admin_api_key": bool(ADMIN_API_KEY),
            "llm_api_url": bool(LLM_API_URL),
        },
    }


@app.get("/admin/db-stats", dependencies=[Depends(verify_admin_key)])
def admin_db_stats():
    t0 = time.perf_counter()
    with get_db() as conn:
        conn.execute("SELECT 1").fetchone()
        tables = {}
        for tbl in ("users", "messages", "moods", "journal", "memories", "user_profiles", "safety_plans", "models"):
            tables[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "database": db_backend_name(),
        "is_remote_db": IS_REMOTE_DB,
        "latency_ms": latency_ms,
        "tables": tables,
        "total_rows": sum(tables.values()),
    }


@app.get("/admin/export", dependencies=[Depends(verify_admin_key)])
def admin_export_snapshot():
    with get_db() as conn:
        users = conn.execute(
            "SELECT id, email, display_name, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
        mood_rows = conn.execute("SELECT mood FROM moods").fetchall()
        tables = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("users", "messages", "moods", "journal", "memories", "user_profiles", "safety_plans", "models")
        }
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "version": "2.4.0",
        "database": db_backend_name(),
        "tables": tables,
        "mood_distribution": dict(Counter(r[0] for r in mood_rows)),
        "models": get_all_models(),
        "users": [
            {"id": u[0], "email": u[1], "display_name": u[2], "created_at": u[3]}
            for u in users
        ],
    }


# --- Push & Admin Broadcast Notifications ---
class PushTokenRegisterRequest(BaseModel):
    user_id: str = ""
    token: str
    platform: str = "unknown"


class AdminSendNotificationRequest(BaseModel):
    title: str
    body: str
    target_user_id: str = "all"


@app.post("/notifications/register-token", dependencies=[Depends(verify_app_secret)])
def register_push_token(
    req: PushTokenRegisterRequest,
    authed: Optional[dict] = Depends(get_optional_user),
):
    uid = resolve_user_id(req.user_id, authed)
    token = req.token.strip()
    if not token or len(token) < 12:
        raise HTTPException(status_code=400, detail="Valid push token is required")
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO push_tokens (token, user_id, platform, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(token) DO UPDATE SET
                user_id = excluded.user_id,
                platform = excluded.platform,
                updated_at = excluded.updated_at
            """,
            (token, uid, (req.platform or "unknown").strip()[:24], now),
        )
    return {"registered": True, "user_id": uid}


@app.get("/notifications/inbox", dependencies=[Depends(verify_app_secret)])
def get_notification_inbox(
    user_id: str = "",
    limit: int = 15,
    authed: Optional[dict] = Depends(get_optional_user),
):
    uid = resolve_user_id(user_id, authed) if (user_id or authed) else ""
    lim = max(1, min(limit, 50))
    with get_db() as conn:
        if uid:
            rows = conn.execute(
                """
                SELECT id, target_user_id, title, body, created_at
                FROM announcements
                WHERE target_user_id = 'all' OR target_user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (uid, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, target_user_id, title, body, created_at
                FROM announcements
                WHERE target_user_id = 'all'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
    return {
        "notifications": [
            {
                "id": r[0],
                "target_user_id": r[1],
                "title": r[2],
                "body": r[3],
                "created_at": r[4],
            }
            for r in rows
        ]
    }


@app.get("/admin/notifications", dependencies=[Depends(verify_admin_key)])
def admin_list_notifications(limit: int = 30):
    lim = max(1, min(limit, 100))
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, target_user_id, title, body, created_at
            FROM announcements
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()
        token_count = conn.execute("SELECT COUNT(*) FROM push_tokens").fetchone()[0]
    return {
        "registered_devices": int(token_count),
        "notifications": [
            {
                "id": r[0],
                "target_user_id": r[1],
                "title": r[2],
                "body": r[3],
                "created_at": r[4],
            }
            for r in rows
        ],
    }


@app.post("/admin/notifications/send", dependencies=[Depends(verify_admin_key)])
async def admin_send_notification(req: AdminSendNotificationRequest):
    title = req.title.strip()
    body = req.body.strip()
    target = (req.target_user_id or "all").strip() or "all"
    if not title or not body:
        raise HTTPException(status_code=400, detail="Title and body are required")

    ann_id = f"ann-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
    now = datetime.now(timezone.utc).isoformat()

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO announcements (id, target_user_id, title, body, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ann_id, target, title, body, now),
        )
        if target == "all":
            token_rows = conn.execute("SELECT token FROM push_tokens").fetchall()
        else:
            token_rows = conn.execute(
                "SELECT token FROM push_tokens WHERE user_id = ?", (target,)
            ).fetchall()

    tokens = [r[0] for r in token_rows if r[0]]
    expo_sent = 0
    expo_errors: List[str] = []

    if tokens:
        messages = [
            {
                "to": t,
                "sound": "default",
                "title": title,
                "body": body,
                "data": {"announcement_id": ann_id, "target": target},
            }
            for t in tokens
        ]
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                # Expo Push API accepts up to 100 messages per batch
                for i in range(0, len(messages), 100):
                    batch = messages[i : i + 100]
                    resp = await client.post(
                        "https://exp.host/--/api/v2/push/send",
                        headers={
                            "Accept": "application/json",
                            "Content-Type": "application/json",
                        },
                        json=batch,
                    )
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        for item in data:
                            if item.get("status") == "ok":
                                expo_sent += 1
                            else:
                                expo_errors.append(
                                    str(item.get("message") or item.get("details") or "push error")
                                )
                    else:
                        expo_errors.append(f"Expo Push HTTP {resp.status_code}")
        except Exception as exc:
            expo_errors.append(str(exc)[:180])

    record_log(
        "info",
        "admin",
        f"Notification sent ({target}): {title[:40]} · {expo_sent}/{len(tokens)} push",
    )
    return {
        "id": ann_id,
        "target_user_id": target,
        "title": title,
        "body": body,
        "created_at": now,
        "tokens_targeted": len(tokens),
        "expo_sent": expo_sent,
        "expo_errors": expo_errors[:5],
    }


@app.delete("/admin/notifications/{announcement_id}", dependencies=[Depends(verify_admin_key)])
def admin_delete_notification(announcement_id: str):
    with get_db() as conn:
        cur = conn.execute("DELETE FROM announcements WHERE id = ?", (announcement_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Notification not found")
    return {"deleted": announcement_id}
