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
app = FastAPI(title="AI Companion API", version="2.2.0")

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
MODEL_NAME = os.getenv("MODEL_NAME", "companion")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
LLM_API_URL = os.getenv("LLM_API_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "Atchyuteswar/ai-companion-qwen2.5-3b").strip()
HF_ROUTER_URL = os.getenv(
    "HF_ROUTER_URL", "https://router.huggingface.co/v1/chat/completions"
).strip()
APP_SHARED_SECRET = os.getenv("APP_SHARED_SECRET", "")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()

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


# --- Helpers ---
def encrypt(text: str) -> str:
    return fernet.encrypt(text.encode()).decode()


def decrypt(token: str) -> str:
    return fernet.decrypt(token.encode()).decode()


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
            "SELECT id, category, fact, created_at FROM memories WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [
        {"id": r[0], "category": r[1], "fact": decrypt(r[2]), "created_at": r[3]}
        for r in rows
    ]


def build_system_prompt(user_id: str, persona: str = "warm") -> str:
    tone = PERSONA_INSTRUCTIONS.get(persona, PERSONA_INSTRUCTIONS["warm"])
    base = f"{SYSTEM_PROMPT} {tone}"
    memories = get_user_memories(user_id)
    if not memories:
        return base
    facts = "\n".join(f"- [{m['category']}] {m['fact']}" for m in memories[:12])
    return f"{base}\n\nThings the user asked you to remember:\n{facts}"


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
    if LLM_API_URL:
        return "openai"
    if HF_TOKEN:
        return "huggingface"
    return "ollama"


async def generate_llm_reply(
    payload_messages: list[dict], timeout: float = 60.0
) -> str:
    provider = active_llm_provider()

    if provider in ("huggingface", "openai"):
        url = LLM_API_URL or HF_ROUTER_URL
        api_key = LLM_API_KEY or HF_TOKEN
        model = HF_CHAT_MODEL if provider == "huggingface" else (os.getenv("LLM_MODEL") or HF_CHAT_MODEL)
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
                        "max_tokens": 220,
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
        "model": HF_CHAT_MODEL if provider == "huggingface" else MODEL_NAME,
        "llm_provider": provider,
        "version": "2.3.0",
        "database": db_backend_name(),
        "model_proxy_ready": bool(HF_TOKEN),
        "features": ["auth", "model_proxy", "sync", "moods", "memories", "insights", "chat", "journal"],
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
    with get_db() as conn:
        conn.executemany(
            "INSERT INTO messages (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [
                (uid, "user", encrypt(req.message), now),
                (uid, "assistant", encrypt(reply), now),
            ],
        )

    return {"is_crisis": False, "reply": reply}


@app.post("/sync", dependencies=[Depends(verify_app_secret)])
def sync_mobile_messages(req: SyncRequest, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(req.user_id, authed)
    with get_db() as conn:
        conn.executemany(
            "INSERT INTO messages (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [(uid, m.role, encrypt(m.content), m.timestamp) for m in req.messages],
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
    with get_db() as conn:
        conn.executemany(
            """
            INSERT INTO moods (user_id, client_id, mood, note, timestamp)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, client_id) DO UPDATE SET
                mood = excluded.mood,
                note = COALESCE(excluded.note, moods.note)
            """,
            [
                (
                    uid,
                    m.id,
                    m.mood,
                    encrypt(m.note) if m.note else None,
                    m.timestamp,
                )
                for m in req.moods
            ],
        )
    return {"synced": len(req.moods)}


@app.get("/moods/{user_id}", dependencies=[Depends(verify_app_secret)])
def get_moods(user_id: str, limit: int = 50, authed: Optional[dict] = Depends(get_optional_user)):
    uid = resolve_user_id(user_id, authed)
    with get_db() as conn:
        rows = conn.execute(
            "SELECT client_id, mood, note, timestamp FROM moods WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (uid, limit),
        ).fetchall()
    return {
        "moods": [
            {
                "id": r[0],
                "mood": r[1],
                "note": decrypt(r[2]) if r[2] else None,
                "timestamp": r[3],
            }
            for r in rows
        ]
    }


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
    with get_db() as conn:
        memory_id = conn.insert_returning_id(
            "INSERT INTO memories (user_id, category, fact, created_at) VALUES (?, ?, ?, ?)",
            (uid, req.category, encrypt(fact), now),
        )
    return {
        "memory": {
            "id": memory_id,
            "category": req.category,
            "fact": fact,
            "created_at": now,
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
    with get_db() as conn:
        conn.executemany(
            """
            INSERT INTO journal (user_id, client_id, body, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, client_id) DO UPDATE SET
                body = excluded.body,
                updated_at = excluded.updated_at
            WHERE excluded.updated_at > journal.updated_at
            """,
            [
                (uid, e.id, encrypt(e.body), e.createdAt, e.updatedAt)
                for e in req.entries
            ],
        )
    return {"synced": len(req.entries)}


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
            msg_c = conn.execute("SELECT COUNT(*) FROM messages WHERE user_id = ?", (uid,)).fetchone()[0]
            mood_c = conn.execute("SELECT COUNT(*) FROM moods WHERE user_id = ?", (uid,)).fetchone()[0]
            jrnl_c = conn.execute("SELECT COUNT(*) FROM journal WHERE user_id = ?", (uid,)).fetchone()[0]
            mem_c = conn.execute("SELECT COUNT(*) FROM memories WHERE user_id = ?", (uid,)).fetchone()[0]
            result.append(
                {
                    "id": uid,
                    "email": u[1],
                    "display_name": u[2],
                    "created_at": u[3],
                    "messages": msg_c,
                    "moods": mood_c,
                    "journal": jrnl_c,
                    "memories": mem_c,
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
    return {"wiped_data_for": user_id}


@app.post("/admin/test-llm", dependencies=[Depends(verify_admin_key)])
async def admin_test_llm(req: AdminLlmTest):
    persona_key = req.persona if req.persona in PERSONA_INSTRUCTIONS else "warm"
    base_sys = (req.system_prompt or "").strip() or SYSTEM_PROMPT
    sys_msg = f"{base_sys} {PERSONA_INSTRUCTIONS[persona_key]}"
    reply = await generate_llm_reply(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": req.prompt},
        ],
        timeout=30.0,
    )
    return {
        "provider": active_llm_provider(),
        "model": HF_CHAT_MODEL if active_llm_provider() == "huggingface" else MODEL_NAME,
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
            "SELECT mood, timestamp FROM moods WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        mem_rows = conn.execute(
            "SELECT category FROM memories WHERE user_id = ?",
            (user_id,),
        ).fetchall()
        jrnl_last = conn.execute(
            "SELECT updated_at FROM journal WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()

    mood_breakdown = dict(Counter(r[0] for r in mood_rows))
    memory_categories = dict(Counter(r[0] for r in mem_rows))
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
        "memory_categories": memory_categories,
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
    if provider == "openai" and LLM_API_URL:
        endpoint = LLM_API_URL.split("/v1/")[0]
    elif provider == "huggingface":
        endpoint = HF_ROUTER_URL.split("/v1/")[0]
    elif provider == "ollama":
        endpoint = OLLAMA_URL.split("/api/")[0]

    return {
        "version": "2.3.0",
        "uptime_seconds": int(time.time() - SERVER_START_TIME),
        "database": db_backend_name(),
        "is_remote_db": IS_REMOTE_DB,
        "llm_provider": provider,
        "model_name": HF_CHAT_MODEL if provider == "huggingface" else MODEL_NAME,
        "llm_endpoint_host": endpoint,
        "allowed_origins": ALLOWED_ORIGINS,
        "personas": list(PERSONA_INSTRUCTIONS.keys()),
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
        for tbl in ("users", "messages", "moods", "journal", "memories", "models"):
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
            for tbl in ("users", "messages", "moods", "journal", "memories", "models")
        }
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "version": "2.3.0",
        "database": db_backend_name(),
        "tables": tables,
        "mood_distribution": dict(Counter(r[0] for r in mood_rows)),
        "models": get_all_models(),
        "users": [
            {"id": u[0], "email": u[1], "display_name": u[2], "created_at": u[3]}
            for u in users
        ],
    }
