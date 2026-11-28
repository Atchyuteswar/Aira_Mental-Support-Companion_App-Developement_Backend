# Aira — Backend API

FastAPI backend for **Aira - Mental Support Companion**. Handles user authentication, encrypted sync for chat history, mood check-ins, journal entries, and personal memories, crisis-safety interception, tokenless OTA GGUF model distribution, Cloud LLM proxying, and the Operations Admin API.

---

## Features

- **Authentication (`auth.py`):** Email/password registration and login using `scrypt` password hashing and HMAC-SHA256 30-day Bearer tokens.
- **Encrypted User Data (`main.py`):** Fernet symmetric encryption at rest for messages, journal entries, mood notes, and personal memories.
- **Multi-Backend Database (`db.py`):**
  - **Turso (libSQL)** over Hrana v2 HTTP API (production).
  - **PostgreSQL** (`DATABASE_URL`) or **SQLite** (local dev & automated tests) fallback.
- **Crisis Safety (`safety.py`):** Real-time risk detection returning verified crisis helpline resources immediately before LLM invocation.
- **Cloud LLM Proxy:** OpenAI-compatible chat completions proxy (configured for Aira's Hugging Face Space serving `Atchyuteswar/ai-companion-qwen2.5-3b`) plus support for Hugging Face Router and Ollama.
- **OTA Model Registry & Streaming Proxy:** Publishes versioned GGUF model manifests (`/models/manifest`) and streams private Hugging Face GGUF weights (`/models/{version}/download`) with HTTP `Range` support so mobile clients never need an HF token.
- **Operations Admin API (`/admin/*`):** Overview metrics, analytics, user directory, password reset, user data deletion, OTA model management, model URL health checks, Cloud LLM live test (`/admin/test-llm`), and an in-memory live activity log stream (`/admin/logs`).

---

## Tech Stack

- **Runtime:** Python 3.11+, FastAPI (`>=0.115.0`), Uvicorn (`>=0.30.0`)
- **HTTP & Crypto:** `httpx`, `cryptography` (Fernet)
- **Database:** Turso (libSQL HTTP) / SQLite / PostgreSQL
- **Deployment:** Docker + Render (`render.yaml`, `Dockerfile`)

---

## Project Structure

```text
companion-backend/
├── main.py             # FastAPI app, routes, encryption, LLM proxy, OTA proxy, Admin API
├── db.py               # Turso Hrana v2 / Postgres / SQLite adapter + .env loader
├── auth.py             # scrypt password hashing + HMAC-SHA256 Bearer tokens
├── safety.py           # Crisis keyword & helpline safety layer
├── requirements.txt    # Production Python dependencies
├── requirements-dev.txt# Test dependencies (pytest)
├── Dockerfile          # Production container image
├── render.yaml         # Render deployment blueprint
├── DEPLOY.md           # Production deployment notes
└── tests/
    └── test_api.py     # Automated API & auth test suite
```

---

## Environment Variables

Configure these in `.env` (local) or Render Environment Settings (production):

| Variable | Required | Description |
| --- | --- | --- |
| `TURSO_DATABASE_URL` | Prod | Turso database URL (`libsql://...`) |
| `TURSO_AUTH_TOKEN` | Prod | Turso read/write auth token |
| `ENCRYPTION_KEY` | Yes | Fernet base64 key for encrypting user data at rest |
| `AUTH_SECRET` | Yes | Secret for signing Bearer session tokens |
| `ADMIN_API_KEY` | Yes | Key required in `X-Admin-Key` header for `/admin/*` endpoints |
| `APP_SECRET` | Optional | Optional shared secret (`X-App-Secret`) for mobile clients |
| `HF_TOKEN` | Yes | Hugging Face token for streaming private GGUF weights / HF inference |
| `LLM_PROVIDER` | Yes | `openai` (HF Space / OpenAI-compatible), `huggingface`, or `ollama` |
| `OPENAI_BASE_URL` | If `openai` | OpenAI-compatible completions endpoint (e.g., HF Space `/v1/chat/completions`) |
| `OPENAI_API_KEY` | If `openai` | Bearer key for the `openai` provider (if required) |
| `MODEL_NAME` | Optional | Model identifier passed to the LLM provider (e.g., `companion`) |

---

## Local Development

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
uvicorn main:app --reload --port 8000
```

Health check:

```bash
curl http://localhost:8000/
```

---

## Running Tests

Tests run against an isolated temporary SQLite database (with `DISABLE_DOTENV=1`):

```bash
pytest -v
```

---

## Key Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Lightweight health check (0 DB queries, ideal for uptime/keep-alive pings) |
| `POST` | `/auth/register`, `/auth/login` | Public | Account creation & login |
| `GET` | `/auth/me` | Bearer | Current user profile |
| `POST` | `/chat` | Bearer / Device | Cloud AI chat with safety layer & memory context |
| `GET/POST/DELETE` | `/history/{user_id}`, `/moods/{user_id}`, `/journal/{user_id}`, `/memories/{user_id}` | Bearer / Device | Encrypted user data sync |
| `GET` | `/models/manifest` | Public / App Secret | Active OTA GGUF model version & metadata |
| `GET` | `/models/{version}/download` | Public / App Secret | Range-capable streaming GGUF download proxy |
| `GET/POST/DELETE` | `/admin/*` | `X-Admin-Key` | Overview, analytics, users, models, logs, `/admin/test-llm` |

---

## Deployment & Keep-Alive

- Deployed on **Render** using `Dockerfile` / `render.yaml`.
- On Render's free tier, configure a `GET` ping to `/` every **10 minutes** (e.g., via `cron-job.org`) to prevent 15-minute cold-start spin-downs without consuming Turso database reads.
