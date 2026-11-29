import importlib
import os
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DISABLE_DOTENV", "1")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("KEY_FILE", str(tmp_path / "secret.key"))
    monkeypatch.setenv("ADMIN_API_KEY", "ci-admin-secret")
    monkeypatch.setenv("AUTH_SECRET", "ci-auth-secret")
    monkeypatch.delenv("TURSO_DATABASE_URL", raising=False)
    monkeypatch.delenv("TURSO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    import db
    import main

    importlib.reload(db)
    importlib.reload(main)
    return TestClient(main.app)


def test_health(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "sqlite"
    assert "auth" in body["features"]
    assert "journal" in body["features"]


def test_auth_lifecycle(client):
    r = client.post(
        "/auth/register",
        json={"email": "test@example.com", "password": "password123", "display_name": "Tester"},
    )
    assert r.status_code == 200
    data = r.json()
    token = data["token"]
    assert data["user"]["email"] == "test@example.com"

    # Duplicate email rejected
    dup = client.post(
        "/auth/register",
        json={"email": "test@example.com", "password": "password123"},
    )
    assert dup.status_code == 409

    # Wrong password rejected
    bad = client.post(
        "/auth/login",
        json={"email": "test@example.com", "password": "wrongpassword"},
    )
    assert bad.status_code == 401

    # Valid login + /auth/me
    ok = client.post(
        "/auth/login",
        json={"email": "test@example.com", "password": "password123"},
    )
    assert ok.status_code == 200

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["user"]["display_name"] == "Tester"


def test_crisis_gate_blocks_llm_and_returns_resources(client):
    r = client.post(
        "/chat",
        json={"user_id": "u-crisis", "message": "I want to kill myself"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["is_crisis"] is True
    assert len(body["resources"]) >= 2


def test_encrypted_moods_journal_memories_and_insights(client):
    reg = client.post(
        "/auth/register",
        json={"email": "user@example.com", "password": "password123", "display_name": "User"},
    ).json()
    uid = reg["user"]["id"]
    auth = {"Authorization": f"Bearer {reg['token']}"}

    # Mood check-in + note upsert
    r = client.post(
        "/moods",
        headers=auth,
        json={
            "moods": [
                {
                    "id": "m1",
                    "mood": "calm",
                    "note": "Good walk outside",
                    "timestamp": "2026-11-29T00:00:00Z",
                }
            ]
        },
    )
    assert r.status_code == 200
    moods = client.get(f"/moods/{uid}", headers=auth).json()["moods"]
    assert moods[0]["note"] == "Good walk outside"

    # Journal sync + fetch + delete
    r = client.post(
        "/journal",
        headers=auth,
        json={
            "entries": [
                {
                    "id": "j1",
                    "body": "Private journal entry",
                    "createdAt": "2026-11-29T00:00:00Z",
                    "updatedAt": "2026-11-29T00:00:00Z",
                }
            ]
        },
    )
    assert r.status_code == 200
    entries = client.get(f"/journal/{uid}", headers=auth).json()["entries"]
    assert entries[0]["body"] == "Private journal entry"
    assert client.delete(f"/journal/{uid}/j1", headers=auth).status_code == 200

    # Memories create + list + delete
    mem = client.post(
        "/memories",
        headers=auth,
        json={"category": "goal", "fact": "Finish alpha release"},
    )
    assert mem.status_code == 200
    mem_id = mem.json()["memory"]["id"]
    mems = client.get(f"/memories/{uid}", headers=auth).json()["memories"]
    assert mems[0]["fact"] == "Finish alpha release"
    assert client.delete(f"/memories/{uid}/{mem_id}", headers=auth).status_code == 200

    # Insights
    ins = client.get(f"/insights/{uid}", headers=auth).json()
    assert ins["top_mood"] == "calm"
    assert ins["total_moods"] == 1

    # User onboarding profile & system prompt injection
    prof_res = client.post(
        "/profile",
        headers=auth,
        json={
            "preferred_name": "Alex",
            "pronouns": "they/them",
            "focus_areas": ["Anxiety & stress", "Sleep & rest"],
            "support_style": "direct",
            "triggers_to_avoid": "No toxic positivity",
            "coping_preferences": "Night walks and journaling",
            "about_me": "Grad student finishing thesis",
            "onboarding_completed": True,
        },
    )
    assert prof_res.status_code == 200
    fetched_prof = client.get(f"/profile/{uid}", headers=auth).json()["profile"]
    assert fetched_prof["preferred_name"] == "Alex"
    assert fetched_prof["onboarding_completed"] is True
    assert "Anxiety & stress" in fetched_prof["focus_areas"]

    import main as backend_main

    sys_prompt = backend_main.build_system_prompt(uid, "direct")
    assert "Alex" in sys_prompt
    assert "No toxic positivity" in sys_prompt
    assert "Grad student finishing thesis" in sys_prompt


def test_admin_api_and_ota_model_activation(client):
    # Unauthenticated admin call rejected
    assert client.get("/admin/overview").status_code == 401

    adm = {"X-Admin-Key": "ci-admin-secret"}
    reg = client.post(
        "/auth/register",
        json={"email": "alpha@example.com", "password": "password123"},
    ).json()
    uid = reg["user"]["id"]

    # Publish & activate v2 model
    pub = client.post(
        "/admin/models",
        headers=adm,
        json={
            "version": "v2",
            "filename": "companion-v2.gguf",
            "url": "https://huggingface.co/Atchyuteswar/ai-companion-qwen2.5-3b/resolve/main/Qwen2.5-3B-Instruct.Q4_K_M.gguf",
            "size_mb": 1950,
            "release_notes": "Improved tone",
            "activate": True,
        },
    )
    assert pub.status_code == 200

    manifest = client.get("/models/manifest").json()
    assert manifest["active_version"] == "v2"
    assert manifest["active_model"]["release_notes"] == "Improved tone"

    # Admin user list, analytics, password reset, data wipe, cascade delete
    users = client.get("/admin/users", headers=adm).json()["users"]
    assert len(users) == 1

    analytics = client.get("/admin/analytics", headers=adm).json()
    assert analytics["new_users_last_7d"] >= 1

    rst = client.post(
        f"/admin/users/{uid}/reset-password",
        headers=adm,
        json={"new_password": "newpassword123"},
    )
    assert rst.status_code == 200
    assert (
        client.post(
            "/auth/login",
            json={"email": "alpha@example.com", "password": "newpassword123"},
        ).status_code
        == 200
    )

    assert client.delete(f"/admin/users/{uid}/data", headers=adm).status_code == 200
    assert client.delete(f"/admin/users/{uid}", headers=adm).status_code == 200
    assert client.get("/admin/overview", headers=adm).json()["counts"]["users"] == 0

    # Live logs endpoint
    logs_resp = client.get("/admin/logs", headers=adm)
    assert logs_resp.status_code == 200
    assert logs_resp.json()["total_buffered"] >= 1
    assert client.delete("/admin/logs", headers=adm).status_code == 200

    # New v2.4.0 config/db-stats/export/safety
    assert client.get("/admin/config", headers=adm).json()["version"] == "2.4.0"
    db_stats = client.get("/admin/db-stats", headers=adm).json()
    assert "user_profiles" in db_stats["tables"]
    assert client.post("/admin/test-safety", headers=adm, json={"text": "kill myself"}).json()["triggered"] is True


def test_turso_hrana_codec_and_pipeline():
    import db

    assert (
        db._turso_pipeline_url("libsql://aira-msc.turso.io")
        == "https://aira-msc.turso.io/v2/pipeline"
    )
    assert db._encode_turso_arg(None) == {"type": "null"}
    assert db._encode_turso_arg(12) == {"type": "integer", "value": "12"}
    assert db._encode_turso_arg(True) == {"type": "integer", "value": "1"}
    assert db._decode_turso_cell({"type": "integer", "value": "9"}) == 9

    def mock_handler(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "type": "ok",
                        "response": {
                            "type": "execute",
                            "result": {
                                "rows": [[{"type": "text", "value": "ok"}]],
                                "affected_row_count": 1,
                                "last_insert_rowid": "5",
                            },
                        },
                    }
                ]
            },
        )

    conn = db.TursoConnection("https://mock.turso.io/v2/pipeline", "tok")
    conn._client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    cur = conn.execute("SELECT 'ok'")
    assert cur.fetchone() == ("ok",)
    assert cur.lastrowid == 5
    conn.close()


def test_user_storage_quota(tmp_path, monkeypatch):
    monkeypatch.setenv("TURSO_DATABASE_URL", "")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "quota.db"))
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-secret")
    monkeypatch.setenv("USER_STORAGE_LIMIT_BYTES", "1500")
    monkeypatch.setenv("MAX_USER_MEMORIES", "3")
    import db
    import main

    importlib.reload(db)
    importlib.reload(main)
    db.init_db()
    client = TestClient(main.app)

    reg = client.post(
        "/auth/register",
        json={"email": "quota@aira.app", "password": "password123", "display_name": "Quota"},
    ).json()
    uid = reg["user"]["id"]
    headers = {"Authorization": f"Bearer {reg['token']}"}

    # Initial storage usage is 0 with configured 1500-byte limit
    st = client.get(f"/storage/{uid}", headers=headers)
    assert st.status_code == 200
    assert st.json()["used_bytes"] == 0
    assert st.json()["limit_bytes"] == 1500

    # Syncing messages increases storage usage
    assert (
        client.post(
            "/sync",
            headers=headers,
            json={
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "Hello Aira!", "timestamp": "2026-01-01T10:00:00Z"},
                    {"role": "assistant", "content": "Hi there!", "timestamp": "2026-01-01T10:00:01Z"},
                ],
            },
        ).status_code
        == 200
    )
    st_after = client.get(f"/storage/{uid}", headers=headers).json()
    assert st_after["used_bytes"] > 0
    assert st_after["breakdown"]["messages"] > 0

    # Writing a huge journal entry exceeding the 1500-byte quota returns 413
    too_big = client.post(
        "/journal",
        headers=headers,
        json={
            "user_id": uid,
            "entries": [
                {
                    "id": "j-big",
                    "body": "x" * 2000,
                    "createdAt": "2026-01-01T10:00:00Z",
                    "updatedAt": "2026-01-01T10:00:00Z",
                }
            ],
        },
    )
    assert too_big.status_code == 413

    # Admin users & summary expose storage bytes
    admin_headers = {"X-Admin-Key": "test-admin-secret"}
    users = client.get("/admin/users", headers=admin_headers).json()["users"]
    assert users[0]["storage_bytes"] == st_after["used_bytes"]
    assert users[0]["storage_limit_bytes"] == 1500
    summary = client.get(f"/admin/users/{uid}/summary", headers=admin_headers).json()
    assert summary["storage"]["used_bytes"] == st_after["used_bytes"]
