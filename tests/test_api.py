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
