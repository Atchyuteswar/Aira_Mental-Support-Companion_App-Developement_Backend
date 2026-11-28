# Deploying `companion-backend`

## 1. Create an Always-Up Database (Turso — Recommended)
1. Go to https://turso.tech and create a free database (5 GB storage, 500M reads/mo, auto-wakes on request, never pauses after 7 days).
2. Copy your **Database URL** (`libsql://your-db-your-org.turso.io`) and generate an **Auth Token**.
   *(Prefer Postgres? You can set `DATABASE_URL=postgresql://...` instead—`db.py` supports both.)*

## 2. Generate Your Production Secrets
Run once locally:
```powershell
python -c "from cryptography.fernet import Fernet; import secrets; print('ENCRYPTION_KEY=' + Fernet.generate_key().decode()); print('AUTH_SECRET=' + secrets.token_urlsafe(32)); print('ADMIN_API_KEY=' + secrets.token_urlsafe(32))"
```
Save these three values—especially `ENCRYPTION_KEY`, because all synced user data is encrypted with it.

## 3. Deploy to Render or Railway
- Push `H:\companion-backend` to a private GitHub repo (`secret.key`, `.env`, and `companion.db` are ignored by `.gitignore`).
- **Render:** New → Blueprint (uses `render.yaml`) or Web Service (Docker) and set:
  - `TURSO_DATABASE_URL` — your Turso `libsql://...` URL
  - `TURSO_AUTH_TOKEN` — your Turso auth token
  - `ENCRYPTION_KEY` — from Step 2
  - `AUTH_SECRET` — from Step 2
  - `ADMIN_API_KEY` — from Step 2
  - `HF_TOKEN` — your Hugging Face read token (stays server-side only)
  - `ALLOWED_ORIGINS` — your deployed `companion-admin` URL (plus `http://localhost:3001` for local admin access)
- **Railway / Fly.io:** Deploy directly from the `Dockerfile` with the same environment variables.

## 4. Connect Mobile & Developer Console
- **Mobile app:** Update `DEFAULT_API_BASE` in `src/api.ts` (or enter it in **Settings → Home Server & Sync**) to your live `https://...` backend URL.
- **Developer Console (`H:\companion-admin`):** Enter your live backend URL and `ADMIN_API_KEY` in the top bar and click **Connect**.
