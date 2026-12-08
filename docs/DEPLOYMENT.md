# LLM Search — Private Ubuntu Server Deployment Guide

Target Host: HP Laptop (2 CPU cores, 8 GB RAM, Ubuntu Server)  
Persistent Storage Root: `/srv/data/llm-search/`

---

## 1. Pre-Deployment Inspection (Read-Only)

Run the read-only preflight script on the Ubuntu Server before making any changes:

```bash
bash scripts/preflight_ubuntu.sh
```

Verify:
- Ubuntu version, `2` CPU cores, `8 GB` RAM, and sufficient free disk on `/srv/data`.
- Docker Engine and `docker compose` plugin installed.
- Ports `8000` (and `8443` if enabling Caddy) are free.
- Firewall (`ufw`) and Tailscale status.

---

## 2. Directory Setup & Permissions

```bash
sudo mkdir -p /srv/data/llm-search/{config,data,logs,backups,searxng}
sudo chown -R "$USER":"$USER" /srv/data/llm-search
chmod 700 /srv/data/llm-search/config /srv/data/llm-search/backups
chmod 750 /srv/data/llm-search/data /srv/data/llm-search/searxng
```

---

## 3. SearXNG & Production `.env` Configuration

1. Copy SearXNG config and generate a secure 32-byte `secret_key`:
   ```bash
   cp deploy/searxng/settings.yml /srv/data/llm-search/searxng/settings.yml
   sed -i "s/REPLACE_WITH_GENERATED_SECRET_KEY/$(openssl rand -hex 32)/" /srv/data/llm-search/searxng/settings.yml
   chmod 640 /srv/data/llm-search/searxng/settings.yml
   ```
   *(Keep `limiter: true` until internal-only Docker network isolation is verified via `ss -tulnp` showing no host port `8080` bound.)*

2. Create `/srv/data/llm-search/config/.env` from `.env.example`:
   ```bash
   cp .env.example /srv/data/llm-search/config/.env
   chmod 600 /srv/data/llm-search/config/.env
   ```
   Set production values in `/srv/data/llm-search/config/.env`:
   - `APP_ENV=production`
   - `API_KEYS=<generated-strong-key>` (`openssl rand -hex 32`)
   - `SEARXNG_BASE_URL=http://searxng:8080`
   - `CACHE_DB_PATH=/srv/data/llm-search/cache.db`
   - `MCP_ALLOWED_HOSTS=127.0.0.1:*,localhost:*` (add your Tailscale private hostname if using Caddy, e.g. `llm-search.tailnet.ts.net:*`)

---

## 4. Build & Start Services

Localhost-only mode (default):
```bash
docker compose build
docker compose up -d
docker compose ps
```

With optional Caddy private HTTPS proxy (`--profile proxy`):
```bash
LLM_SEARCH_PRIVATE_HOST=llm-search.tailnet.ts.net \
CADDY_BIND_IP=<tailscale-ip> \
docker compose --profile proxy up -d
```

---

## 5. Verification Commands

```bash
# Container health & resource usage
docker compose ps
docker stats --no-stream llm-search-api llm-search-searxng

# Confirm SearXNG is NOT exposed on host
ss -tulnp | grep 8080 || echo "OK: SearXNG internal-only"

# REST API liveness
curl -s http://127.0.0.1:8000/api/v1/health

# Authenticated REST search
curl -s -H "X-API-Key: <your-key>" "http://127.0.0.1:8000/api/v1/search?q=python+httpx&mode=quick"

# Authenticated MCP tools/list
curl -s -X POST http://127.0.0.1:8000/mcp/ \
  -H "X-API-Key: <your-key>" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

---

## 6. Backup & Restore

**Backup SQLite WAL cache & config safely (online):**
```bash
TS=$(date +%Y%m%d-%H%M%S)
sqlite3 /srv/data/llm-search/data/cache.db ".backup /srv/data/llm-search/backups/cache-$TS.db"
tar -czf /srv/data/llm-search/backups/config-$TS.tar.gz -C /srv/data/llm-search config searxng
```

**Restore:**
```bash
docker compose down
cp /srv/data/llm-search/backups/cache-<TS>.db /srv/data/llm-search/data/cache.db
rm -f /srv/data/llm-search/data/cache.db-wal /srv/data/llm-search/data/cache.db-shm
docker compose up -d
```

---

## 7. Update & Rollback

```bash
# Update
git pull --ff-only
docker compose build
docker compose up -d

# Rollback
git checkout <previous-commit>
docker compose build
docker compose up -d
```

---

## 8. Troubleshooting

- **`421 Misdirected Request` on `/mcp/`:** Add the exact `Host` header (e.g. `my-host.ts.net:*`) to `MCP_ALLOWED_HOSTS` in `/srv/data/llm-search/config/.env` and restart `llm-search`.
- **`SearXNG` returns 0 results:** Check `docker compose logs searxng` for upstream engine rate limits or CAPTCHAs; specialized providers (Wikipedia, GitHub, arXiv, Crossref, Stack Exchange) continue serving independently.
- **High CPU/memory:** Inspect `docker stats --no-stream` and verify `EXTRACTION_WORKERS=2` and `GLOBAL_MAX_FETCHES=5` in `.env`.
