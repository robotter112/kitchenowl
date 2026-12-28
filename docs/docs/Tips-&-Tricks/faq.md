# FAQ & Troubleshooting

## Requests or live updates are slow behind a reverse proxy

KitchenOwl uses WebSockets (Socket.IO) for real-time updates and some API interactions. If your reverse proxy does not forward WebSocket upgrade headers (`Upgrade` and `Connection`), connections fall back to HTTP polling and can feel noticeably slower.

Check the [Reverse Proxy](../self-hosting/reverse-proxy.md) examples to make sure WebSocket proxying and `X-Forwarded-*` headers are enabled.

## OIDC login or CORS fails

Make sure `FRONT_URL` is set on the backend container and **exactly** matches the URL you access KitchenOwl at, including the scheme (`https://...`) and without a trailing slash.

If your OIDC provider rejects the mobile redirect URI `kitchenowl:/signin/redirect`, you can switch to the alternative URI (`kitchenowl:///signin/redirect`) by setting `OIDC_RFC_COMPLIANT_REDIRECT=false`. See [OpenID Connect](../self-hosting/oidc.md) for details.

## KitchenOwl feels slow on a NAS or network storage

By default, SQLite uses `synchronous=FULL` for maximum crash safety, which can be slow on network-mounted or spinning disks. You can set `DB_SQLITE_SYNCHRONOUS=NORMAL` on the backend container for significantly faster writes, or switch to PostgreSQL. See [Advanced Configuration](../self-hosting/advanced.md#database).

## I forgot my password or locked myself out

If SMTP is not configured, you can reset a user's password or manage accounts directly on the server using the interactive management script:

```bash
docker exec -it BACKEND_CONTAINER_NAME python manage.py
```

See [Server Management](../reference/management.md) for all available commands.

## How do I back up my KitchenOwl instance?

You need to back up both your database (SQLite file or PostgreSQL dump) and your uploaded images (`STORAGE_PATH/upload`, default `/data/upload`). See the [Backup & Restore](../self-hosting/backup.md) guide for step-by-step instructions.

## An ingredient of my recipe is not detected correctly

KitchenOwl finds ingredients with the default items it knows in many languages. If a common word of your language is missing, you can [add it without programming](../self-hosting/ingredient_parsing.md). For better results with unusual ingredients, configure an LLM provider such as OpenAI, Ollama, or OpenRouter. See [AI & Ingredient Parsing](../self-hosting/ingredient_parsing.md).
