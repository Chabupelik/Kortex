# Kortex

**English** | [Русский](README.ru.md)

A personal Python Telegram assistant (`Aiogram 3` + OpenAI-compatible LLM/Whisper API) with long-term hybrid memory in PostgreSQL (`pgvector` + local ONNX embeddings via `FastEmbed`), a domain-based tool router, notes (optionally linked to tasks), tasks, reminders, web/YouTube search, Telegram Business chat support, and an isolated Python sandbox.

Bot access is restricted to an explicit Telegram ID allowlist (`ALLOWED_USER_IDS`); there are no public user roles or web UI.

---

## Architecture

The application runs in polling mode (`app/main.py`) and is structured into layers: `middlewares` → `filters` → `routers` → `services` → `repositories` → PostgreSQL (`SQLAlchemy Async` + `pgvector`), with centralized LLM prompts in `app/core/prompts.py` and external integrations in `app/integrations/`.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                       Telegram Bot API (Aiogram 3)                     │
│  AccessMiddleware (ALLOWED_USER_IDS) │ TypingMiddleware │ BotCommands  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Updates (text, voice, photo, files, fwd, business)
┌───────────────────────────────────▼────────────────────────────────────┐
│                    AssistantService (app/services/)                    │
│  1. Short TX: load history (PostgreSQL) + Auto-RAG (pgvector)          │
│  2. Intent Router (JSON): domains + tool_choice="required" / chat      │
│  3. Tool Loop (up to 12 steps) + recovery & schema expansion on 400    │
│  4. Short TX: persist user/assistant messages to chat_messages         │
└──────────────┬─────────────────────────────────────────┬───────────────┘
               │                                         │
┌──────────────▼──────────────────┐     ┌────────────────▼───────────────┐
│   PostgreSQL 16 + pgvector      │     │ OpenAIClient (sticky failover) │
│ • chat_messages                 │     │ • Chat / Vision / Intent Router│
│ • memories (HNSW + Russian FTS) │     │ • Whisper STT (voice, forwards)│
│ • notes, tasks, reminders       │     │ • Key pool (429/401 cooldown)  │
└─────────────────────────────────┘     └────────────────┬───────────────┘
               ▲                                         │
┌──────────────┴──────────────────┐     ┌────────────────▼───────────────┐
│  APScheduler (AsyncIOScheduler) │     │      13 Tools (6 domains)      │
│ • Reminder poller (15s)         │     │ memory │ notes │ tasks │ remind│
│ • Daily briefings (TIMEZONE)    │     │ web (Tavily/DDGS/YT) │ python  │
└─────────────────────────────────┘     └────────────────────────────────┘
```

### Key Architectural Details
* **Short DB Transactions:** SQLAlchemy sessions are opened solely for reads/writes and closed before making HTTP requests to the LLM, search, or weather APIs so long network calls never hold PostgreSQL connections. Write operations use `session_maker.begin()` for automatic commit/rollback, while read-only calls use short `session_maker()` contexts.
* **Centralized Prompts:** All system prompts, intent-router rules, tool-recovery hints, default media prompts, briefing editor instructions, and YouTube fallback instructions live in `app/core/prompts.py`.
* **Local Embeddings (`FastEmbed`) & Memory Footprint:** Vectorization (`intfloat/multilingual-e5-small`, 384 dimensions) runs locally via ONNX Runtime on a worker thread (`asyncio.to_thread`), cached in `./data/fastembed`, and automatically unloads after idle time (`EMBEDDING_IDLE_UNLOAD_SECONDS=300`) to keep RAM usage low alongside `mem_limit: 512m`, `MALLOC_ARENA_MAX=2`, and `OMP_NUM_THREADS=2`.
* **API Key Rotation (`OpenAIClient`):** When multiple comma-separated keys are passed in `OPENAI_API_KEY`, the client uses sticky failover with per-key cooldowns based on the `retry-after` header (or `60s` on `429` and `3600s` on `401`/`403`) and `max_retries=0` at the SDK level to avoid stalling on an exhausted key. For proper quota isolation on Groq, keys must belong to **separate** organizations/accounts.
* **In-Memory Buffers:** FSM state (`MemoryStorage`), the forwarded-message buffer (`ForwardBufferService`), the Telegram Business chat buffer (`BusinessBufferService` with edit/delete sync), and `APScheduler` jobs live in process RAM; transient chat buffers reset on container restart, while dialog history, memories, notes, reminders, and tasks are persisted in PostgreSQL.

---

## Core Features

### Dialog, History, and Access Control
* **Access Control (`AccessMiddleware`):** The bot ignores messages from bots and users outside `ALLOWED_USER_IDS`; unauthorized callback button clicks receive an "Access denied" alert.
* **Dialog Context (`chat_messages`):** Recent messages per user are loaded within `DIALOG_HISTORY_LIMIT` (`12`) and `DIALOG_HISTORY_MAX_CHARS` (`6000`).
* **History Bloat Protection:** When a long document or forwarded message batch (`extra_context`) is attached to a request, the full payload is sent to the current LLM call while `chat_messages` stores only a compact preview (up to `280` chars) so large dumps are not resent on subsequent turns.
* **Formatting:** Outgoing Markdown is converted to Telegram HTML (`answer_html_long`) with automatic splitting of long messages and plain-text fallback on `TelegramBadRequest`.
* **Language Configuration (`USER_LANGUAGE`):** Configures the primary language (default `ru`) for assistant replies, daily briefing summaries, news queries, YouTube caption selection, and Whisper transcription.

### Long-Term Memory (`pgvector` + `FastEmbed`)
* **Vector + Full-Text Search:** The `intfloat/multilingual-e5-small` model (auto-registered via `TextEmbedding.add_custom_model` with `PoolingType.MEAN` and `onnx/model.onnx` if absent from `fastembed`'s built-in list) stores 384-dimensional vectors in the `memories` table indexed with HNSW (`vector_cosine_ops`, `m=16`, `ef_construction=64`).
* **Hybrid Ranking (PostgreSQL):**
  `score = (1 - cosine_distance) + 0.25 * min(10 * ts_rank('russian'), 1.0) + exact_ilike_boost(0.2)`
  An equivalent Python fallback (`_search_fallback`) is implemented for the SQLite test engine.
* **Auto-RAG:** Before calling the LLM on queries of 4+ characters, up to 5 entries with `min_score = 0.81` (`1000`-char block limit) are injected along with their `#id` so the model can reference an entry directly when updating or deleting it.
* **Memory Management:** `save_memory`, `search_memory`, `update_memory` (updates text and recomputes the `pgvector` embedding), and `delete_memory`.

### Domain Intent Router & Tools (13 Tools across 6 Domains)
For text, voice, document, and image-caption requests when `INTENT_ROUTER_ENABLED=True`, a lightweight text-only JSON routing step runs first (`_route_intent`, `temperature=0.0`, `response_format={"type": "json_object"}`) over the last 4 messages, Auto-RAG hits, and attachment previews:
* If a conversational reply suffices or the answer is already in context (`domains: []`), the main call runs **without tool JSON schemas**.
* If tools are needed and `must_call_tool: true`, step 0 preloads relevant domain context (`tasks`/`notes` open `#id`s and note counts), provides **only the selected domain schemas**, and sets **`tool_choice="required"`** (steps `>= 1` revert to `"auto"` to produce the final answer).
* On `400 BadRequestError` (`attempted to call tool '...' which was not in request.tools` or invalid arguments), `_chat_with_tool_recovery` dynamically expands `tool_schemas` if the requested tool belongs to `ToolRegistry` or retries once with `tool_choice="auto"` and a list of valid names, then falls back cleanly without `tools` (including catching `Tool choice is none, but model called a tool`). On `429 RateLimitError` in the main key pool, the router skips extra calls and returns a wait-time notice to the user.

| Domain | Tools | Purpose |
|---|---|---|
| `memory` | `save_memory`, `search_memory`, `update_memory`, `delete_memory` | Saving, hybrid search, updating with re-vectorization, and deleting personal facts |
| `notes` | `manage_notes` | Structured notes/ideas (concise AI title + body), optional `task_id` linking, filtering by task (`task_id` / `0` for unlinked), and relinking/unlinking via `update` |
| `tasks` | `manage_tasks` | Adding, listing (`pending`/`done`/`all` with `notes_count`), updating by `#id`, completing, and deleting tasks (including batch `titles=[...]` / `task_ids=[...]`) |
| `reminders` | `set_reminder`, `manage_reminders` | One-off (`delay_minutes`, `run_at`), cron reminders (`repeat_cron`), listing, and cancellation |
| `web` | `web_search`, `search_news`, `fetch_url`, `get_weather` | Web search (`Tavily` → `DuckDuckGo`), fresh news (`Google News RSS` / `Tavily` / `ddgs.news`), reading URLs (`trafilatura`) & YouTube metadata/subtitles, weather (`Open-Meteo` / `MET Norway`) |
| `python` | `run_python` | Isolated Python execution for exact math, dates, and parsing |

Tool outputs are capped at `TOOL_RESULT_MAX_CHARS` (`2800`), and system errors are returned with `"retryable": false` to prevent retry loops.

### Web, YouTube, Weather, and Python Sandbox
* **Search, News, URLs & YouTube (`WebIntegration`):** When `TAVILY_API_KEY` is configured, queries use the Tavily API (`search_depth="basic"`; `topic="news"` and `time_range` for `search_news`). Without a key or on failure, `web_search` falls back to `ddgs.text`, and `search_news` uses Google News RSS (`when:Nd`) with fallback to `ddgs.news`. `fetch_url` blocks non-`http/https` schemes, local hosts, and private/reserved IPs (DNS-checked via `_validate_public_url` before fetching), downloads up to `2 MB`, and extracts clean text with `trafilatura` (up to `2600` chars). For YouTube links (`watch`, `shorts`, `youtu.be`, `live`, `embed`), `fetch_url` extracts title, channel, duration, description, and RU/EN subtitles via InnerTube (`ANDROID`) with an `oembed` fallback — avoiding EU consent banners and zero-RAM-overhead transcription limits.
* **Weather (`WeatherIntegration`):** Open-Meteo geocoding and forecasts with automatic retries on transient 5xx/timeouts and fallback to MET Norway (`api.met.no`) — current readings with feels-like temperature, wind/gusts, and humidity, daily min/max range, precipitation types and timing, 24-hour hourly forecast, `outfit_advice` clothing suggestions, and Russian WMO weather descriptions.
* **Python Sandbox (`CodeRunnerService`):** Runs `python -I -c` in a temporary directory with a sanitized `env` (`PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `MALLOC_ARENA_MAX=2`), `PYTHON_SANDBOX_TIMEOUT` (`5.0s`), output truncation at `2400` chars, and Linux `resource` limits (`512 MB` address space, CPU bound by timeout, `1 MB` max file size).

### Reminders, Tasks, and Daily Briefings
* **Reminders (`ReminderService` + `SchedulerService`):** Relative delays (`delay_minutes`) are computed directly in Python from the current time in `TIMEZONE`; `run_at` (ISO 8601) and 5-field `repeat_cron` (`APScheduler CronTrigger.from_crontab`) are supported. The poller checks due reminders every `REMINDER_POLL_SECONDS` (`15s`), automatically stopping retries after repeated or permanent delivery failures (e.g. blocked chat).
* **Daily Briefings (`BriefingService` + `NewspaperRenderer` + `send_morning_digest`):** Runs on `MORNING_DIGEST_CRON` (default `0 8,20 * * *` — morning and evening in `TIMEZONE`) and on demand via `/briefing` (or `/digest`). Sends a standalone **dashboard card** `kortex_0_briefing.png` (weather, precipitation, hourly strip, outfit advice, and daily plans) followed by a **multi-page album** of fresh `Kortex Daily` news cards (🌍 World, 🇷🇺 Russia, 📍 `DEFAULT_CITY`, up to 6–8 curated items per section with timestamps and lead images), pre-fetching full articles (`enclosure` / `og:image`) and falling back per section or to HTML text when needed.

### Voice, Photos, Documents, and Forwarded Messages
* **Voice:** Transcribed via Whisper (`OPENAI_WHISPER_MODEL`), then processed as a regular turn while accounting for possible speech-recognition typos.
* **Images & Vision:** Photos and uncompressed image documents (`.jpg`, `.jpeg`, `.png`, `.webp`, up to `15 MB`, up to 3 images per turn) are downscaled/compressed cleanly (`<= 1024px`, JPEG `<= 250 KB`) and base64-encoded into a multimodal request (overriding the model with `OPENAI_VISION_MODEL` when set, with automatic handoff to the primary text model if vision hits `429` after tool execution).
* **Documents (`app/utils/documents.py`):** Extracts text from `.pdf` (`pypdf`), `.docx` (`python-docx`, paragraphs and tables), `.pptx` (stdlib `zipfile` + `ElementTree` per slide), `.xlsx`/`.xlsm` (`openpyxl`, `read_only=True`), and plain-text/code files (`.txt`, `.md`, `.log`, `.py`, `.js`, `.ts`, `.json`, `.yaml`, `.sql`, `.env`, etc., `utf-8`/`cp1251`/`latin-1`) capped at `5500` chars.
* **Forwarded Batches (`ForwardBufferService`):** Groups bursts of forwarded messages (text, captions, transcribed voice, photos, documents, video/sticker tags) with a `1.0s` debounce (TTL `900s`, max `6000` chars and `3` images) and offers **"🧠 Разобрать сейчас"** / **"✖️ Отмена"** inline buttons — or automatically attaches the collected batch to your next text, voice, or photo message.

### Telegram Business Chats (`BusinessChatService` + `BusinessBufferService`)
* **Strict Owner & Prefix Gate:** `ValidBusinessMessageFilter` drops bots and self-echoes before entering the handler. Connections are authorized via `ALLOWED_USER_IDS` on `business_connection`; the bot only triggers on explicit prefixes configured in `BUSINESS_TRIGGER_WORDS` (default `кортекс,kortex`) or `@bot_username` from the owner — casual messages and messages from the peer never trigger LLM calls.
* **Live Rolling Context & Sync:** Buffers up to `20` recent messages per chat (TTL `24h`) including Kortex's own replies, lazily downloads up to `3` recent screenshots only when triggered, always preserves the peer's `display_name (@username)` even when the buffer is empty or owner-only, and stays in sync on `edited_business_message` and `deleted_business_messages`.
* **Isolation & Presentation:** Shows typing/thinking feedback (`<b>🤖 Kortex</b> · <i>⏳ думаю…</i>`) edited into branded blockquote replies, isolates `use_dialog_history=False` from private bot dialog history, and blocks prompt-injection attempts from the peer.

### Bot Commands
Six core commands are registered in the Telegram menu on startup (`bot.set_my_commands`), plus `/start`:
* `/briefing` — trigger the morning/evening briefing manually (weather, plans, fresh news for World, Russia, and `DEFAULT_CITY`)
* `/notes` — list saved notes and ideas (`/notes #id`, `/notes task #17` / `/notes задача 17` to filter by task, or `/notes query` to search)
* `/tasks` — list open tasks (`#id`, project, deadline in local timezone, linked notes count)
* `/reminders` — list active reminders (`#id`, local time, cron)
* `/clear` — clear `chat_messages` history and reset the forwarded-message buffer
* `/help` — quick feature overview
* `/start` — greeting and command list

---

## Technology Stack

| Component | Technologies |
|---|---|
| **Language & Bot** | Python 3.12, `Aiogram 3` (`aiogram>=3.13.0`), `Pydantic v2`, `pydantic-settings` |
| **LLM & Audio** | `openai` Async SDK (`chat.completions`, `audio.transcriptions`), multimodal Vision |
| **Embeddings & Vector DB** | `fastembed>=0.5.0` (ONNX Runtime, `intfloat/multilingual-e5-small`), `pgvector>=0.3.0` |
| **Database & Migrations** | PostgreSQL 16 (`pgvector/pgvector:pg16`), SQLAlchemy 2.0 (Async), `asyncpg`, Alembic |
| **Scheduler & Networking** | `APScheduler` (`AsyncIOScheduler`), `httpx`, `ddgs`, `trafilatura` |
| **Documents & Graphics** | `pypdf`, `python-docx`, `openpyxl`, `Pillow` (briefing newspaper renderer), stdlib `zipfile` + `xml.etree.ElementTree` (`.pptx`) |
| **Infrastructure & QA** | Docker, Docker Compose, GitHub Actions, `ruff`, `mypy`, `pytest`, `pytest-asyncio`, `aiosqlite` |

---

## Repository Structure

```text
.
├── app/
│   ├── core/            # Configuration (Settings via pydantic-settings) and centralized prompts (prompts.py)
│   ├── db/              # AsyncEngine and async_session_maker (PostgreSQL)
│   ├── embeddings/      # LocalEmbeddingService (FastEmbed + custom E5 + idle unload)
│   ├── filters/         # Aiogram filters (HasUserFilter, NoteQueryFilter, ValidBusinessMessageFilter)
│   ├── integrations/    # OpenAIClient (key failover), WebIntegration (+ YouTube), WeatherIntegration
│   ├── keyboards/       # Inline keyboards for forwarded-message batches
│   ├── middlewares/     # AccessMiddleware (allowlist) and TypingMiddleware
│   ├── models/          # SQLAlchemy models (ChatMessage, Memory, Note, Task, Reminder)
│   ├── repositories/    # DB access + hybrid search (PostgreSQL FTS+Vector / SQLite fallback)
│   ├── routers/         # Thin routers: common, notes, tasks, reminders, briefing, callbacks, business, chat
│   ├── schemas/         # DTOs and assistant response schemas
│   ├── services/        # AssistantService (+ Intent Router), Chat/BusinessChat/Briefing/NewspaperRenderer/Memory/Note/Task/Reminder/Scheduler/Sandbox/ForwardBuffer/BusinessBuffer
│   ├── tools/           # ToolRegistry and registration of 13 tools across 6 domains
│   └── utils/           # Document parsers, HTML formatters & pluralization, Markdown -> Telegram HTML, briefing delivery, timezone conversion
├── migrations/          # Alembic migrations (0001_initial_schema, 0002_add_notes_table, 0003_link_notes_to_tasks)
├── tests/               # Unit and integration tests (mocks + SQLite + SQL assertions)
├── .github/workflows/   # CI/CD: ruff + mypy + pytest → Docker build → SSH deploy → TG notification
├── docker-compose.yml   # db (pgvector/pg16) and bot services (512 MB limit)
├── Dockerfile           # Image based on python:3.12-slim
├── pyproject.toml       # ruff, mypy, and pytest configuration
├── README.md            # English documentation (primary)
├── README.ru.md         # Russian documentation
├── requirements.txt     # Runtime dependencies
├── requirements-dev.txt # Dev dependencies (pytest, aiosqlite, ruff, mypy, pre-commit)
└── .env.example         # Environment variables template
```

---

## Build & Run

### 1. Environment Variables

Clone the repository and create `.env`:

```bash
git clone https://github.com/Chabupelik/Kortex.git
cd Kortex
cp .env.example .env
```

Main `.env` variables:

```env
BOT_TOKEN=1234567890:AAGrAa4b2f2OiT-example
ALLOWED_USER_IDS=123456789

# Single key or comma-separated keys from separate accounts for failover
OPENAI_API_KEY=gsk_key_1,gsk_key_2
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-120b
OPENAI_WHISPER_MODEL=whisper-large-v3-turbo
OPENAI_VISION_MODEL=qwen/qwen3.8-27b
OPENAI_ROUTER_MODEL=openai/gpt-oss-20b
INTENT_ROUTER_ENABLED=True

POSTGRES_USER=kortex
POSTGRES_PASSWORD=strong_password_here
POSTGRES_DB=kortex_db
POSTGRES_HOST=db
POSTGRES_PORT=5432

TIMEZONE=Europe/Moscow
USER_LANGUAGE=ru
DEFAULT_CITY=Moscow
CITY_RSS_URLS=
TAVILY_API_KEY=
MORNING_DIGEST_ENABLED=True
MORNING_DIGEST_CRON=0 8,20 * * *
BUSINESS_TRIGGER_WORDS=кортекс,kortex
```

Remaining settings (`EMBEDDING_MODEL`, `EMBEDDING_IDLE_UNLOAD_SECONDS`, `DIALOG_HISTORY_LIMIT`, `DIALOG_HISTORY_MAX_CHARS`, `TOOL_RESULT_MAX_CHARS`, `PYTHON_SANDBOX_TIMEOUT`, `REMINDER_POLL_SECONDS`) are documented with their defaults in [`.env.example`](.env.example).

### 2. Running with Docker Compose (VPS)

```bash
docker compose up -d --build
docker compose exec -T bot alembic upgrade head
```

The FastEmbed model cache is stored in the bind-mounted `./data` directory (`/app/data/fastembed`), and PostgreSQL data lives in the named `postgres_data` volume. The `bot` container enforces `mem_limit: 512m` with `MALLOC_ARENA_MAX=2`, and the database port is not exposed publicly.

### 3. Local Development & Checks

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Code quality checks (matching CI in `.github/workflows/deploy.yml`):

```bash
ruff check app tests migrations
ruff format --check app tests migrations
mypy app tests
python -m pytest -v tests
```

To run the bot locally outside Docker, set `POSTGRES_HOST=localhost` in `.env`, apply `alembic upgrade head`, and run `python -m app.main`.

### 4. CI/CD (`.github/workflows/deploy.yml`)

Triggered on push/PR to `main` or manually (`workflow_dispatch`):
1. **`lint-and-test`** — runs `ruff check`, `ruff format --check`, `mypy app tests`, `pytest -v tests`.
2. **`build`** — validates `docker compose config --quiet` and builds the Docker image.
3. **`deploy`** (on push to `main`) — connects over SSH (`SERVER_IP`, `SERVER_USER`, `SSH_PRIVATE_KEY`, `SERVER_PORT` variable defaulting to `22`), updates `~/Kortex` to `origin/main`, and runs `docker compose up -d --build --remove-orphans`, `alembic upgrade head`, and `docker image prune -f`.
4. **`notify`** — sends a pipeline status and duration summary to Telegram (`BOT_TOKEN`, `TG_NOTIFY_CHAT_ID`).

---

## License

This project is licensed under the **[MIT](LICENSE)** License.
