# Kortex

[English](README.md) | **Русский**

Личный Telegram-ассистент на Python (`Aiogram 3` + OpenAI-compatible LLM/Whisper API) с долговременной гибридной памятью в PostgreSQL (`pgvector` + локальные ONNX-эмбеддинги `FastEmbed`), доменным маршрутизатором инструментов, заметками (с опциональной привязкой к задачам), задачами, напоминаниями, веб-поиском и чтением YouTube, поддержкой чатов Telegram Business и изолированной Python-песочницей.

Доступ к боту ограничен белым списком Telegram ID (`ALLOWED_USER_IDS`); публичных пользовательских ролей и веб-интерфейса нет.

---

## Архитектура

Приложение работает в режиме polling (`app/main.py`) и разделено на слои: `middlewares` → `filters` → `routers` → `services` → `repositories` → PostgreSQL (`SQLAlchemy Async` + `pgvector`), с централизованными LLM-промптами в `app/core/prompts.py` и внешними интеграциями в `app/integrations/`.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                       Telegram Bot API (Aiogram 3)                     │
│  AccessMiddleware (ALLOWED_USER_IDS) │ TypingMiddleware │ BotCommands  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Updates (текст, голос, фото, файлы, fwd, бизнес)
┌───────────────────────────────────▼────────────────────────────────────┐
│                    AssistantService (app/services/)                    │
│  1. Короткая TX: загрузка history (PostgreSQL) + Auto-RAG (pgvector)   │
│  2. Intent Router (JSON): домены + tool_choice="required" / chat       │
│  3. Tool Loop (до 12 итераций) + восстановление и расширение при 400   │
│  4. Короткая TX: сохранение user/assistant сообщений в chat_messages   │
└──────────────┬─────────────────────────────────────────┬───────────────┘
               │                                         │
┌──────────────▼──────────────────┐     ┌────────────────▼───────────────┐
│   PostgreSQL 16 + pgvector      │     │ OpenAIClient (sticky failover) │
│ • chat_messages                 │     │ • Chat / Vision / Intent Router│
│ • memories (HNSW + Russian FTS) │     │ • Whisper STT (голос, fwd)     │
│ • notes, tasks, reminders       │     │ • Пул ключей (429/401 cooldown)│
└─────────────────────────────────┘     └────────────────┬───────────────┘
               ▲                                         │
┌──────────────┴──────────────────┐     ┌────────────────▼───────────────┐
│  APScheduler (AsyncIOScheduler) │     │      13 тулов (6 доменов)      │
│ • Поллер напоминаний (15 сек)   │     │ memory │ notes │ tasks │ remind│
│ • Брифинги (cron в TIMEZONE)    │     │ web (Tavily/DDGS/YT) │ python  │
└─────────────────────────────────┘     └────────────────────────────────┘
```

### Ключевые архитектурные детали
* **Короткие транзакции БД:** сессии SQLAlchemy открываются только на чтение/запись и закрываются до HTTP-запросов к LLM, поиску или погоде, чтобы долгие сетевые вызовы не держали соединения PostgreSQL. Пишущие операции используют `session_maker.begin()` для автоматического commit/rollback, а операции чтения — короткий контекст `session_maker()`.
* **Централизованные промпты:** все системные промпты, правила intent-роутера, подсказки восстановления тулов, дефолтные промпты для медиа, инструкции редактора брифинга и YouTube-fallback собраны в `app/core/prompts.py`.
* **Локальные эмбеддинги (`FastEmbed`) и память:** векторизация (`intfloat/multilingual-e5-small`, 384 измерения) выполняется локально через ONNX Runtime в отдельном потоке (`asyncio.to_thread`), модель кэшируется в `./data/fastembed` и автоматически выгружается из RAM после простоя (`EMBEDDING_IDLE_UNLOAD_SECONDS=300`) вместе с ограничениями `mem_limit: 512m`, `MALLOC_ARENA_MAX=2` и `OMP_NUM_THREADS=2`.
* **Ротация ключей API (`OpenAIClient`):** при передаче нескольких ключей через запятую в `OPENAI_API_KEY` используется sticky failover с per-key cooldown по заголовку `retry-after` (или `60` с при `429` и `3600` с при `401`/`403`) и `max_retries=0` на уровне SDK, чтобы не ждать паузу на исчерпанном ключе. Для корректного разделения квот на Groq ключи должны принадлежать **разным** организациям/аккаунтам.
* **Буферы в памяти:** FSM-состояния (`MemoryStorage`), буфер пересланных сообщений (`ForwardBufferService`), буфер чатов Telegram Business (`BusinessBufferService` с синхронизацией правок/удалений) и задачи `APScheduler` хранятся в RAM процесса бота; после рестарта контейнера временные буферы сбрасываются, а история диалога, память, заметки, напоминания и задачи сохраняются в PostgreSQL.

---

## Основной функционал

### Диалог, история и доступ
* **Контроль доступа (`AccessMiddleware`):** бот игнорирует сообщения ботов и пользователей не из `ALLOWED_USER_IDS`; для неавторизованных callback-кнопок отвечает алертом «Доступ запрещён».
* **Контекст диалога (`chat_messages`):** для каждого пользователя подгружаются последние сообщения в пределах `DIALOG_HISTORY_LIMIT` (`12`) и `DIALOG_HISTORY_MAX_CHARS` (`6000`).
* **Защита от раздувания истории:** если к запросу приложен длинный текст документа или пачка пересланных сообщений (`extra_context`), в текущий вызов LLM он уходит целиком, а в `chat_messages` сохраняется сжатое превью (до `280` символов), чтобы большие дампы не переотправлялись в следующих вопросах.
* **Форматирование:** исходящий Markdown конвертируется в Telegram HTML (`answer_html_long`) с автоматической разбивкой длинных сообщений и fallback на plain text при `TelegramBadRequest`.
* **Настройка языка (`USER_LANGUAGE`):** задаёт основной язык (по умолчанию `ru`) для ответов ассистента, сводок брифинга, поиска новостей, выбора субтитров YouTube и транскрибации Whisper.

### Долговременная память (`pgvector` + `FastEmbed`)
* **Вектор + полнотекстовый поиск:** модель `intfloat/multilingual-e5-small` (при отсутствии во встроенном списке `fastembed` регистрируется автоматически через `TextEmbedding.add_custom_model` с `PoolingType.MEAN` и `onnx/model.onnx`) пишет 384-мерные векторы в таблицу `memories` с индексом HNSW (`vector_cosine_ops`, `m=16`, `ef_construction=64`).
* **Гибридное ранжирование (PostgreSQL):**
  `score = (1 - cosine_distance) + 0.25 * min(10 * ts_rank('russian'), 1.0) + exact_ilike_boost(0.2)`
  Для тестового SQLite-движка реализован эквивалентный Python fallback (`_search_fallback`).
* **Auto-RAG:** перед вызовом LLM для запроса длиной от 4 символов выбираются до 5 записей с `min_score = 0.81` (лимит блока `1000` символов) вместе с их `#id`, чтобы модель могла сразу ссылаться на запись при правке или удалении.
* **Управление памятью:** `save_memory`, `search_memory`, `update_memory` (обновляет текст и пересчитывает эмбеддинг в `pgvector`) и `delete_memory`.

### Доменный Intent Router и инструменты (13 тулов по 6 доменам)
Для текстовых, голосовых, документных запросов и подписей к изображениям при `INTENT_ROUTER_ENABLED=True` сначала выполняется лёгкий текстовый JSON-шаг маршрутизации (`_route_intent`, `temperature=0.0`, `response_format={"type": "json_object"}`) по последним 4 сообщениям, состоянию Auto-RAG и превью вложений:
* Если достаточно обычного ответа или данные уже есть в контексте (`domains: []`), основной вызов идёт **без JSON-схем инструментов**.
* Если нужны инструменты и `must_call_tool: true`, перед шагом 0 предзагружается контекст домена (`#id` открытых задач и счётчики заметок), модель получает **только схемы выбранных доменов** и **`tool_choice="required"`** (на шагах `>= 1` возвращается `"auto"` для формирования финального ответа).
* При `400 BadRequestError` (`attempted to call tool '...' which was not in request.tools` или неверные аргументы) `_chat_with_tool_recovery` автоматически расширяет `tool_schemas`, если вызванный инструмент есть в `ToolRegistry`, либо делает один повтор с `tool_choice="auto"` и подсказкой валидных имён, а далее — безопасный fallback без `tools` (включая перехват `Tool choice is none, but model called a tool`). При `429 RateLimitError` на основном пуле роутер не тратит лишний запрос и отдаёт пользователю сообщение с временем ожидания.

| Домен | Инструменты | Назначение |
|---|---|---|
| `memory` | `save_memory`, `search_memory`, `update_memory`, `delete_memory` | Сохранение, гибридный поиск, обновление с перевекторизацией и удаление фактов |
| `notes` | `manage_notes` | Структурированные заметки/идеи (заголовок ИИ + выжимка), опциональная привязка `task_id`, выборка по задаче (`task_id` / `0` для непривязанных), перепривязка/отвязка через `update` |
| `tasks` | `manage_tasks` | Добавление, список (`pending`/`done`/`all` с `notes_count`), обновление по `#id`, закрытие и удаление задач (включая батчи `titles=[...]` / `task_ids=[...]`) |
| `reminders` | `set_reminder`, `manage_reminders` | Одноразовые (`delay_minutes`, `run_at`), cron-напоминания (`repeat_cron`), список и отмена |
| `web` | `web_search`, `search_news`, `fetch_url`, `get_weather` | Поиск (`Tavily` → `DuckDuckGo`), свежие новости (`Google News RSS` / `Tavily` / `ddgs.news`), чтение URL (`trafilatura`) и метаданных/субтитров YouTube, погода (`Open-Meteo` / `MET Norway`) |
| `python` | `run_python` | Изолированный запуск Python для точной математики, дат и парсинга |

Результаты тулов ограничиваются `TOOL_RESULT_MAX_CHARS` (`2800`), а системные ошибки возвращаются с `"retryable": false`, чтобы модель не уходила в цикл повторов.

### Веб, YouTube, погода и Python-песочница
* **Поиск, новости, URL и YouTube (`WebIntegration`):** при наличии `TAVILY_API_KEY` запросы идут через Tavily API (`search_depth="basic"`, для `search_news` — `topic="news"` и `time_range`). Без ключа или при ошибке `web_search` использует `ddgs.text`, а `search_news` — Google News RSS (`when:Nd`) с fallback на `ddgs.news`. `fetch_url` блокирует не-`http/https` схемы, локальные хосты и приватные/reserved IP (`_validate_public_url` по DNS до запроса), скачивает до `2 МБ` и извлекает чистый текст через `trafilatura` (до `2600` символов). Для ссылок YouTube (`watch`, `shorts`, `youtu.be`, `live`, `embed`) `fetch_url` достаёт название, канал, длительность, описание и RU/EN-субтитры через InnerTube (`ANDROID`) с fallback на `oembed` — без cookie-баннеров и нагрузки на RAM.
* **Погода (`WeatherIntegration`):** геокодинг и прогноз Open-Meteo с автоматическими повторами при кратковременных 5xx/таймаутах и fallback на MET Norway (`api.met.no`) — текущие показатели с ощущением, ветром/порывами и влажностью, дневной диапазон, детализация типов и времени осадков, почасовой прогноз на ближайшие 24 часа, рекомендации по одежде `outfit_advice`, расшифровка кодов погоды WMO на русском.
* **Python-песочница (`CodeRunnerService`):** запускает `python -I -c` во временной директории со сброшенным `env` (`PYTHONIOENCODING`, `PYTHONUNBUFFERED`, `MALLOC_ARENA_MAX=2`), таймаутом `PYTHON_SANDBOX_TIMEOUT` (`5.0` с), обрезкой вывода на `2400` символов и лимитами `resource` на Linux (`512 МБ` адресного пространства, CPU по таймауту, `1 МБ` на размер файла).

### Напоминания, задачи и ежедневные брифинги
* **Напоминания (`ReminderService` + `SchedulerService`):** относительные задержки (`delay_minutes`) вычисляются напрямую в Python от текущего момента в `TIMEZONE`, поддерживаются `run_at` (ISO 8601) и 5-польный `repeat_cron` (`APScheduler CronTrigger.from_crontab`). Поллер проверяет наступившие напоминания каждые `REMINDER_POLL_SECONDS` (`15` с) и останавливает бесконечные повторы при перманентных сбоях доставки (например, если бот заблокирован).
* **Ежедневные брифинги (`BriefingService` + `NewspaperRenderer` + `send_morning_digest`):** запускаются по `MORNING_DIGEST_CRON` (по умолчанию `0 8,20 * * *` — утром и вечером в `TIMEZONE`) и доступны вручную через `/briefing` (или `/digest`). Отправляют раздельно **карточку-дашборд** `kortex_0_briefing.png` (погода, осадки, почасовая лента, рекомендации по одежде и планы на день) и следом **многостраничный альбом** свежих новостей `Kortex Daily` (🌍 Мир, 🇷🇺 Россия, 📍 `DEFAULT_CITY`, до 6–8 отобранных материалов в рубрике с временем публикации и фото), догружая тексты и картинки (`enclosure` / `og:image`) с fallback по секциям и на HTML-текст.

### Голос, фото, документы и пересланные сообщения
* **Голос:** расшифровка через Whisper (`OPENAI_WHISPER_MODEL`), далее сообщение уходит в обычный диалог с учётом возможных опечаток распознавания.
* **Изображения и Vision:** фото и несжатые картинки-документы (`.jpg`, `.jpeg`, `.png`, `.webp`, до `15 МБ`, до 3 изображений за ход) сжимаются (`<= 1024px`, JPEG `<= 250 КБ`), кодируются в base64 и передаются в мультимодальный запрос (при заданном `OPENAI_VISION_MODEL` модель переопределяется на него, с автоматическим переключением на текстовую модель при `429` уже после выполнения инструментов).
* **Документы (`app/utils/documents.py`):** извлекает текст из `.pdf` (`pypdf`), `.docx` (`python-docx`, абзацы и таблицы), `.pptx` (stdlib `zipfile` + `ElementTree` по слайдам), `.xlsx`/`.xlsm` (`openpyxl`, `read_only=True`) и текстовых/код-файлов (`.txt`, `.md`, `.log`, `.py`, `.js`, `.ts`, `.json`, `.yaml`, `.sql`, `.env` и др., кодировки `utf-8`/`cp1251`/`latin-1`) с лимитом `5500` символов.
* **Пересланные пачки (`ForwardBufferService`):** объединяет серии пересланных сообщений (текст, подписи, транскрибированный голос, фото, документы, метки видео/стикеров) с задержкой debounce `1.0` с (TTL `900` с, макс. `6000` символов и `3` изображения) и предлагает кнопки **«🧠 Разобрать сейчас»** / **«✖️ Отмена»** — либо автоматически прикрепляет собранную пачку к следующему твоему тексту, голосу или фото.

### Чаты Telegram Business (`BusinessChatService` + `BusinessBufferService`)
* **Жёсткий фильтр владельца и префиксов:** `ValidBusinessMessageFilter` отсекает ботов и self-echo до входа в хендлер. Доступ на уровне `business_connection` проверяется по `ALLOWED_USER_IDS`; бот реагирует только на явные префиксы из `BUSINESS_TRIGGER_WORDS` (по умолчанию `кортекс,kortex`) или `@bot_username` от владельца — обычные реплики и обращения собеседника не расходуют токены LLM.
* **Живой буфер контекста и синхронизация:** хранит до `20` последних сообщений на чат (TTL `24 ч`), включая собственные ответы Kortex, лениво скачивает до `3` свежих скриншотов только при вызове, всегда сохраняет идентификатор собеседника `display_name (@username)` (даже если буфер пуст или в нём только сообщения владельца) и синхронизируется по `edited_business_message` и `deleted_business_messages`.
* **Изоляция и оформление:** отправляет статус `<b>🤖 Kortex</b> · <i>⏳ думаю…</i>` с заменой на брендированную цитату, изолирует контекст от основной истории ЛС (`use_dialog_history=False`) и защищён от prompt-injection из реплик собеседника.

### Команды бота
Шесть основных команд регистрируются в меню Telegram при старте (`bot.set_my_commands`), плюс `/start`:
* `/briefing` — ручной запуск брифинга (погода, планы, свежие новости по миру, РФ и `DEFAULT_CITY`)
* `/notes` — список сохранённых заметок и идей (`/notes #id`, `/notes task #17` / `/notes задача 17` для фильтра по задаче, `/notes запрос` для поиска)
* `/tasks` — список открытых задач (`#id`, проект, дедлайн в локальной таймзоне, счётчик привязанных заметок)
* `/reminders` — список активных напоминаний (`#id`, локальное время, cron)
* `/clear` — очистка истории `chat_messages` и сброс буфера пересланных сообщений
* `/help` — краткая справка по возможностям
* `/start` — приветствие и список команд

---

## Стек технологий

| Компонент | Технологии |
|---|---|
| **Язык и бот** | Python 3.12, `Aiogram 3` (`aiogram>=3.13.0`), `Pydantic v2`, `pydantic-settings` |
| **LLM и аудио** | `openai` Async SDK (`chat.completions`, `audio.transcriptions`), мультимодальный Vision |
| **Эмбеддинги и векторка** | `fastembed>=0.5.0` (ONNX Runtime, `intfloat/multilingual-e5-small`), `pgvector>=0.3.0` |
| **БД и миграции** | PostgreSQL 16 (`pgvector/pgvector:pg16`), SQLAlchemy 2.0 (Async), `asyncpg`, Alembic |
| **Планировщик и сеть** | `APScheduler` (`AsyncIOScheduler`), `httpx`, `ddgs`, `trafilatura` |
| **Документы и графика** | `pypdf`, `python-docx`, `openpyxl`, `Pillow` (генерация газеты брифинга), stdlib `zipfile` + `xml.etree.ElementTree` (`.pptx`) |
| **Инфраструктура и QA** | Docker, Docker Compose, GitHub Actions, `ruff`, `mypy`, `pytest`, `pytest-asyncio`, `aiosqlite` |

---

## Структура репозитория

```text
.
├── app/
│   ├── core/            # Конфигурация (Settings на pydantic-settings) и централизованные промпты (prompts.py)
│   ├── db/              # AsyncEngine и async_session_maker (PostgreSQL)
│   ├── embeddings/      # LocalEmbeddingService (FastEmbed + кастомные E5 + auto-unload)
│   ├── filters/         # Фильтры Aiogram (HasUserFilter, NoteQueryFilter, ValidBusinessMessageFilter)
│   ├── integrations/    # OpenAIClient (failover ключей), WebIntegration (+ YouTube), WeatherIntegration
│   ├── keyboards/       # Inline-кнопки для пачек пересланных сообщений
│   ├── middlewares/     # AccessMiddleware (allowlist) и TypingMiddleware
│   ├── models/          # SQLAlchemy-модели (ChatMessage, Memory, Note, Task, Reminder)
│   ├── repositories/    # Доступ к БД + гибридный поиск (PostgreSQL FTS+Vector / SQLite fallback)
│   ├── routers/         # Тонкие роутеры: common, notes, tasks, reminders, briefing, callbacks, business, chat
│   ├── schemas/         # DTO и схемы ответа ассистента
│   ├── services/        # AssistantService (+ Intent Router), Chat/BusinessChat/Briefing/NewspaperRenderer/Memory/Note/Task/Reminder/Scheduler/Sandbox/ForwardBuffer/BusinessBuffer
│   ├── tools/           # ToolRegistry и регистрация 13 инструментов по 6 доменам
│   └── utils/           # Парсеры документов, HTML-форматтеры и склонения, Markdown -> Telegram HTML, доставка брифинга, конвертация таймзон
├── migrations/          # Миграции Alembic (0001_initial_schema, 0002_add_notes_table, 0003_link_notes_to_tasks)
├── tests/               # Модульные и интеграционные тесты (моки + SQLite + проверка SQL)
├── .github/workflows/   # CI/CD: ruff + mypy + pytest → Docker build → SSH деплой → уведомление в TG
├── docker-compose.yml   # Сервисы db (pgvector/pg16) и bot (лимит 512 МБ RAM)
├── Dockerfile           # Образ на python:3.12-slim
├── pyproject.toml       # Конфигурация ruff, mypy и pytest
├── README.md            # Документация на английском (основная)
├── README.ru.md         # Документация на русском
├── requirements.txt     # Runtime-зависимости
├── requirements-dev.txt # Dev-зависимости (pytest, aiosqlite, ruff, mypy, pre-commit)
└── .env.example         # Шаблон переменных окружения
```

---

## Сборка и запуск

### 1. Переменные окружения

Клонируйте репозиторий и создайте `.env`:

```bash
git clone https://github.com/Chabupelik/Kortex.git
cd Kortex
cp .env.example .env
```

Основные переменные в `.env`:

```env
BOT_TOKEN=1234567890:AAGrAa4b2f2OiT-example
ALLOWED_USER_IDS=123456789

# Один ключ или несколько ключей разных аккаунтов через запятую для failover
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

Остальные параметры (`EMBEDDING_MODEL`, `EMBEDDING_IDLE_UNLOAD_SECONDS`, `DIALOG_HISTORY_LIMIT`, `DIALOG_HISTORY_MAX_CHARS`, `TOOL_RESULT_MAX_CHARS`, `PYTHON_SANDBOX_TIMEOUT`, `REMINDER_POLL_SECONDS`) описаны со значениями по умолчанию в [`.env.example`](.env.example).

### 2. Запуск через Docker Compose (VPS)

```bash
docker compose up -d --build
docker compose exec -T bot alembic upgrade head
```

Кэш модели FastEmbed сохраняется в примонтированную директорию `./data` (`/app/data/fastembed`), данные PostgreSQL — в именованный volume `postgres_data`. Для контейнера `bot` задан `mem_limit: 512m` и `MALLOC_ARENA_MAX=2`, а порт БД наружу не пробрасывается.

### 3. Локальная разработка и проверки

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Команды проверки качества кода (идентичны CI в `.github/workflows/deploy.yml`):

```bash
ruff check app tests migrations
ruff format --check app tests migrations
mypy app tests
python -m pytest -v tests
```

Для запуска бота локально вне Docker укажите в `.env` `POSTGRES_HOST=localhost`, примените `alembic upgrade head` и запустите `python -m app.main`.

### 4. CI/CD (`.github/workflows/deploy.yml`)

Запускается при пуше/PR в `main` или вручную (`workflow_dispatch`):
1. **`lint-and-test`** — проверяет `ruff check`, `ruff format --check`, `mypy app tests`, `pytest -v tests`.
2. **`build`** — проверяет `docker compose config --quiet` и собирает Docker-образ.
3. **`deploy`** (при пуше в `main`) — подключается по SSH (`SERVER_IP`, `SERVER_USER`, `SSH_PRIVATE_KEY`, переменная `SERVER_PORT` по умолчанию `22`), обновляет `~/Kortex` до `origin/main` и выполняет `docker compose up -d --build --remove-orphans`, `alembic upgrade head` и `docker image prune -f`.
4. **`notify`** — отправляет сводку статусов и длительность пайплайна в Telegram (`BOT_TOKEN`, `TG_NOTIFY_CHAT_ID`).

---

## Лицензия

Проект распространяется под лицензией **[MIT](LICENSE)**.
