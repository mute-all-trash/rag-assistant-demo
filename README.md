# RAG-ассистент поддержки

Веб-ассистент поддержки вымышленного SaaS "Полка": отвечает по локальной документации с цитатами, вызывает инструменты и создаёт заявку только после подтверждения в интерфейсе. Стек полностью локальный: Ollama, FastAPI, SQLite с FTS5 и `sqlite-vec`, React. Внешних API, ключей и платных сервисов нет.

## Стек

Python 3.12+ (проверялось на 3.15), FastAPI, Uvicorn, Pydantic, httpx, SQLite 3.53 с FTS5 и `sqlite-vec`, Ollama с моделями `qwen2.5:3b` и `qwen2.5:1.5b`, React 18, Vite, pytest и pytest-asyncio. Эмбеддинги и реранк: `fastembed` с моделью `intfloat/multilingual-e5-small` и cross-encoder `BAAI/bge-reranker-base`; если пакет не установлен или модель не загрузилась, режим `auto` переходит на встроенные `HashEmbedder` и `LexicalReranker`. Запуск через Docker Compose или локально.

## Что умеет

- 20 синтетических документов (40 разделов) генерируются детерминированно в `backend/data/docs`.
- Гибридный поиск: BM25 через FTS5 и векторный поиск через `sqlite-vec`, слияние RRF, реранк и порог отказа.
- Бюджет контекста по секциям, последние 4 реплики истории и скользящая сводка старых реплик.
- Агентный цикл до 4 шагов: `get_account`, `list_tickets`, `create_ticket`. Создание заявки возвращает `confirmation_required` и выполняется только после `POST /api/confirmations/{id}/confirm` с `idempotency_key`.
- SSE-стриминг с событиями `queue`, `citation`, `token`, `tool_start`, `tool_result`, `heartbeat`, `done`, `error`. Повтор с тем же `request_id` возвращает сохранённый ответ.
- Лимиты: token bucket по IP и сессии, дневной бюджет в SQLite, ограниченная FIFO-очередь, лимит 3 одновременных вызова модели, освобождение слота при обрыве клиента.
- Деградация: основная модель, запасная модель, circuit breaker, выжимка из найденных чанков без LLM.
- React-чат с потоковым выводом, цитатами, статусом очереди, примерами запросов и карточкой подтверждения заявки.

## Требования

- Docker Engine и Docker Compose v2 для запуска в контейнерах.
- Git.
- Для локального запуска без Docker: Python 3.12 или новее, Node.js 22 или новее и npm.
- Ollama с моделями `qwen2.5:3b` и `qwen2.5:1.5b` для ответов модели. В Docker Compose Ollama запускается отдельным сервисом, а `model-init` скачивает обе модели.
- `fastembed` нужен для мультиязычных эмбеддингов и cross-encoder реранкера. Без него поиск работает на hash-эмбеддере и lexical-реранкере.

## Установка

Переменные читаются из окружения процесса, их пример лежит в `.env.example`. В Docker Compose из `.env` рядом с `docker-compose.yml` подставляются `PRIMARY_MODEL`, `FALLBACK_MODEL`, `EMBED_BACKEND`, `RERANK_BACKEND` и `RERANK_THRESHOLD`.

### Docker Compose

```bash
docker compose up --build
```

После сборки откройте http://localhost:8000. Сервис `model-init` один раз скачивает обе модели в volume `ollama_models`, API поднимается после этого. Документация и индекс создаются при первом старте, база лежит в volume `app_storage`.

### Локальный запуск без Docker

Установите модели Ollama:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
```

Запустите бэкенд:

```bash
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
# опционально для реальных эмбеддингов и реранкера:
.venv/Scripts/python -m pip install -r requirements-local.txt
.venv/Scripts/python scripts/generate_docs.py
.venv/Scripts/python scripts/build_index.py
.venv/Scripts/python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

На Linux и macOS замените `.venv/Scripts` на `.venv/bin`.

Фронтенд собирается в `backend/static`, откуда его раздаёт FastAPI:

```bash
cd frontend
npm ci
npm run build
```

Для разработки `npm run dev` поднимает Vite на `http://localhost:5173` и проксирует `/api` на `http://localhost:8000`. Если `fastembed` не установлен, `EMBED_BACKEND=auto` и `RERANK_BACKEND=auto` используют hash и lexical fallback; текущий режим виден в `GET /api/health`.

## Переменные окружения

| Переменная | Обязательно | Описание |
|---|---|---|
| `DB_PATH` | Нет | Путь к базе SQLite, по умолчанию `backend/data/app.db`. В Docker используется `/app/storage/app.db`. |
| `DOCS_DIR` | Нет | Каталог документов, по умолчанию `backend/data/docs`. |
| `STATIC_DIR` | Нет | Каталог собранного фронтенда, по умолчанию `backend/static`. |
| `OLLAMA_URL` | Нет | Адрес Ollama API, по умолчанию `http://localhost:11434`. В Docker Compose указывает на сервис `ollama`. |
| `PRIMARY_MODEL` | Нет | Основная модель Ollama, по умолчанию `qwen2.5:3b`. |
| `FALLBACK_MODEL` | Нет | Запасная модель Ollama, по умолчанию `qwen2.5:1.5b`. |
| `EMBED_BACKEND` | Нет | Режим эмбеддингов: `auto`, `fastembed` или `hash`. По умолчанию `auto` с откатом на `hash`. |
| `EMBEDDING_MODEL` | Нет | Модель `fastembed` для эмбеддингов, по умолчанию `intfloat/multilingual-e5-small`. |
| `RERANK_BACKEND` | Нет | Режим реранкера: `auto`, `cross-encoder` или `lexical`. По умолчанию `auto` с откатом на `lexical`. |
| `RERANK_MODEL` | Нет | Модель cross-encoder, по умолчанию `BAAI/bge-reranker-base`. |
| `RERANK_THRESHOLD` | Нет | Порог реранкера для отказа от ответа, по умолчанию `0.35`. |
| `RERANK_CANDIDATES` | Нет | Число кандидатов, которые попадают на реранк, по умолчанию `20`. |
| `FIRST_TOKEN_TIMEOUT` | Нет | Таймаут до первого события модели в секундах, по умолчанию `8`. |
| `TOTAL_TIMEOUT` | Нет | Общий таймаут вызова модели в секундах, по умолчанию `90`. |
| `MAX_AGENT_STEPS` | Нет | Максимум шагов агентного цикла, по умолчанию `4`. |
| `TOOL_TIMEOUT` | Нет | Таймаут выполнения инструмента в секундах, по умолчанию `3`. |
| `TRUST_PROXY` | Нет | Значение `1` включает доверие заголовку `X-Forwarded-For`. Включайте только за своим reverse proxy, по умолчанию `0`. |
| `RATE_BURST` | Нет | Ёмкость token bucket на IP и сессию, по умолчанию `120`. |
| `RATE_PER_SECOND` | Нет | Пополнение token bucket в секунду, по умолчанию `0.5`. |
| `DAILY_BUDGET` | Нет | Дневной лимит принятых запросов, по умолчанию `2000`. |
| `MAX_CONCURRENT_LLM` | Нет | Число одновременных вызовов модели, по умолчанию `3`. |
| `QUEUE_MAX_SIZE` | Нет | Длина FIFO-очереди, по умолчанию `50`. |
| `QUEUE_TIMEOUT_SECONDS` | Нет | Ожидание слота в очереди в секундах, по умолчанию `20`. |
| `HEARTBEAT_SECONDS` | Нет | Интервал SSE heartbeat в секундах, по умолчанию `15`. |
| `FASTEMBED_CACHE_PATH` | Нет | Каталог кэша моделей `fastembed`. Если пусто, используется каталог библиотеки по умолчанию; в Docker задан `/app/models`. |

## API

- `POST /api/chat` с телом `{"request_id", "session_id", "message"}`. Возвращает `text/event-stream` с JSON в строках `data:`. При ошибке лимита до открытия потока возвращает `429` и `Retry-After`.
- `POST /api/confirmations/{id}/confirm` с телом `{"idempotency_key"}`. Повтор с тем же ключом или для уже подтверждённой заявки возвращает существующую заявку с `idempotent_replay: true`.
- `POST /api/confirmations/{id}/cancel` отменяет ожидающее подтверждение.
- `GET /api/requests/{request_id}?session_id=...` возвращает сохранённый ответ.
- `GET /api/health` показывает число чанков, эмбеддер, backend модели, векторный поиск и модели Ollama.

## Данные

Аккаунты, заявки, подтверждения, аудит инструментов, сообщения, сводки, сохранённые ответы, дневной расход лимитов, чанки документов и индекс хранятся в SQLite по пути `DB_PATH`. В Docker база лежит в volume `app_storage`.

Документы находятся в `DOCS_DIR` и генерируются детерминированно. При первом старте с пустым индексом бэкенд создаёт документацию и строит индекс. Если сменить модель эмбеддингов, индекс нужно пересобрать или удалить базу.

Внешних API и ключей нет. Для ответов используется локальная Ollama, а `fastembed` при первом запуске может скачать модели в кэш `FASTEMBED_CACHE_PATH`.

## Структура проекта

```text
backend/
  app/
    main.py          FastAPI, маршруты, сборка зависимостей
    service.py       оркестрация чата, SSE, очередь, повторы, сохранение ответов
    retrieval.py     парсинг документации, индекс, BM25 + вектор + RRF + реранк
    context.py       бюджет контекста и цитаты
    llm.py           Ollama-клиент, ResilientLLM, circuit breaker, StubLLM
    tools.py         схемы инструментов, валидация, подтверждения, аудит
    limits.py        token bucket, FIFO-очередь, дневной бюджет
    embeddings.py    fastembed-эмбеддер и hash-fallback
    docs_gen.py      20 документов и 50 eval-вопросов
  data/docs/         синтетическая документация
  evals/             вопросы и отчёт retrieval-eval
  tests/             41 тест
  scripts/           генерация документации, сборка индекса, eval
loadtest/            fake_ollama.py и run_load.py
frontend/            React-чат на Vite
docs/adr/            10 принятых решений
.github/workflows/   CI
Dockerfile
docker-compose.yml
```

## Разработка и проверки

Тесты и API-сценарии с подставной моделью `StubLLM`:

```bash
cd backend
.venv/Scripts/python -m pytest -q
```

В текущем наборе 41 тест. Проверены стриминг, повторы, лимиты, переполнение очереди, таймаут очереди, heartbeat, обрыв клиента, вызовы инструментов, подтверждение заявки и идемпотентность, fallback при недоступных моделях, лимит шагов агента, backlog истории и бюджет контекста.

Retrieval-eval на 50 вопросах (40 с ответом в документации и 10 без ответа):

```bash
cd backend
.venv/Scripts/python scripts/build_index.py
.venv/Scripts/python scripts/run_eval.py --report evals/report_hash.json
```

Результат с hash-эмбеддером и lexical-реранкером: `hit@5 = 1.0`, `refusal_accuracy = 1.0`, 50 из 50. Это проверка конвейера поиска на синтетическом наборе, а не оценка качества реальной LLM.

Сборка фронтенда:

```bash
cd frontend
npm ci
npm run build
```

GitHub Actions при push в `main` и pull request запускает backend-тесты, генерацию документации и индекса, retrieval-eval, сборку фронтенда и `docker build`. Автоматического деплоя нет.

## Нагрузочные прогоны

Генератор `loadtest/run_load.py` читает SSE потоково и считает время до первого события, TTFT, полное время, коды 200/429, завершённые ответы и обрывы. Профили: `baseline` (30 rpm, 60 с), `burst` (120 rpm, 30 с), `abort` (60 rpm, 15 с, обрыв после первого токена).

Подставная модель и API для прогона:

```bash
# терминал 1: подставная Ollama с задержкой 1.5 с до первого токена и 20 токенами
FAKE_FIRST_TOKEN_DELAY=1.5 FAKE_TOKEN_DELAY=0.04 FAKE_TOKENS=20 python loadtest/fake_ollama.py

# терминал 2: API с hash-эмбеддером без скачивания моделей
OLLAMA_URL=http://127.0.0.1:11434 EMBED_BACKEND=hash RERANK_BACKEND=lexical \
  python -m uvicorn app.main:create_app --factory --app-dir backend --port 8000

# терминал 3
python loadtest/run_load.py --base-url http://127.0.0.1:8000 --profile baseline --output loadtest/results/baseline_fake.json
python loadtest/run_load.py --base-url http://127.0.0.1:8000 --profile burst --output loadtest/results/burst_fake.json
python loadtest/run_load.py --base-url http://127.0.0.1:8000 --profile abort --output loadtest/results/abort_fake.json
```

Замеры в `loadtest/results/*_fake.json` сняты на Windows с подставной моделью и hash-эмбеддером. Скорость реальной LLM они не показывают: задержка задана искусственно, чтобы проверить очередь и лимиты.

| Профиль | Запросов | 200 / 429 | TTFT p50 / p95, мс | Полный ответ p50 / p95, мс | Обрывы |
|---|---:|---:|---:|---:|---:|
| baseline | 30 | 30 / 0 | 1557 / 1569 | 2512 / 2525 | 0 |
| burst | 60 | 60 / 0 | 11078 / 19588 | 12063 / 20545 | 0 |
| abort | 15 | 15 / 0 | 1556 / 1569 | 1556 / 1569 | 15 |

Во время burst три слота заняты, запросы ждут в очереди: отсюда рост TTFT при быстром первом событии (p95 около 39 мс). После abort-профиля счётчик активных запросов подставной модели вернулся к нулю, максимальная одновременная активность за все прогоны составила 3.

## Ограничения

- Аккаунтов и авторизации нет. Личность для лимитов - IP и идентификатор сессии из localStorage; смена IP или сессии обходит лимит. Это демо, а не продакшн-шлюз.
- Один процесс и SQLite: очередь и token bucket не переживают перезапуск и не разделяются между экземплярами.
- Путь `fastembed` и запуск через Docker Compose требуют отдельной проверки на целевом окружении. Автотесты и замеры используют hash/lexical fallback, подставную модель и `StubLLM`.
- Целевые p95 из ADR 0001 (TTFT 1.5 с, полный ответ 8 с) относятся к реальной модели на целевом железе и требуют замера после её запуска.
- Валидность цитат в сгенерированном тексте и groundedness автоматически не оцениваются: для этого нужны реальная LLM или судья, которых в офлайн-контуре нет. Скрипт eval проверяет поиск и отказы.
