# Демо AI-ассистента: RAG, инструменты, лимиты и стриминг

Ассистент поддержки вымышленного SaaS «Полка» отвечает по локальной документации с цитатами, вызывает инструменты и создаёт заявку только после подтверждения в интерфейсе. Стек полностью локальный: Ollama, FastAPI, SQLite с FTS5 и `sqlite-vec`, React. Внешних API, ключей и платных сервисов нет.

## Что реализовано

- 20 синтетических документов (40 разделов) генерируются детерминированно в `backend/data/docs`.
- Гибридный поиск: BM25 через FTS5 и векторный поиск через `sqlite-vec`, слияние RRF, реранк и порог отказа.
- Бюджет контекста по секциям, последние 4 реплики истории и скользящая сводка старых реплик.
- Агентный цикл до 4 шагов: `get_account`, `list_tickets`, `create_ticket`. Создание заявки возвращает `confirmation_required` и выполняется только после `POST /api/confirmations/{id}/confirm` с `idempotency_key`.
- SSE-стриминг с событиями `queue`, `citation`, `token`, `tool_start`, `tool_result`, `heartbeat`, `done`, `error`. Повтор с тем же `request_id` возвращает сохранённый ответ.
- Лимиты: token bucket по IP и сессии, дневной бюджет в SQLite, ограниченная FIFO-очередь, лимит 3 одновременных вызова модели, освобождение слота при обрыве клиента.
- Деградация: основная модель, запасная модель, circuit breaker, выжимка из найденных чанков без LLM.
- React-чат с потоковым выводом, цитатами, статусом очереди и карточкой подтверждения заявки.

## Стек

- Python 3.12+ (проверялось на 3.15), FastAPI, Uvicorn, Pydantic, httpx
- SQLite 3.53: FTS5, `sqlite-vec`
- Ollama: `qwen2.5:3b` основная, `qwen2.5:1.5b` запасная
- `fastembed` для мультиязычных эмбеддингов и cross-encoder реранкера; при отсутствии пакета или ошибке загрузки `auto` откатывается на встроенные `HashEmbedder` и `LexicalReranker`
- React 18, Vite
- pytest и pytest-asyncio

## Запуск через Docker Compose

```bash
docker compose up --build
```

После сборки откройте http://localhost:8000. Сервис `model-init` один раз скачивает обе модели в volume `ollama_models`, API поднимается после этого. Документация и индекс создаются при первом старте, база лежит в volume `app_storage`.

В этом окружении Docker недоступен, поэтому `Dockerfile` и `docker-compose.yml` не запускались. В CI есть сборка образа, а бэкенд и фронтенд проверены локально.

## Локальный запуск без Docker

Нужны Python 3.12+, Node 22+ и запущенная Ollama с моделями:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
```

Бэкенд:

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

На Linux и macOS пути в `.venv/Scripts` заменяются на `.venv/bin`.

Фронтенд собирается в `backend/static`, который раздаёт FastAPI:

```bash
cd frontend
npm ci
npm run build
```

Для разработки: `npm run dev` поднимает Vite на `http://localhost:5173` и проксирует `/api` на порт 8000. Если `fastembed` не установлен, `EMBED_BACKEND=auto` и `RERANK_BACKEND=auto` используют hash и lexical fallback; это видно в `GET /api/health`.

## Проверки

Тесты и API-сценарии с подставной моделью `StubLLM`:

```bash
cd backend
.venv/Scripts/python -m pytest -q
```

Результат в этом окружении: 41 тест прошёл. Проверены стриминг, повторы, лимиты, переполнение очереди, таймаут очереди, heartbeat, обрыв клиента, вызовы инструментов, подтверждение заявки и идемпотентность, fallback при недоступных моделях, лимит шагов агента, backlog истории и бюджет контекста.

Retrieval-eval на 50 вопросах (40 с ответом в документации и 10 без ответа):

```bash
.venv/Scripts/python scripts/build_index.py
.venv/Scripts/python scripts/run_eval.py --report evals/report_hash.json
```

Результат с hash-эмбеддером и lexical-реранкером: `hit@5 = 1.0`, `refusal_accuracy = 1.0`, 50 из 50. Это проверка конвейера поиска на синтетическом наборе, а не оценка качества реальной LLM.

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

## Конфигурация

Переменные читаются из окружения, пример в `.env.example`.

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | адрес Ollama |
| `PRIMARY_MODEL` | `qwen2.5:3b` | основная модель |
| `FALLBACK_MODEL` | `qwen2.5:1.5b` | запасная модель |
| `FIRST_TOKEN_TIMEOUT` | `8` | таймаут до первого события модели, секунды |
| `TOTAL_TIMEOUT` | `90` | общий таймаут вызова модели |
| `MAX_AGENT_STEPS` | `4` | лимит шагов агентного цикла |
| `EMBED_BACKEND` | `auto` | `auto`, `fastembed` или `hash` |
| `RERANK_BACKEND` | `auto` | `auto`, `cross-encoder` или `lexical` |
| `RERANK_THRESHOLD` | `0.35` | порог реранкера для отказа |
| `RATE_BURST` | `120` | ёмкость token bucket на IP и сессию |
| `RATE_PER_SECOND` | `0.5` | пополнение token bucket |
| `DAILY_BUDGET` | `2000` | дневной лимит принятых запросов |
| `MAX_CONCURRENT_LLM` | `3` | одновременные вызовы модели |
| `QUEUE_MAX_SIZE` | `50` | длина FIFO-очереди |
| `QUEUE_TIMEOUT_SECONDS` | `20` | ожидание слота |
| `HEARTBEAT_SECONDS` | `15` | интервал heartbeat в SSE |
| `TRUST_PROXY` | `0` | доверять `X-Forwarded-For` только за своим прокси |

## API

- `POST /api/chat` с телом `{"request_id", "session_id", "message"}`. Возвращает `text/event-stream` с JSON в строках `data:`. При ошибке лимита до открытия потока: `429` и `Retry-After`.
- `POST /api/confirmations/{id}/confirm` с телом `{"idempotency_key"}`. Повтор с тем же ключом или для уже подтверждённой заявки возвращает существующую заявку с `idempotent_replay: true`.
- `POST /api/confirmations/{id}/cancel` отменяет ожидающее подтверждение.
- `GET /api/requests/{request_id}?session_id=...` возвращает сохранённый ответ.
- `GET /api/health` показывает число чанков, эмбеддер, backend модели и наличие векторного поиска.

## Структура

```text
backend/app/
  main.py          FastAPI, маршруты, сборка зависимостей
  service.py       оркестрация чата, SSE, очередь, повторы, сохранение ответов
  retrieval.py     парсинг документации, индекс, BM25 + вектор + RRF + реранк
  context.py       бюджет контекста и цитаты
  llm.py           Ollama-клиент, ResilientLLM, circuit breaker, StubLLM
  tools.py         схемы инструментов, валидация, подтверждения, аудит
  limits.py        token bucket, FIFO-очередь, дневной бюджет
  embeddings.py    fastembed-эмбеддер и hash-fallback
  docs_gen.py      20 документов и 50 eval-вопросов
backend/tests/     41 тест
loadtest/           fake_ollama.py и run_load.py
frontend/           React-чат на Vite
docs/adr/           10 принятых решений
```

## Ограничения

- Аккаунтов и авторизации нет. Личность для лимитов - IP и идентификатор сессии из localStorage; смена IP или сессии обходит лимит. Это демо, а не продакшн-шлюз.
- Один процесс и SQLite: очередь и token bucket не переживают перезапуск и не разделяются между экземплярами.
- `fastembed`-путь и Docker Compose в этом окружении не проверялись: пакет и Docker недоступны. Автотесты и замеры используют hash/lexical fallback, подставную модель и `StubLLM`.
- Целевые p95 из ADR 0001 (TTFT 1.5 с, полный ответ 8 с) относятся к реальной модели на целевом железе и требуют замера после её запуска.
- Валидность цитат в сгенерированном тексте и groundedness автоматически не оцениваются: для этого нужны реальная LLM или судья, которых в офлайн-контуре нет. Скрипт eval проверяет поиск и отказы.
- Видео демо не записано.
