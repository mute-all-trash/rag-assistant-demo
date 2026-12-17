import { useCallback, useEffect, useRef, useState } from "react";

const SUGGESTIONS = [
  {
    label: "Тарифы и лимиты",
    question: "Сколько заявок в месяц входит в тариф Team?",
  },
  {
    label: "Данные аккаунта",
    question: "Покажи аккаунт ACC-1001",
  },
  {
    label: "Создание заявки",
    question: "Создай заявку для ACC-1001",
  },
];

function newId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `id-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function getSessionId() {
  const existing = localStorage.getItem("polka_session_id");
  if (existing) return existing;
  const created = newId();
  localStorage.setItem("polka_session_id", created);
  return created;
}

function LogoMark({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M12 2.8l1.9 5.2 5.3 1.9-5.3 1.9L12 17l-1.9-5.2L4.8 9.9l5.3-1.9L12 2.8z"
        fill="currentColor"
      />
      <path d="M18.6 15.2l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8.8-2.2z" fill="currentColor" opacity="0.75" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M5 12h13M13 6l6 6-6 6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ArrowUpRightIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M7 17L17 7M9 7h8v8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ShieldIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M12 3l7 3v5.5c0 4.3-2.9 8.1-7 9.5-4.1-1.4-7-5.2-7-9.5V6l7-3z"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <path d="M9 12l2 2 4-4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

async function readSseStream(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let separator = buffer.indexOf("\n\n");
    while (separator !== -1) {
      const block = buffer.slice(0, separator);
      buffer = buffer.slice(separator + 2);
      separator = buffer.indexOf("\n\n");
      for (const line of block.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        try {
          onEvent(JSON.parse(line.slice(6)));
        } catch {
          // Битый кадр потока пропускаем, следующий кадр может быть корректным.
        }
      }
    }
  }
}

function updateLastAssistant(messages, updater) {
  const next = [...messages];
  for (let index = next.length - 1; index >= 0; index -= 1) {
    if (next[index].role === "assistant") {
      next[index] = updater(next[index]);
      return next;
    }
  }
  return next;
}

export default function App() {
  const [sessionId] = useState(getSessionId);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [health, setHealth] = useState(null);
  const listRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    fetch("/api/health")
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => setHealth(data))
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages]);

  const resizeInput = useCallback(() => {
    const field = inputRef.current;
    if (!field) return;
    field.style.height = "auto";
    const maxHeight = parseFloat(getComputedStyle(field).maxHeight);
    const limit = Number.isFinite(maxHeight) ? maxHeight : field.scrollHeight;
    field.style.height = `${Math.min(field.scrollHeight, limit)}px`;
  }, []);

  useEffect(() => {
    resizeInput();
  }, [input, resizeInput]);

  useEffect(() => {
    window.addEventListener("resize", resizeInput);
    return () => window.removeEventListener("resize", resizeInput);
  }, [resizeInput]);

  const submit = useCallback(
    async (rawText) => {
      const text = rawText.trim();
      if (!text || sending) return;
      setInput("");
      setSending(true);

      const requestId = newId();
      setMessages((current) => [
        ...current,
        { id: newId(), role: "user", content: text },
        {
          id: requestId,
          role: "assistant",
          content: "",
          citations: [],
          confirmations: [],
          status: "Отправка запроса",
          finished: false,
        },
      ]);

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ request_id: requestId, session_id: sessionId, message: text }),
        });

        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          const retryAfter = response.headers.get("Retry-After");
          const suffix = retryAfter ? ` Повторите через ${retryAfter} с.` : "";
          throw new Error(`${payload.message || payload.error || "Ошибка запроса"}.${suffix}`);
        }

        await readSseStream(response, (sse) => {
          setMessages((current) =>
            updateLastAssistant(current, (message) => {
              if (sse.type === "queue") {
                const status = sse.position > 0 ? `В очереди, позиция ${sse.position}` : "Запрос принят";
                return { ...message, status };
              }
              if (sse.type === "token") {
                return { ...message, content: message.content + sse.text, status: "Пишет ответ" };
              }
              if (sse.type === "citation") {
                const key = `${sse.doc_id}#${sse.anchor}`;
                const exists = message.citations.some((item) => `${item.doc_id}#${item.anchor}` === key);
                if (exists) return message;
                return { ...message, citations: [...message.citations, sse] };
              }
              if (sse.type === "tool_start") {
                return { ...message, status: `Вызов инструмента ${sse.tool}` };
              }
              if (sse.type === "tool_result") {
                const confirmations = [...message.confirmations];
                if (sse.status === "confirmation_required" && sse.content.confirmation_id) {
                  if (!confirmations.some((item) => item.id === sse.content.confirmation_id)) {
                    confirmations.push({
                      id: sse.content.confirmation_id,
                      tool: sse.tool,
                      args: sse.content.args || {},
                      summary: sse.content.summary || "Требуется подтверждение",
                      state: "pending",
                      idempotencyKey: newId(),
                      result: null,
                    });
                  }
                }
                return { ...message, confirmations, status: `Инструмент ${sse.tool}: ${sse.status}` };
              }
              if (sse.type === "error") {
                return { ...message, status: "Ошибка", finished: true, error: sse.message || sse.code };
              }
              if (sse.type === "done") {
                const status = sse.fallback ? "Ответ без генерации" : sse.replayed ? "Ответ из кэша" : "Готово";
                return { ...message, status, finished: true };
              }
              return message;
            })
          );
        });
      } catch (error) {
        setMessages((current) =>
          updateLastAssistant(current, (message) => ({
            ...message,
            status: "Ошибка",
            finished: true,
            error: error instanceof Error ? error.message : "Неизвестная ошибка",
          }))
        );
      } finally {
        setMessages((current) =>
          updateLastAssistant(current, (message) =>
            message.finished ? message : { ...message, finished: true, status: message.status || "Готово" }
          )
        );
        setSending(false);
      }
    },
    [sending, sessionId]
  );

  const decideConfirmation = useCallback(async (confirmation, action) => {
    const confirmationId = confirmation.id;
    setMessages((current) =>
      current.map((message) => {
        if (!message.confirmations) return message;
        return {
          ...message,
          confirmations: message.confirmations.map((item) =>
            item.id === confirmationId ? { ...item, state: "sending" } : item
          ),
        };
      })
    );

    const applyResult = (state, result, errorText) => {
      setMessages((current) =>
        current.map((message) => {
          if (!message.confirmations) return message;
          return {
            ...message,
            confirmations: message.confirmations.map((item) =>
              item.id === confirmationId ? { ...item, state, result, error: errorText } : item
            ),
          };
        })
      );
    };

    try {
      if (action === "confirm") {
        const key = confirmation.idempotencyKey || newId();
        const response = await fetch(`/api/confirmations/${confirmationId}/confirm`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ idempotency_key: key }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(payload.error || "Не удалось подтвердить действие");
        }
        applyResult("confirmed", payload.ticket || payload, null);
      } else {
        const response = await fetch(`/api/confirmations/${confirmationId}/cancel`, { method: "POST" });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(payload.error || "Не удалось отменить действие");
        }
        applyResult("cancelled", payload, null);
      }
    } catch (error) {
      applyResult("failed", null, error instanceof Error ? error.message : "Ошибка");
    }
  }, []);

  const handleSubmit = (event) => {
    event.preventDefault();
    submit(input);
  };

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <LogoMark size={22} />
          </div>
          <div>
            <h1>Полка</h1>
            <p className="subtitle">Ассистент поддержки по документации</p>
          </div>
        </div>
        <div className="health" aria-live="polite">
          {health ? (
            <>
              <span className="health-pill" title="Основная модель">модель: {health.primary_model}</span>
              <span className="health-pill" title="Поиск по документации">поиск: {health.embedder}</span>
              <span className="health-pill" title="Проиндексировано фрагментов">фрагментов: {health.chunks}</span>
            </>
          ) : (
            <span className="health-pill offline">сервер недоступен</span>
          )}
        </div>
      </header>

      <main className="chat" ref={listRef} aria-live="polite">
        {messages.length === 0 ? (
          <section className="empty">
            <div className="empty-glow" aria-hidden="true" />
            <div className="empty-mark" aria-hidden="true">
              <LogoMark size={28} />
            </div>
            <span className="eyebrow">RAG · инструменты · подтверждение</span>
            <h2>Чем помочь по «Полке»?</h2>
            <p>Спросите по документации, посмотрите аккаунт или поручите создать заявку. Ответы подкрепляются цитатами из базы знаний.</p>
            <div className="suggestions">
              {SUGGESTIONS.map((item) => (
                <button
                  key={item.label}
                  type="button"
                  className="suggestion"
                  disabled={sending}
                  onClick={() => submit(item.question)}
                >
                  <span className="suggestion-label">{item.label}</span>
                  <span className="suggestion-question">{item.question}</span>
                  <span className="suggestion-arrow" aria-hidden="true">
                    <ArrowUpRightIcon />
                  </span>
                </button>
              ))}
            </div>
          </section>
        ) : (
          messages.map((message) => (
            <article key={message.id} className={`message ${message.role}`}>
              {message.role === "assistant" ? (
                <div className="avatar assistant" aria-hidden="true">
                  <LogoMark size={16} />
                </div>
              ) : null}
              <div className="bubble">
                {message.content ? <p className="text">{message.content}</p> : null}
                {message.role === "assistant" && message.status ? (
                  <p className={`status ${message.finished ? "finished" : "active"}`}>
                    <span className="status-dot" aria-hidden="true" />
                    {message.status}
                  </p>
                ) : null}
                {message.error ? <p className="error">{message.error}</p> : null}
                {message.citations && message.citations.length > 0 ? (
                  <div className="citations">
                    <span className="citations-label">Источники</span>
                    <ul aria-label="Источники">
                      {message.citations.map((citation) => (
                        <li key={`${citation.doc_id}#${citation.anchor}`}>
                          <span className="chip">
                            {citation.doc_id}#{citation.anchor}
                          </span>
                          <span className="citation-title">
                            {citation.title}: {citation.heading}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {message.confirmations && message.confirmations.length > 0
                  ? message.confirmations.map((confirmation) => (
                      <section key={confirmation.id} className="confirmation" aria-label="Подтверждение действия">
                        <div className="confirmation-head">
                          <div className="confirmation-icon" aria-hidden="true">
                            <ShieldIcon />
                          </div>
                          <div>
                            <h3>Создание заявки</h3>
                            <p className={`confirmation-badge ${confirmation.state}`}>
                              {confirmation.state === "pending"
                                ? "Требует подтверждения"
                                : confirmation.state === "sending"
                                  ? "Отправка..."
                                  : confirmation.state === "confirmed"
                                    ? "Подтверждено"
                                    : confirmation.state === "cancelled"
                                      ? "Отменено"
                                      : "Ошибка"}
                            </p>
                          </div>
                        </div>
                        <p>{confirmation.summary}</p>
                        <dl>
                          {Object.entries(confirmation.args || {}).map(([key, value]) => (
                            <div key={key}>
                              <dt>{key}</dt>
                              <dd>{String(value)}</dd>
                            </div>
                          ))}
                        </dl>
                        {confirmation.state === "pending" || confirmation.state === "sending" ? (
                          <div className="actions">
                            <button
                              type="button"
                              className="primary"
                              disabled={confirmation.state === "sending"}
                              onClick={() => decideConfirmation(confirmation, "confirm")}
                            >
                              Подтвердить
                            </button>
                            <button
                              type="button"
                              className="ghost"
                              disabled={confirmation.state === "sending"}
                              onClick={() => decideConfirmation(confirmation, "cancel")}
                            >
                              Отменить
                            </button>
                          </div>
                        ) : null}
                        {confirmation.state === "confirmed" && confirmation.result ? (
                          <p className="confirmation-result success">
                            Заявка создана: <strong>{confirmation.result.id}</strong>, статус{" "}
                            <span className="ticket-status">{confirmation.result.status}</span>
                            {confirmation.result.idempotent_replay ? " (повторный запрос, дубликат не создан)" : ""}
                          </p>
                        ) : null}
                        {confirmation.state === "cancelled" ? <p className="confirmation-result">Действие отменено.</p> : null}
                        {confirmation.state === "failed" ? (
                          <p className="error">{confirmation.error || "Не удалось выполнить действие"}</p>
                        ) : null}
                      </section>
                    ))
                  : null}
              </div>
              {message.role === "user" ? (
                <div className="avatar user" aria-hidden="true">
                  Вы
                </div>
              ) : null}
            </article>
          ))
        )}
      </main>

      <div className="composer-wrap">
        <form className="composer" onSubmit={handleSubmit}>
          <label htmlFor="message" className="sr-only">
            Вопрос ассистенту
          </label>
          <textarea
            id="message"
            ref={inputRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                submit(input);
              }
            }}
            placeholder="Спросите по документации или попросите создать заявку"
            rows={1}
            maxLength={4000}
            disabled={sending}
          />
          <button
            type="submit"
            className="send-button"
            aria-label={sending ? "Отправка" : "Отправить"}
            title={sending ? "Отправка" : "Отправить"}
            disabled={sending || !input.trim()}
          >
            {sending ? <span className="spinner" aria-hidden="true" /> : <SendIcon />}
          </button>
        </form>
        <p className="composer-hint">Enter - отправить, Shift+Enter - новая строка. Ответы строятся по документации «Полки».</p>
      </div>
    </div>
  );
}
