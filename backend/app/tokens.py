from __future__ import annotations

import math

# Оценка по символам: для русского текста 1 токен примерно равен 3 символам.
# Точный подсчёт токенизатором модели подключается в проде, бюджет считается с запасом.
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def truncate_to_tokens(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if estimate_tokens(text) <= limit:
        return text
    cut = max(1, limit * CHARS_PER_TOKEN - 3)
    return text[:cut].rstrip() + "..."
