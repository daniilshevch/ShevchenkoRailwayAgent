"""Прибирає JSON, який модель зрідка пише на початку звичайної відповіді.

Спостерігалося в gpt-5.4-mini: одна відповідь містила і {"message": "..."}, і той самий текст
нормальними словами. Промптом таке надійно не заборонити, тому чистимо кодом:
- clean_reply — готову відповідь перед збереженням у стан (і щоб модель не побачила свій
  JSON в історії й не продовжила в тому ж дусі);
- ReplyFilter — потік токенів, щоб JSON не блимнув на екрані.
"""

import json

_DECODER = json.JSONDecoder()


def _split_leading_object(text: str) -> tuple[dict, str] | None:
    """({...}, решта тексту), якщо текст починається з повного JSON-об'єкта."""
    text = text.lstrip()
    if not text.startswith("{"):
        return None
    try:
        value, end = _DECODER.raw_decode(text)
    except json.JSONDecodeError:
        return None
    return value, text[end:].lstrip()


def clean_reply(text: str) -> str:
    """Текст без JSON на початку; якщо, крім JSON, нічого немає — текст із нього."""
    split = _split_leading_object(text)
    if split is None:
        return text
    value, rest = split
    if rest:
        return clean_reply(rest)
    message = value.get("message")
    # Незнайомий JSON без тексту лишаємо як є: порожня відповідь була б ще гірша
    return message if isinstance(message, str) and message.strip() else text


class ReplyFilter:
    """Те саме для потоку однієї відповіді моделі.

    Звичайний текст іде без затримки. Притримується лише відповідь, що починається з «{»:
    поки об'єкт не закриється і не стане видно, чи є після нього текст.
    """

    def __init__(self) -> None:
        self._held = ""
        self._passing = False

    def feed(self, delta: str) -> str:
        """Що з нового шматка можна показати зараз."""
        if self._passing:
            return delta
        self._held += delta
        text = self._held
        while (split := _split_leading_object(text)) and split[1]:
            text = split[1]
        if not text.strip() or text.lstrip().startswith("{"):
            return ""
        self._passing = True
        self._held = ""
        return text

    def finish(self) -> str:
        """Відповідь завершено: що лишилося показати з притриманого."""
        held, self._held = self._held, ""
        self._passing = False
        return clean_reply(held)
