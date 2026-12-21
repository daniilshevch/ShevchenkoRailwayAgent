"""Пошук станції за назвою українською або англійською.

.NET API приймає лише англійські назви станцій ("Lviv", "Odesa-Holovna"), а користувач
пише українською і часто скорочено ("Одеса"). Тут назва зводиться до точної англійської.

station_names.json — тимчасова КОПІЯ словника з бекенду
(ShevchenkoRailwayBackEnd/.../TranslationServices/Dictionaries/StationNames.json).
Якщо в бекенді додали станцію, файл треба оновити вручну. Пізніше його замінить
публічний ендпоінт зі списком станцій.
"""

import difflib
import json
from dataclasses import dataclass
from importlib import resources


@dataclass(frozen=True)
class Station:
    english: str  # саме цю назву приймає .NET API
    ukrainian: str


class StationNotResolvedError(Exception):
    """Станцію не знайдено. suggestions — схожі назви (на випадок одруку)."""

    def __init__(self, query: str, suggestions: list[str]):
        self.query = query
        self.suggestions = suggestions
        super().__init__(f"Станцію '{query}' не знайдено. Можливо: {', '.join(suggestions) or '—'}")


class AmbiguousStationError(Exception):
    """Назві відповідає кілька станцій (наприклад, коротка назва-префікс)."""

    def __init__(self, query: str, candidates: list[Station]):
        self.query = query
        self.candidates = candidates
        names = ", ".join(c.ukrainian for c in candidates)
        super().__init__(f"Назві '{query}' відповідає кілька станцій: {names}")


def _normalize(name: str) -> str:
    """Регістр, зайві пробіли та різні апострофи не мають значення."""
    name = name.strip().casefold()
    for apostrophe in ("’", "ʼ", "`", "‘"):
        name = name.replace(apostrophe, "'")
    return " ".join(name.split())


class StationResolver:
    def __init__(self, stations: list[Station]):
        self._stations = stations
        # Нормалізована назва (обома мовами) -> станція
        self._by_name: dict[str, Station] = {}
        # Точна англійська назва з API -> українська (для відповідей агента)
        self._ukrainian_by_english: dict[str, str] = {}
        for station in stations:
            self._by_name[_normalize(station.ukrainian)] = station
            self._by_name[_normalize(station.english)] = station
            self._ukrainian_by_english[station.english] = station.ukrainian

    def to_ukrainian(self, english_title: str) -> str:
        """Українська назва для назви з API; якщо її немає у словнику — повертає як є."""
        return self._ukrainian_by_english.get(english_title, english_title)

    def known_ukrainian(self, english_title: str) -> str | None:
        """Українська назва, лише якщо така англійська назва є в довіднику; інакше None."""
        return self._ukrainian_by_english.get(english_title)

    @classmethod
    def from_package_data(cls) -> "StationResolver":
        """Завантажує словник, що лежить поруч із цим модулем."""
        raw = resources.files(__package__).joinpath("station_names.json").read_text("utf-8")
        stations = [
            Station(english=s["english"], ukrainian=s["ukrainian"]) for s in json.loads(raw)
        ]
        return cls(stations)

    def resolve(self, query: str) -> Station:
        """Повертає станцію або кидає StationNotResolvedError / AmbiguousStationError.

        Порядок: точний збіг (укр. або англ.) -> збіг за початком назви
        ("Одеса" -> "Одеса-Головна").
        Нічого не вгадуємо: якщо збігу немає, повертаємо схожі назви як підказку.
        Станцій, яких немає у словнику бекенду (напр. Rivne, Lutsk), тут теж немає.
        """
        key = _normalize(query)
        if not key:
            raise StationNotResolvedError(query, [])

        if key in self._by_name:
            return self._by_name[key]

        prefix_matches = {s for name, s in self._by_name.items() if name.startswith(key)}
        if len(prefix_matches) == 1:
            return prefix_matches.pop()
        if len(prefix_matches) > 1:
            raise AmbiguousStationError(query, sorted(prefix_matches, key=lambda s: s.ukrainian))

        close = difflib.get_close_matches(key, self._by_name.keys(), n=3, cutoff=0.7)
        suggestions = list(dict.fromkeys(self._by_name[name].ukrainian for name in close))
        raise StationNotResolvedError(query, suggestions)
