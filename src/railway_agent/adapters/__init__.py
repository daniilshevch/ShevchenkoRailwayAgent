"""Адаптери: перетворюють відповіді .NET API на компактний вигляд для LLM і картки для UI."""

from railway_agent.adapters.schedule import (
    CompactSchedule,
    ScheduleCard,
    compact_schedule,
    schedule_card,
)
from railway_agent.adapters.search import (
    CompactSearchResult,
    CompactTrain,
    TrainCard,
    compact_search,
    train_cards,
)

__all__ = [
    "CompactSchedule",
    "CompactSearchResult",
    "CompactTrain",
    "ScheduleCard",
    "TrainCard",
    "compact_schedule",
    "compact_search",
    "schedule_card",
    "train_cards",
]
