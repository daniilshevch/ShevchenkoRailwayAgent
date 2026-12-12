"""Адаптери: перетворюють відповіді .NET API на компактний вигляд для LLM."""

from railway_agent.adapters.search import (
    CompactSearchResult,
    CompactTrain,
    TrainCard,
    compact_search,
    train_cards,
)

__all__ = ["CompactSearchResult", "CompactTrain", "TrainCard", "compact_search", "train_cards"]
