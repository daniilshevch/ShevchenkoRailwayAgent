"""Адаптери: перетворюють відповіді .NET API на компактний вигляд для LLM."""

from railway_agent.adapters.search import CompactSearchResult, CompactTrain, compact_search

__all__ = ["CompactSearchResult", "CompactTrain", "compact_search"]
