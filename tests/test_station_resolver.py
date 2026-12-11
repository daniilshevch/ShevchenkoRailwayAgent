import pytest

from railway_agent.stations import (
    AmbiguousStationError,
    StationNotResolvedError,
    StationResolver,
)


@pytest.fixture(scope="module")
def resolver() -> StationResolver:
    return StationResolver.from_package_data()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Львів", "Lviv"),  # точна українська назва
        ("Lviv", "Lviv"),  # точна англійська назва
        ("  львів ", "Lviv"),  # регістр і пробіли
        ("Одеса", "Odesa-Holovna"),  # початок назви
        ("Роздільна", "Rozdilna-1"),
        ("odesa-holovna", "Odesa-Holovna"),
    ],
)
def test_resolves_known_station(resolver: StationResolver, query: str, expected: str) -> None:
    assert resolver.resolve(query).english == expected


def test_typo_gives_suggestions(resolver: StationResolver) -> None:
    with pytest.raises(StationNotResolvedError) as error:
        resolver.resolve("Тернопль")
    assert "Тернопіль" in error.value.suggestions


def test_ambiguous_prefix(resolver: StationResolver) -> None:
    # "Ка" — початок кількох назв (Карпати, Калинівка-1, Казатин-1, ...): не вгадуємо
    with pytest.raises(AmbiguousStationError) as error:
        resolver.resolve("Ка")
    assert len(error.value.candidates) > 1


def test_empty_query(resolver: StationResolver) -> None:
    with pytest.raises(StationNotResolvedError):
        resolver.resolve("   ")
