"""GET /trains/{id}/carriages: свіжий склад для картки в чаті — без LLM."""

import httpx
import pytest
from fastapi.testclient import TestClient
from test_carriages_tool import backend as carriages_backend

from railway_agent.api.dependencies import get_backend_client
from railway_agent.backend_client import BackendClient
from railway_agent.config import Settings
from railway_agent.main import create_app

URL = "/trains/21SH_2026_12_12/carriages"
PARAMS = {"from": "Odesa-Holovna", "to": "Lviv"}


def make_client(handler, requests: list[httpx.Request] | None = None) -> TestClient:
    def record(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return handler(request)

    app = create_app(Settings())
    app.dependency_overrides[get_backend_client] = lambda: BackendClient(
        httpx.AsyncClient(base_url="http://backend:8080", transport=httpx.MockTransport(record))
    )
    return TestClient(app)


def test_returns_same_card_as_carriages_event() -> None:
    requests: list[httpx.Request] = []
    with make_client(carriages_backend, requests) as client:
        response = client.get(URL, params=PARAMS, headers={"Authorization": "Bearer jwt-1"})

    assert response.status_code == 200
    card = response.json()
    assert card["train_race_id"] == "21SH_2026_12_12"
    assert (card["trip_from_id"], card["trip_to_id"]) == ("Odesa-Holovna", "Lviv")
    assert {c["number"] for c in card["carriages"]} == {2, 3, 4, 5, 6, 30}
    # той самий шлях до бекенду, що в інструмента, з JWT користувача
    (request,) = requests
    assert request.url.path.endswith("/21SH_2026_12_12/Odesa-Holovna/Lviv")
    assert request.headers["Authorization"] == "Bearer jwt-1"
    assert "passenger" not in response.text  # дані пасажирів бекенду не просочуються


@pytest.mark.parametrize(("status", "expected"), [(404, 404), (500, 502)])
def test_backend_errors_become_http_errors(status: int, expected: int) -> None:
    with make_client(lambda request: httpx.Response(status, text="error")) as client:
        assert client.get(URL, params=PARAMS).status_code == expected


@pytest.mark.parametrize(
    ("url", "params"),
    [
        ("/trains/21SH 2026/carriages", PARAMS),
        (URL, {"from": "../admin", "to": "Lviv"}),
        (URL, {"from": "Odesa-Holovna"}),
    ],
)
def test_bad_input_is_rejected_before_backend(url: str, params: dict) -> None:
    requests: list[httpx.Request] = []
    with make_client(carriages_backend, requests) as client:
        assert client.get(url, params=params).status_code == 422
    assert requests == []
