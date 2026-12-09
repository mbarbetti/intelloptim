"""Trial history, importance, versions and shared studies over a mock server."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List

import httpx
import pytest

import intelloptim as intopt
from intelloptim._internal.schemas import API_VERSION, TrialState
from intelloptim.client.api import Client
from intelloptim.client.errors import (
    IncompatibleServerError,
    ResultsRateLimitError,
    TrialHistoryTooLargeError,
)
from intelloptim.version import __version__

Responder = Callable[[httpx.Request], httpx.Response]


def _row(number: int, **extra: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "number": number,
        "trial_id": str(number),
        "state": "complete",
        "value": float(number),
        "params": {"x": float(number), "kind": "a"},
        "datetime_start": None,
        "datetime_complete": None,
        "duration_seconds": 1.5,
    }
    row.update(extra)
    return row


class Server:
    """A programmable mock transport that records the requests."""

    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []
        self.routes: Dict[str, Responder] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self.routes.get(request.url.path)
        if handler is None:
            return httpx.Response(404, json={"detail": "no route"})
        return handler(request)


@pytest.fixture
def server() -> Server:
    return Server()


@pytest.fixture
def client(server: Server, token: str) -> Iterator[Client]:
    http = httpx.Client(transport=httpx.MockTransport(server), base_url="http://mock")
    with Client(url="http://mock", token=token, http_client=http) as c:
        yield c
    http.close()


def _paged(rows: List[Dict[str, Any]]) -> Responder:
    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        after = int(q["after"]) if "after" in q else -1
        limit = int(q["limit"]) if "limit" in q else len(rows)
        page = [r for r in rows if r["number"] > after][:limit]
        headers = {}
        if page and page[-1]["number"] != rows[-1]["number"]:
            headers["X-Next-After"] = str(page[-1]["number"])
        return httpx.Response(200, json=page, headers=headers)

    return handler


@pytest.fixture
def results(client: Client, server: Server):
    server.routes["/studies/s1/trials"] = _paged([_row(i) for i in range(5)])
    return client.study_results("s1", "minimize")


def test_trials_returns_typed_records(results) -> None:
    records = results.trials()
    assert [r.number for r in records] == [0, 1, 2, 3, 4]
    assert records[0].state is TrialState.COMPLETE


def test_trials_sends_filters_as_query(results, server: Server) -> None:
    results.trials(
        state=[TrialState.COMPLETE, TrialState.PRUNED],
        after=1,
        limit=2,
        include_sources=True,
    )
    q = server.requests[-1].url.params
    assert q["state"] == "complete,pruned"
    assert q["after"] == "1" and q["limit"] == "2" and q["include"] == "sources"


def test_iter_trials_follows_the_cursor(results, server: Server) -> None:
    numbers = [r.number for r in results.iter_trials(page_size=2)]
    assert numbers == [0, 1, 2, 3, 4]
    assert len(server.requests) == 3


def test_iter_trials_on_an_empty_study(client: Client, server: Server) -> None:
    server.routes["/studies/e/trials"] = lambda req: httpx.Response(200, json=[])
    assert list(client.study_results("e", "minimize").iter_trials()) == []


def test_to_records_flattens_parameters(results) -> None:
    rows = results.to_records()
    assert rows[2]["number"] == 2 and rows[2]["state"] == "complete"
    assert rows[2]["params_x"] == 2.0 and rows[2]["params_kind"] == "a"
    assert "params" not in rows[2]


def test_history_413_and_429_map_to_typed_errors(
    client: Client, server: Server
) -> None:
    server.routes["/studies/big/trials"] = lambda req: httpx.Response(
        413, json={"detail": "paginate"}
    )
    with pytest.raises(TrialHistoryTooLargeError):
        client.study_results("big", "minimize").trials()
    server.routes["/studies/big/trials"] = lambda req: httpx.Response(
        429, json={"detail": "slow"}, headers={"Retry-After": "7"}
    )
    with pytest.raises(ResultsRateLimitError) as excinfo:
        client.study_results("big", "minimize").trials()
    assert excinfo.value.retry_after_seconds == 7.0


def test_importance_is_parsed(client: Client, server: Server) -> None:
    server.routes["/studies/s1/importance"] = lambda req: httpx.Response(
        200, json={"available": True, "importances": {"x": 0.9}}
    )
    out = client.study_results("s1", "minimize").importance()
    assert out.available and out.importances == {"x": 0.9}


def test_best_trial_of_a_results_view(client: Client, server: Server) -> None:
    server.routes["/studies/s1/best_trial"] = lambda req: httpx.Response(
        200, json={"available": False}
    )
    assert client.study_results("s1", "minimize").best_trial is None


def test_shared_studies_ignore_unknown_fields(client: Client, server: Server) -> None:
    server.routes["/studies/shared"] = lambda req: httpx.Response(
        200,
        json=[
            {
                "study_id": "s1",
                "name": "n",
                "direction": "maximize",
                "state": "active",
                "n_trials": 3,
                "n_complete": 2,
            }
        ],
    )
    (item,) = client.shared_studies()
    assert item.direction == "maximize" and item.n_complete == 2


def _version(api: str = API_VERSION, sdk: str = __version__) -> Responder:
    return lambda req: httpx.Response(
        200, json={"sdk_version": sdk, "api_version": api, "server_version": "9.9.9"}
    )


def test_server_version_is_cached(client: Client, server: Server) -> None:
    server.routes["/version"] = _version()
    first = client.server_version()
    assert first is not None and first.server_version == "9.9.9"
    client.server_version()
    assert sum(r.url.path == "/version" for r in server.requests) == 1


def test_server_without_a_version_route_is_unknown(client: Client) -> None:
    assert client.server_version() is None


def test_create_study_rejects_another_protocol_version(
    client: Client, server: Server
) -> None:
    server.routes["/version"] = _version(api="v1")
    with pytest.raises(IncompatibleServerError, match="v1"):
        client.create_study(
            "n",
            "minimize",
            [intopt.params.Float("x", 0.0, 1.0)],
            intopt.samplers.RandomSamplerSpec(),
        )


def test_older_server_sdk_logs_a_warning(
    client: Client, server: Server, log_records: pytest.LogCaptureFixture
) -> None:
    server.routes["/version"] = _version(sdk="0.0.1")
    client._check_compatibility()
    assert "older than this SDK" in log_records.text


def test_matching_server_sdk_logs_nothing(
    client: Client, server: Server, log_records: pytest.LogCaptureFixture
) -> None:
    server.routes["/version"] = _version()
    client._check_compatibility()
    assert "older than this SDK" not in log_records.text


def test_requests_announce_the_sdk_version(client: Client, server: Server) -> None:
    server.routes["/version"] = _version()
    client.server_version()
    assert server.requests[-1].headers["x-intelloptim-client-version"] == __version__
