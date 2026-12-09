"""HTTP-status → client-exception translation."""

from __future__ import annotations

from typing import Iterator

import httpx
import pytest

from intelloptim._internal.schemas import ErrorCode
from intelloptim.client.api import Client
from intelloptim.client.errors import (
    ConfigDigestMismatchError,
    IntelloptimAPIError,
    IntelloptimError,
    PruneRateLimitError,
    StudyLimitExceededError,
    StudyNotFoundError,
    StudyRebuildingError,
    StudyStoppedError,
    TrialNotFoundError,
)


@pytest.fixture
def mock_client(token) -> Iterator[Client]:
    """A client wired to a programmable per-test mock transport."""
    handler: dict = {}

    def dispatch(request: httpx.Request) -> httpx.Response:
        return handler["responder"](request)

    transport = httpx.MockTransport(dispatch)
    with httpx.Client(transport=transport, base_url="http://mock") as http:
        client = Client(url="http://mock", token=token, http_client=http)
        client.__test_handler = handler  # type: ignore[attr-defined]
        try:
            yield client
        finally:
            client.close()


def _set(mock_client: Client, responder) -> None:
    mock_client.__test_handler["responder"] = responder  # type: ignore[attr-defined]


def test_404_on_ask_maps_to_study_not_found(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(404, json={"detail": "study sha256:x"}),
    )
    with pytest.raises(StudyNotFoundError):
        mock_client._post_json("/studies/sha256:x/ask", {"config_digest": "d"})


def test_404_on_tell_maps_to_trial_not_found(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(404, json={"detail": "trial 9"}),
    )
    with pytest.raises(TrialNotFoundError):
        mock_client._post_json("/studies/sha256:x/trials/9/tell", {"x": 1})


def test_409_maps_to_config_digest_mismatch(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(409, json={"detail": "digest mismatch"}),
    )
    with pytest.raises(ConfigDigestMismatchError):
        mock_client._post_json("/studies/sha256:x/ask", {})


def test_410_maps_to_study_stopped(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(410, json={"detail": "stopped"}),
    )
    with pytest.raises(StudyStoppedError):
        mock_client._post_json("/studies/sha256:x/ask", {})


def test_503_maps_to_study_rebuilding_with_retry_after(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(
            503,
            json={"detail": "rebuilding"},
            headers={"Retry-After": "5"},
        ),
    )
    with pytest.raises(StudyRebuildingError) as excinfo:
        mock_client._post_json("/studies/sha256:x/ask", {})
    assert excinfo.value.retry_after_seconds == 5.0


def test_429_on_should_prune_maps_to_rate_limit_error(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(
            429,
            json={"detail": "should_prune rate limit exceeded"},
            headers={"Retry-After": "1"},
        ),
    )
    with pytest.raises(PruneRateLimitError) as excinfo:
        mock_client._post_json("/studies/suid:x/trials/0/should_prune", {})
    assert excinfo.value.retry_after_seconds == 1.0


def test_429_on_ask_remains_generic_api_error(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(429, json={"detail": "quota exceeded"}),
    )
    with pytest.raises(IntelloptimAPIError) as excinfo:
        mock_client._post_json("/studies/suid:x/ask", {})
    assert excinfo.value.status_code == 429


def test_other_4xx_falls_through_to_api_error(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(400, json={"detail": "bad request"}),
    )
    with pytest.raises(IntelloptimAPIError) as excinfo:
        mock_client._post_json("/studies/sha256:x/ask", {})
    assert excinfo.value.status_code == 400


def test_401_unauthorized_falls_through_to_api_error(mock_client) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(401, json={"detail": "no token"}),
    )
    with pytest.raises(IntelloptimAPIError):
        mock_client._post_json("/studies/sha256:x/ask", {})


def test_error_hierarchy() -> None:
    """Every specific error inherits from :class:`IntelloptimError`."""
    for cls in (
        StudyNotFoundError,
        TrialNotFoundError,
        ConfigDigestMismatchError,
        StudyStoppedError,
        StudyRebuildingError,
        PruneRateLimitError,
        IntelloptimAPIError,
    ):
        assert issubclass(cls, IntelloptimError), cls.__name__


@pytest.mark.parametrize(
    ("status", "path", "error"),
    [
        (503, "/studies/sha256:x/ask", StudyRebuildingError),
        (429, "/studies/suid:x/trials/0/should_prune", PruneRateLimitError),
    ],
)
@pytest.mark.parametrize(
    "headers",
    [
        {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
        {"Retry-After": "soon"},
        {},
    ],
    ids=["http-date", "garbage", "absent"],
)
def test_unusable_retry_after_is_reported_as_none(
    mock_client, status: int, path: str, error: type, headers: dict
) -> None:
    """A Retry-After that is not a number of seconds must not break the mapping."""
    _set(
        mock_client,
        lambda req: httpx.Response(status, json={"detail": "busy"}, headers=headers),
    )
    with pytest.raises(error) as excinfo:
        mock_client._post_json(path, {})
    assert excinfo.value.retry_after_seconds is None


def test_403_with_the_study_limit_code_maps_to_study_limit_exceeded(
    mock_client,
) -> None:
    _set(
        mock_client,
        lambda req: httpx.Response(
            403,
            json={"detail": {"code": "study_limit_exceeded", "active": 3, "max": 3}},
        ),
    )
    with pytest.raises(StudyLimitExceededError, match="Delete an existing study"):
        mock_client._post_json("/studies/resolve", {})


@pytest.mark.parametrize(
    "body",
    [
        {"detail": "forbidden"},
        {"detail": {"code": "something_else"}},
        {"detail": {"code": 7}},
        {"other": "shape"},
    ],
    ids=["text", "other-code", "non-string-code", "no-detail"],
)
def test_other_403_responses_stay_generic_api_errors(mock_client, body) -> None:
    _set(mock_client, lambda req: httpx.Response(403, json=body))
    with pytest.raises(IntelloptimAPIError) as excinfo:
        mock_client._post_json("/studies/resolve", {})
    assert excinfo.value.status_code == 403


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        ({"code": "study_limit_exceeded"}, ErrorCode.STUDY_LIMIT_EXCEEDED),
        ({"code": "quota_exceeded"}, ErrorCode.QUOTA_EXCEEDED),
        ({"code": "added_by_a_newer_server"}, None),
        ({"code": 7}, None),
        ({"other": 1}, None),
        ("plain text", None),
    ],
    ids=["limit", "quota", "unknown", "non-string", "no-code", "text-detail"],
)
def test_detail_code_returns_a_known_code_or_none(detail, expected) -> None:
    response = httpx.Response(403, json={"detail": detail})
    assert Client._detail_code(response) is expected
