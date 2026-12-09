"""Client-side exception hierarchy.

Every exception raised by the SDK derives from :class:`IntelloptimError`, so a
single ``except IntelloptimError`` catches them all. They mirror the server's
failure modes but live in a hierarchy of their own, so user scripts can catch
them without importing any server module. Reach them through this module,
e.g. ``intelloptim.client.errors.StudyStoppedError``.

An error response from the server is translated by the HTTP status code:

- ``404`` on a ``/tell`` request → :class:`TrialNotFoundError`
- ``404`` on any other request → :class:`StudyNotFoundError`
- ``409`` → :class:`ConfigDigestMismatchError`
- ``410`` → :class:`StudyStoppedError`
- ``503`` → :class:`StudyRebuildingError`
- ``403`` reporting the active-study cap → :class:`StudyLimitExceededError`
- ``413`` on a trial-history read → :class:`TrialHistoryTooLargeError`
- ``429`` on ``/should_prune`` → :class:`PruneRateLimitError`
- ``429`` on a results read (``/trials``, ``/importance``) →
  :class:`ResultsRateLimitError`
- any other 4xx or 5xx, including ``401`` (invalid token) and ``429`` (quota
  exhausted on the server) → :class:`IntelloptimAPIError`

Four errors are raised locally, before any request is sent:

- :class:`MissingTokenError` — no API token could be found.
- :class:`InsecureTokenFileError` — the on-disk token file is unsafe to read.
- :class:`InsufficientQuotaError` — the requested number of trials exceeds the
  remaining call budget.
- :class:`IncompatibleServerError` — the server speaks another protocol version.

:class:`StudyLimitExceededError` is the server's refusal to create a study
because the active-study cap has been reached.

:class:`TrialPruned` is not an error: it is the signal an objective raises to
stop a trial that the pruner has given up on. It deliberately does not derive
from :class:`IntelloptimError`, so that ``except IntelloptimError`` does not
swallow it.
"""

from __future__ import annotations

from typing import Optional


class IntelloptimError(Exception):
    """Base class for all intelloptim SDK exceptions."""


class TrialPruned(Exception):
    """Raised by an objective to end a trial that the pruner has stopped.

    :meth:`~intelloptim.client.StudyHandle.optimize` catches it, reports
    the trial as ``PRUNED`` with the last intermediate value reported, and moves
    on to the next trial. It is not logged as a failure::

        trial.report(loss, step)
        if trial.should_prune():
            raise intopt.client.errors.TrialPruned
    """


class IntelloptimAPIError(IntelloptimError):
    """The server answered with an error that has no more specific exception.

    This is the catch-all for HTTP error responses that are not translated
    into one of the dedicated errors, such as ``401`` for an invalid token,
    ``429`` for an exhausted quota or any ``5xx`` other than ``503``.

    Args:
        status_code (int): HTTP status code of the response.
        detail (Optional[str]): The ``detail`` field of the response body, or
            its raw text, when available. Defaults to ``None``.

    Attributes:
        status_code (int): HTTP status code of the response.
        detail (Optional[str]): Server-provided explanation, if any.
    """

    def __init__(self, status_code: int, detail: Optional[str] = None) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail or 'unknown error'}")


class MissingTokenError(IntelloptimError):
    """Raised when no API token can be found in any of the supported sources.

    The client looks for a token in the ``token`` argument, the
    ``INTELLOPTIM_TOKEN`` environment variable and the file
    ``~/.config/intelloptim/token``, in that order, and fails when creating
    the :class:`~intelloptim.client.Client` if none of them provides one.
    """


class InsecureTokenFileError(IntelloptimError):
    """Raised when the on-disk token file cannot be read safely.

    The client refuses token files that are not regular, owner-owned files with
    no group or other permissions. Use ``INTELLOPTIM_TOKEN`` for secret-manager
    and container workflows that do not meet this local-file contract.
    """


class StudyNotFoundError(IntelloptimError):
    """Raised when the server has no study with the requested ``study_id``."""


class TrialNotFoundError(IntelloptimError):
    """Raised when the trial reported in a ``tell`` is unknown to the server."""


class ConfigDigestMismatchError(IntelloptimError):
    """Raised when the study configuration differs from the one on the server.

    Every study request carries a ``config_digest`` computed from the client's
    specification of the study. A mismatch usually means that two callers
    believe they share a study but submitted different specifications, for
    example a different parameter range or sampler setting.
    """


class StudyStoppedError(IntelloptimError):
    """Raised when asking for or enqueueing a trial on a stopped study.

    A stopped study no longer accepts ``ask`` or ``enqueue`` requests, but it
    still accepts the ``tell`` of trials that were already running.
    """


class StudyRebuildingError(IntelloptimError):
    """Raised when the study is rebuilding its sampler and cannot serve asks.

    This is transient rather than a hard failure: back off and retry. While a
    rebuild is in progress the server keeps accepting ``tell`` requests.

    Args:
        message (str): Description of the failure.
        retry_after_seconds (Optional[float]): Seconds to wait before retrying,
            taken from the ``Retry-After`` header of the response. ``None`` if
            the header is missing or is not a number of seconds. Defaults to
            ``None``.

    Attributes:
        retry_after_seconds (Optional[float]): Suggested wait before retrying.
    """

    def __init__(
        self, message: str, retry_after_seconds: Optional[float] = None
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class PruneRateLimitError(IntelloptimError):
    """Raised when pruning requests exceed the server's short-window limit.

    Intermediate values remain buffered on the trial, so callers can continue
    reporting steps and retry :meth:`~intelloptim.client.Trial.should_prune`
    after the suggested delay without losing observations.

    Args:
        message (str): Description of the rate-limit response.
        retry_after_seconds (Optional[float]): Seconds to wait before retrying,
            taken from the ``Retry-After`` response header. ``None`` when the
            server did not provide a valid delay. Defaults to ``None``.

    Attributes:
        retry_after_seconds (Optional[float]): Suggested wait before retrying.
    """

    def __init__(
        self, message: str, retry_after_seconds: Optional[float] = None
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ResultsRateLimitError(IntelloptimError):
    """Raised when reads of a study's results exceed the server's rate limit.

    Reading the trial history or the importance is limited per minute. Retry
    after the suggested delay.

    Args:
        message (str): Description of the rate-limit response.
        retry_after_seconds (Optional[float]): Seconds to wait before retrying,
            taken from the ``Retry-After`` response header. ``None`` when the
            server did not provide a valid delay. Defaults to ``None``.

    Attributes:
        retry_after_seconds (Optional[float]): Suggested wait before retrying.
    """

    def __init__(
        self, message: str, retry_after_seconds: Optional[float] = None
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class TrialHistoryTooLargeError(IntelloptimError):
    """Raised when a trial history is too large to be read in one request.

    The server refuses to return more than its cap of trials at once. Read the
    history in pages instead, with ``limit`` and ``after``, or with
    :meth:`~intelloptim.client.StudyHandle.iter_trials`, which does it for you.
    """


class IncompatibleServerError(IntelloptimError):
    """Raised when the server speaks a different version of the wire protocol.

    The SDK checks the protocol version of the server before it creates a
    study, because a mismatch otherwise surfaces later as a confusing
    validation error. The message names the release of ``intelloptim`` the
    server runs and, for a published release, the ``pip`` command that installs
    a matching SDK.
    """


class InsufficientQuotaError(IntelloptimError):
    """Raised before any trial runs when ``n_trials`` exceeds the call budget.

    This is a client-side pre-flight check, made by
    :meth:`~intelloptim.client.StudyHandle.optimize` against the quota
    snapshot fetched when the study was created. It prevents obvious
    over-budget runs without consuming any quota. The server enforces the
    limit independently on every ``ask`` and ``tell``.
    """


class StudyLimitExceededError(IntelloptimError):
    """Raised when the server refuses to create a study at the active-study cap.

    :meth:`~intelloptim.client.Client.create_study` raises it when the study does
    not exist yet and the caller already has the maximum number of active
    studies. A study that already exists is never refused, so a user at the cap
    can still start workers on it. Delete an existing study to free a slot, or
    contact your admin to upgrade your role.
    """


__all__ = [
    "ConfigDigestMismatchError",
    "IncompatibleServerError",
    "InsufficientQuotaError",
    "InsecureTokenFileError",
    "IntelloptimAPIError",
    "IntelloptimError",
    "MissingTokenError",
    "PruneRateLimitError",
    "ResultsRateLimitError",
    "StudyLimitExceededError",
    "StudyNotFoundError",
    "StudyRebuildingError",
    "StudyStoppedError",
    "TrialHistoryTooLargeError",
    "TrialNotFoundError",
    "TrialPruned",
]
