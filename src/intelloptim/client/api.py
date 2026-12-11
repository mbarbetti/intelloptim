"""The :class:`Client` — entry point of the intelloptim SDK.

A :class:`Client` is a thin wrapper around :class:`httpx.Client` that adds:

- authentication: every request carries the API token as a bearer token, which
  is looked up by :func:`~intelloptim.client.auth.resolve_token`;
- the translation of server error responses into the typed hierarchy of
  :mod:`intelloptim.client.errors`;
- :meth:`Client.create_study`, which declares a study and returns the
  :class:`~intelloptim.client.StudyHandle` used to ask for trials and
  report their results.

Typical usage::

    import intelloptim as intopt

    with intopt.client.Client(url="https://intelloptim.local") as client:
        study = client.create_study(...)

Tests can inject a pre-built ``httpx.Client`` so that they run against an
in-process app via ``httpx.ASGITransport`` or a mock transport, without
opening a real socket.
"""

from __future__ import annotations

import re
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import httpx

from intelloptim._internal.hashing import config_digest as _config_digest
from intelloptim._internal.logging import get_logger
from intelloptim._internal.schemas import (
    API_VERSION,
    ErrorCode,
    SharedStudySummary,
    StudyResolveRequest,
    StudyResolveResponse,
    VersionResponse,
    WhoAmIResponse,
)
from intelloptim.client.auth import resolve_token
from intelloptim.client.errors import (
    ConfigDigestMismatchError,
    IncompatibleServerError,
    IntelloptimAPIError,
    PruneRateLimitError,
    ResultsRateLimitError,
    StudyLimitExceededError,
    StudyNotFoundError,
    StudyRebuildingError,
    StudyStoppedError,
    TrialHistoryTooLargeError,
    TrialNotFoundError,
)
from intelloptim.core.parameters import ParameterSpec
from intelloptim.core.pruners import NopPrunerSpec, PrunerSpec
from intelloptim.version import __version__

_log = get_logger(__name__)

if TYPE_CHECKING:
    from intelloptim.client.results import StudyResults
    from intelloptim.client.study import StudyHandle
    from intelloptim.core.samplers import SamplerSpec

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)


def _minor(version: str) -> Tuple[int, int]:
    """Return the ``(major, minor)`` of a version string, or ``(0, 0)``."""
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return 0, 0


_RELEASE = re.compile(r"^(\d+)\.(\d+)\.\d+$")
_API_NUMBER = re.compile(r"^v(\d+)$")


def _install_command(server_sdk_version: str) -> Optional[str]:
    """Return the ``pip`` command that aligns this SDK with a server's, if known.

    The command allows any patch release of the server's minor version. A
    pre-release or development version of the server has no such command,
    since it is not necessarily published.

    Args:
        server_sdk_version (str): Version of ``intelloptim`` the server runs.

    Returns:
        Optional[str]: The command, or ``None`` if the version is not a release.
    """
    match = _RELEASE.match(server_sdk_version)
    if match is None:
        return None
    return f'pip install "intelloptim~={match.group(1)}.{match.group(2)}.0"'


def _api_number(api_version: str) -> Optional[int]:
    """Return ``2`` for ``"v2"``, or ``None`` for any other form."""
    match = _API_NUMBER.match(api_version)
    return int(match.group(1)) if match else None


class Client:
    """REST client for an intelloptim server.

    The client owns an HTTP connection pool, so it is best used as a context
    manager, which closes the pool on exit::

        with Client(url="https://intelloptim.local") as client:
            ...

    Args:
        url (str): Base URL of the server, e.g. ``"https://intelloptim.local"``.
            Trailing slashes are stripped.
        token (Optional[str]): API bearer token. If ``None`` it is looked up in
            the ``INTELLOPTIM_TOKEN`` environment variable and then in
            ``~/.config/intelloptim/token``. Defaults to ``None``.
        timeout (Optional[httpx.Timeout]): Timeouts for the HTTP requests.
            Defaults to ``None``, which uses a 5 s connect and 30 s read
            timeout.
        verify (bool): Whether to verify the server's TLS certificate. Pass
            ``False`` only against self-signed certificates, for example in a
            local compose stack. Ignored when *http_client* is given. Defaults
            to ``True``.
        http_client (Optional[httpx.Client]): Pre-built HTTP client to use
            instead of creating one, typically wired to an in-process
            transport in tests. The caller keeps ownership: :meth:`close` does
            not close it. Defaults to ``None``.

    Raises:
        MissingTokenError: If no token is passed and none can be found.
    """

    def __init__(
        self,
        url: str,
        token: Optional[str] = None,
        *,
        timeout: Optional[httpx.Timeout] = None,
        verify: bool = True,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._token = resolve_token(token)
        self._who_am_i: Optional[WhoAmIResponse] = None
        self._server_version: Optional[VersionResponse] = None
        self._version_checked = False
        if http_client is not None:
            self._http = http_client
            self._owns_http = False
        else:
            self._http = httpx.Client(
                base_url=self._url, timeout=timeout or DEFAULT_TIMEOUT, verify=verify
            )
            self._owns_http = True

    # ------------------------------------------------------------------
    # context-manager support
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release the HTTP connection pool, unless it was passed in."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "Client":
        """Return the client itself, for use in a ``with`` block."""
        return self

    def __exit__(self, *_exc: Any) -> None:
        """Close the client when the ``with`` block ends."""
        self.close()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    @property
    def token(self) -> str:
        """The API token in use. Treat it as a secret: never log or print it."""
        return self._token

    @property
    def url(self) -> str:
        """The base URL of the server, without a trailing slash."""
        return self._url

    def create_study(
        self,
        study_name: str,
        direction: str,
        parameters: List[ParameterSpec],
        sampler_spec: "SamplerSpec",
        pruner_spec: Optional[PrunerSpec] = None,
    ) -> "StudyHandle":
        """Create a study, or join it if it already exists.

        The search space and the sampler and pruner settings are declared here,
        once; the objective then only reads the values the server sampled.
        The call is idempotent: the same arguments from any process that shares
        the same user or group identity yield the same ``study_id``, so several
        workers can call it independently to work on one study. The server is
        the sole authority on the identity, and no local check of it is made.

        The first call also fetches the caller's quota snapshot, which is
        cached on the client and used for the pre-flight checks of this method
        and of :meth:`~intelloptim.client.StudyHandle.optimize`. A
        warning is logged if the call budget is limited.

        Args:
            study_name (str): Human-readable label of the study. Two studies
                with the same name but a different configuration are different
                studies.
            direction (str): ``"minimize"`` or ``"maximize"``.
            parameters (List[ParameterSpec]): Declaration of the search space.
                The order is part of the study identity.
            sampler_spec (SamplerSpec): Declaration of the sampler the server
                runs.
            pruner_spec (Optional[PrunerSpec]): Declaration of the pruner.
                Defaults to ``None``, which means no pruning.

        Returns:
            StudyHandle: Handle to the study, whether it was just created or
            already existed.

        Raises:
            IncompatibleServerError: If the server speaks another version of the
                wire protocol.
            StudyLimitExceededError: If the study does not exist yet and the
                server refuses to create it because the caller has reached the
                cap on active studies. Resolving a study that already exists is
                never refused, so workers can always join it.
            IntelloptimAPIError: For any other error response from the server,
                such as an invalid token.
        """
        from intelloptim.client.study import StudyHandle  # late: cycles

        self._check_compatibility()
        self._fetch_who_am_i()

        request = StudyResolveRequest(
            study_name=study_name,
            direction=direction,
            parameters=list(parameters),
            sampler_spec=sampler_spec,
            pruner_spec=pruner_spec or NopPrunerSpec(),
        )
        # Compute config_digest locally (no token in this digest).
        params_dicts = [p.model_dump(mode="json") for p in request.parameters]
        local_digest = _config_digest(
            direction=request.direction,
            parameters=params_dicts,
            sampler_spec=request.sampler_spec.model_dump(mode="json"),
            pruner_spec=request.pruner_spec.model_dump(mode="json"),
        )
        response = self._post_json("/studies/resolve", request.model_dump(mode="json"))
        result = StudyResolveResponse.model_validate(response.json())
        return StudyHandle(
            client=self,
            study_id=result.study_id,
            existed=result.existed,
            n_trials=result.n_trials,
            config_digest=local_digest,
            direction=direction,
        )

    def shared_studies(self) -> List[SharedStudySummary]:
        """List the studies other users shared with the caller.

        Returns:
            List[SharedStudySummary]: One summary per shared study, without any
            configuration.

        Raises:
            IntelloptimAPIError: For any error response from the server.
        """
        response = self._get("/studies/shared")
        return [SharedStudySummary.model_validate(row) for row in response.json()]

    def study_results(self, study_id: str, direction: str) -> "StudyResults":
        """Open the results of a study the caller may read but not run.

        Use it for a study listed by :meth:`shared_studies`, or to read your own
        study without a handle. The view reads the trial history, the best trial
        and the importance, and draws the plots; it cannot ask or tell.

        Args:
            study_id (str): Identifier of the study.
            direction (str): ``"minimize"`` or ``"maximize"``, as reported by
                :meth:`shared_studies`.

        Returns:
            StudyResults: The read-only view.
        """
        from intelloptim.client.results import StudyResults

        return StudyResults(client=self, study_id=study_id, direction=direction)

    # ------------------------------------------------------------------
    # server version
    # ------------------------------------------------------------------

    def server_version(self) -> Optional[VersionResponse]:
        """Return the versions the server runs, fetching them once.

        The answer is cached on the client. A server that predates the version
        route answers ``404``; that is reported as ``None``, not as an error. So
        is an answer that is not a version report, for example the page of a
        reverse proxy that does not forward the route; a warning says so.

        Returns:
            Optional[VersionResponse]: The version of the SDK installed on the
            server, of the wire protocol and of the server itself, or ``None``
            if the server does not report them.

        Raises:
            IntelloptimAPIError: For any error response other than ``404``,
                such as an invalid token.
        """
        if self._version_checked:
            return self._server_version
        try:
            response = self._get("/version")
        except StudyNotFoundError:
            _log.debug("The server has no /version route; skipping the check.")
            self._server_version = None
        else:
            try:
                self._server_version = VersionResponse.model_validate(response.json())
            except ValueError:
                _log.warning(
                    "The answer of /version is not a version report; is the route "
                    "forwarded to the server? The version check is skipped."
                )
                self._server_version = None
        self._version_checked = True
        return self._server_version

    def _check_compatibility(self) -> None:
        """Compare the server's versions with this SDK's.

        The message of the error, of the warning for a server on an older SDK
        and of the info record for a server on a newer one names the release of
        ``intelloptim`` the server runs and, for a release, the ``pip`` command
        that installs a matching SDK.

        Raises:
            IncompatibleServerError: If the wire protocol versions differ.
        """
        server = self.server_version()
        if server is None:
            return
        command = _install_command(server.sdk_version)
        if server.api_version != API_VERSION:
            raise IncompatibleServerError(
                f"The server speaks protocol {server.api_version!r} but this "
                f"SDK speaks {API_VERSION!r}. "
                + self._alignment_advice(
                    server.api_version, server.sdk_version, command
                )
            )
        server_minor, local_minor = _minor(server.sdk_version), _minor(__version__)
        suffix = f" To match the server, run: {command}" if command else ""
        if server_minor < local_minor:
            _log.warning(
                f"The server runs intelloptim {server.sdk_version}, older than "
                f"this SDK ({__version__}). Samplers added since then may be "
                f"unavailable on the server.{suffix}"
            )
        elif server_minor > local_minor:
            _log.info(
                f"The server runs intelloptim {server.sdk_version}, newer than "
                f"this SDK ({__version__}). Features added since then are not "
                f"available in this SDK.{suffix}"
            )

    @staticmethod
    def _alignment_advice(
        server_api: str, server_sdk: str, command: Optional[str]
    ) -> str:
        """Say how to bring the SDK and the server onto the same protocol.

        Args:
            server_api (str): Protocol version the server speaks.
            server_sdk (str): Version of ``intelloptim`` the server runs.
            command (Optional[str]): The ``pip`` command for that version, if any.

        Returns:
            str: One or two sentences for an error message.
        """
        install = f" (run: {command})" if command else ""
        match = f"the release the server runs, intelloptim {server_sdk}{install}"
        server_number = _api_number(server_api)
        local_number = _api_number(API_VERSION)
        if server_number is not None and local_number is not None:
            if server_number > local_number:
                return f"The server is newer: install {match}."
            return (
                f"The server is older than this SDK: ask its administrator to "
                f"upgrade it, or install {match}."
            )
        return f"Install {match}."

    # ------------------------------------------------------------------
    # identity / quota (internal)
    # ------------------------------------------------------------------

    def _fetch_who_am_i(self) -> WhoAmIResponse:
        """Fetch the caller's identity and quota, caching the answer.

        Called lazily by the first :meth:`create_study`. A warning is logged
        when the caller works under a limited call budget, so that it is known
        before any trial is consumed.

        Returns:
            WhoAmIResponse: The identity and quota snapshot of the token.

        Raises:
            IntelloptimAPIError: For any error response from the server, such
                as an invalid token.
        """
        if self._who_am_i is not None:
            return self._who_am_i
        response = self._get("/auth/me")
        who = WhoAmIResponse.model_validate(response.json())
        self._who_am_i = who
        if who.is_group_context:
            if who.group_calls_remaining is not None:
                _log.warning(
                    f"Group '{who.group_name}': {who.group_calls_remaining} "
                    f"ask/tell call(s) remaining in the shared "
                    f"pool this month. Resets {who.period_resets_at or 'N/A'}.",
                )
            else:
                _log.info(
                    f"Operating in group context '{who.group_name}' "
                    f"(unlimited budget).",
                )
        elif who.calls_remaining is not None:
            _log.warning(
                f"Role '{who.role_name}': {who.calls_remaining} ask/tell "
                f"call(s) remaining this month. "
                f"Resets {who.period_resets_at or 'N/A'}. Contact your "
                f"admin to extend the quota.",
            )
        return who

    # ------------------------------------------------------------------
    # request plumbing (internal; used by StudyHandle)
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        """Return the headers that authenticate a request."""
        return {
            "Authorization": f"Bearer {self._token}",
            "X-Intelloptim-Client-Version": __version__,
        }

    def _post_json(self, path: str, body: Dict[str, Any]) -> httpx.Response:
        """POST *body* as JSON to *path* and return the successful response.

        Raises:
            IntelloptimError: The typed error for an error response; see
                :meth:`_raise_for_status`.
        """
        response = self._http.post(path, json=body, headers=self._headers())
        self._raise_for_status(response, path=path)
        return response

    def _get(
        self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> httpx.Response:
        """GET *path* and return the successful response.

        Args:
            path (str): Path of the request.
            params (Optional[Dict[str, Any]]): Query parameters. Defaults to
                ``None``.

        Raises:
            IntelloptimError: The typed error for an error response; see
                :meth:`_raise_for_status`.
        """
        response = self._http.get(path, params=params, headers=self._headers())
        self._raise_for_status(response, path=path)
        return response

    @staticmethod
    def _detail(response: httpx.Response) -> Optional[str]:
        """Return the explanation in an error response, or its raw text."""
        try:
            body = response.json()
        except Exception:  # pragma: no cover - non-JSON error body
            return response.text or None
        if isinstance(body, dict):
            detail = body.get("detail")
            if isinstance(detail, str):
                return detail
        return response.text or None

    @staticmethod
    def _detail_code(response: httpx.Response) -> Optional[ErrorCode]:
        """Return the machine-readable ``code`` of an error response, if any.

        A code this SDK does not know, for example one added by a newer server,
        is reported as ``None``.
        """
        try:
            body = response.json()
        except Exception:  # pragma: no cover - non-JSON error body
            return None
        if isinstance(body, dict) and isinstance(body.get("detail"), dict):
            raw = body["detail"].get("code")
            try:
                return ErrorCode(raw)
            except ValueError:
                return None
        return None

    def _raise_for_status(self, response: httpx.Response, *, path: str) -> None:
        """Raise the typed error that matches an HTTP error response.

        Does nothing for a successful response. Otherwise the status code
        selects the error: ``404`` is a trial error for a ``/tell`` request
        (its path contains ``/trials/``) and a study error otherwise, ``409``,
        ``410``, ``413``, ``503``, a ``403`` that reports the active-study cap and
        prune-specific ``429`` responses map to dedicated errors, and anything else becomes
        :class:`~intelloptim.client.errors.IntelloptimAPIError`. See
        :mod:`intelloptim.client.errors` for the full mapping.

        Args:
            response (httpx.Response): The response to check.
            path (str): Path of the request, used to tell a missing trial from
                a missing study.

        Raises:
            IntelloptimError: The error that matches *response*.
        """
        if not response.is_error:
            return
        detail = self._detail(response)
        code = response.status_code
        retry_after_raw = response.headers.get("retry-after")
        retry_after: Optional[float]
        try:
            retry_after = (
                float(retry_after_raw) if retry_after_raw is not None else None
            )
        except ValueError:
            retry_after = None

        if code == HTTPStatus.NOT_FOUND:
            # ``/tell`` endpoint is the only place 404 means "trial",
            # everything else means "study".
            if "/trials/" in path:
                raise TrialNotFoundError(detail or "trial not found")
            raise StudyNotFoundError(detail or "study not found")
        if code == HTTPStatus.CONFLICT:
            raise ConfigDigestMismatchError(
                detail or "config_digest does not match stored study"
            )
        if (
            code == HTTPStatus.FORBIDDEN
            and self._detail_code(response) == ErrorCode.STUDY_LIMIT_EXCEEDED
        ):
            raise StudyLimitExceededError(
                "Active study limit reached. Delete an existing study to free a "
                "slot, or contact your admin to upgrade your role."
            )
        if code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE:
            raise TrialHistoryTooLargeError(
                detail or "the trial history is too large to read at once"
            )
        if code == HTTPStatus.GONE:
            raise StudyStoppedError(detail or "study is stopped")
        if code == HTTPStatus.SERVICE_UNAVAILABLE:
            raise StudyRebuildingError(
                detail or "study is rebuilding", retry_after_seconds=retry_after
            )
        if code == HTTPStatus.TOO_MANY_REQUESTS and path.endswith("/should_prune"):
            raise PruneRateLimitError(
                detail or "should_prune rate limit exceeded",
                retry_after_seconds=retry_after,
            )

        if code == HTTPStatus.TOO_MANY_REQUESTS and (
            path.endswith("/trials") or path.endswith("/importance")
        ):
            raise ResultsRateLimitError(
                detail or "results rate limit exceeded",
                retry_after_seconds=retry_after,
            )

        raise IntelloptimAPIError(code, detail)


__all__ = ["Client", "DEFAULT_TIMEOUT"]
