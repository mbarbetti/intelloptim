"""Read-only access to a study's results.

:class:`StudyResults` holds what a caller may do with a study without changing
it: read the trial history, the best trial and the parameter importance, and
draw the standard plots. :class:`~intelloptim.client.StudyHandle` extends it
with the calls that run trials. A user who was only granted access to the
results of someone else's study, reached with
:meth:`~intelloptim.client.Client.study_results`, gets a :class:`StudyResults`.

Reads never use the call budget. Trial records carry the latest value of each
trial only: the intermediate values reported for pruning are not exposed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import quote

from intelloptim._internal.schemas import (
    ImportanceResponse,
    TrialRecord,
    TrialState,
)
from intelloptim.analysis import ROBUST_QUANTILES
from intelloptim.client.trial import Trial

if TYPE_CHECKING:
    from intelloptim.client.api import Client

DEFAULT_PAGE_SIZE = 500
"""Number of trials :meth:`StudyResults.iter_trials` asks for per request."""


def _path_segment(value: str) -> str:
    """Encode an opaque identifier for use as exactly one URL path segment."""
    return quote(value, safe="")


class StudyResults:
    """Read-only view of the results of a study.

    Args:
        client (Client): The client used to send every request.
        study_id (str): Server-assigned identifier of the study.
        direction (str): ``"minimize"`` or ``"maximize"``; it decides which
            trial is the best and how the plots are oriented.
    """

    def __init__(self, *, client: "Client", study_id: str, direction: str) -> None:
        self._client = client
        self._study_id = study_id
        self._direction = direction

    @property
    def id(self) -> str:
        """The content-addressed identifier of the study."""
        return self._study_id

    @property
    def direction(self) -> str:
        """``"minimize"`` or ``"maximize"``."""
        return self._direction

    def _url(self, suffix: str) -> str:
        """Return the path of a study sub-resource."""
        return f"/studies/{_path_segment(self._study_id)}/{suffix}"

    @property
    def best_trial(self) -> Optional[Trial]:
        """The best completed trial of the study, if there is one.

        Each access asks the server, so the result reflects the trials of every
        client up to that moment.

        Returns:
            Optional[Trial]: The best trial, with its ``value`` set, or ``None``
            if no trial has completed yet.
        """
        response = self._client._get(self._url("best_trial"))
        payload = response.json()
        if not payload.get("available", False):
            return None
        return Trial(
            trial_id=payload["trial_id"],
            number=payload["number"],
            params=payload["params"],
            value=payload["value"],
        )

    def trials(
        self,
        state: Optional[Sequence[TrialState]] = None,
        after: Optional[int] = None,
        limit: Optional[int] = None,
        include_sources: bool = False,
    ) -> List[TrialRecord]:
        """Read one page of the trial history, in trial-number order.

        Without ``limit`` and ``after`` the whole history is requested, which the
        server refuses above its cap; use :meth:`iter_trials` for large studies.

        Args:
            state (Optional[Sequence[TrialState]]): Keep only trials in these
                states. Defaults to ``None``, which keeps all.
            after (Optional[int]): Keep only trials whose number is greater than
                this. Defaults to ``None``.
            limit (Optional[int]): Maximum number of trials to return, between 1
                and 1000. Defaults to ``None``.
            include_sources (bool): Also return the worker and site of each
                trial. Only the owner of the study receives them. Defaults to
                ``False``.

        Returns:
            List[TrialRecord]: The matching trials.

        Raises:
            TrialHistoryTooLargeError: If no ``limit`` was given and the history
                exceeds the server's cap.
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        records, _ = self._read_page(state, after, limit, include_sources)
        return records

    def iter_trials(
        self,
        state: Optional[Sequence[TrialState]] = None,
        page_size: int = DEFAULT_PAGE_SIZE,
        include_sources: bool = False,
    ) -> Iterator[TrialRecord]:
        """Iterate over the whole trial history, one page per request.

        Args:
            state (Optional[Sequence[TrialState]]): Keep only trials in these
                states. Defaults to ``None``, which keeps all.
            page_size (int): Trials per request, between 1 and 1000. Defaults to
                :data:`DEFAULT_PAGE_SIZE`.
            include_sources (bool): Also return the worker and site of each
                trial, for the owner. Defaults to ``False``.

        Yields:
            TrialRecord: The trials, in trial-number order.

        Raises:
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        after: Optional[int] = None
        while True:
            records, next_after = self._read_page(
                state, after, page_size, include_sources
            )
            yield from records
            if next_after is None:
                return
            after = next_after

    def _read_page(
        self,
        state: Optional[Sequence[TrialState]],
        after: Optional[int],
        limit: Optional[int],
        include_sources: bool,
    ) -> Tuple[List[TrialRecord], Optional[int]]:
        """Fetch one page and the cursor of the next one, if any."""
        params: Dict[str, Any] = {}
        if state:
            params["state"] = ",".join(TrialState(s).value for s in state)
        if after is not None:
            params["after"] = after
        if limit is not None:
            params["limit"] = limit
        if include_sources:
            params["include"] = "sources"
        response = self._client._get(self._url("trials"), params=params)
        records = [TrialRecord.model_validate(row) for row in response.json()]
        cursor = response.headers.get("x-next-after")
        try:
            next_after = int(cursor) if cursor is not None else None
        except ValueError:
            next_after = None
        return records, next_after

    def to_records(self, include_sources: bool = False) -> List[Dict[str, Any]]:
        """Return the whole history as flat dictionaries.

        Each dictionary holds the trial fields, with the parameters as
        ``params_<name>`` keys, so that ``pandas.DataFrame(study.to_records())``
        works without the SDK depending on pandas.

        Args:
            include_sources (bool): Also return the worker and site of each
                trial, for the owner. Defaults to ``False``.

        Returns:
            List[Dict[str, Any]]: One dictionary per trial.
        """
        rows: List[Dict[str, Any]] = []
        for rec in self.iter_trials(include_sources=include_sources):
            row = rec.model_dump(mode="python", exclude={"params"})
            row["state"] = rec.state.value
            for name, value in rec.params.items():
                row[f"params_{name}"] = value
            rows.append(row)
        return rows

    def importance(self) -> ImportanceResponse:
        """Read the parameter importance computed by the server.

        Returns:
            ImportanceResponse: The scores, or ``available=False`` with the
            reason when they cannot be computed yet.

        Raises:
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        response = self._client._get(self._url("importance"))
        return ImportanceResponse.model_validate(response.json())

    # ------------------------------------------------------------------
    # plots (need the ``plot`` extra)
    # ------------------------------------------------------------------

    def plot_history(
        self,
        ax: Optional[Any] = None,
        *,
        color: Optional[Any] = None,
        size: Optional[float] = None,
    ) -> Any:
        """Plot the value of each completed trial, the running best and a rolling mean.

        Needs the ``plot`` extra: ``pip install "intelloptim[plot]"``.

        Args:
            ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
                which creates a new figure.
            color (Optional[Any]): Matplotlib colour of the running best and of
                the improvement points. Defaults to ``None``, the dashboard's
                highlight colour.
            size (Optional[float]): Area of the trial markers, in points squared;
                the improvement points are drawn about twice as large. Defaults
                to ``None``, which uses the standard size.

        Returns:
            Any: The Matplotlib figure.

        Raises:
            ImportError: If Matplotlib is not installed.
            ValueError: If *size* is not positive.
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        from intelloptim.client import plot

        return plot.history(
            list(self.iter_trials()), self._direction, ax=ax, color=color, size=size
        )

    def plot_importance(
        self, ax: Optional[Any] = None, *, color: Optional[Any] = None
    ) -> Any:
        """Plot the parameter importance computed by the server as horizontal bars.

        Needs the ``plot`` extra: ``pip install "intelloptim[plot]"``.

        Args:
            ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
                which creates a new figure.
            color (Optional[Any]): Matplotlib colour of the bars. Defaults to
                ``None``, the dashboard's highlight colour.

        Returns:
            Any: The Matplotlib figure.

        Raises:
            ImportError: If Matplotlib is not installed.
            ValueError: If the importance is not available yet.
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        from intelloptim.client import plot

        return plot.importance(self.importance(), ax=ax, color=color)

    def plot_scatter(
        self,
        x: str,
        y: Optional[str] = None,
        ax: Optional[Any] = None,
        *,
        cmap: Optional[Any] = None,
        size: Optional[float] = None,
    ) -> Any:
        """Plot a parameter against another parameter or against the objective.

        Against the objective the colour is the trial number; against another
        parameter it is the objective value, with the scale reversed when
        minimizing so that the best trials are always at the same end of the scale.

        Needs the ``plot`` extra: ``pip install "intelloptim[plot]"``.

        Args:
            x (str): Name of the parameter on the horizontal axis.
            y (Optional[str]): Name of the parameter on the vertical axis.
                Defaults to ``None``, which plots the objective value.
            ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
                which creates a new figure.
            cmap (Optional[Any]): Matplotlib colormap, as a name or an object,
                used as given. Defaults to ``None``, which uses ``"viridis"``
                (reversed when minimizing the objective value). With another
                map, pass its reversed form, for example ``"plasma_r"``, to keep
                the best trials at the same end of the scale when minimizing.
            size (Optional[float]): Area of the markers, in points squared.
                Defaults to ``None``, which uses the standard size.

        Returns:
            Any: The Matplotlib figure.

        Raises:
            ImportError: If Matplotlib is not installed.
            ValueError: If a name is not a parameter of the study, or if *size*
                is not positive.
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        from intelloptim.client import plot

        return plot.scatter(
            list(self.iter_trials()),
            self._direction,
            x,
            y,
            ax=ax,
            cmap=cmap,
            size=size,
        )

    def plot_distribution(
        self,
        name: Optional[str] = None,
        ax: Optional[Any] = None,
        *,
        bins: Optional[int] = None,
        quantile_range: Tuple[float, float] = ROBUST_QUANTILES,
        color: Optional[Any] = None,
    ) -> Any:
        """Plot the histogram of a parameter or of the objective value.

        By default the bin width is set from the range between two quantiles of
        the values, so that outliers do not stretch the bins. A parameter with
        non-numeric choices is drawn as a bar chart of counts, and *bins* and
        *quantile_range* do not apply to it.

        Needs the ``plot`` extra: ``pip install "intelloptim[plot]"``.

        Args:
            name (Optional[str]): Name of the parameter. Defaults to ``None``,
                which plots the objective value.
            ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
                which creates a new figure.
            bins (Optional[int]): Number of equal-width bins over the whole range
                of the values. Defaults to ``None``, which uses the robust
                strategy.
            quantile_range (Tuple[float, float]): Lower and upper quantile of the
                robust strategy. Defaults to ``(0.2, 0.8)``, the dashboard's
                choice. Ignored when *bins* is given.
            color (Optional[Any]): Matplotlib colour of the bars. Defaults to
                ``None``, the dashboard's highlight colour.

        Returns:
            Any: The Matplotlib figure.

        Raises:
            ImportError: If Matplotlib is not installed.
            ValueError: If *name* is not a parameter of the study, if *bins* is
                not positive or if *quantile_range* is not two increasing
                quantiles in ``[0, 1]``.
            ResultsRateLimitError: If reads are too frequent.
            StudyNotFoundError: If the study is not visible to the caller.
        """
        from intelloptim.client import plot

        return plot.distribution(
            list(self.iter_trials()),
            name,
            ax=ax,
            bins=bins,
            quantile_range=quantile_range,
            color=color,
        )


__all__ = ["DEFAULT_PAGE_SIZE", "StudyResults"]
