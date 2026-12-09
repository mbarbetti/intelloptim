Reading results
===============

A study keeps every trial on the server, and the SDK reads them back without
using the call budget. Trial records carry the **latest value of each trial
only**: the intermediate values reported for pruning are never returned.

The trial history
-----------------

.. code-block:: python

   from intelloptim.client import TrialState

   for trial in study.iter_trials(state=[TrialState.COMPLETE]):
       print(trial.number, trial.value, trial.params)

``study.trials(after=..., limit=...)`` returns one page. ``iter_trials`` follows
the server's cursor for you and is the right call for large studies: without a
``limit`` the server answers ``413`` above its cap, which the SDK raises as
:class:`~intelloptim.client.errors.TrialHistoryTooLargeError`. Reads are rate
limited, and an excess raises
:class:`~intelloptim.client.errors.ResultsRateLimitError` with the delay to wait.

Use ``study.to_records()`` for flat dictionaries, with the parameters as
``params_<name>``, that build a dataframe without the SDK depending on pandas:

.. code-block:: python

   import pandas as pd

   frame = pd.DataFrame(study.to_records())

The owner of a study can add ``include_sources=True`` to also get the worker and
site of each trial.

Plots
-----

Install the extra, then draw the figures; each returns a Matplotlib figure:

.. code-block:: console

   pip install "intelloptim[plot]"

.. code-block:: python

   study.plot_history()
   study.plot_importance()
   study.plot_scatter("lr", "momentum")
   study.plot_distribution("lr")

Each method takes ``ax`` to draw on your own axes, and keyword options to style
the figure. :doc:`plotting` shows every plot, how to read it and how to
personalize it.

Only completed trials with a value are drawn. The numbers behind them (running
best, improvement points, rolling mean, summary statistics, robust bins) are
available without Matplotlib in :mod:`intelloptim.analysis`.

Studies shared with you
-----------------------

The owner of a study can share its results with a group or with named users.
You can read the history, the best trial and the importance, but never the
configuration or the sources:

.. code-block:: python

   for item in client.shared_studies():
       results = client.study_results(item.study_id, item.direction)
       print(item.name, results.best_trial)

Server version
--------------

``client.server_version()`` reports the version of the SDK installed on the
server (which decides the samplers you can use), of the wire protocol and of the
server itself. ``create_study`` checks the protocol before it sends anything and
raises :class:`~intelloptim.client.errors.IncompatibleServerError` on a
mismatch; it logs a warning if the server runs an older SDK than yours.
