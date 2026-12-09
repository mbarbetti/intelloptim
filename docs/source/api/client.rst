Client SDK
==========

Everything here lives in ``intelloptim.client`` and is reached as
``intopt.client``.

.. code-block:: python

   import intelloptim as intopt

   with intopt.client.Client(url="https://intelloptim.example.org") as client:
       study = client.create_study(...)

.. currentmodule:: intelloptim.client

Client
------

.. autoclass:: Client
   :members: create_study, server_version, shared_studies, study_results,
             close, url

Studies
-------

.. autoclass:: StudyHandle
   :members: existed, config_digest, ask, tell, enqueue, optimize, stop
   :show-inheritance:

.. autoclass:: StudyResults
   :members: id, direction, best_trial, trials, iter_trials, to_records,
             importance, plot_history, plot_importance, plot_scatter,
             plot_distribution

Trials
------

.. autoclass:: Trial
   :members: sampled_float, sampled_int, sampled_categorical, report,
             should_prune, intermediate_values, trial_id, number, params, value

.. autoclass:: TrialState
   :members:
   :undoc-members:

Analysis
--------

.. automodule:: intelloptim.analysis
   :members:

Errors
------

.. automodule:: intelloptim.client.errors
   :members:
   :show-inheritance:
