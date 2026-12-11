Plotting results
================

A study can draw its own results. Each ``plot_*`` method of a study (or of a
shared-study view, see :doc:`results`) reads the trial history, draws a
`Matplotlib <https://matplotlib.org/>`_ figure and returns it, so you can show
it, save it, or change it with ordinary Matplotlib calls.

The figures on this page were drawn by the SDK from a seeded synthetic study of
80 trials that minimizes a loss over ``lr`` (sampled on a log scale),
``momentum`` and a categorical ``optimizer``. Every tenth trial was pruned and
every twentieth failed. The importance values are illustrative: on a real study
the server computes them. The repository has the script that rebuilds the images
(``scripts/generate_plot_images.py``).

Setup
-----

Plotting needs Matplotlib, which the base install does not require:

.. code-block:: console

   pip install "intelloptim[plot]"

.. code-block:: python

   fig = study.plot_history()
   fig.savefig("history.png", dpi=200, bbox_inches="tight")

Only completed trials with a value are drawn. Pruned and failed trials have no
objective value and do not appear in any plot.

Optimization history
--------------------

``study.plot_history()`` shows how the search progressed.

.. image:: ../../images/plot-history.png
   :alt: Objective value of each trial, with the running best and a rolling mean.
   :width: 85%
   :align: center

* Grey dots are the objective value of each completed trial.
* The purple step line is the best value found so far, and a purple dot marks
  each trial that improved it.
* The black line is the mean of the last 10 completed trials. It starts at the
  tenth one, because a mean over fewer trials is too noisy to read.

A curve that is still falling means the study has not converged. A long flat
stretch of the best value, while the dots keep scattering, means the sampler is
no longer finding improvements.

Options: ``color`` (the running best and the improvement dots) and ``size`` (the
area of the markers, in points squared).

Parameter importance
--------------------

``study.plot_importance()`` shows which parameters matter most.

.. image:: ../../images/plot-importance.png
   :alt: Horizontal bars with the importance of each parameter.
   :width: 70%
   :align: center

The server computes the importance from the completed trials, so the call needs
enough of them. When the importance is not available yet it raises
``ValueError`` with the reason. The members of a study that was shared with you
can read it as well. Option: ``color``.

Parameters against the objective or each other
----------------------------------------------

``study.plot_scatter("lr")`` plots a parameter against the objective value. The
colour of a point is its trial number, so you can see where the sampler
concentrated its later trials.

.. image:: ../../images/plot-scatter-objective.png
   :alt: Learning rate against the objective value, coloured by trial number.
   :width: 85%
   :align: center

``study.plot_scatter("momentum", "lr")`` plots two parameters against each other.
The colour is now the objective value, and the colour scale is reversed when
minimizing, so that the best trials are always at the same end of the scale (the
yellow end with the default colormap).

.. image:: ../../images/plot-scatter-parameters.png
   :alt: Learning rate against momentum, coloured by objective value.
   :width: 85%
   :align: center

The axes are linear. ``lr`` was sampled on a log scale and most of its points
sit close to zero, so a log axis shows them better (see
:ref:`personalize-a-figure`). Options: ``cmap`` and ``size``.

Distributions
-------------

``study.plot_distribution()`` draws the histogram of the objective value, and
``study.plot_distribution("lr")`` the histogram of a parameter.

.. image:: ../../images/plot-distribution.png
   :alt: Histogram of the objective value.
   :width: 85%
   :align: center

A categorical parameter is drawn as a bar chart of counts, one bar per choice:

.. image:: ../../images/plot-distribution-categorical.png
   :alt: Number of completed trials for each optimizer.
   :width: 70%
   :align: center

By default the bins are *robust*: their width comes from the range between the
20th and the 80th percentile of the values, so that a few extreme values do not
squeeze the bulk of the distribution into a single bar. The same rule draws the
dashboard's histograms. At most 200 bins are drawn. With fewer than five values,
or with all values equal, the histogram has 10 bins.

Two options change this:

``quantile_range``
   The lower and upper quantile of the robust strategy, ``(0.2, 0.8)`` by
   default. A narrower range makes finer bins, a wider one coarser bins.

``bins``
   A number of equal-width bins over the whole range of the values. It replaces
   the robust strategy, and ``quantile_range`` is then ignored.

.. image:: ../../images/plot-distribution-options.png
   :alt: The same histogram with the default bins, a narrow quantile range and 12 bins.
   :width: 100%
   :align: center

``color`` sets the colour of the bars.

.. _personalize-a-figure:

Personalize a figure
--------------------

The keyword options above cover what changes the *content* of a plot:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Method
     - Options
   * - ``plot_history``
     - ``color`` (running best and improvement points), ``size`` (marker area)
   * - ``plot_importance``
     - ``color`` (bars)
   * - ``plot_scatter``
     - ``cmap`` (colormap, used as given) and ``size`` (marker area)
   * - ``plot_distribution``
     - ``bins`` (number of bins), ``quantile_range`` and ``color`` (bars)

Everything else is done on the returned figure. A figure holds its axes in
``fig.axes``; in ``plot_scatter`` the second one is the colour bar. The figure
below changes the colormap and the marker size with the options, then uses
Matplotlib for the rest:

.. code-block:: python

   fig = study.plot_scatter("lr", "momentum", cmap="plasma_r", size=45)
   ax, colorbar_ax = fig.axes

   ax.set_xscale("log")                      # lr was sampled on a log scale
   ax.set_xlabel("learning rate")
   ax.set_ylabel("momentum")
   ax.set_title("Momentum against learning rate")
   ax.collections[0].set_clim(0.5, 2.5)      # range of the colour scale
   colorbar_ax.set_ylabel("validation loss")

.. image:: ../../images/plot-customized.png
   :alt: Scatter plot with a log axis, a custom colormap and custom labels.
   :width: 85%
   :align: center

With a colormap other than the default, pass its reversed form (here
``"plasma_r"``) when minimizing, to keep the best trials at the same end of the
scale.

Other common changes:

.. code-block:: python

   ax = fig.axes[0]
   ax.set_xlim(0, 100)                       # axis limits
   ax.set_ylim(0.0, 3.0)

   # Bar width of a bar chart (categorical distribution); the loop keeps each
   # bar centred. For the horizontal bars of the importance, use get_height,
   # set_height and set_y instead.
   for bar in ax.patches:
       centre = bar.get_x() + bar.get_width() / 2
       bar.set_width(0.4)
       bar.set_x(centre - 0.2)

   fig.savefig("figure.png", dpi=200, bbox_inches="tight")

A Matplotlib style applies if the figure is drawn inside its context:

.. code-block:: python

   import matplotlib.pyplot as plt

   with plt.style.context("ggplot"):
       fig = study.plot_history()

Several plots in one figure
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every method takes ``ax``, the axes to draw on, so you can lay out your own
figure:

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, axes = plt.subplots(2, 2, figsize=(11, 7))
   study.plot_history(ax=axes[0, 0])
   study.plot_importance(ax=axes[0, 1])
   study.plot_scatter("lr", ax=axes[1, 0])
   study.plot_distribution("optimizer", ax=axes[1, 1])
   fig.tight_layout()

.. image:: ../../images/plot-overview.png
   :alt: Four plots of a study in one figure.
   :width: 100%
   :align: center

What is fixed
~~~~~~~~~~~~~

The window of the rolling mean (10 completed trials) is not an option, so that
the SDK and the dashboard draw the same curve. The highlight and the muted
colours are the module constants ``HIGHLIGHT`` and ``MUTED`` of
``intelloptim.client.plot``; setting them changes every later plot in the
process.

Fewer reads, or no server
-------------------------

Each ``plot_*`` call reads the trial history from the server, and reads count
towards a per-minute limit. To draw several plots from one read, fetch the
history once and call the helpers of ``intelloptim.client.plot``, which take the
records and the direction instead of a study:

.. code-block:: python

   from intelloptim.client import plot

   trials = list(study.iter_trials())
   plot.history(trials, study.direction)
   plot.scatter(trials, study.direction, "lr")
   plot.distribution(trials, "optimizer", bins=20)
   plot.importance(study.importance())

The helpers accept any sequence of trial records (the objects that
``iter_trials`` yields), for instance from a saved history, so plotting does not
need a live server. The numbers behind the plots
(running best, improvement points, rolling mean, summary statistics and bins)
are available without Matplotlib in :mod:`intelloptim.analysis`.
