.. |link-qc-pre| raw:: html

  <a href="https://github.com/mborn1/pyoptex/blob/

.. |link-qc-mid0-fs| raw:: html

  /examples/doe/fixed_structure/

.. |link-qc-mid0-fs-splitk| raw:: html

  /examples/doe/fixed_structure/splitk_plot/

.. |link-qc-mid0-cost-codex| raw:: html

  /examples/doe/cost_optimal/codex/

.. |link-qc-mid1| raw:: html

  ">

.. |link-qc-post| raw:: html

  </a>

.. _d_example_scenarios:

Example scenarios
=================

.. _fs_examples:

Fixed structure
---------------

This section provides a few examples related to fixed structure designs.


.. _fs_complete:

Complete example
^^^^^^^^^^^^^^^^

The first example is similar to :ref:`qc_other_fixed` in the Quickstart
guide. However, it shows the different possible features such as :ref:`design
augmentation <cust_augment>`, :ref:`covariates <cust_cov>`, :ref:`run level constraints <cust_constraints>`, 
and :ref:`evaluation <qc_evaluation>` in a single script.
The complete Python script is found at 
|link-qc-pre|\ |version|\ |link-qc-mid0-fs|\ example_strip_plot.py\ |link-qc-mid1|\ example_strip_plot.py\ |link-qc-post|.

.. _fs_mixture:

Mixtures
^^^^^^^^

This example is an example on how to generate mixture experiments for a fixed randomization structure.
The complete Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs|\ example_mixture.py\ |link-qc-mid1|\ example_mixture.py\ |link-qc-post|.
There are two special aspects to generating a design with mixture components.

First, the factors require the type `mixture` and **one mixture component is omitted**. For example,
below is the code to create a mixture with four components, completely defined by three factors
(as the fourth factor is one minus the sum of the other three).

>>> factors = [
>>>     Factor('A', type='mixture', levels=np.arange(0, 1.001, 0.05)),
>>>     Factor('B', type='mixture', levels=np.arange(0, 1.001, 0.05)),
>>>     Factor('C', type='mixture', levels=np.arange(0.2, 0.501, 0.05)),
>>> ]

A mixture factor is a factor with a value between 0 and 1 (which represents a fraction of
the total). By default, only the levels 0, 0.5, and 1 are considered, however, by 
manually specifying the levels, the user can assign minimum and maximum constraints on the mixture component.
For example, here, every run requires at least 20% of component C, and at most 50%.

Second, the model is commonly adjusted to a Scheffé-model.

>>> Y2X = mixtureY2X(
>>>     factors, 
>>>     mixture_effects=(('A', 'B', 'C'), 'tfi'), 
>>> )

Using the :py:func:`mixtureY2X <pyoptex.utils.model.mixtureY2X>`, we can generate a Y2X function
which automatically adds the final mixture component and computes the model. Note that
the function also permits to easily add process variables and any level of cross-terms between
the mixture components and the process variables.

To see the model, call :py:func:`mixture_scheffe_model <pyoptex.utils.model.mixture_scheffe_model>`
with the same effects: one row per term, with a column for the omitted component (here named D).
To change it, drop or add rows and pass the model to
:py:func:`mixture_model2Y2X <pyoptex.utils.model.mixture_model2Y2X>`, which also checks that the
edited model can be estimated. For example, without the blend of A and B:

>>> model = mixture_scheffe_model((('A', 'B', 'C'), 'tfi'), mcomp='D')
>>> model = model[~((model['A'] == 1) & (model['B'] == 1))]
>>> Y2X = mixture_model2Y2X(model, factors)

Finally, for export, we can add the fourth mixture component

>>> Y['D'] = 1 - Y.sum(axis=1)

.. note::
    The mixture constraint, indicating the sum of the mixture components cannot be larger than one,
    is automatically when the algorithm detects mixture components.

.. _fs_pomars:

An approximated OMARS design (anti-aliasing)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Besides the well-known D-, I- and A-optimality criteria, a new type of
designs is emerging: OMARS (orthogonally, minimally aliased response surface designs, 
`Núñez Ares and Goos (2019) <https://www.tandfonline.com/doi/abs/10.1080/00401706.2018.1549103>`_).
These designs permit to estimate the main effects of a model, but guarantee
complete orthogonality (or decorrelation) from the two-factor interactions and 
quadratic effects. They are `anti-aliasing`.

The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs|\ example_approx_omars.py\ |link-qc-mid1|\ example_approx_omars.py\ |link-qc-post|.

While with heuristic algorithms, we cannot guarantee complete orthogonality,
we can optimize for anti-aliasing using the :py:class:`Aliasing <pyoptex.doe.fixed_structure.metric.Aliasing>`
metric. In other words, in this example, we optimize for minimal
covariance between the main effects, and the two-factor interactions and quadratic effects.

To do so, we first specify six factors

>>> factors = [
>>>     Factor('A', type='continuous'),
>>>     Factor('B', type='continuous'),
>>>     Factor('C', type='continuous'),
>>>     Factor('D', type='continuous'),
>>>     Factor('E', type='continuous'),
>>>     Factor('F', type='continuous'),
>>> ]

Next, we require a full response surface model

>>> model = partial_rsm_names({
>>>     'A': 'quad',
>>>     'B': 'quad',
>>>     'C': 'quad',
>>>     'D': 'quad',
>>>     'E': 'quad',
>>>     'F': 'quad',
>>> })
>>> Y2X = model2Y2X(model, factors)

Finally, we specify which covariance we want to minimize

>>> from_aliasing = np.arange(len(factors)+1)
>>> to_aliasing = np.arange(len(model))

The first term in the model is the intercept, followed by the main effects
of the factors. Therefore, we specify the `from_aliasing` as the first
seven terms. Next, we want to minimize the aliasing of these main effects
to every other element in the matrix, specified by `to_aliasing`.

Next, we define the weights of these covariances. The weight-matrix 
has in this case 7 rows, and 28 columns. We more heavily weigh to the
main effects and intercept (w1) compared to the other effects in the model (w2).

.. list-table:: The weighting block-matrix of the design
   :widths: 23 23 23 23
   :align: center

   * - w1 :math:`\in \mathcal{R}^{1 \times 1}`
     - w1 :math:`\in \mathcal{R}^{1 \times n_1}`
     - w2 :math:`\in \mathcal{R}^{1 \times n_2}`
     - w2 :math:`\in \mathcal{R}^{1 \times n_1}`
   * - w1 :math:`\in \mathcal{R}^{n_1 \times 1}`
     - w1 :math:`\in \mathcal{R}^{n_1 \times n_1}`
     - w2 :math:`\in \mathcal{R}^{n_1 \times n_2}`
     - w2 :math:`\in \mathcal{R}^{n_1 \times n_1}`

with :math:`n_1=6` the number of main effects and :math:`n_2=15` the number of interaction effects.
The first row is from the intercept to the different effects, the second row contains all main effects
to the different effects. The first column is to the intercept, the second column to the main effects,
the third column to the interaction effects, and the fourth column to the quadratic effects.

>>> n1, n2 = len(factors), len(model)-2*len(factors)-1
>>> w1, w2 = 1/((n1+1)*(n1+1)), 1/((n2+n1)*(n1+1))
>>> W = np.block([
>>>     [ w1 * np.ones(( 1, 1)), w1 * np.ones(( 1, n1)), w2 * np.ones(( 1, n2)), w2 * np.zeros(( 1, n1))], # Intercept
>>>     [ w1 * np.ones((n1, 1)), w1 * np.ones((n1, n1)), w2 * np.ones((n1, n2)), w2 *  np.ones((n1, n1))], # Main effects
>>> ])

Finally, to show that we can completely control the desired aliasing, we can specify that we are only interested
in the covariances of the parameter estimates, but not the variances.

>>> W[np.arange(len(W)), np.arange(len(W))] = 0

The final metric is then

>>> metric = Aliasing(effects=from_aliasing, alias=to_aliasing, W=W)

The two typical small covariance bands between the main effects and the
other factors are clearly visible.

.. figure:: /assets/img/pomars.png
        :width: 400
        :alt: The aliasing result
        :align: center

        The estimation covariance-matrix of the anti-aliasing experiment.

.. _split_complete:

Complete split\ :sup:`k`\ -plot design
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Similar to the first example, this example shows the different features
implemented to generate a split\ :sup:`k`\ -plot design. The Python
script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs-splitk|\ example_splitk_plot.py\ |link-qc-mid1|\ example_splitk_plot.py\ |link-qc-post|.

.. _split_augment:

Split\ :sup:`k`\ -plot design augmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Augmentation at the end of the design can easily be done by providing the
algorithm with a prior design. The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs-splitk|\ example_splitk_augment.py\ |link-qc-mid1|\ example_splitk_augment.py\ |link-qc-post|.
For example

>>> prior = (
>>>     pd.DataFrame([
>>>         ['L1', 0, -1],
>>>         ['L1', 1, 1],
>>>         ['L1', -1, 0],
>>>         ['L1', -1, -1],
>>>         ['L2', -1, 0],
>>>         ['L2', 0, 0],
>>>         ['L2', 1, 0],
>>>         ['L2', 0, -1],
>>>     ], columns=['A', 'B', 'C']),
>>>     [Plot(level=0, size=4), Plot(level=1, size=2)]
>>> )

specifies a prior split-plot design with 2 whole plots, and 4 runs per whole plot.
To augment the design, we specify the sizes of the new design (including the prior)
we want to have. For example

>>> etc = Plot(level=0, size=4)
>>> htc = Plot(level=1, size=8)

specifies we want to generate a split-plot design with 8 whole plots and 4 runs per whole plot.
The first two whole plots are already specified by the prior.

.. _split_augment_plot:

Split\ :sup:`k`\ -plot design augmentation in each plot
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sometimes, we do not know how many runs per plot are possible upfront. In such a case, we generally make
an estimate and generate the design based on this estimate. If we underestimate the number of runs, there 
are two options in practice:

* Either we regenerate the complete design once we notice more runs per whole plot are feasible
* Or, if there is no time, we can generate such an augmentation upfront. For example, if the person who
  generates the design is unavailable during the experimentation.

In the latter case, we can augment the design by adding one or multiple additional runs to each plot.
This approach permits us to have an optimal design in case our estimate is good, and a near-optimal design
in case our estimate was bad, without needing to regenerate the design.

The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs-splitk|\ example_splitk_augment_split.py\ |link-qc-mid1|\ example_splitk_augment_split.py\ |link-qc-post|.

Let us consider a prior with 4 whole plots, and 2 runs per whole plot

>>> prior = (
>>>     pd.DataFrame([
>>>         ['L1', 0, -1],
>>>         ['L1', 1, 1],
>>>         ['L2', -1, 0],
>>>         ['L2', 0, 0],
>>>         ['L3', -1, 0],
>>>         ['L3', 1, 1],
>>>         ['L2', 1, -1],
>>>         ['L2', 0, 1],
>>>     ], columns=['A', 'B', 'C']),
>>>     [Plot(level=0, size=2), Plot(level=1, size=4)]
>>> )

meaning we estimate two runs per whole plot to be possible. However, it may be larger, up to four runs per whole plot.
We can then specify an augmentation

>>> etc = Plot(level=0, size=4)
>>> htc = Plot(level=1, size=4)

with again four whole plots, but now 4 runs per whole plot. The first two runs of each whole plot will be the
prior, the last two are optimized by the algorithm.

.. note::
    We can combine this, and the previous example to extend both the number of runs per whole plot,
    and the number of whole plots simultaneously.

.. _split_fixed_factor:

Split\ :sup:`k`\ -plot design with a predetermined factor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose there is a factor which must be fixed because it requires a certain order
in the execution. For example, the hard-to-change factor must first be set to 1,
then 0, then -1.

The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-fs-splitk|\ example_splitk_fixed_factor.py\ |link-qc-mid1|\ example_splitk_fixed_factor.py\ |link-qc-post|.

We can specify such a design by creating a prior and noting to the algorithm that
from this prior, not all levels must be fixed. Some can still be optimized.

.. note::
  The same effect is possible with a covariate function. However, the covariate function
  is computationally more expensive due to a lack of update formulas, 
  and cannot be included in :ref:`run level constraints <cust_constraints>`.

Assume we have the following prior

>>> prior = (
>>>     pd.DataFrame([
>>>         ['L1'], ['L1'], ['L1'], ['L1'],
>>>         ['L2'], ['L2'], ['L2'], ['L2'],
>>>         ['L3'], ['L3'], ['L3'], ['L3'],
>>>         ['L2'], ['L2'], ['L2'], ['L2'],
>>>         ['L1'], ['L1'], ['L1'], ['L1'],
>>>         ['L3'], ['L3'], ['L3'], ['L3'],
>>>         ['L1'], ['L1'], ['L1'], ['L1'],
>>>         ['L2'], ['L2'], ['L2'], ['L2'],
>>>     ], columns=['A']).assign(B=0, C=0),
>>>     [Plot(level=0, size=4), Plot(level=1, size=8)]
>>> )

with 8 whole plots, and 4 runs per whole plot. The levels of factor A 
must be fixed in this order, but the levels of factors B and C can be
anything. We create a prior with the correct levels of factor A, and set
the levels of factors B and C to zero.

Next, we specify the groups from the prior to be optimized.

>>> grps = [np.array([]), np.arange(nruns), np.arange(nruns)]

Every factor requires a group, which is an array of indices of the groups
to be optimized. For example, the first group could have values from 0 up to
(not including) 8. If 0 is included in the first array, 
factor A can be changed in the first group, 
meaning the first four rows in this scenario. However, as factor A should be fixed, 
we specify an empty array indicating no group can be optimized. The easy-to-change factors
B and C can have indices from 0 up to 8*4 = 32. We specify all as none should be fixed.

Finally, we specify an overall design of the same size

>>> etc = Plot(level=0, size=4)
>>> htc = Plot(level=1, size=8)

.. _cost_examples:

Cost-optimal
------------

This section provides a few examples related to the cost optimal designs.

.. _cost_complete:

Complete CODEX example
^^^^^^^^^^^^^^^^^^^^^^

The first example is similar to :ref:`qc_codex` in the Quickstart
guide. However, it shows the different possible features such as :ref:`design
augmentation <cust_augment>`, :ref:`covariates <cust_cov>`, :ref:`run level constraints <cust_constraints>`, 
and :ref:`evaluation <qc_evaluation>` in a single script.
The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_codex.py\ |link-qc-mid1|\ example_codex.py\ |link-qc-post|.

.. _cost_mixture:

Mixtures
^^^^^^^^

This example is an example on how to generate mixture experiments for a fixed randomization structure.
The complete Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_mixture.py\ |link-qc-mid1|\ example_mixture.py\ |link-qc-post|.
There are two special aspects to generating a design with mixture components.

First, the factors require the type `mixture` and **one mixture component is omitted**. For example,
below is the code to create a mixture with three components, completely defined by two factors
(as the third factor is one minus the sum of the other two).

>>> factors = [
>>>     Factor('A', type='mixture', grouped=False, levels=np.arange(0, 1.0001, 0.05)),
>>>     Factor('B', type='mixture', grouped=False, levels=np.arange(0, 1.0001, 0.05)),
>>> ]

A mixture factor is a factor with a value between 0 and 1 (which represents a fraction of
the total). By default, only the levels 0, 0.5, and 1 are considered, however, by 
manually specifying the levels, the user can specify minimum and maximum constraints on the mixture component.
For an example, see :ref:`fs_mixture`.

Second, the model is commonly adjusted to a Scheffé-model.

>>> Y2X = mixtureY2X(
>>>     factors, 
>>>     mixture_effects=(('A', 'B'), 'tfi'), 
>>> )

Using the :py:func:`mixtureY2X <pyoptex.utils.model.mixtureY2X>`, we can generate a Y2X function
which automatically adds the final mixture component and computes the model. Note that
the function also permits to easily add process variables and any level of cross-terms between
the mixture components and the process variables.

Finally, for export, we can add the fourth mixture component

>>> Y['D'] = 1 - Y.sum(axis=1)

.. note::
    The mixture constraint, indicating the sum of the mixture components cannot be larger than one,
    is automatically when the algorithm detects mixture components.

.. _cost_scaled:

The cost depends on the magnitude of the change in a factor's level
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

What if the transition cost depends on the magnitude of the transition? For example,
heating an oven from 0°C to 100°C requires more time than heating it to 50°C.
Accounting for this transition is only possible with cost-optimal designs which determine
the structure of the design automatically.

The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_scaled.py\ |link-qc-mid1|\ example_scaled.py\ |link-qc-post|.

Let us specify an experiment with two hard-to-change factors A and B, and two easy-to-change factors C and D 

>>> factors = [
>>>     Factor('A', type='continuous', min=2, max=5),
>>>     Factor('B', type='continuous'),
>>>     Factor('E', type='continuous', grouped=False),
>>>     Factor('F', type='continuous', grouped=False),
>>> ]

We can specify a scaled transition cost using the 
:py:func:`scaled_parallel_worker_cost <pyoptex.doe.cost_optimal.cost.scaled_parallel_worker_cost>` or
:py:func:`scaled_single_worker_cost <pyoptex.doe.cost_optimal.cost.scaled_single_worker_cost>` functions.
Each transition cost is specified as a tuple of four elements, of which, for now, we consider the first two and
the last two to be the same. A complete example is in :ref:`cost_asymmetric`.

The general transition cost of a scaled scenario is specified as :math:`a + b \cdot mag`, with
`a` the base cost, `b` the scaling term, and `mag` the magnitude of the transition. The base
cost is specified in the first two elements of the tuple. The scaling term, from the minimum to the maximum,
is specified in the latter two elements of the tuple.

In this example, factor `A` has a scaled cost with no base cost. The time to go from the minimum
to the maximum is two hours. Factor `B` has a fixed reset cost of one hour. Finally, the easy-to-change
factors (which are reset with every run) require one minute to reset. There is also an experiment
execution time of five minutes. The total transition time is determined by the 
most-hard-to-change factor as specified in :ref:`qc_codex`.

>>> max_transition_cost = 3*4*60
>>> transition_costs = {
>>>     'A': (0, 0, 2*60, 2*60), # From -1 to +1, scaled in between, no base cost
>>>     'B': (60, 60, 0, 0), # Constant transition cost
>>>     'E': (1, 1, 0, 0), # Constant transition cost
>>>     'F': (1, 1, 0, 0), # Constant transition cost
>>> }
>>> execution_cost = 5
>>> 
>>> cost_fn = scaled_parallel_worker_cost(
>>>     transition_costs, factors, 
>>>     max_transition_cost, execution_cost
>>> )

.. _cost_asymmetric:

The cost depends on the magnitude and direction of the change in a factor's level
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

What if the cost not only depends on the magnitude, but also the direction? 
Heating an oven from 0°C to 100°C takes longer than heating it to 50°C. On top,
cooling is even slower because there is an active heating element, but no active
cooling element in the oven. In such a scenario, the cost depends on the magnitude, but also the direction
of the change. There is an asymmetry in the cost function.

The Python script is found at
|link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_asymmetric.py\ |link-qc-mid1|\ example_asymmetric.py\ |link-qc-post|.

Let us again specify an experiment with two hard-to-change factors A and B, and two easy-to-change factors C and D 

>>> factors = [
>>>     Factor('A', type='continuous', min=2, max=5),
>>>     Factor('B', type='continuous'),
>>>     Factor('E', type='continuous', grouped=False),
>>>     Factor('F', type='continuous', grouped=False),
>>> ]

We use the same cost function as in :ref:`cost_scaled`, however, now we require all four elements
of the tuple. The tuple defines:

* The base cost in the positive direction (heating, from minimum to maximum)
* The base cost in the negative direction (cooling, from maximum to minimum)
* The scale in the positive direction
* The scale in the negative direction

In this example, it takes one hour to go from the minimum to the maximum, and
two hours to go from the maximum back to the minimum. There is also an
execution cost of five minutes.

>>> max_transition_cost = 3*4*60
>>> transition_costs = {
>>>     'A': (0, 0, 1*60, 2*60), # Positive change is 1 hour, negative is 2 hours
>>>     'B': (60, 60, 0, 0), # Constant transition cost
>>>     'E': (1, 1, 0, 0), # Constant transition cost
>>>     'F': (1, 1, 0, 0), # Constant transition cost
>>> }
>>> execution_cost = 5
>>>
>>> cost_fn = scaled_parallel_worker_cost(
>>>     transition_costs, factors,
>>>     max_transition_cost, execution_cost
>>> )

.. _cost_levels:

A cost for every change between two levels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sometimes the cost of a change follows no formula at all: it simply depends on which two levels
a factor changes between, and the only way to give it is to list it. For example, a production line
switches between three setups, and each changeover has its own duration because some need more
cleaning than others. The scaled cost functions of :ref:`cost_scaled` need a cost that grows linearly
with the size of a change, and they give a categorical factor one cost for every change. Here you
instead fill in a table with a cost for every combination of from-level and to-level, for continuous
and categorical factors alike. On top of that, each level can add extra execution costs to the run.

The :py:func:`level_parallel_worker_cost <pyoptex.doe.cost_optimal.cost.level_parallel_worker_cost>` and
:py:func:`level_single_worker_cost <pyoptex.doe.cost_optimal.cost.level_single_worker_cost>` functions
take, per factor, a table where row i, column j is the cost of changing from level i to level j, in the
order of the factor's levels. A single number gives the same cost for every change, and factors that are
left out cost nothing to change. For a fixed cost per change, see :ref:`qc_codex`.

>>> factors = [
>>>     Factor('A', type='categorical', levels=['L1', 'L2', 'L3']),
>>>     Factor('T', type='continuous', levels=[20, 40, 60], min=20, max=60),
>>>     Factor('E', type='continuous', grouped=False),
>>> ]

All costs are in minutes. Changing the setup `A` takes between 10 and 60 minutes, depending
on the setups and the direction: from L1 to L3 takes an hour, from L3 back to L1 only 20 minutes.
Changing the temperature `T` takes an hour, between any two levels, and the easy-to-change
factor `E` one minute. Every run takes 5 minutes, plus 2 minutes at 40 degrees or 5 minutes at
60 degrees. Changes happen in parallel, so the transition between two runs takes as long as its
slowest factor change; the level costs are always added to the run. The budget is three days of
four hours.

>>> max_transition_cost = 3*4*60
>>> transition_costs = {
>>>     'A': np.array([ # From level (row) to level (column)
>>>         [0, 30, 60],
>>>         [10, 0, 30],
>>>         [20, 50, 0],
>>>     ]),
>>>     'T': 60, # Every change takes one hour
>>>     'E': 1,
>>> }
>>> level_costs = {'T': np.array([0, 2, 5])} # Extra minutes of a run at 20, 40 and 60 degrees
>>> execution_cost = 5
>>>
>>> cost_fn = level_parallel_worker_cost(
>>>     transition_costs, factors,
>>>     max_transition_cost, execution_cost, level_costs
>>> )

.. _cost_partitioned:

Daily budgets, startup and shutdown costs, and several resources
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A heat treatment is run for five days of eight hours. Time left at the end of a day is lost.
Every day starts by heating the furnace up from room temperature and filling it with the right
atmosphere, and ends by cooling it down. Between runs, the temperature and the atmosphere are
changed at the same time, and the furnace is left to stabilise. A run takes ten minutes of loading
plus its duration. Next to time, the experiment has a single budget of money: a day in the furnace
costs 150 EUR, and every run costs its gas. Two runs of a pilot day, a short day of five hours,
are already done: they are the prior. The pilot day is the first partition of the time budget, with
the 300 minutes it really had, so that the walk puts the two runs on it; the new runs start on the
next day.

The :ref:`cust_cost_framework` describes this without writing a cost function: one resource
per budget, and one cost component per thing that costs time or money.

>>> def change_temperature(a, b):
>>>     # Minutes to heat (1 minute per 2 degrees) or cool (1 minute per degree)
>>>     return (b - a) / 2 if b > a else a - b
>>>
>>> purge = pd.DataFrame(  # Minutes to purge from one atmosphere (row) to another (column)
>>>     [[0, 15, 10], [20, 0, 10], [25, 25, 0]],
>>>     index=['nitrogen', 'argon', 'air'], columns=['nitrogen', 'argon', 'air'],
>>> )
>>>
>>> time_resource = Resource('time', unit='min', budget=[300] + [480] * 5, components=[
>>>     CostComponent('heat_up', category='startup', aggregation='parallel',
>>>                   costs={'temperature': lambda t: change_temperature(20, t), 'atmosphere': 15}),
>>>     CostComponent('changeover', category='transition', aggregation='parallel',
>>>                   costs={'temperature': change_temperature, 'atmosphere': purge}),
>>>     CostComponent('stabilise', category='transition', base_cost=5),
>>>     CostComponent('treatment', category='execution', base_cost=10, aggregation='sequential',
>>>                   costs={'duration': lambda d: d}),
>>>     CostComponent('cool_down', category='shutdown', aggregation='parallel',
>>>                   costs={'temperature': lambda t: change_temperature(t, 60)}),
>>> ])
>>> money_resource = Resource('money', unit='EUR', budget=2500, components=[
>>>     CostComponent('furnace_day', category='startup', base_cost=150),
>>>     CostComponent('consumables', category='execution', base_cost=10, aggregation='sequential',
>>>                   costs={'atmosphere': pd.Series([20, 45, 0], index=['nitrogen', 'argon', 'air'])}),
>>> ])
>>>
>>> budget_constraints = BudgetConstraints([time_resource, money_resource], factors)
>>> cost_fn = budget_cost(budget_constraints)
>>>
>>> fn = default_fn(nsims, factors, cost_fn, metric, Y2X)
>>> params = create_parameters(factors, fn, prior=prior)

After the optimization, the costmap gives the day of every run.

>>> costmap = cost_fn.costmap(state.Y)
>>> Y['day'] = costmap.partition_ids

The Python script is found at |link-qc-pre|\ |version|\ |link-qc-mid0-cost-codex|\ example_partitioned_budget.py\ |link-qc-mid1|\ example_partitioned_budget.py\ |link-qc-post|.

.. _space_filling:

Designs without a model (space-filling)
---------------------------------------

Some experiments are not analysed with a linear model that is known in advance:

* computer experiments, where a simulation replaces the physical experiment;
* surrogate models, such as Gaussian processes or machine-learning models;
* exploring an unknown response surface;
* test or validation runs, to check a fitted model where it has seen no data.

Such experiments need runs that spread over the region, rather than runs that estimate a model.
The coverage criterion measures how far the points of the region are from their nearest run,
and the design makes that distance small. It needs no model: pass None as `Y2X` to `default_fn`.

For a fixed structure design, with
:py:class:`Coverage <pyoptex.doe.fixed_structure.metric.Coverage>`, give the number of runs

>>> from pyoptex.doe.fixed_structure import (
>>>     Factor, create_fixed_structure_design, create_parameters, default_fn
>>> )
>>> from pyoptex.doe.fixed_structure.metric import Coverage
>>>
>>> factors = [
>>>     Factor('A', type='categorical', levels=['L1', 'L2', 'L3']),
>>>     Factor('E', type='continuous', levels=np.linspace(-1, 1, 11)),
>>>     Factor('F', type='continuous', min=2, max=5, levels=np.linspace(2, 5, 11)),
>>> ]
>>> fn = default_fn(factors, Coverage(), None)
>>> params = create_parameters(factors, fn, nruns=20)
>>> Y, state = create_fixed_structure_design(params)

For a cost-optimal design, with
:py:class:`Coverage <pyoptex.doe.cost_optimal.metric.Coverage>`, CODEX uses the budget instead.
The factors and the cost function are set up as in :ref:`qc_codex`.

>>> from pyoptex.doe.cost_optimal.codex import (
>>>     create_cost_optimal_codex_design, create_parameters, default_fn
>>> )
>>> from pyoptex.doe.cost_optimal.metric import Coverage
>>>
>>> fn = default_fn(nsims, factors, cost_fn, Coverage(), None)
>>> params = create_parameters(factors, fn)
>>> Y, state = create_cost_optimal_codex_design(params, nsims=nsims)

Give the continuous factors more levels than the default three: a new run at a level
that is already covered adds little.

With an existing design as the prior, its runs count, so the new runs fill its gaps.
In a fixed structure design, `nruns` then counts the existing runs too.

>>> params = create_parameters(factors, fn, prior=existing_design)
>>> Y, state = create_cost_optimal_codex_design(params, nsims=nsims)
>>> new_runs = Y.iloc[len(existing_design):]

For validating a fitted model, the new runs test it where the existing design has gaps; a few runs
close to existing ones show how its accuracy changes with distance.

Coverage or maximin?

* :py:class:`Coverage <pyoptex.doe.fixed_structure.metric.Coverage>` spreads runs over the whole region,
  minimizing the worst-covered spot with a large `p` (minimax). It works in every module and in CODEX
  (not yet for mixture components), where it uses the budget.
* :py:class:`Maximin <pyoptex.doe.fixed_structure.metric.Maximin>` pushes runs apart, mostly towards
  the edges, and is only for a fixed number of runs (not yet for mixture components).
