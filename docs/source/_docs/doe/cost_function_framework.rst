.. _cust_cost_framework:

Cost function framework
=======================

The native cost functions in :py:mod:`pyoptex.doe.cost_optimal.cost` each model one kind of
cost with one budget for the whole experiment: a number of runs, a number of changes, or the
time of changing between runs. Many experiments are constrained in more ways at once:

* The budget is split into parts that cannot be carried over. Eight hours a day for thirteen days
  is not the same as 104 hours: time left over on Monday is lost. The same holds for batches of
  raw material or separate monetary budgets. These parts are called **budget partitions**.
* Starting and stopping cost something. The first run of a day needs the equipment heated up,
  the last one needs it cleaned.
* Costs depend on the levels in ways a formula of the change cannot express: heating follows
  a curve, some changes between two specific levels need an extra step, and the execution of
  a run itself depends on the levels.
* Several resources constrain the experiment at once (time, money, material), each with its
  own budget.

The cost function framework builds a cost function for such a problem from a description of
the resources, their budgets and their cost components, without writing a cost function. The
result is an ordinary cost function for CODEX, used like any other, and it is imported from the
same place as the native cost functions.

>>> from pyoptex.doe.cost_optimal.cost import (
>>>     BudgetConstraints, CostComponent, Resource, budget_cost
>>> )

A complete script is found in :ref:`cost_partitioned`.

Resources and budgets
---------------------

A :py:class:`Resource <pyoptex.doe.cost_optimal.partition.resources.Resource>` has a name, a budget, a
unit for display, and a list of cost components. The budget is either a single number, for one
budget for the whole experiment, or one entry per partition. An entry of `None` means that the
partition gets what was left at the end of the previous partition. For example, two sites over
three days each, each site with its own stock of material and every day with its own time budget:

>>> Resource('material', budget=[200, None, None, 150, None, None], components=[...])
>>> Resource('time', budget=[480, 480, 480, 480, 480, 480], components=[...])
>>> Resource('money', budget=2500, components=[...])

The resources are walked together, run by run. A partition ends on the latest run for which the
costs so far, plus the shutdown cost of that run, fit the budget of every resource; the next run
starts the next partition. The last partition takes all remaining runs, so a design that does not
fit is over its budget there, and CODEX removes runs. A partition in which not even one run fits
stays empty.

Every partition after the first needs a budget of its own in at least one resource, because that
budget decides where the partition starts. A list of budgets must have one entry, or one entry
per partition; budgets must be positive.

The cost function returns one cost per budget given: one per partition with a budget of its own,
and one for all partitions that share a carried-over budget.

Cost components
---------------

A :py:class:`CostComponent <pyoptex.doe.cost_optimal.partition.resources.CostComponent>` belongs to one
of four categories, which say when it is charged:

* **startup**: the first run of a partition (heating up, setting up).
* **transition**: every later run of a partition, depending on the previous run (a changeover).
  No transition is charged across a partition boundary: that is what the startup is for.
* **execution**: every run.
* **shutdown**: the last run of a partition (cleaning, cooling down).

Components of the same category are added. A component has a base cost, charged whatever the
levels (for a transition, also when no factor changes), and optionally a cost per factor. The
costs of the factors are combined with an **aggregation**:

* `'parallel'`: the largest counts, as when several people change the factors at the same time
  (as in :py:func:`parallel_worker_cost <pyoptex.doe.cost_optimal.cost.parallel_worker_cost>`).
* `'sequential'`: they are added, as when one person changes them one after the other
  (as in :py:func:`single_worker_cost <pyoptex.doe.cost_optimal.cost.single_worker_cost>`).

A factor that is not mentioned does not take part in the component.

Factor costs are never negative. A base cost may be negative, which is useful when a factor cost
includes a part that the base should not repeat, as long as the base cost plus the smallest
possible factor part is not negative. That smallest part is computed with every factor at its
cheapest level independently, so the check ignores the factor constraints of the design.

Giving the costs
----------------

The cost of a factor is one of:

* a number: the same for every level; for a transition, the same for every change of level and
  zero when the level stays the same,
* an array in the order of the factor's levels: one cost per level, or for a transition a table
  with a row per from-level and a column per to-level,
* a pandas Series indexed by the levels, or for a transition a DataFrame with the from-levels as
  index and the to-levels as columns, in any order,
* a function of the level in real units, or for a transition of the from-level and the to-level.

The levels of a factor are its `levels`, or its minimum, middle and maximum when none are given.
A function is called once per level (or pair of levels) when the constraints are built, so it costs
nothing during the optimization. Levels can be as fine as needed, but they are also the values
CODEX tries, and a transition table has levels × levels entries, so fine grids suit per-level costs
better than transitions.

>>> def change_temperature(a, b):
>>>     # Minutes to heat (1 minute per 2 degrees) or cool (1 minute per degree)
>>>     return (b - a) / 2 if b > a else a - b
>>>
>>> CostComponent(
>>>     'heat_up', category='startup', aggregation='parallel',
>>>     costs={'temperature': lambda t: change_temperature(20, t), 'atmosphere': 15}
>>> )
>>> CostComponent(
>>>     'changeover', category='transition', aggregation='parallel',
>>>     costs={'temperature': change_temperature, 'atmosphere': purge_table}
>>> )
>>> CostComponent('cleaning', category='shutdown', base_cost=30)

Unlike :py:func:`level_parallel_worker_cost <pyoptex.doe.cost_optimal.cost.level_parallel_worker_cost>`,
the diagonal of a transition table counts: it is the cost of a transition when the level stays the
same, the per-level version of the base cost.

A change of level that is not allowed within a partition is a resource of its own, whose only cost
is 1 per such change, with a budget of 0.5 in every partition. The walk then ends the partition
before the change instead (the rest of that partition goes unused, which CODEX avoids when it can),
so the change can still happen across a partition boundary, after a shutdown and a startup. In the
last partition, or with a single partition, it makes the design over budget. A change that is not
allowed across partitions either is a constraint on consecutive runs, which no cost description
expresses.

A run can only take the levels of a factor with costs: a value in between (in a prior, for example)
raises an error.

Costs in a workbook
^^^^^^^^^^^^^^^^^^^

Tables are easiest to fill in by hand in a workbook, one per resource, given as the `workbook` of the
resource. Every sheet is named after a factor. Its first table has the factor's levels across the top,
an empty top-left cell, and one row per startup, execution or shutdown component that depends on the
factor. Every further table, after an empty row, is the grid of one transition component: the
component's name in the top-left cell, the to-levels across the top and the from-levels down the side.

.. code-block:: text

                |  5  | 10  | 15  | 24  | 43
    heating     |  0  |  0  | 142 |  0  | 142
    passage     | 12  | 25  | 42  | 60  | 98

    changeover  |  5  | 10  | 15  | 24  | 43
    5           |  0  |  0  | 610 |  0  | 610
    10          |  0  |  0  | 610 |  0  | 610
    15          |  0  |  0  |  0  |  0  |  0
    24          |  0  |  0  | 610 |  0  | 610
    43          |  0  |  0  |  0  |  0  |  0

Each component takes the rows (or grid) with its own name from every sheet, and costs given in
`costs` can be added for other factors, for instance a function:

>>> Resource('time', budget=[480] * 13, unit='min', workbook='time.xlsx', components=[
>>>     CostComponent('heating', category='startup', aggregation='parallel',
>>>                   costs={'oven_temperature': heat_up}),
>>>     CostComponent('changeover', category='transition', aggregation='parallel'),
>>>     CostComponent('passage', category='execution', aggregation='sequential'),
>>>     CostComponent('cleaning', category='shutdown', base_cost=30),
>>> ])

Reading is strict: a sheet must be a factor, the header must be the factor's levels, and a row or grid
must be named after a component of the resource. Cells are read as they are stored: costs are stored as
numbers, and a label stored as text stays text. A level such as `'1'` of a categorical factor may be typed
as a number, unless that number stands for several levels (1.1 for `'1.1'` and `'1.10'`), which is
reported: store such labels as text.

Building the cost function
--------------------------

:py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints>` checks the whole
description at once and raises one error that lists every problem it finds.
:py:func:`budget_cost <pyoptex.doe.cost_optimal.cost.budget_cost>` then creates the cost function.
The factors come from the constraints, so the cost function does not take them.

>>> budget_constraints = BudgetConstraints([time_resource, money_resource], factors)
>>> cost_fn = budget_cost(budget_constraints)

`budget_constraints.to_dict()` gives a description in plain lists and numbers (the tables with their
levels, not the functions or workbooks they came from), which
:py:meth:`BudgetConstraints.from_dict <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints.from_dict>`
reads back. The levels of the factors it is given may be in another order.

The costmap
^^^^^^^^^^^

Besides the costs CODEX uses, the cost function gives the costmap of a design (encoded, as in the
state): the partition of every run, and what every run is charged per resource and category.

>>> costmap = cost_fn.costmap(state.Y)
>>> costmap.partition_ids  # The partition (day) of every run
>>> costmap.costs          # Per resource, category and run
>>> costmap.start          # Where every run starts, per resource

Time covariates
^^^^^^^^^^^^^^^

The native covariates
:py:func:`cov_time_trend <pyoptex.doe.cost_optimal.cov.cov_time_trend>`,
:py:func:`cov_double_time_trend <pyoptex.doe.cost_optimal.cov.cov_double_time_trend>` and
:py:func:`cov_block <pyoptex.doe.cost_optimal.cov.cov_block>` read one tuple of the costs,
the one at `cost_index`, as the cost of every run. With partitioned budgets, a tuple covers only the
partitions of its budget, so point `cost_index` at a resource with a single budget, whose tuple covers
every run. For a time trend over daily budgets, add a resource with the same time components and one
budget of the total time; its tuple is the time of every run. The tuples come resource by resource,
so as the last resource it is `cost_index=-1`:

>>> clock = Resource('clock', budget=sum(daily_budgets), components=time_components)
>>> budget_constraints = BudgetConstraints([time_resource, clock], factors)
>>> cov = cov_time_trend(cost_index=-1)

A prior
-------

A prior (see :ref:`cust_augment`) is given once, to
:py:func:`create_parameters <pyoptex.doe.cost_optimal.codex.create_parameters>`, and the cost function
takes it from the parameters on its first call.

>>> cost_fn = budget_cost(budget_constraints)
>>> fn = default_fn(nsims, factors, cost_fn, metric, Y2X)
>>> params = create_parameters(factors, fn, prior=prior)

The walk places the prior's runs from the budgets, and every partition of the prior is closed: the new
runs start, with a startup, in the partition after the prior's last one. To make the prior land on the
days it was really run, give those partitions the budgets they really had: a short day its real hours,
a day that ran over what it used. A prior day's budget that is smaller than what its runs really cost
moves the prior's runs to a later day.

* A budget that is carried over (`None`, or a single number) continues with what the prior left, so
  money and material need nothing extra.
* An experiment with a single partition continues it anyway, because the last partition takes all
  remaining runs. If the prior reaches the last of several partitions, the new runs continue it too,
  and a warning says how much budget is left there.
* To continue a day that is not over, give its remaining time a partition of its own, which charges a
  startup again.

A cost function that was never called treats the whole design as new runs in its costmap;
`create_parameters` calls it on the prior, so from then on the costmap knows the prior. The costs
always follow the prior in the parameters. The costmap gets no parameters and uses the prior of the last
call: after using other parameters, call the cost function with the design and its own parameters first.

Mixtures
--------

A mixture component takes the values of its levels, and its costs are given like those of a
continuous factor. The component that is left out of the design (one minus the others) can have
costs too: describe it as a mixture factor with its levels, and pass it as `mixture_rest`.

For example, a blend of three ingredients A, B and C in steps of a quarter, where pyoptex designs
A and B and C is the rest. Ingredient C is expensive, so its share drives the cost of a run:

>>> grid = [0, 0.25, 0.5, 0.75, 1]
>>> factors = [
>>>     Factor('A', type='mixture', levels=grid),
>>>     Factor('B', type='mixture', levels=grid),
>>> ]
>>> money = Resource('money', budget=1000, components=[
>>>     CostComponent('ingredients', category='execution', aggregation='sequential',
>>>                   costs={'A': lambda a: 10 * a, 'C': lambda c: 80 * c}),
>>> ])
>>> budget_constraints = BudgetConstraints(
>>>     [money], factors, mixture_rest=Factor('C', type='mixture', levels=grid)
>>> )

A run with A = 0.25 and B = 0.5 has C = 1 - 0.25 - 0.5 = 0.25, and costs 10 * 0.25 + 80 * 0.25 = 22.5.
The design itself still has the columns A and B only, and C is computed per run by the cost function.
The levels of A and B can leave C values that are not its levels. When all its costs are functions or
numbers, as here, those values are added to its levels and the functions are evaluated there as well.
A table (an array, a Series, a DataFrame or a workbook) has no cost for them: building the constraints
then gives a warning that names the values, and a run with such a value raises an error. Add them as
levels, unless a constraint rules those runs out.
