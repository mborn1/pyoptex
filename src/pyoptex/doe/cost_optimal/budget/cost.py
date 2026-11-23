"""
Module for the cost function of the cost function framework: the numba kernels
that cost every run and walk the partitions of the budget, and
:py:func:`budget_cost <pyoptex.doe.cost_optimal.budget.budget_cost>`.
"""

import warnings

import numba
import numpy as np

from ....utils.design import decode_design
from ..cost import cost_fn
from ..costmap import Costmap
from .resources import CATEGORIES, BudgetConstraints


@numba.njit
def _create_index_matrix(Y, mixture_cols, cost_indices, n_levels):
    """
    Find the index of the level for each (run, factor) pair: the first
    coordinate within 1e-9, or -1 if there is none (an error for a factor with
    costs, raised by the caller; a factor without costs may take any value).
    A column after the factors is the implied mixture component, one minus the
    mixture columns: it exists only here, so that costs can refer to it.
    """
    N, K = Y.shape[0], cost_indices.shape[0]

    # Output is an INTEGER index matrix, shape (N, K)
    index_matrix = np.empty((N, K), dtype=np.int64)

    for i in range(N):
        for j in range(K):
            if j < Y.shape[1]:
                y_val = Y[i, j]
            else:
                y_val = 1.0
                for m in mixture_cols:
                    y_val -= Y[i, m]

            found = False
            for k in range(n_levels[j]):
                # Find the FIRST match within tolerance
                if np.abs(y_val - cost_indices[j, k]) < 1e-9:
                    index_matrix[i, j] = k
                    found = True
                    break  # Found it, move to next j

            if not found:
                index_matrix[i, j] = -1

    return index_matrix


@numba.njit
def _compute_single_run(index_matrix, base_cost, cost_matrix, cost_agg_mode, non_zero_costs):
    """
    The cost per resource of every run for the components of one category that depend
    on the run alone (startup, execution or shutdown). Per component the base cost, plus
    the sum (mode 1) or the largest (mode 2) of the costs of the factors with non-zero costs.
    Shapes: base_cost and cost_agg_mode (R, S), cost_matrix (R, S, K, L),
    non_zero_costs (R, S, K), -1 terminated.
    """
    N = index_matrix.shape[0]
    R, S = base_cost.shape
    res_final = np.empty((R, N), dtype=np.float64)

    for run in range(N):
        for rsc in range(R):
            sum_over_cst = 0.0
            for cst in range(S):
                mode = cost_agg_mode[rsc, cst]

                if mode == 1:  # SUM
                    tmp = 0.0
                    for fct in non_zero_costs[rsc, cst]:
                        if fct == -1:
                            break
                        tmp += cost_matrix[rsc, cst, fct, index_matrix[run, fct]]
                    sum_over_cst += base_cost[rsc, cst] + tmp

                elif mode == 2:  # MAX
                    tmp_max = 0.0
                    for fct in non_zero_costs[rsc, cst]:
                        if fct == -1:
                            break
                        val = cost_matrix[rsc, cst, fct, index_matrix[run, fct]]
                        if val > tmp_max:
                            tmp_max = val
                    sum_over_cst += base_cost[rsc, cst] + tmp_max

                else:
                    sum_over_cst += base_cost[rsc, cst]

            res_final[rsc, run] = sum_over_cst

    return res_final


@numba.njit
def _compute_change_run(index_matrix, base_cost, cost_matrix, cost_agg_mode, non_zero_costs):
    """
    The transition cost per resource of every run, from the previous run's levels to
    its own. As :py:func:`_compute_single_run`, with cost_matrix (R, S, K, L, L).
    The first run has no previous run and costs nothing.
    """
    N = index_matrix.shape[0]
    R, S = base_cost.shape
    res_final = np.zeros((R, N), dtype=np.float64)

    # Start at run=1, as run=0 has no previous run
    for run in range(1, N):
        for rsc in range(R):
            sum_over_cst = 0.0
            for cst in range(S):
                mode = cost_agg_mode[rsc, cst]

                if mode == 1:  # SUM
                    tmp = 0.0
                    for fct in non_zero_costs[rsc, cst]:
                        if fct == -1:
                            break
                        tmp += cost_matrix[rsc, cst, fct, index_matrix[run - 1, fct], index_matrix[run, fct]]
                    sum_over_cst += base_cost[rsc, cst] + tmp

                elif mode == 2:  # MAX
                    tmp_max = 0.0
                    for fct in non_zero_costs[rsc, cst]:
                        if fct == -1:
                            break
                        val = cost_matrix[rsc, cst, fct, index_matrix[run - 1, fct], index_matrix[run, fct]]
                        if val > tmp_max:
                            tmp_max = val
                    sum_over_cst += base_cost[rsc, cst] + tmp_max

                else:
                    sum_over_cst += base_cost[rsc, cst]

            res_final[rsc, run] = sum_over_cst

    return res_final


@numba.njit
def _cost(Y, columns, startup, transition, execution, shutdown, budget, prior):
    """
    Cost the decoded design: the cost of every run per category, then the walk over
    the partitions of the budget for all resources together.

    The arguments other than Y are tuples: `columns` (mixture_cols, cost_indices, n_levels,
    used), each category (base_cost, cost_matrix, cost_agg_mode, non_zero_costs), `budget`
    (budgets, min_shutdown, tuple_of, tuple_budgets) and `prior` (start_run, start_partition,
    left, prior_charged, prior_partitions): where the walk starts after the prior.

    Returns the costs (one tuple per budget), what every run is charged per resource and
    category, the partition of every run, what is left at the end of every partition, and
    the first run and column whose value is not one of its levels (-1, -1 if none).

    The categories are numbered in the order of `CATEGORIES`: 0 startup (charged to the first
    run of a partition), 1 transition (every later run), 2 execution (every run) and
    3 shutdown (the last run of a partition).
    """
    mixture_cols, cost_indices, n_levels, used = columns
    budgets, min_shutdown, tuple_of, tuple_budgets = budget
    start_run, start_partition, left, prior_charged, prior_partitions = prior
    n_resources, n_partitions = budgets.shape
    N = Y.shape[0]

    # Initialize storage matrix of costs: the prior's are fixed
    charged = np.zeros((n_resources, 4, N))
    partitions = np.zeros(N, dtype=np.int64)
    charged[:, :, :start_run] = prior_charged
    partitions[:start_run] = prior_partitions
    left_after = np.full((n_resources, n_partitions), np.nan)
    left = left.copy()
    available = np.empty(n_resources)
    total = np.empty(n_resources)
    bad_run, bad_col = -1, -1

    if N > start_run:
        Ynew = Y[start_run:]

        # A factor with costs only takes its levels (the caller raises an error; until then, any level)
        index_matrix = _create_index_matrix(Ynew, mixture_cols, cost_indices, n_levels)
        for i in range(index_matrix.shape[0]):
            for j in range(index_matrix.shape[1]):
                if index_matrix[i, j] == -1:
                    if used[j] and bad_run == -1:
                        bad_run, bad_col = start_run + i, j
                    index_matrix[i, j] = 0

        start_cost = _compute_single_run(index_matrix, *startup)
        trans_cost = _compute_change_run(index_matrix, *transition)
        exec_cost = _compute_single_run(index_matrix, *execution)
        end_cost = _compute_single_run(index_matrix, *shutdown)

        start = 0
        # Loop over partitions
        for partition in range(start_partition, n_partitions):
            if start >= len(Ynew):
                break

            # The budget of this partition: its own, or what was left of the previous one
            for rsc in range(n_resources):
                available[rsc] = left[rsc] if np.isnan(budgets[rsc, partition]) else budgets[rsc, partition]

            if partition != n_partitions - 1:
                # Find the latest run on which the partition can end: the costs so far plus
                # that run's shutdown cost fit the budget of every resource
                end = start - 1
                total[:] = 0.0
                for run in range(start, len(Ynew)):
                    fits, stop = True, False
                    for rsc in range(n_resources):
                        total[rsc] += (start_cost if run == start else trans_cost)[rsc, run] + exec_cost[rsc, run]
                        if total[rsc] + end_cost[rsc, run] > available[rsc]:
                            fits = False
                        # Costs are never negative: once even the cheapest shutdown does not fit, no later run can
                        if total[rsc] + min_shutdown[rsc] > available[rsc]:
                            stop = True
                    if fits:
                        end = run
                    if stop:
                        break

            else:
                # The last partition takes all remaining runs
                end = len(Ynew) - 1

            # Assign the costs: startup on the first run, transitions on the others, shutdown on the last
            for run in range(start, end + 1):
                i = start_run + run
                partitions[i] = partition
                if run == start:
                    charged[:, 0, i] = start_cost[:, run]
                else:
                    charged[:, 1, i] = trans_cost[:, run]
                charged[:, 2, i] = exec_cost[:, run]
                if run == end:
                    charged[:, 3, i] = end_cost[:, run]
                for rsc in range(n_resources):
                    available[rsc] -= charged[rsc, 0, i] + charged[rsc, 1, i] + charged[rsc, 2, i] + charged[rsc, 3, i]

            # What is left, for a partition that carries over this budget
            left[:] = available
            left_after[:, partition] = available
            start = end + 1

    # Returns final calculated cost, max cost and listing of runs: one per budget given
    cc = np.zeros((tuple_budgets.size, N))
    for i in range(N):
        for rsc in range(n_resources):
            cc[tuple_of[rsc, partitions[i]], i] = (
                charged[rsc, 0, i] + charged[rsc, 1, i] + charged[rsc, 2, i] + charged[rsc, 3, i]
            )
    runs = np.arange(N)
    costs = [(cc[i], tuple_budgets[i], runs) for i in range(tuple_budgets.size)]

    return costs, charged, partitions, left_after, bad_run, bad_col


class _LastCall:
    """The design and results of the most recent evaluation of a cost function. Never sent to another process."""

    def __init__(self) -> None:
        self.Y: np.ndarray | None = None
        self.results: tuple = ()

    def __reduce__(self):
        return (_LastCall, ())


def _category_arrays(bc: BudgetConstraints, category: int) -> tuple:
    """
    The arrays of the components of one category, per resource, padded to the largest
    number of components of that category in a resource: (base_cost, cost_matrix,
    cost_agg_mode, non_zero_costs). Padding components cost nothing.
    """
    n_resources = bc.budgets.shape[0]
    is_category = bc.component_categories == category
    per_resource = [np.flatnonzero(is_category & (bc.component_resources == r)) for r in range(n_resources)]
    n_components = max(len(c) for c in per_resource)
    tables = bc.transition_costs if category == CATEGORIES.index("transition") else bc.level_costs

    base_cost = np.zeros((n_resources, n_components))
    cost_matrix = np.zeros((n_resources, n_components, *tables.shape[1:]))
    cost_agg_mode = np.zeros((n_resources, n_components), dtype=np.int64)
    non_zero_costs = np.full((n_resources, n_components, tables.shape[1]), -1, dtype=np.int64)
    for r, components in enumerate(per_resource):
        base_cost[r, : len(components)] = bc.base_costs[components]
        cost_matrix[r, : len(components)] = tables[components]
        cost_agg_mode[r, : len(components)] = bc.component_aggregations[components]
        non_zero_costs[r, : len(components)] = bc.non_zero_costs[components]
    return base_cost, cost_matrix, cost_agg_mode, non_zero_costs


class BudgetCost:
    """
    The cost function of the cost function framework, created by
    :py:func:`budget_cost <pyoptex.doe.cost_optimal.budget.budget_cost>`.
    An object rather than a function, so that it keeps its costmap and its
    constraints when it is sent to another process.

    Parameters
    ----------
    Y : np.array(2d)
        The design, encoded and normalized, starting with the prior.
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.

    Returns
    -------
    costs : list(tuple(np.array(1d), float, np.array(1d)))
        Per budget, resource by resource: the cost of every run, the budget
        and the indices of all runs.

    Attributes
    ----------
    budget_constraints : :py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.budget.BudgetConstraints>`
        The constraints the cost function was created from.
    """

    def __init__(self, budget_constraints: BudgetConstraints) -> None:
        bc = budget_constraints
        self.__name__ = "budget_cost"
        self.budget_constraints = bc
        n_resources = bc.budgets.shape[0]

        # pyoptex's decorator decodes the design before the kernels see it. Without categorical factors
        # there is nothing to decode, and the decorator would have no layer to put its note on
        if any(f.is_categorical for f in bc.factors):
            self._fn = cost_fn(
                self._decoded_cost, denormalize=False, decoded=True, contains_params=True, dataframe=False
            )
        else:
            self._fn = self._decoded_cost

        # The columns: the factors and the implied mixture component, and whether a component uses them
        self._columns = [str(f.name) for f in bc.factors] + ([str(bc.mixture_rest.name)] if bc.mixture_rest else [])
        used = np.zeros(len(self._columns), dtype=np.bool_)
        used[bc.non_zero_costs[bc.non_zero_costs >= 0]] = True
        mixture_cols = np.array([i for i, f in enumerate(bc.factors) if f.is_mixture], dtype=np.int64)
        self._column_args = (mixture_cols, bc.cost_indices, bc.n_levels, used)

        # Per category, the arrays of its components
        self._category_args = tuple(_category_arrays(bc, c) for c in range(len(CATEGORIES)))

        # The cheapest shutdown of each resource, and per resource the tuple of each partition:
        # partitions that share a carried-over budget share a tuple
        is_shutdown = bc.component_categories == CATEGORIES.index("shutdown")
        min_shutdown = np.array(
            [np.sum(bc.component_min_costs[is_shutdown & (bc.component_resources == r)]) for r in range(n_resources)]
        )
        own = ~np.isnan(bc.budgets)
        tuple_of = (np.cumsum(own.ravel()) - 1).reshape(own.shape).astype(np.int64)
        self._budget_args = (bc.budgets, min_shutdown, tuple_of, bc.budgets[own])

        # To decode a design for the costmap, as pyoptex's decorator does
        self._effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in bc.factors], dtype=np.int64)
        self._coords = [f.coords_ for f in bc.factors]

        # Where the walk starts after the prior, the same for every design: set on the first call, from
        # the prior in the parameters. Until then, the whole design is new runs
        self._last = _LastCall()
        self._prior_set = False
        self._nprior = 0
        self._prior_args: tuple = (
            0,
            0,
            np.zeros(n_resources),
            np.zeros((n_resources, len(CATEGORIES), 0)),
            np.zeros(0, dtype=np.int64),
        )

    def _set_prior(self, prior: np.ndarray) -> None:
        """
        Walk the prior, encoded as in the parameters, and keep where the new runs start.
        """
        bc = self.budget_constraints
        n_resources, n_partitions = bc.budgets.shape
        if len(prior) > 0:
            Yprior = decode_design(prior, self._effect_types, coords=self._coords)
            self._nprior = len(Yprior)
            _, charged, partitions, left_after = self._evaluate(Yprior)
            last = int(partitions[-1])

            if last < n_partitions - 1:
                # Every partition of the prior is closed: its costs are final, and the new runs
                # start in the next partition
                start_run = self._nprior
                start_partition = last + 1
                left = left_after[:, last]
            else:
                # The last partition takes all remaining runs: walk it again with the new runs
                start_run = int(np.flatnonzero(partitions == last)[0])
                start_partition = last
                left = left_after[:, last - 1] if last > 0 else np.zeros(n_resources)
                # With a single partition that is the rule, not a likely mistake
                if n_partitions > 1:
                    budget_left = ", ".join(
                        f"{name} {b:g}" for name, b in zip(bc.resource_names, left_after[:, last], strict=True)
                    )
                    warnings.warn(
                        f"The prior reaches the last partition of the budget, so the new runs all go to that "
                        f"partition, which has left: {budget_left}",
                        stacklevel=2,
                    )

            self._prior_args = (
                start_run,
                start_partition,
                np.ascontiguousarray(left),
                np.ascontiguousarray(charged[:, :, :start_run]),
                np.ascontiguousarray(partitions[:start_run]),
            )
            self._last = _LastCall()  # The prior alone was evaluated without the state above
        self._prior_set = True

    def _evaluate(self, Y: np.ndarray) -> tuple:
        """
        The costs of the decoded design, what every run is charged per category, the partition
        of every run, and what is left at the end of every partition. The most recent result is
        kept, so that the costmap of a design that was just costed costs nothing.
        """
        # A copy in C order: numba would compile again for another layout, and the copy keeps the cache
        # independent of the caller's array, which CODEX changes in place
        Y = np.array(Y, dtype=np.float64, order="C")
        last = self._last
        if last.Y is not None and last.Y.shape == Y.shape and np.array_equal(last.Y, Y):
            return last.results
        if len(Y) < self._nprior:
            raise ValueError(f"The design must start with the {self._nprior} runs of the prior, but has {len(Y)} runs")

        startup, transition, execution, shutdown = self._category_args
        costs, charged, partitions, left_after, bad_run, bad_col = _cost(
            Y, self._column_args, startup, transition, execution, shutdown, self._budget_args, self._prior_args
        )

        # A factor with costs only takes its levels
        if bad_run >= 0:
            bc = self.budget_constraints
            if bad_col < Y.shape[1]:
                value = bc.factors[bad_col].denormalize(Y[bad_run, bad_col])
            else:
                value = 1 - Y[bad_run, self._column_args[0]].sum()
            raise ValueError(
                f"Run {bad_run}{' (of the prior)' if bad_run < self._nprior else ''} has the value "
                f"{value:g} for {self._columns[bad_col]!r}, which is not one of its levels: a factor with costs "
                f"only takes its levels; give it one of them, or add that value as a level with its costs"
            )

        last.Y, last.results = Y, (costs, charged, partitions, left_after)
        return last.results

    def __call__(self, Y: np.ndarray, params) -> list[tuple[np.ndarray, float, np.ndarray]]:
        costs: list[tuple[np.ndarray, float, np.ndarray]] = self._fn(Y, params)
        return costs

    def _decoded_cost(self, Y: np.ndarray, params) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """
        The costs of the decoded design.

        Parameters
        ----------
        Y : np.array(2d)
            The design, decoded and normalized, starting with the prior.
        params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
            The simulation parameters. The prior is taken from them on the first call.

        Returns
        -------
        costs : list(tuple(np.array(1d), float, np.array(1d)))
            Per budget, resource by resource: the cost of every run, the budget
            and the indices of all runs.
        """
        if not self._prior_set:
            self._set_prior(params.prior)
        return list(self._evaluate(Y)[0])

    def costmap(self, Y: np.ndarray) -> Costmap:
        """
        The costmap of a design: the partition of every run, and what it is
        charged per resource and category.

        Parameters
        ----------
        Y : np.array(2d)
            The design, encoded and normalized as pyoptex holds it,
            starting with the prior.

        Returns
        -------
        costmap : :py:class:`Costmap <pyoptex.doe.cost_optimal.costmap.Costmap>`
            The costmap.
        """
        # The decoded design, as the cost function receives it
        Y = decode_design(Y, self._effect_types, coords=self._coords)
        _, charged, partitions, _ = self._evaluate(Y)
        return Costmap(partitions.copy(), charged.copy(), self.budget_constraints.resource_names)


def budget_cost(budget_constraints: BudgetConstraints) -> BudgetCost:
    """
    Create the cost function of the cost function framework from a description
    of resources, budgets and cost components.

    The budget of every resource can be split into partitions (days, batches of
    material) that are walked in run order. Each partition starts with the
    startup cost of its first run; every later run in it costs its transition
    from the previous run; every run costs its execution; and the partition ends
    on the latest run for which the costs so far plus that run's shutdown cost
    fit the budget of every resource. The last partition takes all remaining
    runs, so a design that does not fit is over its budget there.

    Unlike the native cost functions, this function does not take the factors:
    they are part of the budget constraints.

    Parameters
    ----------
    budget_constraints : :py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.budget.BudgetConstraints>`
        The resources, budgets and cost components.

    Returns
    -------
    cost_fn : :py:class:`BudgetCost <pyoptex.doe.cost_optimal.budget.cost.BudgetCost>`
        The cost function, func(Y, params). It returns one tuple per budget given,
        resource by resource: one per partition with a budget of its own, and one
        for all partitions that share a carried-over budget. It also has a method
        `costmap(Y)`, and the attribute `budget_constraints`.
    """
    return BudgetCost(budget_constraints)
