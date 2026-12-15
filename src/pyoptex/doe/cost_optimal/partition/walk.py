"""
Module for the walk of the cost function framework, in numba: the level of every run,
its cost per category, and the walk over the partitions of the budget, for
:py:func:`budget_cost <pyoptex.doe.cost_optimal.cost.budget_cost>`.
"""

import numba
import numpy as np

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
    Shapes: base_cost and cost_agg_mode (R, S), cost_matrix (R, S, T, L), non_zero_costs
    (R, S, T): per component its tables, and the factor column of each, -1 after the last.
    """
    N = index_matrix.shape[0]
    R, S = base_cost.shape
    T = non_zero_costs.shape[2]
    res_final = np.empty((R, N), dtype=np.float64)

    for run in range(N):
        for rsc in range(R):
            sum_over_cst = 0.0
            for cst in range(S):
                mode = cost_agg_mode[rsc, cst]

                if mode == 1:  # SUM
                    tmp = 0.0
                    for t in range(T):
                        fct = non_zero_costs[rsc, cst, t]
                        if fct == -1:
                            break
                        tmp += cost_matrix[rsc, cst, t, index_matrix[run, fct]]
                    sum_over_cst += base_cost[rsc, cst] + tmp

                elif mode == 2:  # MAX
                    tmp_max = 0.0
                    for t in range(T):
                        fct = non_zero_costs[rsc, cst, t]
                        if fct == -1:
                            break
                        val = cost_matrix[rsc, cst, t, index_matrix[run, fct]]
                        if val > tmp_max:
                            tmp_max = val
                    sum_over_cst += base_cost[rsc, cst] + tmp_max

                else:
                    sum_over_cst += base_cost[rsc, cst]

            # Never below 0: the sum of a base cost and factor costs that cancel can round below it, and totals that
            # went down would stop the walk early
            res_final[rsc, run] = max(0.0, sum_over_cst)

    return res_final


@numba.njit
def _compute_change_run(index_matrix, base_cost, cost_matrix, cost_agg_mode, non_zero_costs):
    """
    The transition cost per resource of every run, from the previous run's levels to
    its own. As :py:func:`_compute_single_run`, with cost_matrix (R, S, T, L, L).
    The first run has no previous run and costs nothing.
    """
    N = index_matrix.shape[0]
    R, S = base_cost.shape
    T = non_zero_costs.shape[2]
    res_final = np.zeros((R, N), dtype=np.float64)

    # Start at run=1, as run=0 has no previous run
    for run in range(1, N):
        for rsc in range(R):
            sum_over_cst = 0.0
            for cst in range(S):
                mode = cost_agg_mode[rsc, cst]

                if mode == 1:  # SUM
                    tmp = 0.0
                    for t in range(T):
                        fct = non_zero_costs[rsc, cst, t]
                        if fct == -1:
                            break
                        tmp += cost_matrix[rsc, cst, t, index_matrix[run - 1, fct], index_matrix[run, fct]]
                    sum_over_cst += base_cost[rsc, cst] + tmp

                elif mode == 2:  # MAX
                    tmp_max = 0.0
                    for t in range(T):
                        fct = non_zero_costs[rsc, cst, t]
                        if fct == -1:
                            break
                        val = cost_matrix[rsc, cst, t, index_matrix[run - 1, fct], index_matrix[run, fct]]
                        if val > tmp_max:
                            tmp_max = val
                    sum_over_cst += base_cost[rsc, cst] + tmp_max

                else:
                    sum_over_cst += base_cost[rsc, cst]

            # Never below 0: the sum of a base cost and factor costs that cancel can round below it, and totals that
            # went down would stop the walk early
            res_final[rsc, run] = max(0.0, sum_over_cst)

    return res_final


@numba.njit
def _cost(Y, columns, startup, transition, execution, shutdown, budget, prior):
    """
    Cost the decoded design: the cost of every run per category, then the walk over
    the partitions of the budget for all resources together.

    The arguments other than Y are tuples: `columns` (mixture_cols, cost_indices, n_levels,
    used), each category (base_cost, cost_matrix, cost_agg_mode, non_zero_costs), `budget`
    (budgets, tuple_of, tuple_budgets) and `prior` (start_run, start_partition,
    left, prior_charged, prior_partitions, prior_Y): where the walk starts after the prior, the
    charges and partitions of the runs before it, and all decoded runs of the prior.

    Returns the cost of every run per budget given (a row per tuple), the indices of all runs,
    what every run is charged per resource and category, the partition of every run, what is
    left at the end of every partition, the first run and column whose value is not one of its
    levels (-1, -1 if none), and the first run that differs from that run of the prior (-1 if none).

    The categories are numbered in the order of `CATEGORIES`: 0 startup (charged to the first
    run of a partition), 1 transition (every later run), 2 execution (every run) and
    3 shutdown (the last run of a partition).
    """
    mixture_cols, cost_indices, n_levels, used = columns
    budgets, tuple_of, tuple_budgets = budget
    start_run, start_partition, left, prior_charged, prior_partitions, prior_Y = prior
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

    # The design starts with the prior, whose charges and partitions are kept (the caller raises an error):
    # all its runs, also those in the last partition, which is walked again
    bad_prior = -1
    for i in range(min(prior_Y.shape[0], N)):
        for j in range(Y.shape[1]):
            if np.abs(Y[i, j] - prior_Y[i, j]) > 1e-9:
                bad_prior = i
                break
        if bad_prior >= 0:
            break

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

        # The cheapest shutdown from every run on, from the walk's own shutdown costs
        min_end = end_cost.copy()
        for run in range(len(Ynew) - 2, -1, -1):
            for rsc in range(n_resources):
                min_end[rsc, run] = min(end_cost[rsc, run], min_end[rsc, run + 1])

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
                        # Costs are never negative, so the total never goes down: once even the cheapest shutdown
                        # of this run or a later one does not fit, no later run can
                        if total[rsc] + min_end[rsc, run] > available[rsc]:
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

    return cc, runs, charged, partitions, left_after, bad_run, bad_col, bad_prior


def _category_arrays(bc: BudgetConstraints, category: int) -> tuple:
    """
    The arrays of the components of one category, per resource, padded to the largest
    number of components of that category in a resource: (base_cost, cost_matrix,
    cost_agg_mode, non_zero_costs). Padding components cost nothing. The tables of a
    component are by their position in its own list, not by factor column, so the cost
    matrix has as many tables as the component with the most, each as many levels wide as
    the largest table of the category.
    """
    n_resources = bc.budgets.shape[0]
    is_category = bc.component_categories == category
    per_resource = [np.flatnonzero(is_category & (bc.component_resources == r)) for r in range(n_resources)]
    n_components = max(len(c) for c in per_resource)
    n_tables = max((len(bc.component_tables[i]) for i in np.flatnonzero(is_category)), default=0)
    width = max((len(t) for i in np.flatnonzero(is_category) for t in bc.component_tables[i].values()), default=1)
    levels = (width, width) if category == CATEGORIES.index("transition") else (width,)

    base_cost = np.zeros((n_resources, n_components))
    cost_matrix = np.zeros((n_resources, n_components, n_tables, *levels))
    cost_agg_mode = np.zeros((n_resources, n_components), dtype=np.int64)
    non_zero_costs = np.full((n_resources, n_components, n_tables), -1, dtype=np.int64)
    for r, components in enumerate(per_resource):
        base_cost[r, : len(components)] = bc.base_costs[components]
        for c, i in enumerate(components):
            for t, table in enumerate(bc.component_tables[i].values()):
                cost_matrix[r, c, t][tuple(slice(0, n) for n in table.shape)] = table
        cost_agg_mode[r, : len(components)] = bc.component_aggregations[components]
        non_zero_costs[r, : len(components)] = bc.non_zero_costs[components, :n_tables]
    return base_cost, cost_matrix, cost_agg_mode, non_zero_costs
