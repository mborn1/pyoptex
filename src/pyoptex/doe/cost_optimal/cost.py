"""
Module containing all the cost functions of the cost optimal designs
"""

import re
import warnings
from collections.abc import Callable, Sequence
from functools import partial, wraps

import numba
import numpy as np
import pandas as pd

from ...utils.design import decode_design
from .costmap import Costmap
from .partition.resources import (  # noqa: F401 (BudgetConstraints, CostComponent and Resource are re-exported)
    CATEGORIES,
    BudgetConstraints,
    CostComponent,
    Resource,
)
from .partition.walk import _category_arrays, _cost
from .utils import Factor


def _fn_no_params(f, Y, params):
    return f(Y)


def _fn_decoded(f, Y, params):
    Y = decode_design(Y, params.effect_types, coords=params.coords)
    return f(Y, params)


def _fn_as_dataframe(f, Y, params):
    Y = pd.DataFrame(Y, columns=[str(factor.name) for factor in params.factors])
    return f(Y, params)


def _fn_denormalized(f, Y, params):
    for factor in params.factors:
        Y[str(factor.name)] = factor.denormalize(Y[str(factor.name)])
    return f(Y, params)


def __cost_fn(f, denormalize=True, decoded=True, contains_params=False, dataframe=None):
    """
    Cost function decorator code.

    Parameters
    ----------
    f : func(Y, params) or func(Y)
        The cost function to be wrapped.
    denormalize : bool
        Whether to denormalize (and decode) the data before passing it to `f`.
    decoded : bool
        Whether to only decode, but not denormalize the data before passing it to `f`.
    contains_params : bool
        Whether the cost function requires the CODEX
        :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`.
        This prevents numba compilation.
    dataframe : bool or None, default None
        Whether to convert the design to a pandas DataFrame before passing it to `f`.
        If None, this defaults to True when `denormalize=True` or `decoded=True`
        and False otherwise. Ignored when denormalize=True: denormalized inputs
        are always passed as a DataFrame.

    Returns
    -------
    fn : func(Y, params)
        The decorated function
    """
    # Denormalized inputs are always a DataFrame
    if denormalize and dataframe is False:
        dataframe = True

    if dataframe is None:
        dataframe = denormalize or decoded

    # Encoded categoricals span several columns, so column names cannot be assigned
    if dataframe and not (denormalize or decoded):
        raise ValueError(
            "dataframe=True requires decoded=True or denormalize=True: "
            "encoded designs have no one-column-per-factor layout."
        )

    # Check if parameters are required (prevents direct use of numba.njit compilation)
    if not contains_params:
        f = wraps(f)(partial(_fn_no_params, f))

    # The last wrapper added runs first: decode, then DataFrame, then denormalize
    if denormalize:
        f = wraps(f)(partial(_fn_denormalized, f))

    if dataframe:
        f = wraps(f)(partial(_fn_as_dataframe, f))

    if denormalize or decoded:
        f = wraps(f)(partial(_fn_decoded, f))

    # Always a new wrapper, so the note never goes into the caller's own function or method
    if contains_params and not (denormalize or decoded or dataframe):
        f = wraps(f)(partial(f))

    if denormalize:
        NOTE = "This cost function works on denormalized inputs"

    elif decoded:
        NOTE = "This cost function works on decoded categorical inputs"

    else:
        NOTE = "This cost function works on normalized (encoded) inputs"

    # The note goes before the Parameters header, in its indent (Python 3.13 strips docstring indentation)
    match = re.search(r"^([ \t]*)Parameters\n[ \t]*-{3,}", f.__doc__, re.MULTILINE) if f.__doc__ else None
    if match is not None:
        indent = match.group(1)
        note = f"{indent}.. note::\n{indent}    {NOTE}\n\n"
        f.__doc__ = f.__doc__[: match.start()] + note + f.__doc__[match.start() :]

    return f


def cost_fn(*args, **kwargs):
    """
    Parameters
    ----------
    f : func(Y, params) or func(Y)
        The cost function to be wrapped.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        A list of factors for the design.
    denormalize : bool
        Whether to denormalize (and decode) the data before passing it to `f`.
    decoded : bool
        Whether to only decode, but not denormalize the data before passing it to `f`.
    contains_params : bool
        Whether the cost function requires the
        :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`.
        This prevents numba compilation.
    dataframe : bool or None, default None
        Whether to convert the design to a pandas DataFrame before passing it to `f`.
        If None, this defaults to True when `denormalize=True` or `decoded=True`
        and False otherwise. Ignored when denormalize=True: denormalized inputs
        are always passed as a DataFrame.

    Returns
    -------
    fn : func(Y, params)
        The decorated function
    """
    if len(args) > 0 and callable(args[0]):
        return __cost_fn(args[0], *args[1:], **kwargs)
    else:

        def wrapper(f):
            return __cost_fn(f, *args, **kwargs)

        return wrapper


############################################################


def _combined(Y, params, costs):
    return [c for cf in costs for c in cf(Y, params)]


def combine_costs(costs):
    """
    Combine multiple cost functions together.

    Parameters
    ----------
    costs : iterable(func)
        An iterable of cost functions to concatenate

    Returns
    -------
    cost_fn : func(Y, params)
        The combined cost function for the simulation algorithm.
    """
    # A module-level function with a partial (not a closure) can be sent to worker processes
    costs = tuple(costs)
    _cost = wraps(_combined)(partial(_combined, costs=costs))

    # pylint: disable=line-too-long
    _cost.__doc__ = "This is a combined cost function of:\n* " + "\n* ".join(cf.__name__ for cf in costs)

    return _cost


def discount_cost(costs, factors, max_cost, base_cost=1):
    """
    Create a transition cost function according to the formula C = max(c1, c2, ..., base).
    This means the total transition cost is determined by the most-hard-to-change factor.

    Parameters
    ----------
    costs : dict(str, float)
        A dictionary mapping the factor name to the transition cost.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    base_cost : float
        The base cost when no factors are changed, i.e., when a run
        is repeated.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # Expand the costs to categorically encoded
    costs = np.array(
        [
            c
            for f in factors
            for c in ([costs[str(f.name)]] if f.is_continuous else [costs[str(f.name)]] * (len(f.levels) - 1))
        ]
    )

    # Define the transition costs
    @numba.njit
    def _cost(Y):
        """Internal cost function according to
        :py:function:`discount_cost <pyoptex.doe.cost_optimal.cost.discount_cost>`"""
        # Initialize costs
        cc = np.zeros(len(Y))
        cc[0] = base_cost

        # Loop for each cost
        for i in range(1, len(Y)):
            # Extract runs
            old_run = Y[i - 1]
            new_run = Y[i]

            # Detect change in runs
            c = 0
            for j in range(old_run.size):
                if old_run[j] != new_run[j] and costs[j] > c:
                    c = costs[j]

            # Set base cost
            c = max(c, base_cost)

            # Set the cost
            cc[i] = c

        return [(cc, max_cost, np.arange(len(Y)))]

    return cost_fn(_cost, denormalize=False, decoded=False, contains_params=False)


def parallel_worker_cost(transition_costs, factors, max_cost, execution_cost=1):
    """
    Create a transition cost function for a problem where
    multiple workers can work on the transition between
    two consecutive runs in parallel. The total transition
    cost is determined by the most-hard-to-change factor.

    Parameters
    ----------
    transition_costs : dict(str, float)
        A dictionary mapping the factor name to the transition cost.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        the execution cost of a run.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    return discount_cost(
        {k: v + execution_cost for k, v in transition_costs.items()}, factors, max_cost, execution_cost
    )


def additive_cost(costs, factors, max_cost, base_cost=1):
    """
    Create a transition cost function according to the formula C = c1 + c2 + ... + base.
    This means that every factor is independently, and sequentially changed.

    Parameters
    ----------
    costs : dict(str, float)
        A dictionary mapping the factor name to the transition cost.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    base_cost : float
        The base cost when no factors are changed, i.e., when a run
        is repeated.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # Compute the column starts
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors])
    colstart = np.concatenate(([0], np.cumsum(np.where(effect_types == 1, 1, effect_types - 1))))
    costs = np.array([costs[str(f.name)] for f in factors])

    # Define the transition costs
    @numba.njit
    def _cost(Y):
        # Initialize the costs
        cc = np.zeros(len(Y))
        cc[0] = base_cost

        for i in range(1, len(Y)):
            # Base cost of a run
            tc = base_cost

            # Define the old / new run for transition
            old_run = Y[i - 1]
            new_run = Y[i]

            # Additive costs
            for j in range(colstart.size - 1):
                if np.any(old_run[colstart[j] : colstart[j + 1]] != new_run[colstart[j] : colstart[j + 1]]):
                    tc += costs[j]

            cc[i] = tc

        # Return the costs
        return [(cc, max_cost, np.arange(len(Y)))]

    return cost_fn(_cost, denormalize=False, decoded=False, contains_params=False)


def single_worker_cost(transition_costs, factors, max_cost, execution_cost=1):
    """
    Create a transition cost function for a problem where
    only a single worker can work on the transition between
    two consecutive runs. The total transition
    cost is determined by the sum of all transition costs.

    Parameters
    ----------
    transition_costs : dict(str, float)
        A dictionary mapping the factor name to the transition cost.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        the execution cost of a run.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    return additive_cost(
        {k: v + execution_cost for k, v in transition_costs.items()}, factors, max_cost, execution_cost
    )


def scaled_parallel_worker_cost(transition_costs, factors, max_cost, execution_cost=1):
    """
    Create a transition cost function for a problem where
    multiple workers can work on the transition between
    two consecutive runs in parallel. The total transition
    cost is determined by the most-hard-to-change factor.
    The transition cost is determined by scaling the
    transition cost between start and stop with a base cost.
    See the parameters for more information.

    Parameters
    ----------
    transition_costs : dict(str, tuple(float, float, float, float) or float)
        A dictionary mapping the factor name to the transition cost.
        The cost is a tuple with as first element the base cost of any
        positive transition (-1 to +1), as second element the base cost
        of any negative transition (+1 to -1), as third element the
        additional cost to positively scale between min (-1) and max (+1),
        and as third element the additional cost to negatively scale between
        max (+1) and min (-1).
        Categorical factors should have only a float indicating the base cost
        of any transition.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        the execution cost of a run.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # Validate the categorical factors
    assert all(isinstance(transition_costs[str(f.name)], (int, float)) for f in factors if f.is_categorical), (
        "Categorical factors must only have a single float or integer representing the base transition cost of any transition"
    )
    # Validate continuous factors
    assert all(len(transition_costs[str(f.name)]) == 4 for f in factors if f.is_continuous), (
        "Continuous variables must specify (base positive, base negative, scaling positive, scaling negative)"
    )

    # Restructure transition costs
    transition_costs = {
        str(f.name): (
            transition_costs[str(f.name)]
            if f.is_continuous
            else (transition_costs[str(f.name)], transition_costs[str(f.name)], 0, 0)
        )
        for f in factors
    }

    # Compute the column starts
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors])
    colstart = np.concatenate(([0], np.cumsum(np.where(effect_types == 1, 1, effect_types - 1))))
    is_continuous = np.array([f.is_continuous for f in factors])

    # Expand the costs to arrays
    base_costs = np.array([[transition_costs[str(f.name)][0], transition_costs[str(f.name)][1]] for f in factors])
    scale_costs = np.array(
        [[transition_costs[str(f.name)][2] / 2, transition_costs[str(f.name)][3] / 2] for f in factors]
    )

    # Define the transition costs
    @numba.njit
    def _cost(Y):
        # Initialize the costs
        cc = np.zeros(len(Y))
        cc[0] = execution_cost

        for i in range(1, len(Y)):
            # Define the old / new run for transition
            old_run = Y[i - 1]
            new_run = Y[i]

            # Additive costs
            cc_ = np.zeros(colstart.size - 1)
            for j in range(colstart.size - 1):
                # Check for a transition
                if np.any(old_run[colstart[j] : colstart[j + 1]] != new_run[colstart[j] : colstart[j + 1]]):
                    # Check if continuous or categorical factor
                    if is_continuous[j]:
                        diff = new_run[colstart[j]] - old_run[colstart[j]]
                        if diff > 0:
                            # Positive transition
                            cc_[j] = base_costs[j][0] + scale_costs[j][0] * diff
                        else:
                            # Negative transition
                            cc_[j] = base_costs[j][1] - scale_costs[j][1] * diff
                    else:
                        # Categorical base cost
                        cc_[j] = base_costs[j][0]

            # Take the maximum as most-hard-to-change
            cc[i] = np.max(cc_) + execution_cost

        # Return the costs
        return [(cc, max_cost, np.arange(len(Y)))]

    return cost_fn(_cost, denormalize=False, decoded=False, contains_params=False)


def scaled_single_worker_cost(transition_costs, factors, max_cost, execution_cost=1):
    """
    Create a transition cost function for a problem where
    only a single worker can work on the transition between
    two consecutive runs. The total transition
    cost is determined by the sum of all transition costs.
    The transition cost is determined by scaling the
    transition cost between start and stop with a base cost.
    See the parameters for more information.

    Parameters
    ----------
    transition_costs : dict(str, tuple(float, float, float, float) or float)
        A dictionary mapping the factor name to the transition cost.
        The cost is a tuple with as first element the base cost of any
        positive transition (-1 to +1), as second element the base cost
        of any negative transition (+1 to -1), as third element the
        additional cost to positively scale between min (-1) and max (+1),
        and as third element the additional cost to negatively scale between
        max (+1) and min (-1).
        Categorical factors should have only a float indicating the base cost
        of any transition.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        the execution cost of a run.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # Validate the categorical factors
    assert all(isinstance(transition_costs[str(f.name)], (int, float)) for f in factors if f.is_categorical), (
        "Categorical factors must only have a single float or integer representing the base transition cost of any transition"
    )
    # Validate continuous factors
    assert all(len(transition_costs[str(f.name)]) == 4 for f in factors if f.is_continuous), (
        "Continuous variables must specify (base positive, base negative, scaling positive, scaling negative)"
    )

    # Restructure transition costs
    transition_costs = {
        str(f.name): (
            transition_costs[str(f.name)]
            if f.is_continuous
            else (transition_costs[str(f.name)], transition_costs[str(f.name)], 0, 0)
        )
        for f in factors
    }

    # Compute the column starts
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors])
    colstart = np.concatenate(([0], np.cumsum(np.where(effect_types == 1, 1, effect_types - 1))))
    is_continuous = np.array([f.is_continuous for f in factors])

    # Expand the costs to arrays
    base_costs = np.array([[transition_costs[str(f.name)][0], transition_costs[str(f.name)][1]] for f in factors])
    scale_costs = np.array(
        [[transition_costs[str(f.name)][2] / 2, transition_costs[str(f.name)][3] / 2] for f in factors]
    )

    # Define the transition costs
    @numba.njit
    def _cost(Y):
        # Initialize the costs
        cc = np.zeros(len(Y))
        cc[0] = execution_cost

        for i in range(1, len(Y)):
            # Define the old / new run for transition
            old_run = Y[i - 1]
            new_run = Y[i]

            # Additive costs
            cc_ = np.zeros(colstart.size - 1)
            for j in range(colstart.size - 1):
                # Check for a transition
                if np.any(old_run[colstart[j] : colstart[j + 1]] != new_run[colstart[j] : colstart[j + 1]]):
                    # Check if continuous or categorical factor
                    if is_continuous[j]:
                        diff = new_run[colstart[j]] - old_run[colstart[j]]
                        if diff > 0:
                            # Positive transition
                            cc_[j] = base_costs[j][0] + scale_costs[j][0] * diff
                        else:
                            # Negative transition
                            cc_[j] = base_costs[j][1] - scale_costs[j][1] * diff
                    else:
                        # Categorical base cost
                        cc_[j] = base_costs[j][0]

            # Take the maximum as most-hard-to-change
            cc[i] = np.sum(cc_) + execution_cost

        # Return the costs
        return [(cc, max_cost, np.arange(len(Y)))]

    return cost_fn(_cost, denormalize=False, decoded=False, contains_params=False)


def _level_cost(
    transition_costs: dict[str, float | np.ndarray],
    factors: Sequence[Factor],
    max_cost: float,
    execution_cost: float,
    level_costs: dict[str, np.ndarray] | None,
    parallel: bool,
) -> Callable:
    """
    Create a transition cost function from tables with a cost for every
    pair of levels, per factor. The cost of a run is

        C = execution_cost + l1 + l2 + ... + max(t1, t2, ...)   (parallel)
        C = execution_cost + l1 + l2 + ... + t1 + t2 + ...      (single worker)

    with lf the level cost of factor f at its level in this run, and tf
    the table's cost of changing factor f from its level in the previous
    run to its level in this run, or its single cost when its value
    differs from the previous run (zero for the first run).
    Shared by :py:func:`level_parallel_worker_cost <pyoptex.doe.cost_optimal.cost.level_parallel_worker_cost>`
    and :py:func:`level_single_worker_cost <pyoptex.doe.cost_optimal.cost.level_single_worker_cost>`;
    see those for the other parameters.

    Parameters
    ----------
    parallel : bool
        Whether the change between two runs costs the most expensive
        factor change (parallel workers) or the sum of the factor
        changes (a single worker).

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    level_costs = {} if level_costs is None else level_costs
    names = [str(f.name) for f in factors]
    for argument, costs in (("transition_costs", transition_costs), ("level_costs", level_costs)):
        unknown = [name for name in costs if name not in names]
        assert len(unknown) == 0, f"The {argument} contain factors {unknown} that are not among the factors {names}"

    # The levels of each factor: categorical factors by index, continuous factors by their normalized coordinates
    nlevels = np.array([len(f.levels) if f.is_categorical else len(f.coords_) for f in factors], dtype=np.int64)
    is_continuous = np.array([f.is_continuous for f in factors])
    coords = np.zeros((len(factors), int(np.max(nlevels))), dtype=np.float64)

    # Per factor, a single change cost (zero when left out) or the index of its table (-1 without one)
    single_costs = np.zeros(len(factors), dtype=np.float64)
    table_idx = np.full(len(factors), -1, dtype=np.int64)
    tables_list: list[np.ndarray] = []
    for i, (f, name, k) in enumerate(zip(factors, names, nlevels, strict=True)):
        if f.is_continuous:
            coords[i, :k] = np.asarray(f.coords_)[:, 0]
        if name not in transition_costs:
            continue

        # A single number is charged on any change of the factor's value
        if np.ndim(transition_costs[name]) == 0:
            s = float(np.asarray(transition_costs[name]))
            assert np.isfinite(s) and s >= 0, (
                f"The transition costs of factor {name} must be non-negative and finite, but are {s}"
            )
            single_costs[i] = s
            continue

        # The cost of changing from level a (row) to level b (column), without the diagonal
        t = np.array(transition_costs[name], dtype=np.float64)
        assert t.shape == (k, k), (
            f"The transition costs of factor {name} must be a ({k}, {k}) matrix, one row and column per level, "
            f"but have shape {t.shape}"
        )
        np.fill_diagonal(t, 0)
        assert np.all(np.isfinite(t) & (t >= 0)), (
            f"The transition costs of factor {name} must be non-negative and finite, but are {t.tolist()}"
        )
        table_idx[i] = len(tables_list)
        tables_list.append(t)

    # The extra execution cost of a run at each level, per factor the index of its costs (-1 without)
    level_idx = np.full(len(factors), -1, dtype=np.int64)
    level_list: list[np.ndarray] = []
    for i, (name, k) in enumerate(zip(names, nlevels, strict=True)):
        if name in level_costs:
            c = np.array(level_costs[name], dtype=np.float64)
            assert c.shape == (k,), f"The level costs of factor {name} must have one cost per level ({k}), but are {c}"
            assert np.all(np.isfinite(c) & (c >= 0)), (
                f"The level costs of factor {name} must be non-negative and finite, but are {c.tolist()}"
            )
            level_idx[i] = len(level_list)
            level_list.append(c)

    # Stack the tables and level costs, padded to the largest one
    max_table = max((len(t) for t in tables_list), default=1)
    tables = np.zeros((len(tables_list), max_table, max_table), dtype=np.float64)
    for i, t in enumerate(tables_list):
        tables[i, : len(t), : len(t)] = t
    max_level_costs = max((len(c) for c in level_list), default=1)
    run_costs = np.zeros((len(level_list), max_level_costs), dtype=np.float64)
    for i, c in enumerate(level_list):
        run_costs[i, : len(c)] = c

    assert np.isfinite(execution_cost) and execution_cost >= 0, (
        f"The execution cost must be non-negative and finite, but is {execution_cost}"
    )

    @numba.njit
    def _cost(Y):
        # The execution cost and level costs of each run, plus the change from the previous run
        cc = np.full(len(Y), float(execution_cost))
        prev_levels = np.zeros(Y.shape[1], dtype=np.int64)
        for i in range(len(Y)):
            change = 0.0
            for j in range(Y.shape[1]):
                # The level, only where a table or level costs need it:
                # the index of a categorical factor, the nearest level of a continuous one
                level = 0
                if table_idx[j] >= 0 or level_idx[j] >= 0:
                    if is_continuous[j]:
                        distances = np.abs(coords[j, : nlevels[j]] - Y[i, j])
                        level = np.argmin(distances)
                        if distances[level] > 1e-9:
                            raise ValueError(
                                "A factor with a cost table or level costs has a value that is not one of its "
                                "levels (a prior run?): give it one of the factor's levels, or add that value "
                                "as a level with its costs."
                            )
                    else:
                        level = int(Y[i, j])
                if level_idx[j] >= 0:
                    cc[i] += run_costs[level_idx[j], level]

                # The change cost: from the table, or the single cost on any change of the value
                if i > 0:
                    if table_idx[j] >= 0:
                        c = tables[table_idx[j], prev_levels[j], level]
                    elif Y[i - 1, j] != Y[i, j]:
                        c = single_costs[j]
                    else:
                        c = 0.0
                    change = max(change, c) if parallel else change + c
                prev_levels[j] = level
            cc[i] += change

        return [(cc, max_cost, np.arange(len(Y)))]

    fn: Callable = cost_fn(_cost, denormalize=False, decoded=True, contains_params=False, dataframe=False)
    return fn


def level_parallel_worker_cost(
    transition_costs: dict[str, float | np.ndarray],
    factors: Sequence[Factor],
    max_cost: float,
    execution_cost: float = 1,
    level_costs: dict[str, np.ndarray] | None = None,
) -> Callable:
    """
    Create a transition cost function for a problem where
    multiple workers can work on the transition between
    two consecutive runs in parallel. The total transition
    cost is the most expensive of the factors' transition costs.

    Each factor's transition cost is read from a table with a
    cost for every combination of from-level and to-level, for
    costs that follow no formula in the levels, and for
    categorical factors whose changes cost different amounts.
    Optionally, each level also adds its own cost to the
    execution of a run.
    Factors with a table or level costs only take their levels:
    a value in between (such as a prior run) raises an error.
    A table may make a detour through another run cheaper than the
    direct change (for example, a run in between that saves
    cleaning). CODEX's initial design does not yet use such
    detours, so with these tables it can stop on the budget
    although a design within budget exists.
    For a fixed cost per change, see
    :py:func:`parallel_worker_cost <pyoptex.doe.cost_optimal.cost.parallel_worker_cost>`;
    for a cost that grows linearly with the size of the change, see
    :py:func:`scaled_parallel_worker_cost <pyoptex.doe.cost_optimal.cost.scaled_parallel_worker_cost>`.

    Parameters
    ----------
    transition_costs : dict(str, np.array(2d) or float)
        A dictionary mapping the factor name to its transition costs:
        a (k, k) table for a factor with k levels, where element
        (i, j) is the cost of changing from level i to level j, in
        the order of the factor's levels; the diagonal is ignored.
        A float gives the same cost for every change. Factors that
        are left out cost nothing to change.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        The (base) execution cost of a run.
    level_costs : None or dict(str, np.array(1d))
        A dictionary mapping the factor name to the extra execution
        cost of a run at each of its levels, in the order of the
        factor's levels.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    return _level_cost(transition_costs, factors, max_cost, execution_cost, level_costs, parallel=True)


def level_single_worker_cost(
    transition_costs: dict[str, float | np.ndarray],
    factors: Sequence[Factor],
    max_cost: float,
    execution_cost: float = 1,
    level_costs: dict[str, np.ndarray] | None = None,
) -> Callable:
    """
    Create a transition cost function for a problem where
    only a single worker can work on the transition between
    two consecutive runs. The total transition cost is the
    sum of the factors' transition costs.

    Each factor's transition cost is read from a table with a
    cost for every combination of from-level and to-level, for
    costs that follow no formula in the levels, and for
    categorical factors whose changes cost different amounts.
    Optionally, each level also adds its own cost to the
    execution of a run.
    Factors with a table or level costs only take their levels:
    a value in between (such as a prior run) raises an error.
    A table may make a detour through another run cheaper than the
    direct change (for example, a run in between that saves
    cleaning). CODEX's initial design does not yet use such
    detours, so with these tables it can stop on the budget
    although a design within budget exists.
    For a fixed cost per change, see
    :py:func:`single_worker_cost <pyoptex.doe.cost_optimal.cost.single_worker_cost>`;
    for a cost that grows linearly with the size of the change, see
    :py:func:`scaled_single_worker_cost <pyoptex.doe.cost_optimal.cost.scaled_single_worker_cost>`.

    Parameters
    ----------
    transition_costs : dict(str, np.array(2d) or float)
        A dictionary mapping the factor name to its transition costs:
        a (k, k) table for a factor with k levels, where element
        (i, j) is the cost of changing from level i to level j, in
        the order of the factor's levels; the diagonal is ignored.
        A float gives the same cost for every change. Factors that
        are left out cost nothing to change.
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_cost : float
        The budget available for this cost function.
    execution_cost : float
        The (base) execution cost of a run.
    level_costs : None or dict(str, np.array(1d))
        A dictionary mapping the factor name to the extra execution
        cost of a run at each of its levels, in the order of the
        factor's levels.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    return _level_cost(transition_costs, factors, max_cost, execution_cost, level_costs, parallel=False)


def _fixed_runs(Y, max_runs):
    return [(np.ones(len(Y)), max_runs, np.arange(len(Y)))]


def fixed_runs_cost(max_runs):
    """
    Cost function to deal with a fixed maximum number of experiments.
    The maximum cost is supposed to be the number of runs, and this cost function
    simply returns 1 for each run.

    Parameters
    ----------
    max_runs : int
        The maximum number of runs.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # A module-level function with a partial (not a closure) can be sent to worker processes
    _cost_fn = wraps(_fixed_runs)(partial(_fixed_runs, max_runs=max_runs))
    return cost_fn(_cost_fn, denormalize=False, decoded=False, contains_params=False)


def max_changes_cost(factor, factors, max_changes):
    """
    Cost function to deal with a fixed maximum number of changes in a specific factor.
    The maximum cost is supposed to be the number of changes, and this cost function
    simply returns 1 for each change.

    .. note::
        It does not account for the initial setup and final result

    Parameters
    ----------
    factor : str or int
        The name or index of the factor
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors for the design.
    max_changes : int
        The maximum number of changes in the specified factor.

    Returns
    -------
    cost_fn : func(Y, params)
        The cost function.
    """
    # Expand factor for categorical variables
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors])
    colstart = np.concatenate(([0], np.cumsum(np.where(effect_types == 1, 1, effect_types - 1))))

    # Determine the columns of the factor
    if isinstance(factor, str):
        factor = [str(f.name) for f in factors].index(factor)
    cols = slice(colstart[factor], colstart[factor + 1])

    # A module-level function with a partial (not a closure) can be sent to worker processes
    _cost_fn = wraps(_max_changes_cost)(partial(_max_changes_cost, cols=cols, max_changes=max_changes))
    return cost_fn(_cost_fn, denormalize=False, decoded=False, contains_params=False)


def _max_changes_cost(Y, *, cols, max_changes):
    changes = np.zeros(len(Y))
    changes[1:] = np.any(np.diff(Y[:, cols], axis=0), axis=1).astype(int)
    return [(changes, max_changes, np.arange(len(Y)))]


# The cost function framework: any cost problem described as BudgetConstraints (resources, partitioned
# budgets and startup, transition, execution and shutdown components), costed by the walk in partition/


class BudgetCost:
    """
    The cost function of the cost function framework, created by
    :py:func:`budget_cost <pyoptex.doe.cost_optimal.cost.budget_cost>`.
    An object rather than a function, so that it keeps its costmap, its
    constraints and where the walk starts after the prior when it is sent to
    another process.

    On its first call, and again for parameters with other factors, it checks
    that the factors in `params` are those of the constraints. On its first
    call, and again for parameters with another prior, it walks the prior in
    `params.prior` and keeps where the new runs start: in the partition after
    the prior's last one, or in the last partition if the prior reaches it.
    Until then, its costmap treats the whole design as new runs. A design must
    start with the prior, and the returned cost arrays are read-only.

    Parameters
    ----------
    Y : np.array(2d)
        The design, encoded and normalized, starting with the prior.
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters, with the prior.

    Returns
    -------
    costs : list(tuple(np.array(1d), float, np.array(1d)))
        Per budget, resource by resource: the cost of every run, the budget
        and the indices of all runs.

    Attributes
    ----------
    budget_constraints : :py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints>`
        The constraints the cost function was created from.
    """

    def __init__(self, budget_constraints: BudgetConstraints) -> None:
        bc = budget_constraints
        self.__name__ = "budget_cost"
        self.budget_constraints = bc
        n_resources = bc.budgets.shape[0]

        # pyoptex's decorator decodes the design before the walk sees it (only categorical factors need it)
        self._fn = cost_fn(
            self._decoded_cost,
            denormalize=False,
            decoded=any(f.is_categorical for f in bc.factors),
            contains_params=True,
            dataframe=False,
        )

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
        self._tuple_budgets = [float(b) for b in bc.budgets[own]]

        # To decode a design for the costmap, as pyoptex's decorator does
        self._effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in bc.factors], dtype=np.int64)
        self._coords = [f.coords_ for f in bc.factors]

        # Where the walk starts after the prior, the same for every design: set on the first call, from
        # the prior in the parameters (kept to see whether a later call has another one). Until then,
        # the whole design is new runs
        self._last_Y: np.ndarray | None = None
        self._last_results: tuple = ()
        self._prior_source: np.ndarray | None = None
        self._factors_source: list | None = None
        self._set_prior(np.zeros((0, 0)))

    def _set_prior(self, prior: np.ndarray) -> None:
        """
        Walk the prior, encoded as in the parameters, and keep where the new runs start.
        """
        bc = self.budget_constraints
        n_resources, n_partitions = bc.budgets.shape
        self._last_Y = None
        self._nprior = 0
        self._prior_args: tuple = (
            0,
            0,
            np.zeros(n_resources),
            np.zeros((n_resources, len(CATEGORIES), 0)),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, len(bc.factors))),
        )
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
                        f"The prior given to create_parameters reaches the last partition of the budget, so the "
                        f"new runs all go to that partition, which has left: {budget_left}",
                        stacklevel=2,
                    )

            self._prior_args = (
                start_run,
                start_partition,
                np.ascontiguousarray(left),
                np.ascontiguousarray(charged[:, :, :start_run]),
                np.ascontiguousarray(partitions[:start_run]),
                np.ascontiguousarray(Yprior, dtype=np.float64),
            )
            self._last_Y = None  # The prior alone was evaluated without the state above

    def _evaluate(self, Y: np.ndarray) -> tuple:
        """
        The costs of the decoded design, what every run is charged per category, the partition
        of every run, and what is left at the end of every partition. The most recent result is
        kept, so that the costmap of a design that was just costed costs nothing.
        """
        # A copy in C order: numba would compile again for another layout, and the copy keeps the cache
        # independent of the caller's array, which CODEX changes in place
        Y = np.array(Y, dtype=np.float64, order="C")
        if self._last_Y is not None and self._last_Y.shape == Y.shape and np.array_equal(self._last_Y, Y):
            return self._last_results
        if len(Y) < self._nprior:
            raise ValueError(f"The design must start with the {self._nprior} runs of the prior, but has {len(Y)} runs")

        startup, transition, execution, shutdown = self._category_args
        cc, runs, charged, partitions, left_after, bad_run, bad_col, bad_prior = _cost(
            Y, self._column_args, startup, transition, execution, shutdown, self._budget_args, self._prior_args
        )

        # The prior's charges and partitions are kept, so the design must start with it
        if bad_prior >= 0:
            raise ValueError(
                f"Run {bad_prior} of the design differs from run {bad_prior} of the prior: the design must "
                f"start with the prior given to create_parameters"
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

        # One tuple per budget given; kept for the next call, so nobody may change them
        cc.setflags(write=False)
        runs.setflags(write=False)
        costs = [(cc[i], budget, runs) for i, budget in enumerate(self._tuple_budgets)]
        self._last_Y, self._last_results = Y, (costs, charged, partitions, left_after)
        return self._last_results

    def __getstate__(self) -> dict:
        # The cache stays behind: a pickle gives its read-only arrays back writable, so the first call in the other
        # process builds them again. Where the walk starts after the prior is kept
        state = self.__dict__.copy()
        state["_last_Y"], state["_last_results"] = None, ()
        return state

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
            The simulation parameters. Their factors are checked on the first call and
            again when they hold other factors; the prior is taken from them on the first
            call, and again when they hold another prior.

        Returns
        -------
        costs : list(tuple(np.array(1d), float, np.array(1d)))
            Per budget, resource by resource: the cost of every run, the budget
            and the indices of all runs.
        """
        # The factors are checked on the first call and again for other factors; the prior is read on the
        # first call and again for another one. An identity test each, so a call with the same parameters
        # costs nothing extra
        factors, prior = params.factors, params.prior
        if factors is not self._factors_source:
            self._check_factors(factors)
            self._factors_source = factors
        if prior is not self._prior_source:
            source = self._prior_source
            if source is None or source.shape != prior.shape or not np.array_equal(source, prior):
                # A prior that cannot be walked changes nothing
                state = self._nprior, self._prior_args, self._last_Y, self._last_results
                try:
                    self._set_prior(prior)
                except BaseException:
                    self._nprior, self._prior_args, self._last_Y, self._last_results = state
                    raise
            self._prior_source = prior
        return list(self._evaluate(Y)[0])

    def _check_factors(self, factors) -> None:
        """
        The factors given to create_parameters must be those the constraints were built for:
        the same number, in the same order, with the same name, type, range, levels and coordinates
        (everything the costs depend on; not the ratio or grouping). The type is compared by kind,
        as pyoptex reads it: 'cont' and 'continuous' are the same.
        """

        def kind(f):
            return "mixture" if f.is_mixture else "continuous" if f.is_continuous else "categorical"

        ours = self.budget_constraints.factors
        for i, (theirs, mine) in enumerate(zip(factors, ours, strict=False)):
            for field in ("name", "type", "min", "max", "levels", "coords_"):
                if field == "type":
                    a, b = kind(theirs), kind(mine)
                else:
                    a, b = getattr(theirs, field), getattr(mine, field)
                if (a is None) != (b is None) or (a is not None and not np.array_equal(np.asarray(a), np.asarray(b))):
                    raise ValueError(
                        f"The factors given to create_parameters differ from those of the budget constraints: "
                        f"factor {i} ({str(mine.name)!r}) has {field.rstrip('_')} {a!r} in the parameters and "
                        f"{b!r} in the budget constraints"
                    )
        if len(factors) != len(ours):
            i = min(len(factors), len(ours))
            which = (
                f"factor {i} ({str(ours[i].name)!r}) of the budget constraints is not in the parameters"
                if len(factors) < len(ours)
                else f"factor {i} ({str(factors[i].name)!r}) of the parameters is not in the budget constraints"
            )
            raise ValueError(
                f"The factors given to create_parameters differ from those of the budget constraints: {which}"
            )

    def costmap(self, Y: np.ndarray) -> Costmap:
        """
        The costmap of a design: the partition of every run, and what it is
        charged per resource and category.

        Parameters
        ----------
        Y : np.array(2d)
            The design, encoded and normalized as pyoptex holds it,
            starting with the prior. Before the first call of the cost
            function, the whole design counts as new runs. The costs always
            follow the prior in the parameters. The costmap gets no parameters
            and uses the prior of the last call: after using other parameters,
            call the cost function with the design and its own parameters
            first.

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

    A prior is given to
    :py:func:`create_parameters <pyoptex.doe.cost_optimal.codex.create_parameters>`,
    and the cost function takes it from the parameters on its first call. The
    walk places the prior's runs from the budgets, and every partition of the
    prior is closed: the new runs start in the partition after the prior's last
    one, unless that is the last partition, which they continue. A carried-over
    budget continues with what the prior left.

    Unlike the native cost functions, this function does not take the factors:
    they are part of the budget constraints.

    Parameters
    ----------
    budget_constraints : :py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints>`
        The resources, budgets and cost components.

    Returns
    -------
    cost_fn : :py:class:`BudgetCost <pyoptex.doe.cost_optimal.cost.BudgetCost>`
        The cost function, func(Y, params). It returns one tuple per budget given,
        resource by resource: one per partition with a budget of its own, and one
        for all partitions that share a carried-over budget. It also has a method
        `costmap(Y)`, and the attribute `budget_constraints`. Before its first
        call, the costmap treats the whole design as new runs.
    """
    return BudgetCost(budget_constraints)
