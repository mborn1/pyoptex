"""
Module for all init functions of the cost optimal designs
"""

import warnings
from functools import partial

import numpy as np
from tqdm import tqdm

from ...utils.design import encode_design
from ..utils.init import MAX_REJECTED_RUNS, full_factorial, init_design_region, init_single_unconstrained


def greedy_cost_minimization(Y, params):
    """
    Greedily minimizes the cost of the design Y.

    Parameters
    ----------
    Y : np.array(2d)
        The design to cost minimize.
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.

    Returns
    -------
    Y : np.array(2d)
        The greedily cost minimized design.
    """
    # Initialization (force prior)
    nprior = len(params.prior)
    Yn = np.zeros_like(Y)
    Yn[:nprior] = params.prior
    chosen = np.zeros(len(Y), dtype=np.bool_)
    chosen[:nprior] = True

    # Iteratively use greedy cost minimization
    for i in range(nprior, len(Y)):
        # Find parameters that are not chosen
        non_chosen = np.where(~chosen)[0]

        # # Initialize all costs
        costs = [None] * non_chosen.size

        # Compute all costs
        for k in range(non_chosen.size):
            Yn[i] = Y[non_chosen[k]]
            costs[k] = params.fn.cost(Yn[: i + 1], params)

        # Compute the total cost of each operation
        costs_Y = np.array([np.sum([np.sum(c) / m * c.size / (i + 1) for c, m, _ in cost]) for cost in costs])
        min_cost_idx = non_chosen[np.argmin(costs_Y)]

        # Chose the index
        Yn[i] = Y[min_cost_idx]
        chosen[min_cost_idx] = True

    return Yn


################################################


def init(params, n=1, complete=False):
    """
    Initialize a design with `n` randomly sampled runs. They must
    be within the constraints. By default (`complete=False`), only the
    factors' levels are sampled; with `complete=True`, the whole region:
    continuous factors anywhere between their min and max, and mixture
    components uniformly over the mixture region.

    Parameters
    ----------
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.
    n : int
        The number of runs to initialize
    complete : bool
        False means use the coordinates and prior specified in params,
        otherwise, no coords or prior are used.
        True samples the whole region: continuous factors anywhere between
        their min and max, and mixture components uniformly over the mixture region.

    Returns
    -------
    run : np.array(2d)
        The resulting design.
    """
    # Initialize
    run = np.zeros((n, params.colstart[-1]), dtype=np.float64)
    invalid = np.ones(n, dtype=np.bool_)

    # Adjust for completeness
    if complete:
        # Must still use the correct categorical encoding
        coords = [None if f.is_continuous else params.coords[i] for i, f in enumerate(params.factors)]
    else:
        nprior = len(params.prior)
        run[:nprior] = params.prior
        invalid[:nprior] = False
        coords = params.coords

    # Loop until all are valid
    sample = partial(init_design_region, factors=params.factors) if complete else init_single_unconstrained
    rejected = 0  # Candidate runs rejected in a row
    while np.any(invalid):
        n_invalid = np.sum(invalid)
        run[invalid] = sample(params.colstart, coords, run[invalid], params.effect_types)
        invalid[invalid] = params.fn.constraints(run[invalid])
        rejected = rejected + n_invalid if np.sum(invalid) == n_invalid else 0
        if rejected >= MAX_REJECTED_RUNS:
            raise ValueError(
                f"No run satisfies the constraints in {MAX_REJECTED_RUNS:,} random runs of the design region: "
                "check the constraints and the factor levels"
            )

    return run


def init_feasible(params, max_tries=3, max_size=None, force_cost_feasible=True):
    """
    Generate a random initial and feasible design. From a random
    permutation of a full factorial design, the runs are dropped one-by-one
    as long as they still provide a feasible design. Finally, the design
    is greedily reordered for minimal cost.

    Parameters
    ----------
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.
    max_tries : int
        The maximum number of random tries. If all random tries fail, a
        final non-randomized design is created. If this also fails, a ValueError is thrown.
    max_size : int
        The maximum number of runs before iteratively removing them.
    force_cost_feasible : bool
        Force a final cost feasibility check.

    Returns
    -------
    Y : np.array(2d)
        The initial design.
    """
    # Initialize the tries for randomization
    tries = -1
    reverse = False

    # Check if prior is estimeable
    Xprior = params.fn.Y2X(params.prior)
    if Xprior.shape[0] != 0 and np.linalg.matrix_rank(Xprior) >= Xprior.shape[1]:
        return params.prior
    nprior = len(Xprior)

    feasible = False
    while not feasible:
        # Add one try
        tries += 1

        # Create a full factorial design
        Y = full_factorial(params.colstart, params.coords)
        n_combinations = len(Y)

        # Permute to randomize
        if tries < max_tries:
            Y = np.random.permutation(Y)

        # Drop impossible combinations
        Y = Y[~params.fn.constraints(Y)]

        # Check that the constraints leave runs
        if len(Y) == 0:
            raise ValueError(
                f"No run satisfies the constraints (checked all {n_combinations} level combinations). "
                "Check the constraints and the factor levels."
            )

        # Define a maximum size (for feasibility)
        if max_size is not None:
            Y = Y[:max_size]

        # Compute X
        X = params.fn.Y2X(Y)

        # Augmentation
        Y = np.concatenate((params.prior, Y), axis=0)
        X = np.concatenate((Xprior, X), axis=0)

        # Drop runs
        keep = np.ones(len(Y), dtype=np.bool_)
        keep[:nprior] = True
        r = range(nprior, len(Y)) if not reverse else range(len(Y) - 1, nprior - 1, -1)
        for i in tqdm(r):
            keep[i] = False
            Xk = X[keep]
            if len(Xk) == 0 or np.linalg.matrix_rank(Xk) < X.shape[1]:
                keep[i] = True
        Y = Y[keep]

        # Reorder for cost optimization (greedy)
        if tries < max_tries:
            Y = greedy_cost_minimization(Y, params)

        # Fill it up
        X = params.fn.Y2X(Y)
        costs = params.fn.cost(Y, params)
        cost_Y = np.array([np.sum(c) for c, _, _ in costs])
        max_cost = np.array([m for _, m, _ in costs])
        feasible = (np.linalg.matrix_rank(X) >= X.shape[1]) and (np.all(cost_Y <= max_cost) or not force_cost_feasible)

        # Raise an error if no feasible design can be found
        if tries >= max_tries and not feasible:
            if reverse:
                # Check the model first: a rank-deficient model is not a budget problem
                if np.linalg.matrix_rank(X) < X.shape[1]:
                    # Determine which column causes rank deficiency
                    for i in range(1, X.shape[1] + 1):
                        if np.linalg.matrix_rank(X[:, :i]) < i:
                            break

                    # pylint: disable=line-too-long
                    raise ValueError(
                        f"Unable to find a feasible design due to the model: component {i} causes rank collinearity with all prior components (note that these are categorically encoded)"
                    )

                # pylint: disable=line-too-long
                raise ValueError(
                    f"Unable to find a feasible design due to the budget: maximum costs are {max_cost}, design costs are {cost_Y}"
                )
            else:
                reverse = True

    return Y


def init_feasible_(params, max_tries=3, minimal=True, max_size=None, force_cost_feasible=True):
    """
    Generate a random initial and feasible design. From a random
    permutation of a full factorial design, the runs are dropped one-by-one
    as long as they still provide a feasible design. Finally, the design
    is greedily reordered for minimal cost.

    Parameters
    ----------
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.
    max_tries : int
        The maximum number of random tries. If all random tries fail, a
        final non-randomized design is created. If this also fails, a ValueError is thrown.
    minimal : bool
        Whether to remove runs for a minimal initial design, or only until
        the cost is satisfied.
    max_size : int
        The maximum number of runs before iteratively removing them. This parameter
        can be set when the computational time is too long for the initialization
        in large problems with many factors and factor levels.
    force_cost_feasible : bool
        Permit a design whose cost function is too high if no feasible
        design is found.

    Returns
    -------
    Y : np.array(2d)
        The initial design.
    """
    # Initialize the tries for randomization
    tries = -1

    # Check if prior is estimeable
    Xprior = params.fn.Y2X(params.prior)
    if minimal and Xprior.shape[0] != 0 and np.linalg.matrix_rank(Xprior) >= Xprior.shape[1]:
        return params.prior
    nprior = len(Xprior)

    feasible = False
    while not feasible:
        # Add one try
        tries += 1

        # Create a full factorial design
        Y = full_factorial(params.colstart, params.coords)

        # Permute to randomize
        if tries < max_tries:
            Y = np.random.permutation(Y)

        # Drop impossible combinations
        Y = Y[~params.fn.constraints(Y)]

        # Define a maximum size (for computational feasibility)
        if max_size is not None:
            Y = Y[:max_size]

        # Compute X
        X = params.fn.Y2X(Y)

        # Augmentation
        Y = np.concatenate((params.prior, Y), axis=0)
        X = np.concatenate((Xprior, X), axis=0)

        # Initialize the array of which runs to keep
        keep = np.ones(len(Y), dtype=np.bool_)

        # Check for a minimal or maximal design
        if minimal:
            # Keep dropping terms until no more are droppable
            for i in tqdm(range(nprior, len(Y))):
                # Drop term
                keep[i] = False

                # Test for feasibility
                if len(X[keep]) == 0 or np.linalg.matrix_rank(X[keep]) < X.shape[1]:
                    # Keep the term
                    keep[i] = True
            Y = Y[keep]

        else:
            # Keep dropping terms until within the cost constraints
            for i in tqdm(range(nprior, len(Y))):
                # Drop term
                keep[i] = False

                # Test for feasibility
                if len(X[keep]) == 0 or np.linalg.matrix_rank(X[keep]) < X.shape[1]:
                    # Keep the term
                    keep[i] = True

                else:
                    # Check if within budget
                    costs = params.fn.cost(Y[keep], params)
                    cost_Y = np.array([np.sum(c) for c, _, _ in costs])
                    max_cost = np.array([m for _, m, _ in costs])
                    if np.all(cost_Y <= max_cost):
                        break
            Y = Y[keep]

        # Reorder for cost optimization (greedy)
        if tries < max_tries:
            Y = greedy_cost_minimization(Y, params)

        # Fill it up
        X = params.fn.Y2X(Y)
        costs = params.fn.cost(Y, params)
        cost_Y = np.array([np.sum(c) for c, _, _ in costs])
        max_cost = np.array([m for _, m, _ in costs])
        feasible = (np.linalg.matrix_rank(X) >= X.shape[1]) and (np.all(cost_Y <= max_cost) or not force_cost_feasible)

        # Raise an error if no feasible design can be found
        if tries >= max_tries and not feasible:
            # Check if within budget
            if np.all(cost_Y <= max_cost) or not force_cost_feasible:
                # Determine which column causes rank deficiency
                for i in range(1, X.shape[1] + 1):
                    if np.linalg.matrix_rank(X[:, :i]) < i:
                        break

                # pylint: disable=line-too-long
                raise ValueError(
                    f"Unable to find a feasible design due to the model: component {i} causes rank collinearity with all prior components (note that these are categorically encoded)"
                )

            # pylint: disable=line-too-long
            raise ValueError(
                f"Unable to find a feasible design due to the budget: maximum costs are {max_cost}, design costs are {cost_Y}"
            )

    return Y


def init_warm_feasible(params, df, group_col=None, n_keep=None, max_tries=5000):
    """
    Seed the optimizer from an existing design by keeping a random subset of intact groups.

    Sampling by group (rather than by individual rows) can ensure that hard-to-change factor
    settings remain together. Runs that violate the constraints are removed from their group
    first; the remaining runs of a group are always kept or dropped together. The prior is
    always placed first. Because feasibility and estimability are not guaranteed
    by a random draw, the function resamples until the retained subset yields a full-rank
    model matrix and satisfies all cost constraints. If the maximum number of attempts is
    reached without finding a fully feasible set, it warns and returns the full-rank attempt
    with the smallest relative cost overrun, letting the caller decide how to proceed.

    Parameters
    ----------
    params : :py:class:`Parameters <pyoptex.doe.cost_optimal.utils.Parameters>`
        The simulation parameters.
    df : pandas.DataFrame
        The design DataFrame containing the denormalized factor levels,
        optionally with a grouping column
    group_col : str, optional
        The column name to group rows by (e.g., a batch or day identifier). If None,
        defaults to the run index.
    n_keep : int, optional
        The number of groups to retain in the warm start subset. If None, defaults
        to half of the unique groups. If it is at least the number of groups, the
        full design is checked instead.
    max_tries : int, default=5000
        The maximum number of random draws to attempt before yielding the best
        infeasible (but full-rank) subset.

    Returns
    -------
    Y : np.array(2d)
        The warm-started initial design subset.

    Example
    -------
    >>> init_fn = lambda params: init_warm_feasible(params, df, group_col="day", n_keep=3)
    >>> fn = default_fn(..., init=init_fn)
    """
    # Normalize and encode the design
    Ydf = df.copy()
    for f in params.factors:
        Ydf[str(f.name)] = f.normalize(Ydf[str(f.name)])
    factor_names = [str(f.name) for f in params.factors]
    Ydec = Ydf[factor_names].to_numpy()
    Yenc = encode_design(Ydec, params.effect_types, coords=params.coords)
    group = Ydf.index.to_numpy() if group_col is None else Ydf[group_col].to_numpy()

    # Drop impossible combinations
    valid = ~params.fn.constraints(Yenc)
    Yenc, group = Yenc[valid], group[valid]
    ndropped = np.sum(~valid)
    if ndropped > 0:
        warnings.warn(
            f"Dropped {ndropped} of {len(df)} warm-start runs that violate the constraints.", UserWarning, stacklevel=2
        )

    groups, sizes = np.unique(group, return_counts=True)
    k = n_keep if n_keep is not None else max(1, len(groups) // 2)

    # Nothing to subsample: check the full design once
    full = k >= len(groups)
    tries = min(max_tries, 1) if full else max_tries
    nparams = params.fn.Y2X(params.prior).shape[1]

    # Fail fast: even the k largest groups cannot reach full rank
    nmax = len(params.prior) + np.sort(sizes)[::-1][:k].sum()
    if nmax < nparams:
        raise ValueError(
            f"At most {nmax} runs can be kept ({len(params.prior)} prior + {min(k, len(groups))} of {len(groups)} "
            f"groups), but the model has {nparams} parameters. Use a larger n_keep or group_col with larger groups."
        )

    best, best_overrun = None, np.inf
    for _ in tqdm(range(tries)):
        # Draw groups, prior first
        pick = groups if full else np.random.choice(groups, size=k, replace=False)
        Y = np.concatenate((params.prior, Yenc[np.isin(group, pick)]), axis=0)

        # Skip rank-deficient attempts
        X = params.fn.Y2X(Y)
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue

        # Done if within budget
        costs = params.fn.cost(Y, params)
        cost_Y = np.array([np.sum(c) for c, _, _ in costs])
        max_cost = np.array([m for _, m, _ in costs])
        if np.all(cost_Y <= max_cost):
            return Y

        # Keep the smallest relative overrun
        overrun = np.sum(np.maximum(cost_Y - max_cost, 0) / max_cost)
        if overrun < best_overrun:
            best, best_overrun = Y, overrun

    if best is None:
        raise ValueError(
            f"No full-rank subset found in {tries} attempts ({min(k, len(groups))} of {len(groups)} groups each); "
            f"the model has {nparams} parameters. Cannot warm start; try a larger n_keep or max_tries."
        )

    warnings.warn(
        f"No full-rank subset within budget found in {tries} attempts ({min(k, len(groups))} of "
        f"{len(groups)} groups each); returning the full-rank subset with the smallest cost overrun "
        f"({best_overrun:.3g}, summed relative to the maximum costs).",
        stacklevel=2,
    )
    return best
