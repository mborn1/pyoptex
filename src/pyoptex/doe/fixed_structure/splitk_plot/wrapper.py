"""
Module for the interface to run the split^k-plot algorithm
"""

from math import prod

import numpy as np
import pandas as pd
from tqdm import tqdm

from ....utils.design import decode_design
from ....utils.model import model2Y2X
from ...constraints import mixture_constraints, no_constraints
from ...utils.init import full_factorial
from ..utils import Factor, FunctionSet, State
from .init import initialize_feasible
from .optimize import optimize
from .utils import Parameters, Plot, extend_design, level_grps, obs_var, obs_var_Zs


def _compute_cs(plot_sizes, ratios, thetas):
    """
    Computes the c-coefficients of the inverse of the
    observation covariance matrix (Vinv).

    Parameters
    ----------
    plot_sizes : np.array(1d)
        The plot sizes.
    ratios : np.array(2d)
        Multiple sets of a-priori variance ratios.
    thetas : np.array(1d)
        The array of thetas.
        thetas = np.cumprod(np.concatenate((np.array([1]), plot_sizes)))

    Returns
    -------
    cs : np.array(2d)
        The c-coefficients for each set of a-priori variance ratios.
    """
    # Compute c-coefficients for all ratios
    c = np.zeros((ratios.shape[0], plot_sizes.size))
    for j, ratio in enumerate(ratios):
        c[j, 0] = 1
        for i in range(1, c.shape[1]):
            c[j, i] = (
                -ratio[i - 1] * np.sum(thetas[:i] * c[j, :i]) / (thetas[0] + np.sum(ratio[:i] * thetas[1 : i + 1]))
            )
    c = c[:, 1:]
    return c


def default_fn(factors, metric, Y2X, constraints=no_constraints, init=initialize_feasible):
    """
    Create a functionset with the default operators. Each
    operator can be manually overriden by providing the parameter.

    Parameters
    ----------
    factors : list(:py:class:`Factor <pyoptex.doe.fixed_stucture.utils.Factor>`)
        The factors of the experiment.
    metric : :py:class:`SplitkPlotMetricMixin <pyoptex.doe.fixed_structure.splitk_plot.metric.SplitkPlotMetricMixin>`
        The metric object.
    Y2X : func or None
        The function converting from the design matrix to the
        model matrix. None for no model (the intercept only), for criteria
        that do not use a model, such as space-filling designs.
    constraints : func
        The constraints function,
        :py:func:`no_constraints <pyoptex.doe.constraints.no_constraints>`
        by default.
    init : func
        The initialization function,
        :py:func:`initialize_feasible <pyoptex.doe.fixed_structure.splitk_plot.init.initialize_feasible>`
        by default.

    Returns
    -------
    fn : :py:class:`FunctionSet <pyoptex.doe.fixed_structure.utils.FunctionSet>`
        The function set.
    """

    # Without a model, the intercept only
    if Y2X is None:
        Y2X = model2Y2X(pd.DataFrame([[0] * len(factors)], columns=[str(f.name) for f in factors]), factors)

    # The user's script, without the mixture constraint added below: "" for none, None if it has no script
    script = "" if constraints is None or constraints is no_constraints else constraints.script

    # Check if factors contain mixtures
    if any(f.is_mixture for f in factors):
        # Create the mixture constraints
        mix_constr = mixture_constraints([str(f.name) for f in factors if f.is_mixture], factors)

        # Add the mixture constraints
        constraints = mix_constr if constraints is None else (constraints | mix_constr)

    # Default to no constraints
    if constraints is None:
        constraints = no_constraints

    encoded = constraints.encode()
    encoded.script = script
    return FunctionSet(metric, Y2X, encoded, constraints.func(), init)


def create_parameters(factors, fn, prior=None, grps=None, use_formulas=True):
    """
    Creates the parameters object by preprocessing the inputs.
    This is a utility function to transform each variable
    to its correct representation.

    Parameters
    ----------
    factors : list(:py:class:`Factor <pyoptex.doe.fixed_structure.utils.Factor>`)
        The list of factors.
    fn : :py:class:`FunctionSet <pyoptex.doe.fixed_structure.utils.FunctionSet>`
        A set of operators for the algorithm.
    prior : None or (pd.DataFrame, list(:py:class:`Plot <pyoptex.doe.fixed_structure.splitk_plot.utils.Plot>`)
        A possible prior design to use for augmentation. Must be
        denormalized and decoded. The list of plots represents the configuration
        of the prior.
    grps : list(np.array(1d) or None)
        A list of groups to optimize for each factor. If None, all groups are optimized
        for that factor.
    use_formulas : bool
        Whether to use the internal update formulas or not.

    Returns
    -------
    params : :py:class:`Parameters <pyoptex.doe.fixed_structure.splitk_plot.utils.Parameters>`
        The simulation parameters.
    """
    # Assertions
    assert len(factors) > 0, "At least one factor must be provided"
    for i, f in enumerate(factors):
        assert isinstance(f, Factor), f"Factor {i} is not of type Factor"
        assert isinstance(f.re, Plot), f"Factor {i} with name {f.name} does not have a Plot as random effect"
    if prior is not None:
        assert isinstance(prior[0], pd.DataFrame), f"The prior must be specified as a dataframe but is a {type(prior)}"
    assert min(f.re.level for f in factors) == 0, "The plots must start from level 0 (easy-to-change factors)"

    # Extract the plot sizes
    nb_plots = max(f.re.level for f in factors) + 1
    plot_sizes = np.ones(nb_plots, dtype=np.int64) * -1
    ratios = [None] * nb_plots
    for f in factors:
        # Fix plot sizes
        if plot_sizes[f.re.level] == -1:
            plot_sizes[f.re.level] = f.re.size
        else:
            assert plot_sizes[f.re.level] == f.re.size, (
                f"Plot sizes at the same plot level must be equal, but are {plot_sizes[f.re.level]} and {f.re.size}"
            )

        # Fix ratios
        r = np.sort(f.re.ratio) if isinstance(f.re.ratio, (tuple, list, np.ndarray)) else [f.re.ratio]
        if ratios[f.re.level] is None:
            ratios[f.re.level] = r
        else:
            assert all(i == j for i, j in zip(ratios[f.re.level], r, strict=True)), (
                f"Plot ratios at the same plot level must be equal, but are {ratios[f.re.level]} and {r}"
            )
    assert not any(r is None for r in ratios), "Must specify every integer level in the interval [0, nb_plots)"

    # Compute number of runs
    nruns = np.prod(plot_sizes)

    # Align ratios
    nratios = max([len(r) for r in ratios])
    assert all(len(r) == 1 or len(r) == nratios for r in ratios), (
        "All ratios must be either a single number or and array of the same size"
    )
    ratios = np.array([np.repeat(ratio, nratios) if len(ratio) == 1 else ratio for ratio in ratios]).T

    # Normalize ratios
    ratios = ratios[:, 1:] / ratios[:, 0:1]

    # Extract parameter arrays
    col_names = [str(f.name) for f in factors]
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors], dtype=np.int64)
    effect_levels = np.array([f.re.level for f in factors], dtype=np.int64)
    coords = [f.coords_ for f in factors]

    # Encode the coordinates
    colstart = np.concatenate(
        ([0], np.cumsum(np.where(effect_types == 1, effect_types, effect_types - 1))), dtype=np.int64
    )

    # Alphas and thetas
    alphas = np.cumprod(plot_sizes[::-1])[::-1]
    thetas = np.cumprod(np.concatenate((np.array([1]), plot_sizes)))
    thetas_inv = np.cumsum(np.concatenate((np.array([0], dtype=np.float64), 1 / thetas[1:])))

    # Compute cs
    cs = _compute_cs(plot_sizes, ratios, thetas)

    # Compute Zs
    Zs = obs_var_Zs(plot_sizes)

    # Compute Vinv
    Vinv = np.array([obs_var(plot_sizes, ratios=c) for c in cs])

    # Determine a prior
    nprior, prior_plots = 0, None
    if prior is not None:
        # Expand prior
        prior, old_plots = prior
        nprior, prior_plots = len(prior), old_plots
        assert all(isinstance(p, Plot) for p in old_plots), "Old plots must be of type Plot"

        # Normalize factors (on a copy, so the caller's prior is not changed)
        prior = prior.copy()
        for f in factors:
            prior[str(f.name)] = f.normalize(prior[str(f.name)])

        # Convert from pandas to numpy
        prior = prior[col_names].to_numpy()

        # Don't encode the design
        # prior = encode_design(prior, effect_types, coords=coords)

        # Compute old plot sizes
        nb_old_plots = max(p.level for p in old_plots) + 1
        old_plot_sizes = np.ones(nb_old_plots, dtype=np.int64) * -1
        for p in old_plots:
            if old_plot_sizes[p.level] == -1:
                old_plot_sizes[p.level] = p.size
            else:
                assert plot_sizes[p.level] == p.size, (
                    f"Prior plot sizes at the same prior plot level must be equal, but are {plot_sizes[p.level]} and {p.size}"
                )

        # Assert the prior
        assert np.prod(old_plot_sizes) == len(prior), (
            f"Prior plot sizes are misspecified, prior has {len(prior)} runs, but plot sizes require {np.prod(old_plot_sizes)} runs"
        )
        assert nb_old_plots == nb_plots, (
            f"The prior must specify the same number of levels as the factors: prior has {len(old_plot_sizes)} levels, but new design requires {len(plot_sizes)} levels"
        )

        # Validate prior
        assert not np.any(fn.constraintso(prior)), "Prior contains constraint violating runs"
        alphas_old = np.cumprod(old_plot_sizes[::-1])[::-1]
        for i, f in enumerate(factors):
            if f.re.level != 0:
                p = prior[:, i].reshape(alphas_old[f.re.level], -1)
                assert np.all(np.all(p == np.expand_dims(p[:, 0], 1), axis=1)), (
                    f"Prior is not a split-plot design for factor {f.name}"
                )

        # Augment the design
        prior = extend_design(prior, old_plot_sizes, plot_sizes, effect_levels)

        # Make prior contiguous for cython
        prior = np.ascontiguousarray(prior)
    else:
        # Nothing to start from
        old_plot_sizes = np.zeros_like(plot_sizes)

    # Define which groups to optimize
    lgrps = level_grps(old_plot_sizes, plot_sizes)
    extra_grps = grps
    if grps is None:
        grps = [lgrps[lvl] for lvl in effect_levels]
    else:
        grps = [
            np.concatenate((grps[i].astype(np.int64), lgrps[effect_levels[i]]), dtype=np.int64)
            for i in range(len(effect_levels))
        ]
    grp_runs = None  # Not implemented yet for this optimization

    # Create the parameters
    params = Parameters(
        fn=fn,
        factors=factors,
        nruns=nruns,
        effect_types=effect_types,
        effect_levels=effect_levels,
        grps=grps,
        grp_runs=grp_runs,
        ratios=ratios,
        coords=coords,
        prior=prior,
        colstart=colstart,
        Zs=Zs,
        Vinv=Vinv,
        block_effects=(),
        nprior=nprior,
        extra_grps=extra_grps,
        plot_sizes=plot_sizes,
        c=np.ascontiguousarray(cs),
        alphas=alphas,
        thetas=thetas,
        thetas_inv=thetas_inv,
        compute_update=use_formulas,
        prior_plots=prior_plots,
    )

    return params


def create_splitk_plot_design(params, n_tries=10, max_it=10000, validate=False):
    """
    Creates an optimal split^k-plot design using the parameters.

    Parameters
    ----------
    params : :py:class:`Parameters <pyoptex.doe.fixed_structure.splitk_plot.utils.Parameters>`
        The simulation parameters.
    n_tries : int
        The number of random start repetitions. Must be larger than zero.
    max_it : int
        The maximum number of iterations per random initialization for the
        coordinate-exchange algorithm. Prevents infinite loop scenario.
    validate : bool
        Whether to validate each state.

    Returns
    -------
    Y : pd.DataFrame
        A pandas dataframe with the best found design. The
        design is decoded and denormalized.
    best_state : :py:class:`State <pyoptex.doe.fixed_structure.splitk_plot.utils.State>`
        The state corresponding to the returned design.
        Contains the encoded design, model matrix, metric, etc.
    """
    assert n_tries > 0, "Must specify at least one random initialization (n_tries > 0)"
    assert max_it > 0, "Must specify at least one iteration of the coordinate-exchange per random initialization"

    # Check before the random starts that the constraints leave runs (else the initialization retries forever)
    if prod(len(c) for c in params.coords) <= 200_000:
        excluded = params.fn.constraints(full_factorial(params.colstart, params.coords))
        if np.all(excluded):
            raise ValueError("No run satisfies the constraints. Check the constraints and the factor levels.")

    # Pre initialize metric
    params.fn.metric.preinit(params)

    # Main loop
    best_metric = -np.inf
    best_state = None
    try:
        for _ in tqdm(range(n_tries)):
            # Optimize the design
            Y, state = optimize(params, max_it, validate=validate)

            # Store the results
            if state.metric > best_metric:
                best_metric = state.metric
                best_state = State(np.copy(state.Y), np.copy(state.X), state.metric)
    except KeyboardInterrupt:
        print("Interrupted: returning current results...")

    # Decode the design
    if best_state is not None:
        Y = decode_design(best_state.Y, params.effect_types, coords=params.coords)
        Y = pd.DataFrame(Y, columns=[str(f.name) for f in params.factors])
        for f in params.factors:
            Y[str(f.name)] = f.denormalize(Y[str(f.name)])
    else:
        Y = None

    return Y, best_state
