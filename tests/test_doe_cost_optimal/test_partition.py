import itertools
import json
import re
import warnings
from multiprocessing.reduction import ForkingPickler

import numpy as np
import openpyxl
import pandas as pd
import pytest

from pyoptex._seed import set_seed

pytestmark = pytest.mark.filterwarnings("ignore:Metric is .*:UserWarning")
from pyoptex.doe.cost_optimal import Factor
from pyoptex.doe.cost_optimal.codex import create_cost_optimal_codex_design, create_parameters, default_fn
from pyoptex.doe.cost_optimal.cost import BudgetConstraints, CostComponent, Resource, budget_cost
from pyoptex.doe.cost_optimal.costmap import Costmap
from pyoptex.doe.cost_optimal.metric import Dopt
from pyoptex.doe.cost_optimal.partition.resources import CATEGORIES
from pyoptex.doe.cost_optimal.partition.walk import _compute_change_run, _compute_single_run, _create_index_matrix
from pyoptex.utils.design import encode_design
from pyoptex.utils.model import model2Y2X, partial_rsm_names
from tests._helpers import assert_frame_equal, load_reference

#######################################################################
# The definition, written out for clarity rather than speed
#######################################################################


def reference(problem, levels, nprior):
    """
    What the cost function computes, by its definition. `problem` describes the
    resources with full tables per column; `levels` holds the level of every run in
    every column, the prior first. The prior is walked on its own and its partitions
    are final: the new runs start in the partition after the prior's last one, or
    continue it if it is the last partition (which takes all remaining runs). Returns
    what every run is charged per resource and category, the partition of every run,
    the tuples (cost per run, budget), and what happened on the way (for the coverage
    of the test).
    """
    budgets, n_partitions = problem["budgets"], len(problem["budgets"][0])
    n, n_res = len(levels), len(budgets)
    seen = set()

    # The cost of every component for every run
    per = np.zeros((n_res, 4, n))
    for r, components in enumerate(problem["components"]):
        for category, aggregation, base, tables in components:
            for i in range(n):
                if category == "transition":
                    if i == 0:
                        continue
                    parts = [t[levels[i - 1, c], levels[i, c]] for c, t in tables.items()]
                else:
                    parts = [t[levels[i, c]] for c, t in tables.items()]
                part = sum(parts) if aggregation == "sequential" else max(parts, default=0) if aggregation else 0
                per[r, CATEGORIES.index(category), i] += base + part
    # As the cost function, a run's cost per resource and category is never below 0
    per = np.maximum(per, 0.0)

    charged = np.zeros((n_res, 4, n))
    partition = np.full(n, -1)

    def walk(runs, first, left):
        """Walk the runs over the partitions from `first`, with what the partition before left; returns what is left."""
        s = 0
        for p in range(first, n_partitions):
            if s == len(runs):
                break
            available = [left[r] if budgets[r][p] is None else budgets[r][p] for r in range(n_res)]
            if any(budgets[r][p] is None for r in range(n_res)):
                seen.add("carried-over budget")

            def cost_to(k, r, s=s):
                # The cost of the partition's runs up to run k, without shutdown
                return sum(per[r, 0 if j == s else 1, runs[j]] + per[r, 2, runs[j]] for j in range(s, k + 1))

            def fits(k, r, available=available):
                return cost_to(k, r) + per[r, 3, runs[k]] <= available[r]

            if p == n_partitions - 1:
                end = len(runs) - 1
            else:
                # The latest run on which the partition can end
                ends = [k for k in range(s, len(runs)) if all(fits(k, r) for r in range(n_res))]
                end = max(ends, default=s - 1)
                first_failure = next(
                    (k for k in range(s, len(runs)) if not all(fits(k, r) for r in range(n_res))), None
                )
                if first_failure is not None and end > first_failure:
                    seen.add("latest end after a failure")
                if end >= s and any(cost_to(end, r) + per[r, 3, runs[end]] == available[r] for r in range(n_res)):
                    seen.add("exactly on the budget")
                if end < s:
                    seen.add("empty partition")

            for k in range(s, end + 1):
                i = runs[k]
                partition[i] = p
                charged[:, 0 if k == s else 1, i] = per[:, 0 if k == s else 1, i]
                charged[:, 2, i] = per[:, 2, i]
                if k == end:
                    charged[:, 3, i] = per[:, 3, i]
            left = [available[r] - sum(charged[r, :, runs[k]].sum() for k in range(s, end + 1)) for r in range(n_res)]
            s = end + 1
        return left

    # Walk the prior on its own, then the new runs
    left = walk(list(range(nprior)), 0, [0.0] * n_res)
    if nprior == 0:
        walk(list(range(n)), 0, left)
    else:
        last = partition[nprior - 1]
        seen.add("prior spans partitions" if last > 0 else "prior in the first partition")
        if n > nprior and last < n_partitions - 1:
            # The new runs start in the next partition, with what the prior left of a carried-over budget
            seen.add("new runs start after the prior")
            walk(list(range(nprior, n)), last + 1, left)
        elif n > nprior:
            # The last partition takes all remaining runs: the new runs join it, and its shutdown moves to the end
            seen.add("new runs continue the prior's last partition (it is the last)")
            charged[:, 3, nprior - 1] = 0
            partition[nprior:] = last
            charged[:, 1:3, nprior:] = per[:, 1:3, nprior:]
            charged[:, 3, n - 1] = per[:, 3, n - 1]

    # One tuple per budget given: a partition with its own budget, and the partitions that carry it over
    tuples = []
    for r in range(n_res):
        for p in range(n_partitions):
            if budgets[r][p] is not None:
                group = [p, *itertools.takewhile(lambda q, r=r: budgets[r][q] is None, range(p + 1, n_partitions))]
                cost = np.where(np.isin(partition, group), charged[r].sum(axis=0), 0)
                tuples.append((cost, budgets[r][p]))
                if cost.sum() > budgets[r][p]:
                    seen.add("over budget")
    return charged, partition, tuples, seen


#######################################################################
# Generated problems
#######################################################################


def random_problem(rng, n_resources, budget_kind, mixture=False):
    """A random problem, with its factors, its constraints, and its description for the reference."""
    if mixture:
        # Two mixture components on a grid of 0.25, a continuous factor, and the implied component
        grid = [0, 0.25, 0.5, 0.75, 1]
        factors = [
            Factor("M1", type="mixture", levels=grid),
            Factor("M2", type="mixture", levels=grid),
            Factor("X", type="continuous", min=0, max=8, levels=[0, 2, 8]),
        ]
        mixture_rest = Factor("M3", type="mixture", levels=grid)
        columns = [*factors, mixture_rest]
    else:
        kinds = rng.choice(["continuous", "categorical", "mixed"])
        types = {"continuous": ["cont"] * 3, "categorical": ["cat"] * 3, "mixed": ["cont", "cat", "cont"]}[kinds]
        factors = [
            (
                Factor("A", type="continuous", min=-5, max=5)
                if t == "cont" and i == 0
                else (
                    Factor(f"F{i}", type="continuous", min=0, max=10, levels=[0, 2.5, 5, 10])
                    if t == "cont"
                    else Factor(f"F{i}", type="categorical", levels=["p", "q", "r"][: 2 + i % 2])
                )
            )
            for i, t in enumerate(types[: rng.integers(2, 4)])
        ]
        mixture_rest = None
        columns = factors
    n_levels = [len(f.levels) if f.levels is not None else 3 for f in columns]

    # Budgets: one partition, one budget per partition, or some carried over
    n_partitions = 1 if budget_kind == "one" else int(rng.integers(2, 5))
    own = np.ones((n_resources, n_partitions), dtype=bool)
    if budget_kind == "carried":
        own = rng.random((n_resources, n_partitions)) < 0.5
        own[:, 0] = True
        for p in np.flatnonzero(~own.any(axis=0)):
            own[rng.integers(n_resources), p] = True
    budgets = []
    for r in range(n_resources):
        b = [float(rng.integers(15, 70)) if rng.random() > 0.1 else float(rng.integers(1, 6)) for _ in own[r]]
        budgets.append([b[p] if own[r, p] else None for p in range(n_partitions)])

    # Components: a random selection per resource, every kind of aggregation and base cost
    components, resources = [], []
    for r in range(n_resources):
        categories = [c for c in CATEGORIES if rng.random() < 0.7] or ["execution"]
        if rng.random() < 0.3:
            categories.append(str(rng.choice(CATEGORIES)))
        comps, spec = [], []
        for j, category in enumerate(categories):
            aggregation = rng.choice(["sequential", "parallel", None])
            tables, costs = {}, {}
            if aggregation is not None:
                for c in rng.choice(len(columns), size=rng.integers(1, len(columns) + 1), replace=False):
                    k = n_levels[c]
                    if rng.random() < 0.25:
                        # A number: the same for every level, or every change of level
                        value = int(rng.integers(0, 6))
                        table = np.full((k, k) if category == "transition" else k, float(value))
                        if category == "transition":
                            np.fill_diagonal(table, 0.0)
                        costs[str(columns[c].name)] = value
                    else:
                        table = rng.integers(0, 9, (k, k) if category == "transition" else k).astype(float)
                        costs[str(columns[c].name)] = table.copy()
                    tables[int(c)] = table
            # Base cost: positive, zero, or negative down to minus the smallest factor part
            mins = [t.min() for t in tables.values()] or [0.0]
            smallest = sum(mins) if aggregation == "sequential" else max(mins) if aggregation else 0.0
            base = float(rng.choice([rng.integers(1, 6), 0, -rng.integers(0, int(smallest) + 1)]))
            comps.append(CostComponent(f"c{j}", category, base_cost=base, aggregation=aggregation, costs=costs))
            spec.append((category, aggregation, base, tables))
        budget = budgets[r] if budget_kind != "one" else budgets[r][0]
        resources.append(Resource(f"r{r}", budget=budget, components=comps))
        components.append(spec)

    constraints = BudgetConstraints(resources, factors, mixture_rest=mixture_rest)
    return factors, constraints, {"budgets": budgets, "components": components, "n_levels": n_levels}


def random_levels(rng, n_levels, n, mixture):
    """Level indices of n runs: half uniform, half blocky (a column keeps its level with probability 0.7)."""
    if mixture:
        # Two components on the grid, the third the rest
        m = np.array([(a, b) for a in range(5) for b in range(5) if a + b <= 4])[rng.integers(0, 15, n)]
        x = rng.integers(0, 3, n)
        return np.column_stack([m, x, 4 - m.sum(axis=1)]).astype(int) if n > 0 else np.empty((0, 4), dtype=int)
    blocky = rng.random() < 0.5
    levels = np.empty((n, len(n_levels)), dtype=int)
    for i in range(n):
        new = rng.integers(0, n_levels)
        levels[i] = np.where(rng.random(len(n_levels)) < 0.7, levels[i - 1], new) if blocky and i > 0 else new
    return levels


def encoded(factors, levels, params):
    """The encoded design of the level indices, as pyoptex holds it."""
    decoded = np.column_stack(
        [np.asarray(f.coords_)[levels[:, j], 0] if f.is_continuous else levels[:, j] for j, f in enumerate(factors)]
    ).astype(float)
    return encode_design(decoded.reshape(len(levels), len(factors)), params.effect_types, coords=params.coords)


def test_cost_equals_definition():
    """The cost function, its tuples and its costmap equal the definition, over generated problems, and every path of
    the definition is taken."""
    rng = np.random.default_rng(42)
    seen = set()
    cases = [
        (n_res, kind, prior, False)
        for n_res, kind, prior in itertools.product(
            (1, 2, 3), ("one", "several", "carried"), ("none", "inside", "spanning")
        )
    ]
    cases += [(2, "several", "spanning", True)]
    for n_res, kind, prior_kind, mixture in cases * 4:
        factors, constraints, problem = random_problem(rng, n_res, kind, mixture)
        params = create_parameters(factors, None)
        n_levels = problem["n_levels"]

        # The prior, in the parameters as create_parameters puts it, and costed once as it does
        nprior = {"none": 0, "inside": int(rng.integers(1, 3)), "spanning": int(rng.integers(6, 11))}[prior_kind]
        prior_levels = random_levels(rng, n_levels, nprior, mixture)
        fn = budget_cost(constraints)
        if nprior > 0:
            params = params._replace(prior=encoded(factors, prior_levels[:, : len(factors)], params))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fn(params.prior, params)

            # A warning exactly when the prior reaches the last of several partitions
            _, partition, _, _ = reference(problem, prior_levels, nprior)
            n_partitions = len(problem["budgets"][0])
            reaches_last = partition[-1] == n_partitions - 1
            assert any("last partition" in str(w.message) for w in caught) == (reaches_last and n_partitions > 1)
            if reaches_last and n_partitions > 1:
                seen.add("prior reaches the last partition")

        lengths = [0, 1, *rng.integers(2, 25, 10)]
        designs = [np.vstack([prior_levels, random_levels(rng, n_levels, n, mixture)]) for n in lengths]
        for levels, other in zip(designs, designs[::-1], strict=True):
            Y = encoded(factors, levels[:, : len(factors)], params)
            charged, partition, tuples, s = reference(problem, levels, nprior)
            seen |= s

            # The tuples: per budget the cost of every run, the budget, and all runs
            costs = fn(Y, params)
            assert len(costs) == len(tuples)
            for (c, m, idx), (c_ref, m_ref) in zip(costs, tuples, strict=True):
                np.testing.assert_array_equal(c, c_ref)
                assert m == m_ref
                np.testing.assert_array_equal(idx, np.arange(len(Y)))

            # The costmap of the design just costed, and of another design
            for lv, ref in ((levels, (charged, partition)), (other, None)):
                if ref is None:
                    ref = reference(problem, lv, nprior)[:2]
                costmap = fn.costmap(encoded(factors, lv[:, : len(factors)], params))
                np.testing.assert_array_equal(costmap.costs, ref[0])
                np.testing.assert_array_equal(costmap.partition_ids, ref[1])
                np.testing.assert_array_equal(costmap.cost, ref[0].sum(axis=1))
                np.testing.assert_array_equal(costmap.start, np.cumsum(ref[0].sum(axis=1), axis=1) - ref[0].sum(axis=1))
                # Within its partition, a run starts after the earlier runs of that partition
                cost, ids = ref[0].sum(axis=1), ref[1]
                partition_start = np.zeros((n_res, len(ids)))
                for i in range(len(ids)):
                    partition_start[:, i] = cost[:, :i][:, ids[:i] == ids[i]].sum(axis=1)
                np.testing.assert_allclose(costmap.partition_start, partition_start, atol=1e-9)

    # Every path of the definition was taken
    assert seen == {
        "carried-over budget",
        "latest end after a failure",
        "exactly on the budget",
        "empty partition",
        "over budget",
        "prior in the first partition",
        "prior spans partitions",
        "prior reaches the last partition",
        "new runs start after the prior",
        "new runs continue the prior's last partition (it is the last)",
    }

    # A run starts after the earlier runs: a small cost before a large one is not lost
    costmap = Costmap(np.array([0, 0]), np.array([[[0.0, 0], [0, 0], [1, 1e16], [0, 0]]]), ["r"])
    assert costmap.start.tolist() == [[0, 1]]


def test_prior_partitions_are_closed():
    """The prior's partitions are final: the new runs start in the partition after the prior's last one."""
    # The prior's partitions are final. Execution 10 and a shutdown of 30 for p and 5 for q: the prior [p] uses
    # all of day 0, and a new q run that would fit there (10 + 10 + 5) starts day 1 instead. Execution 1 and
    # a shutdown of 0 for p and 20 for q, three days of 10: the prior [p, q] ends day 0 on p and day 1 has no
    # room for q, so the new p run continues the last day, though p, q, p would fit in day 0 (1 + 1 + 1 + 0)
    factors = [Factor("A", type="categorical", levels=["p", "q"])]
    params = create_parameters(factors, None)
    for execution, shutdown, budget, prior_levels, levels, expected_partitions, expected_cost in (
        (10, [30, 5], [40, 40], [0], [0, 1], [0, 1], [40, 15]),
        (1, [0, 20], [10, 10, 10], [0, 1], [0, 1, 0], [0, 2, 2], [1, 1, 1]),
    ):
        components = [
            CostComponent("run", "execution", execution),
            CostComponent("clean", "shutdown", aggregation="sequential", costs={"A": shutdown}),
        ]
        problem = {
            "budgets": [[float(b) for b in budget]],
            "components": [
                [("execution", None, float(execution), {}), ("shutdown", "sequential", 0.0, {0: np.array(shutdown)})]
            ],
        }
        prior_levels, levels = np.array(prior_levels)[:, None], np.array(levels)[:, None]
        prior_params = params._replace(prior=encoded(factors, prior_levels, params))
        fn = budget_cost(BudgetConstraints([Resource("r", budget, components)], factors))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn(prior_params.prior, prior_params)
        costmap = fn.costmap(encoded(factors, levels, params))
        assert costmap.partition_ids.tolist() == expected_partitions
        assert costmap.cost[0].tolist() == expected_cost
        _, partition, _, _ = reference(problem, levels, len(prior_levels))
        assert partition.tolist() == expected_partitions


def test_prior_between_calls():
    """The prior comes from the parameters of every call; a design must start with it; a prior that fails changes
    nothing; the returned costs cannot be changed."""
    factors = [Factor("A", type="categorical", levels=["p", "q"])]
    params = create_parameters(factors, None)

    # One cost function used with parameters without, with and again without a prior costs as fresh ones do
    # (with the prior [p] the run q starts day 1, without it both runs fit in day 0)
    components = [
        CostComponent("run", "execution", 10),
        CostComponent("clean", "shutdown", aggregation="sequential", costs={"A": [30, 5]}),
    ]
    constraints = BudgetConstraints([Resource("r", [40, 40], components)], factors)
    with_prior = params._replace(prior=encoded(factors, np.array([[0]]), params))
    Y = encoded(factors, np.array([[0], [1]]), params)
    fn = budget_cost(constraints)
    for p in (params, with_prior, params):
        for (c, m, _), (c0, m0, _) in zip(fn(Y, p), budget_cost(constraints)(Y, p), strict=True):
            np.testing.assert_array_equal(c, c0)
            assert m == m0

    # The prior's charges are kept, so a design must start with the prior
    with pytest.raises(ValueError, match="Run 0 of the design differs from run 0 of the prior"):
        fn(encoded(factors, np.array([[1], [1]]), params), with_prior)

    # Also in the last partition, which the new runs continue (the prior [p, p] fills day 0 and reaches day 1)
    reaching = params._replace(prior=encoded(factors, np.array([[0], [0]]), params))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn(reaching.prior, reaching)
    assert fn.costmap(reaching.prior).partition_ids.tolist() == [0, 1]
    with pytest.raises(ValueError, match="Run 1 of the design differs from run 1 of the prior"):
        fn(encoded(factors, np.array([[0], [1], [1]]), params), reaching)

    # A prior that fails leaves the cost function and its costmap as they were: the good prior closes day 0, so the
    # new run starts day 1, though it would fit in day 0 (12 + 12 + 10)
    factor = [Factor("A", type="continuous", min=0, max=2)]
    components = [CostComponent("run", "execution", 10, "sequential", {"A": [0, 1, 2]})]
    failing = budget_cost(BudgetConstraints([Resource("r", [40, 40], components)], factor))
    problem_fn = default_fn(1, factor, failing, Dopt(), model2Y2X(partial_rsm_names({"A": "lin"}), factor))
    good = create_parameters(factor, problem_fn, prior=pd.DataFrame({"A": [2.0, 2.0]}))
    design = np.vstack([good.prior, [[-1.0]]])
    before, costmap = failing(design, good), failing.costmap(design)
    assert costmap.partition_ids.tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match=r"Run 1 \(of the prior\) has the value 0.5"):
        create_parameters(factor, problem_fn, prior=pd.DataFrame({"A": [0.0, 0.5]}))
    for longer in (design, np.vstack([design, [[0.0]]])):
        # The costmap first: it has no parameters to notice the failed prior by
        after = failing.costmap(longer)
        np.testing.assert_array_equal(after.costs[:, :, :3], costmap.costs)
        assert after.partition_ids[:3].tolist() == [0, 0, 1]
        for (c, m, _), (c0, m0, _) in zip(failing(longer, good), before, strict=True):
            np.testing.assert_array_equal(c[:3], c0)
            assert m == m0

    # The returned arrays are kept for the next call, so they cannot be changed
    with pytest.raises(ValueError, match="read-only"):
        fn(Y, with_prior)[0][0][0] = 0


def test_walk_stops_only_when_no_later_run_fits():
    """The walk stops trying runs only when no later run can end the partition, on its own run costs: a shutdown base
    that cancels large factor costs does not move runs to a later partition."""
    # The exact smallest shutdown is 1, but the walk's own sums give the runs 2 and 0: the second run ends day 0
    factors = [Factor(name, type="continuous", min=-1, max=1, levels=[-1, 1]) for name in "AB"]
    components = [
        CostComponent("down", "shutdown", -1e16, "sequential", {"A": [1e16, 1e16], "B": [2, 1]}),
        CostComponent("run", "execution", 0, "sequential", {"B": [0.5, 0]}),
    ]
    fn = budget_cost(BudgetConstraints([Resource("r", [0.75, 0.25], components)], factors))
    assert fn.costmap(np.array([[-1.0, -1.0], [-1.0, 1.0]])).partition_ids.tolist() == [0, 0]

    # Random designs with such bases: the partitions of a walk that tries every run, on the walk's own run costs
    rng = np.random.default_rng(0)
    factors = [Factor(name, type="continuous", min=-1, max=1, levels=[-1, 0, 1]) for name in "ABC"]
    for _ in range(100):
        big = float(rng.choice([1e15, 1e16, 2.0**53, 3e16, 1e17]))
        down = {"A": [big, big, big + rng.integers(0, 9)], "B": rng.integers(0, 4, 3), "C": rng.integers(0, 4, 3)}
        components = [
            CostComponent("down", "shutdown", -big, "sequential", {k: np.asarray(v, float) for k, v in down.items()}),
            CostComponent("run", "execution", 0, "sequential", {"B": rng.random(3), "C": rng.random(3)}),
        ]
        bc = BudgetConstraints([Resource("r", list(rng.random(3) * 3), components)], factors)
        fn = budget_cost(bc)
        Y = rng.choice([-1.0, 0.0, 1.0], (8, 3))
        index = _create_index_matrix(Y, *fn._column_args[:3])
        startup, transition, execution, shutdown = fn._category_args
        first = _compute_single_run(index, *startup) + _compute_single_run(index, *execution)
        later = _compute_change_run(index, *transition) + _compute_single_run(index, *execution)
        end = _compute_single_run(index, *shutdown)
        partitions, s = np.zeros(len(Y), dtype=int), 0
        for p in range(bc.budgets.shape[1]):
            total, last = np.zeros(len(bc.budgets)), s - 1
            for run in range(s, len(Y)):
                total += (first if run == s else later)[:, run]
                if p == bc.budgets.shape[1] - 1 or np.all(total + end[:, run] <= bc.budgets[:, p]):
                    last = run
            partitions[s : last + 1] = p
            s = last + 1
        np.testing.assert_array_equal(fn.costmap(Y).partition_ids, partitions)


def test_only_levels_are_costed():
    """A factor with costs, and the implied mixture component, only take their levels."""
    # A factor with costs only takes its levels, in a new run or in the prior
    factors = [Factor("A", type="continuous", min=0, max=10, levels=[0, 5, 10])]
    constraints = BudgetConstraints(
        [Resource("r", 10, [CostComponent("c", "execution", 0, "sequential", {"A": 1})])], factors
    )
    params = create_parameters(factors, None)
    with pytest.raises(ValueError, match=re.escape("Run 1 has the value 2.5 for 'A', which is not one of its levels")):
        budget_cost(constraints)(np.array([[0.0], [-0.5]]), params)
    prior = np.array([[-0.5]])
    with pytest.raises(ValueError, match=r"Run 0 \(of the prior\) has the value 2.5"):
        budget_cost(constraints)(prior, params._replace(prior=prior))

    # The implied mixture component only takes its levels too. A value off the levels of a mixture factor (M1 has
    # no costs) leaves it another
    grid = [0, 0.25, 0.5, 0.75, 1]
    factors = [Factor("M1", type="mixture", levels=grid), Factor("M2", type="mixture", levels=grid)]
    rest = Factor("M3", type="mixture", levels=grid)
    constraints = BudgetConstraints(
        [Resource("r", 10, [CostComponent("c", "execution", 0, "sequential", {"M3": 1})])], factors, mixture_rest=rest
    )
    params = create_parameters(factors, None)
    with pytest.raises(ValueError, match=re.escape("the value 0.2 for 'M3'")):
        budget_cost(constraints)(np.array([[0.3, 0.5]]), params)

    # The mixture factors can leave the implied component values that are not its levels: a function is evaluated
    # there, next to a number; a table has no cost for them, which gives a warning, and such a run raises
    rest = Factor("M3", type="mixture", levels=[0, 0.5, 1])
    components = [
        CostComponent("f", "execution", 0, "sequential", {"M3": lambda c: 80 * c, "M1": 4}),
        CostComponent("move", "transition", 0, "sequential", {"M3": lambda c, d: 10 * abs(c - d)}),
        CostComponent("n", "startup", 0, "sequential", {"M3": 3}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        functions = BudgetConstraints([Resource("r", 100, components)], factors, mixture_rest=rest)
    assert functions.mixture_rest.levels == [0, 0.5, 1, 0.25, 0.75]
    Y = np.array([[0.25, 0.5], [0.5, 0.5], [0.25, 0]])
    for bc in (functions, BudgetConstraints.from_dict(functions.to_dict(), factors)):
        ((cost, _, _),) = budget_cost(bc)(Y, params)
        assert cost.tolist() == [3 + 20 + 4, 2.5 + 0 + 4, 7.5 + 60 + 4]
    components = [CostComponent("f", "execution", 0, "sequential", {"M3": [0, 40, 80]}), *components[1:]]
    message = (
        "The levels of the mixture factors 'M1', 'M2' leave mixture_rest 'M3' the values 0.25, 0.75, which are not "
        "its levels and have no cost in its tables: a run with such a value stops the optimization with an error, "
        "so add them as levels unless a constraint rules those runs out"
    )
    with pytest.warns(UserWarning, match=re.escape(message)):
        arrays = BudgetConstraints([Resource("r", 100, components)], factors, mixture_rest=rest)
    with pytest.raises(ValueError, match=re.escape("Run 0 has the value 0.25 for 'M3'")):
        budget_cost(arrays)(Y, params)

    # Sixths add up with rounding errors, but leave no other values than sixths
    sixths = [i / 6 for i in range(7)]
    three = [Factor(name, type="mixture", levels=sixths) for name in ("M1", "M2", "M4")]
    components = [CostComponent("f", "execution", 0, "sequential", {"M3": lambda c: c})]
    bc = BudgetConstraints(
        [Resource("r", 100, components)], three, mixture_rest=Factor("M3", type="mixture", levels=sixths)
    )
    assert bc.mixture_rest.levels == sixths

    # Levels within 1e-9 of each other in coded units, or the same label within rounding, would get the same costs: a
    # factor with costs must not have them, nor the mixture factors when the implied component has costs. Without
    # costs they are allowed
    close = [Factor("C", type="continuous", min=-1, max=1, levels=[0, 5e-10, 1])]
    components = [CostComponent("c", "execution", 0, "sequential", {"C": [2, 7, 9]})]
    with pytest.raises(ValueError, match=re.escape("factor 'C': the levels 0, 5e-10 are within rounding")):
        BudgetConstraints([Resource("r", 10, components)], close)
    BudgetConstraints([Resource("r", 10, [CostComponent("c", "execution", 1)])], close)
    wide = [Factor("W", type="continuous", min=0, max=1000, levels=[0, 8e-7, 1000])]
    components = [CostComponent("c", "execution", 0, "sequential", {"W": [2, 7, 9]})]
    with pytest.raises(ValueError, match=re.escape("factor 'W': the levels 0, 8e-07 are within rounding")):
        BudgetConstraints([Resource("r", 10, components)], wide)
    tiny = [Factor(name, type="mixture", levels=[0, 7.5e-10, 1]) for name in ("M1", "M2")]
    components = [CostComponent("c", "execution", 0, "sequential", {"M3": 1})]
    rest = Factor("M3", type="mixture", levels=[0, 1])
    with pytest.raises(ValueError) as e:
        BudgetConstraints([Resource("r", 10, components)], tiny, mixture_rest=rest)
    for name in ("M1", "M2"):
        assert f"mixture factor '{name}': the levels 0, 7.5e-10 are within rounding" in str(e.value), str(e.value)

    # Levels 7.5e-10 apart in the mixture factors leave mixture_rest remainders that close; merged, they would add up
    # over the factors and lose one
    mix = [Factor(f"A{i}", type="mixture", levels=[0, 0.25 if i % 2 == 0 else 0.25000000075, 1]) for i in range(4)]
    remainders = "0.2499999985, 0.24999999925, 0.4999999985, 0.49999999925, 0.5, 0.74999999925, 0.75"
    with pytest.raises(ValueError, match=re.escape(f"factor 'M3': the levels {remainders} are within rounding")):
        BudgetConstraints([Resource("r", 10, components)], mix, mixture_rest=rest)

    # The remainders are those the walk computes: 0.25 and 0.25000000000075 leave 0.75, within 1e-9 of a level of R,
    # but also 0.74999999999925, which is not. A number adds it as a level; a table names it, and so does the run
    mix = [Factor(f"M{i}", type="mixture", levels=[0, level, 1]) for i, level in enumerate((0.25, 0.25000000000075))]
    rest = Factor("R", type="mixture", levels=[0, 0.7500000009995, 1])
    params, run = create_parameters(mix, None), np.array([[0, 0.25000000000075]])
    component = CostComponent("c", "execution", 0, "sequential", {"R": 1})
    number = BudgetConstraints([Resource("r", 10, [component])], mix, mixture_rest=rest)
    ((cost, _, _),) = budget_cost(number)(run, params)
    assert cost.tolist() == [1]
    component = CostComponent("c", "execution", 0, "sequential", {"R": [1, 2, 3]})
    with pytest.warns(UserWarning, match=re.escape("'R' the values 0.499999999999, 0.749999999999, which")):
        table = BudgetConstraints([Resource("r", 10, [component])], mix, mixture_rest=rest)
    with pytest.raises(ValueError, match=re.escape("Run 0 has the value 0.749999999999 for 'R'")):
        budget_cost(table)(run, params)

    # Random mixture levels within 1e-12 or 1e-9 of round values, a number as the cost of the rest: every run the
    # levels allow is costed (or the levels are reported when the constraints are built)
    rng = np.random.default_rng(3)
    offsets = [0, 7.5e-13, 1e-12, 5e-10, 9.995e-10, 1e-9, 1.0003e-9, 2e-9]

    def near(values):
        return [float(v + rng.choice(offsets) * rng.choice([-1, 1])) for v in values]

    round_values = [0.25, 0.5, 0.2, 0.4]
    resources = [Resource("r", 1e9, [CostComponent("c", "execution", 0, "sequential", {"R": 1})])]
    for _ in range(400):
        mix = [
            Factor(f"M{i}", type="mixture", levels=sorted({0, 1, *near(rng.choice(round_values, 2))}))
            for i in range(int(rng.integers(2, 4)))
        ]
        rest = Factor("R", type="mixture", levels=sorted({0, 1, *near(1 - rng.choice(round_values, 3))}))
        try:
            bc = BudgetConstraints(resources, mix, mixture_rest=rest)
        except ValueError:
            continue
        fn, params = budget_cost(bc), create_parameters(mix, None)
        for run in itertools.product(*[np.asarray(m.coords_)[:, 0] for m in mix]):
            remainder = 1.0
            for value in run:
                remainder -= value
            if remainder >= -1e-9:
                fn(np.array([run]), params)


#######################################################################
# Input forms
#######################################################################


def write_workbook(path, sheets):
    """A workbook in the layout of the cost function framework: per sheet, the per-level rows and the grids."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for factor, (levels, rows, grids) in sheets.items():
        ws = wb.create_sheet(factor)
        if len(rows) > 0:
            ws.append([None, *levels])
            for name, values in rows.items():
                ws.append([name, *(float(v) for v in values)])
            ws.append([])
        for name, grid in grids.items():
            ws.append([name, *levels])
            for level, row in zip(levels, grid, strict=True):
                ws.append([level, *(float(v) for v in row)])
            ws.append([])
    wb.save(path)


def shuffled(table, levels):
    """A table labelled by the levels, with its levels in another order."""
    order = [2, 0, 1]
    labels = [levels[i] for i in order]
    if table.ndim == 1:
        return pd.Series(table[order], index=labels)
    return pd.DataFrame(table[np.ix_(order, order)], index=labels, columns=labels)


def test_cost_forms(tmp_path):
    """Numbers and arrays, labelled tables, functions and a workbook give the same costs, also after to_dict and
    from_dict."""
    factors = [
        Factor("A", type="categorical", levels=["x", "y", "z"]),
        Factor("T", type="continuous", min=20, max=60, levels=[20, 40, 60]),
        Factor("B", type="continuous", min=1, max=3),
        Factor("C", type="categorical", levels=["1", "2", "3.5"]),
    ]
    a, t, b, c = ["x", "y", "z"], [20, 40, 60], [1.0, 2.0, 3.0], ["1", "2", "3.5"]
    grid = np.array([[1, 3, 5], [2, 1, 4], [6, 2, 1]], dtype=float)
    heat_t = np.array([v / 2 for v in t])
    change_t = np.array([[abs(v - w) / 4 for w in t] for v in t])
    run_b, run_t = np.array([2 * v for v in b]), np.array([v / 20 for v in t])
    clean_a, use_a = np.array([1, 2, 3], dtype=float), np.array([5, 0, 2], dtype=float)
    use_c = np.array([4, 1, 7], dtype=float)

    def build(time_costs, money_costs, workbooks=(None, None)):
        return BudgetConstraints(
            [
                Resource(
                    "time",
                    budget=[60, 60, 60],
                    workbook=workbooks[0],
                    components=[
                        CostComponent("heat", "startup", aggregation="parallel", costs=time_costs["heat"]),
                        CostComponent("change", "transition", aggregation="parallel", costs=time_costs["change"]),
                        CostComponent("run", "execution", 3, "sequential", costs=time_costs["run"]),
                        CostComponent("clean", "shutdown", aggregation="parallel", costs=time_costs["clean"]),
                    ],
                ),
                Resource(
                    "money",
                    budget=200,
                    workbook=workbooks[1],
                    components=[
                        CostComponent("setup", "startup", 10),
                        CostComponent("use", "execution", aggregation="sequential", costs=money_costs["use"]),
                    ],
                ),
            ],
            factors,
        )

    arrays = build(
        {
            "heat": {"T": heat_t, "A": 4},
            "change": {"T": change_t, "A": grid, "C": grid},
            "run": {"B": run_b, "T": run_t},
            "clean": {"A": clean_a},
        },
        {"use": {"A": use_a, "C": use_c}},
    )
    labelled = build(
        {
            "heat": {"T": shuffled(heat_t, t), "A": shuffled(np.full(3, 4.0), a)},
            "change": {"T": shuffled(change_t, t), "A": shuffled(grid, a), "C": shuffled(grid, c)},
            "run": {"B": shuffled(run_b, b), "T": shuffled(run_t, t)},
            "clean": {"A": shuffled(clean_a, a)},
        },
        {"use": {"A": shuffled(use_a, a), "C": shuffled(use_c, c)}},
    )
    functions = build(
        {
            "heat": {"T": lambda v: v / 2, "A": lambda v: 4},
            "change": {
                "T": lambda v, w: abs(v - w) / 4,
                "A": lambda v, w: grid[a.index(v), a.index(w)],
                "C": lambda v, w: grid[c.index(v), c.index(w)],
            },
            "run": {"B": lambda v: 2 * v, "T": lambda v: v / 20},
            "clean": {"A": lambda v: clean_a[a.index(v)]},
        },
        {"use": {"A": lambda v: use_a[a.index(v)], "C": lambda v: use_c[c.index(v)]}},
    )
    # In the workbook, the levels of C are typed as numbers, and those of B are stored as text
    write_workbook(
        tmp_path / "time.xlsx",
        {
            "A": (a, {"heat": [4, 4, 4], "clean": clean_a}, {"change": grid}),
            "T": (t, {"heat": heat_t, "run": run_t}, {"change": change_t}),
            "B": (["1", "2", "3.0"], {"run": run_b}, {}),
            "C": ([1, 2, 3.5], {}, {"change": grid}),
        },
    )
    write_workbook(tmp_path / "money.xlsx", {"A": (a, {"use": use_a}, {}), "C": ([1, 2, 3.5], {"use": use_c}, {})})
    empty = {"heat": None, "change": None, "run": None, "clean": None}
    workbook = build(empty, {"use": None}, (tmp_path / "time.xlsx", tmp_path / "money.xlsx"))

    # The same costs on random designs, for every form and after a round trip through to_dict
    forms = [arrays, labelled, functions, workbook]
    forms += [BudgetConstraints.from_dict(bc.to_dict(), factors) for bc in forms]
    assert all(bc.to_dict() == arrays.to_dict() for bc in forms)
    params = create_parameters(factors, None)
    rng = np.random.default_rng(42)
    fns = [budget_cost(bc) for bc in forms]
    for n in (1, 5, 12, 30):
        Y = encoded(factors, rng.integers(0, 3, (n, 4)), params)
        expected = fns[0](Y, params)
        for fn in fns[1:]:
            for (cost, m, _), (cost0, m0, _) in zip(fn(Y, params), expected, strict=True):
                np.testing.assert_array_equal(cost, cost0)
                assert m == m0

    # Read back by label: with the levels of the factors in another order (tables per level and grids), the same runs
    # cost the same
    turned = [
        Factor("A", type="categorical", levels=["z", "x", "y"]),
        Factor("T", type="continuous", min=20, max=60, levels=[60, 20, 40]),
        factors[2],
        Factor("C", type="categorical", levels=["2", "3.5", "1"]),
    ]
    runs = rng.integers(0, 3, (30, 4))
    position = np.array([[1, 2, 0], [1, 2, 0], [0, 1, 2], [2, 0, 1]])  # Per factor, where each level went
    turned_runs = np.stack([position[j, runs[:, j]] for j in range(4)], axis=1)
    read_back = BudgetConstraints.from_dict(json.loads(json.dumps(arrays.to_dict())), turned)
    turned_params = create_parameters(turned, None)
    costs = budget_cost(read_back)(encoded(turned, turned_runs, turned_params), turned_params)
    for (cost, m, _), (cost0, m0, _) in zip(costs, fns[0](encoded(factors, runs, params), params), strict=True):
        np.testing.assert_array_equal(cost, cost0)
        assert m == m0

    # The description is plain JSON, also for levels given as an array of integers
    mixture = [Factor("M1", type="mixture", levels=np.array([0, 1]))]
    rest = Factor("M2", type="mixture", levels=np.array([0, 1]))
    resource = Resource("money", 100, [CostComponent("use", "execution", 0, "sequential", {"M1": 2, "M2": [0, 8]})])
    bc = BudgetConstraints([resource], mixture, mixture_rest=rest)
    read_back = BudgetConstraints.from_dict(json.loads(json.dumps(bc.to_dict())), mixture)
    mixture_params = create_parameters(mixture, None)
    for constraints in (bc, read_back):
        ((cost, _, _),) = budget_cost(constraints)(np.array([[0.0], [1.0]]), mixture_params)
        assert cost.tolist() == [2 + 8, 2 + 0]


def test_level_labels(tmp_path):
    """Labels in tables and workbooks denote the levels: numbers within rounding, text as stored."""
    use_c = np.array([4, 1, 7], dtype=float)
    grid = np.array([[1, 3, 5], [2, 1, 4], [6, 2, 1]], dtype=float)

    # Labels denote the levels within rounding of the factor's own size: tiny levels are told apart, and what
    # rounding leaves of 0 still denotes 0
    computed = [-0.3 + 0.1 * i for i in range(7)]
    assert 0 < abs(computed[3]) < 1e-15
    for levels, labels in (
        ([1e-10, 2e-10, 5e-10], [5e-10, 1e-10, 2e-10]),
        ([-0.3, 0.0, 0.3], [computed[6], computed[0], computed[3]]),
    ):
        factor = [Factor("A", type="continuous", min=levels[0], max=levels[2], levels=levels)]
        component = CostComponent("c", "execution", 0, "sequential", {"A": pd.Series([3, 1, 2], index=labels)})
        fn = budget_cost(BudgetConstraints([Resource("r", 10, [component])], factor))
        Y = np.array([[factor[0].normalize(v)] for v in levels])
        assert fn(Y, create_parameters(factor, None))[0][0].tolist() == [1, 2, 3]

    # Labels stored as text stay as they are: years and long codes in a grid and in a row, decimals that are the same
    # number, and a level that reads as an empty cell
    codes, decimals = ["2020", "10000000001", "10000000002"], ["1.1", "1.10", "None"]
    text_factors = [Factor(n, type="categorical", levels=v) for n, v in (("Y", codes), ("V", decimals))]

    def text_constraints(workbook=None, costs=None):
        costs = costs or {"use": None, "change": None}
        components = [
            CostComponent("use", "execution", aggregation="sequential", costs=costs["use"]),
            CostComponent("change", "transition", aggregation="sequential", costs=costs["change"]),
        ]
        return BudgetConstraints([Resource("r", 100, components, workbook=workbook)], text_factors)

    path = tmp_path / "text.xlsx"
    write_workbook(path, {n: (v, {"use": use_c}, {"change": grid}) for n, v in (("Y", codes), ("V", decimals))})
    inline = text_constraints(costs={"use": {"Y": use_c, "V": use_c}, "change": {"Y": grid, "V": grid}})
    assert text_constraints(path).to_dict() == inline.to_dict()

    # A number that stands for several levels is reported
    write_workbook(path, {"V": ([1.1, "None"], {"use": [4, 7]}, {})})
    with pytest.raises(ValueError, match=re.escape("the labels use 1.1 for several levels: ['1.1', '1.10']")):
        text_constraints(path)


#######################################################################
# Wrong input
#######################################################################


def test_problems_reported_together(tmp_path):
    """A description with many different mistakes raises one error that names each of them."""
    factors = [
        Factor("A", type="categorical", levels=["x", "y", "z"]),
        Factor("T", type="continuous", min=20, max=60, levels=[20, 40, 60]),
    ]
    write_workbook(
        tmp_path / "time.xlsx",
        {
            "A": (["x", "y", "w"], {"heat": [1, 1, 1]}, {}),
            "T": ([20, 40, 60], {"heatng": [1, 2, 3]}, {}),
            "Z": ([1, 2], {"heat": [1, 1]}, {}),
        },
    )

    # A workbook whose tables are wrong in every way the reader checks, one table each
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "A"
    for row in (
        [None, "x", "y", "z"],
        [None, 1, 2, 3],  # A row without a name
        [],
        [None, "x", "y", "z"],
        ["fuel", 1, 2, 3, 4],  # A value in a column without a label
        [],
        [None, "x", "y", "z"],
        ["fuel", 1, "two", 3],  # A cell that is not a number
        [],
        ["swap", "x", "y", "z"],
        ["x", 0, 1, 1],
        ["y", 1, 0, 1],
        ["w", 1, 1, 0],  # The side differs from the top
        [],
        [None, "x", "y", "z"],
        ["fuel", 1, 2, 3],
        [],
        [None, "x", "y", "z"],
        ["fuel", 1, 2, 3],  # The same component again
    ):
        ws.append(row)
    wb.save(tmp_path / "money.xlsx")
    sheet_a = "sheet 'A' of " + str(tmp_path / "money.xlsx")
    (tmp_path / "text.xlsx").write_text("not a workbook")

    resources = [
        Resource(
            "time",
            budget=[60, 60, 60],
            workbook=tmp_path / "time.xlsx",
            components=[
                CostComponent("heat", "startup", aggregation="parallel", costs={"Q": 1}),
                CostComponent("run", "execution", costs={"T": [1, 2, 3]}),
                CostComponent("cool", "shutdwn"),
                CostComponent("negative", "execution", aggregation="sequential", costs={"T": [-1, 0, 1]}),
                CostComponent("base", "execution", -5, "sequential", costs={"T": [1, 2, 3]}),
                CostComponent("function", "execution", aggregation="sequential", costs={"T": lambda v: 1 / (v - 40)}),
            ],
        ),
        Resource(
            "money",
            budget=[10, 20],
            workbook=tmp_path / "money.xlsx",
            components=[
                CostComponent("fuel", "execution", aggregation="sequential", costs={"A": 1}),
                CostComponent(
                    "repeat",
                    "execution",
                    aggregation="sequential",
                    costs={"A": pd.Series([1, 2, 3, 4], index=["x", "y", "z", "x"])},
                ),
                CostComponent("grid", "transition", aggregation="sequential", costs={"T": [1, 2, 3]}),
                CostComponent("short", "execution", aggregation="sequential", costs={"T": [1, 2]}),
                CostComponent("nan", "execution", aggregation="sequential", costs={"T": [1, np.nan, 3]}),
            ],
        ),
        Resource("material", budget=[None, 0, None], workbook=tmp_path / "missing.xlsx", components=[]),
        Resource("paper", budget=10, workbook=tmp_path / "text.xlsx", components=[]),
        Resource("energy", budget=[], components=[]),
    ]
    with pytest.raises(ValueError) as e:
        BudgetConstraints(resources, factors)
    message = str(e.value)
    expected = (
        "unknown factor 'Q'",
        "component 'run': has factor costs, so it needs an aggregation",
        "unknown category 'shutdwn'",
        "costs must not be negative",
        "the base cost plus the smallest possible factor part is -4",
        "the function raises ZeroDivisionError: division by zero at level 40",
        "resource 'money': has 2 budgets, but must have one, or one per partition (3)",
        "resource 'material': the first budget must be a number",
        "the budget of partition 1 must be a positive number, but is 0",
        "resource 'energy': has no budgets",
        "the workbook " + str(tmp_path / "missing.xlsx") + " does not exist",
        "resource 'paper': the workbook " + str(tmp_path / "text.xlsx") + " cannot be read",
        "the sheet 'Z' of " + str(tmp_path / "time.xlsx") + " is not a factor",
        "encountered 'heatng' on sheet 'T' of "
        + str(tmp_path / "time.xlsx")
        + ", which is not a component of resource 'time'",
        "factor 'A': the labels miss the levels ['z']",
        "the labels ['w'] are not levels of the factor",
        f"{sheet_a}: a table without labels in its top row or its first column",
        f"{sheet_a}: a value in a column without a label",
        f"{sheet_a}: the first table has cells that are not numbers",
        f"{sheet_a}: the grid 'swap' must have the same levels down its side as across its top",
        f"{sheet_a}: the component 'fuel' appears twice",
        "component 'fuel': factor 'A' has costs both in the workbook and in costs",
        "component 'repeat', factor 'A': the labels repeat the levels ['x']",
        "component 'grid', factor 'T': the array has shape (3,), but must have shape (3, 3)",
        "component 'short', factor 'T': the array has shape (2,), but must have shape (3,)",
        "component 'nan', factor 'T': the costs must be finite numbers",
    )
    for problem in expected:
        assert problem in message, f"{problem!r} not in\n{message}"
    assert message.startswith(f"The budget constraints have {len(expected)} problem(s)"), message

    # A base cost that cancels the factor part exactly is not negative, though a plain sum can round below 0
    eight = [Factor(f"F{i}", type="categorical", levels=["x", "y"]) for i in range(8)]
    component = CostComponent("c", "execution", -0.8, "sequential", {f"F{i}": 0.1 for i in range(8)})
    assert BudgetConstraints([Resource("r", 1, [component])], eight).component_min_costs[0] == 0

    # A large base cost does not hide a negative cost per run in its rounding
    two_levels = [Factor("F0", type="categorical", levels=["x", "y"])]
    for base, costs, negative in ((-1e9, [1e9 + 2, 1e9 - 0.5], "-0.5"), (-(2.0**53), [2.0**53 + 8, 2.0**53 - 1], "-1")):
        component = CostComponent("c", "execution", base, "parallel", {"F0": costs})
        with pytest.raises(ValueError, match=re.escape(f"smallest possible factor part is {negative},")):
            BudgetConstraints([Resource("r", 1, [component])], two_levels)

    # Nothing decides where a partition starts if every resource carries its budget over
    resources = [Resource("time", budget=[60, None]), Resource("money", budget=100)]
    with pytest.raises(ValueError, match="partition 1 has no budget of its own in any resource"):
        BudgetConstraints(resources, factors)


def test_factors_must_match():
    """The factors given to create_parameters must be those of the budget constraints."""

    # The factors given to create_parameters must be those of the constraints, the implied mixture component aside
    def built(max_b=10, type_b="continuous"):
        return [
            Factor("A", type="categorical", levels=["x", "y"]),
            Factor("B", type=type_b, min=0, max=max_b),
            Factor("M1", type="mixture", levels=[0, 0.5, 1]),
            Factor("M2", type="mixture", levels=[0, 0.5, 1]),
        ]

    rest = Factor("M3", type="mixture", levels=[0, 0.5, 1])
    resources = [Resource("r", 10, [CostComponent("c", "execution", 0, "sequential", {"A": 1, "M3": 2})])]
    constraints = BudgetConstraints(resources, built(), mixture_rest=rest)
    for factors, problem in (
        ([*built()[:1], built(20)[1], *built()[2:]], "factor 1 ('B') has max 20 in the parameters and 10 in"),
        ([*built()[1::-1], *built()[2:]], "factor 0 ('A') has name 'B' in the parameters and 'A' in"),
        (built()[:3], "factor 3 ('M2') of the budget constraints is not in the parameters"),
        (built(), None),
        (built(type_b="cont"), None),
    ):
        params = create_parameters(factors, None)
        fn = budget_cost(constraints)
        if problem is None:
            fn(params.prior, params)
        else:
            with pytest.raises(ValueError, match=re.escape(problem)):
                fn(params.prior, params)

    # Also for one cost function given other factors with the same prior (here none)
    fn = budget_cost(constraints)
    params = create_parameters(built(), None)
    fn(params.prior, params)
    params = create_parameters([*built()[:1], built(20)[1], *built()[2:]], None)
    with pytest.raises(ValueError, match=re.escape("factor 1 ('B') has max 20 in the parameters")):
        fn(params.prior, params)


#######################################################################
# Inside CODEX
#######################################################################


def test_codex_snapshot():
    """The example: a cost-optimal design with daily time budgets, a money budget and a prior."""
    ref = load_reference("doe_cost_optimal/partitioned_budget")
    set_seed(42)

    factors = [
        Factor("temperature", type="continuous", min=150, max=200, levels=[150, 175, 200]),
        Factor("duration", type="continuous", grouped=False, min=10, max=30),
        Factor("atmosphere", type="categorical", levels=["nitrogen", "argon", "air"]),
    ]
    assert [str(f.name) for f in factors] == ref["factor_names"]

    model = partial_rsm_names({"temperature": "quad", "duration": "quad", "atmosphere": "tfi"})
    Y2X = model2Y2X(model, factors)
    assert list(model.shape) == ref["model_shape"]

    metric = Dopt()
    prior = pd.DataFrame(
        [[175, 20, "nitrogen"], [200, 20, "nitrogen"]], columns=["temperature", "duration", "atmosphere"]
    )

    def change_temperature(a, b):
        return (b - a) / 2 if b > a else a - b

    purge = pd.DataFrame(
        [[0, 15, 10], [20, 0, 10], [25, 25, 0]],
        index=["nitrogen", "argon", "air"],
        columns=["nitrogen", "argon", "air"],
    )
    time_resource = Resource(
        "time",
        unit="min",
        budget=[300, *[480] * 5],
        components=[
            CostComponent(
                "heat_up",
                category="startup",
                aggregation="parallel",
                costs={"temperature": lambda t: change_temperature(20, t), "atmosphere": 15},
            ),
            CostComponent(
                "changeover",
                category="transition",
                aggregation="parallel",
                costs={"temperature": change_temperature, "atmosphere": purge},
            ),
            CostComponent("stabilise", category="transition", base_cost=5),
            CostComponent(
                "treatment",
                category="execution",
                base_cost=10,
                aggregation="sequential",
                costs={"duration": lambda d: d},
            ),
            CostComponent(
                "cool_down",
                category="shutdown",
                aggregation="parallel",
                costs={"temperature": lambda t: change_temperature(t, 60)},
            ),
        ],
    )
    money_resource = Resource(
        "money",
        unit="EUR",
        budget=2500,
        components=[
            CostComponent("furnace_day", category="startup", base_cost=150),
            CostComponent(
                "consumables",
                category="execution",
                base_cost=10,
                aggregation="sequential",
                costs={"atmosphere": pd.Series([20, 45, 0], index=["nitrogen", "argon", "air"])},
            ),
        ],
    )
    budget_constraints = BudgetConstraints([time_resource, money_resource], factors)
    cost_fn = budget_cost(budget_constraints)

    nsims = 10
    nreps = 1
    fn = default_fn(nsims, factors, cost_fn, metric, Y2X)
    params = create_parameters(factors, fn, prior=prior)

    Y, state = create_cost_optimal_codex_design(params, nsims=nsims, nreps=nreps, validate=True)
    costmap = cost_fn.costmap(state.Y)

    assert list(Y.shape) == ref["Y_shape"]
    assert Y.columns.tolist() == ref["Y_columns"]
    np.testing.assert_allclose(state.metric, ref["metric"], rtol=1e-6)
    assert len(state.Y) == ref["n_experiments"]
    assert_frame_equal(Y, {"shape": ref["Y_shape"], "columns": ref["Y_columns"], "data": ref["Y_values"]})
    assert costmap.partition_ids.tolist() == ref["partition_ids"]
    np.testing.assert_allclose(state.cost_Y, ref["cost_Y"], rtol=1e-6)

    # Sent to another process (parallel generation), the cost function computes the same costs and costmap, and
    # they are read-only there too
    restored = ForkingPickler.loads(ForkingPickler.dumps(cost_fn))
    for (c, m, i), (rc, rm, ri) in zip(cost_fn(state.Y, params), restored(state.Y, params), strict=True):
        np.testing.assert_array_equal(rc, c)
        assert rm == m
        np.testing.assert_array_equal(ri, i)
        assert not rc.flags.writeable and not ri.flags.writeable
    restored_costmap = restored.costmap(state.Y)
    np.testing.assert_array_equal(restored_costmap.costs, costmap.costs)
    np.testing.assert_array_equal(restored_costmap.partition_ids, costmap.partition_ids)
