#!/usr/bin/env python3

# Normal imports
import os
import time

import numpy as np
import pandas as pd

try:
    from examples._log_checkpoint import log_checkpoint
except ImportError:
    log_checkpoint = lambda *args, **kwargs: None

# Library imports
from pyoptex._seed import set_seed
from pyoptex.doe.cost_optimal import Factor
from pyoptex.doe.cost_optimal.codex import create_cost_optimal_codex_design, create_parameters, default_fn
from pyoptex.doe.cost_optimal.cost import BudgetConstraints, CostComponent, Resource, budget_cost
from pyoptex.doe.cost_optimal.metric import Dopt
from pyoptex.utils.model import model2Y2X, partial_rsm_names

# Set the seed
set_seed(42)

# Define the factors of a heat treatment
factors = [
    Factor("temperature", type="continuous", min=150, max=200, levels=[150, 175, 200]),
    Factor("duration", type="continuous", grouped=False, min=10, max=30),
    Factor("atmosphere", type="categorical", levels=["nitrogen", "argon", "air"]),
]

# Create a partial response surface model
model = partial_rsm_names({"temperature": "quad", "duration": "quad", "atmosphere": "tfi"})
Y2X = model2Y2X(model, factors)
log_checkpoint("factor_names", [str(f.name) for f in factors])
log_checkpoint("model_shape", list(model.shape))

# Define the criterion for optimization
metric = Dopt()

# Define the prior design for augmentation: two runs of a pilot day
prior = pd.DataFrame([[175, 20, "nitrogen"], [200, 20, "nitrogen"]], columns=["temperature", "duration", "atmosphere"])


# Minutes to heat (1 minute per 2 degrees) or cool (1 minute per degree) the furnace
def change_temperature(a, b):
    return (b - a) / 2 if b > a else a - b


# Minutes to purge the furnace from one atmosphere to another
purge = pd.DataFrame(
    [[0, 15, 10], [20, 0, 10], [25, 25, 0]],
    index=["nitrogen", "argon", "air"],
    columns=["nitrogen", "argon", "air"],
)

# Time: the pilot day with the 300 minutes it really had (so the walk puts the prior's two runs on it;
# the new runs start on the next day), then five days of eight hours; time left on a day cannot be
# carried over
time_resource = Resource(
    "time",
    unit="min",
    budget=[300] + [480] * 5,
    components=[
        # Heat up from room temperature and fill the atmosphere at the start of a day
        CostComponent(
            "heat_up",
            category="startup",
            aggregation="parallel",
            costs={"temperature": lambda t: change_temperature(20, t), "atmosphere": 15},
        ),
        # Change temperature and atmosphere at the same time between runs, then stabilise
        CostComponent(
            "changeover",
            category="transition",
            aggregation="parallel",
            costs={"temperature": change_temperature, "atmosphere": purge},
        ),
        CostComponent("stabilise", category="transition", base_cost=5),
        # Loading plus the treatment itself
        CostComponent(
            "treatment", category="execution", base_cost=10, aggregation="sequential", costs={"duration": lambda d: d}
        ),
        # Cool down to a safe temperature at the end of a day
        CostComponent(
            "cool_down",
            category="shutdown",
            aggregation="parallel",
            costs={"temperature": lambda t: change_temperature(t, 60)},
        ),
    ],
)

# Money: one budget for the whole experiment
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

# Cost function
budget_constraints = BudgetConstraints([time_resource, money_resource], factors)
cost_fn = budget_cost(budget_constraints)

#######################################################################

# Simulation parameters
nsims = 10
nreps = 1
fn = default_fn(nsims, factors, cost_fn, metric, Y2X)
params = create_parameters(factors, fn, prior=prior)

# Create design
start_time = time.time()
Y, state = create_cost_optimal_codex_design(params, nsims=nsims, nreps=nreps, validate=True)
end_time = time.time()

# The partition (day) of every run, and the cost per budget
costmap = cost_fn.costmap(state.Y)

log_checkpoint("Y_shape", list(Y.shape))
log_checkpoint("Y_columns", Y.columns.tolist())
log_checkpoint("Y_values", Y.values.tolist())
log_checkpoint("metric", float(state.metric))
log_checkpoint("n_experiments", len(state.Y))
log_checkpoint("partition_ids", costmap.partition_ids.tolist())
log_checkpoint("cost_Y", state.cost_Y.tolist())

#######################################################################

# Write design to storage
root = os.path.split(__file__)[0]
Y.assign(day=costmap.partition_ids).to_csv(os.path.join(root, "example_partitioned_budget.csv"), index=False)
print(Y.assign(day=costmap.partition_ids))

print("Completed optimization")
print(f"Metric: {state.metric:.3f}")
print(f"Cost per budget: {np.round(state.cost_Y, 1)}")
print(f"Budgets: {state.max_cost}")
print(f"Number of experiments: {len(state.Y)}")
print(f"Execution time: {end_time - start_time:.3f}")
