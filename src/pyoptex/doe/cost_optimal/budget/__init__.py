"""
The cost function framework: a cost function built from a description of
resources, partitioned budgets and startup, transition, execution and shutdown
cost components, without writing a cost function.
"""

# ruff: noqa: F401
from .cost import budget_cost
from .resources import BudgetConstraints, CostComponent, Resource
