"""
Module for the description of a cost function framework problem: the resources,
their budgets and their cost components.
"""

import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils import Factor
from .cost_tables import _same_label, _scale, cost_table, is_finite_number, level_values, read_workbook

CATEGORIES = ("startup", "transition", "execution", "shutdown")
AGGREGATIONS = {"sequential": 1, "parallel": 2}


@dataclass
class CostComponent:
    """
    One component of the cost of a run, such as heating up, a changeover,
    the run itself, or cleaning.

    Attributes
    ----------
    name : str
        The name of the component. In a workbook, the name of its rows or grids.
    category : str
        When the component is charged: 'startup' (the first run of a partition),
        'transition' (every run after the first of a partition, depending on the
        previous run), 'execution' (every run) or 'shutdown' (the last run of a
        partition).
    base_cost : float
        The cost of the component whatever the levels. It may be negative, as long
        as the base cost plus the smallest possible factor part is not.
    aggregation : None or str
        How the costs of the factors are combined: 'parallel' (the largest counts)
        or 'sequential' (they are added). Required when the component has factor costs.
    costs : None or dict(str, float or np.array(1d or 2d) or pd.Series or pd.DataFrame or func)
        Per factor name, its cost: a number (the same for every level; for a transition,
        for every change of level and zero when the level stays), an array in the order
        of the factor's levels (1d per level, 2d from-level by to-level), a table labelled
        by the levels (a Series, or a DataFrame with the from-levels as index and the
        to-levels as columns), or a function of the level in real units (of the from-level
        and the to-level for a transition). Factors that are left out do not take part
        in this component. All factor costs must be non-negative.
    """

    name: str
    category: str
    base_cost: float = 0.0
    aggregation: str | None = None
    costs: dict | None = None


@dataclass
class Resource:
    """
    A resource the experiment consumes, such as time, money or material,
    with its budget and its cost components.

    Attributes
    ----------
    name : str
        The name of the resource.
    budget : float or list(float or None)
        A single number for one budget for the whole experiment, or one entry
        per partition of the budget (a day, a batch of material). None means
        the partition gets what was left at the end of the previous one.
    components : list(:py:class:`CostComponent <pyoptex.doe.cost_optimal.partition.resources.CostComponent>`)
        The cost components of this resource.
    unit : str
        The unit of the resource, for display.
    workbook : None or str or os.PathLike
        A workbook with cost tables for the components, one sheet per factor:
        see :ref:`cust_cost_framework`. Each component takes the rows (or the grid)
        with its own name.
    """

    name: str
    budget: float | Sequence[float | None]
    components: Sequence[CostComponent] = field(default_factory=list)
    unit: str = ""
    workbook: str | os.PathLike | None = None


class BudgetConstraints:
    """
    The complete description of the costs and budgets of an experiment, the
    input of :py:func:`budget_cost <pyoptex.doe.cost_optimal.cost.budget_cost>`.
    All problems in the description are collected and raised as one ValueError.

    Attributes
    ----------
    factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
        The factors of the design.
    mixture_rest : None or :py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`
        The mixture component that is left out of the design, with the levels that
        were added to it.
    resource_names : list(str)
        The names of the resources.
    resource_units : list(str)
        The units of the resources.
    n_partitions : int
        The number of partitions of the budget.
    budgets : np.array(2d)
        The budget of every resource (rows) in every partition (columns),
        nan where the budget is carried over from the previous partition.
    component_names : list(str)
        The names of the components, of all resources one after the other.
    """

    def __init__(
        self, resources: Sequence[Resource], factors: Sequence[Factor], mixture_rest: Factor | None = None
    ) -> None:
        """
        Parameters
        ----------
        resources : list(:py:class:`Resource <pyoptex.doe.cost_optimal.partition.resources.Resource>`)
            The resources.
        factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
            The factors of the design.
        mixture_rest : None or :py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`
            For mixtures: the mixture component that is left out of the design
            (one minus the others), described as a mixture factor with its levels,
            so that costs can name it. If its costs are functions or numbers, the other
            values the levels of the mixture factors can leave it are added to its
            levels. A table of costs has no cost for them, which gives a warning.
        """
        problems: list[str] = []
        self.factors = list(factors)
        self.mixture_rest = mixture_rest
        self.resource_names = [str(r.name) for r in resources]
        self.resource_units = [str(r.unit) for r in resources]

        # The columns the costs refer to: the factors, and the implied mixture component
        columns = self.factors + ([mixture_rest] if mixture_rest is not None else [])
        names = [str(f.name) for f in columns]
        values = [level_values(f) for f in columns]
        if mixture_rest is not None:
            if not mixture_rest.is_mixture:
                problems.append(f"mixture_rest {mixture_rest.name!r} must be a mixture factor")
            if not any(f.is_mixture for f in self.factors):
                problems.append("mixture_rest is given, but no factor is a mixture component")
            if str(mixture_rest.name) in names[:-1]:
                problems.append(f"mixture_rest {mixture_rest.name!r} has the name of a factor")

        if len(resources) == 0:
            problems.append("there must be at least one resource")
        if len(self.factors) == 0:
            problems.append("there must be at least one factor")
        for name in {n for n in self.resource_names if self.resource_names.count(n) > 1}:
            problems.append(f"there are several resources named {name!r}")

        # Budgets
        self.budgets = self._budgets(resources, problems)
        self.n_partitions = self.budgets.shape[1]

        # Components: per component its settings, and its costs per factor as given
        components, given = [], []
        for r, resource in enumerate(resources):
            where_r = f"resource {resource.name!r}"
            comp_names = [str(c.name) for c in resource.components]
            for name in {n for n in comp_names if comp_names.count(n) > 1}:
                problems.append(f"{where_r}: there are several components named {name!r}")

            # The tables in the workbook, per component and sheet (factor)
            workbook: dict[str, dict[str, Any]] = {}
            if resource.workbook is not None:
                workbook, wb_problems = read_workbook(resource.workbook)
                problems.extend(f"{where_r}: {p}" for p in wb_problems)
                for name, sheets in workbook.items():
                    if name not in comp_names:
                        sheet_list = ", ".join(repr(s) for s in sheets)
                        problems.append(
                            f"{where_r}: encountered {name!r} on sheet {sheet_list} of {resource.workbook}, "
                            f"which is not a component of resource {resource.name!r}"
                        )
                for sheet in sorted({s for sheets in workbook.values() for s in sheets}):
                    if sheet not in names:
                        problems.append(f"{where_r}: the sheet {sheet!r} of {resource.workbook} is not a factor")

            for comp in resource.components:
                where = f"{where_r}, component {comp.name!r}"
                if comp.category not in CATEGORIES:
                    problems.append(f"{where}: unknown category {comp.category!r} (one of {list(CATEGORIES)})")
                if comp.aggregation is not None and comp.aggregation not in AGGREGATIONS:
                    problems.append(
                        f"{where}: unknown aggregation {comp.aggregation!r} (one of {list(AGGREGATIONS)} or None)"
                    )
                if not is_finite_number(comp.base_cost):
                    problems.append(f"{where}: the base cost must be a finite number, but is {comp.base_cost!r}")

                # The costs given inline and those in the workbook, per factor
                entries = dict(comp.costs or {})
                sheets = workbook.get(str(comp.name), {})
                for sheet, table in sheets.items():
                    if sheet in entries:
                        problems.append(f"{where}: factor {sheet!r} has costs both in the workbook and in costs")
                    entries[sheet] = table
                if len(entries) > 0 and comp.aggregation is None:
                    problems.append(
                        f"{where}: has factor costs, so it needs an aggregation ('parallel' or 'sequential')"
                    )

                # A sheet that is not a factor is reported above
                for fname in entries:
                    if fname not in names and fname not in sheets:
                        problems.append(f"{where}: unknown factor {fname!r} (factors are {names})")
                components.append((r, comp))
                given.append((where, {names.index(f): e for f, e in entries.items() if f in names}))

        # The implied mixture component can take values that are not its levels. Costs that are functions (or the
        # same for every level) extend to them: they are added as levels. A table cannot (a warning below)
        rest = len(self.factors)
        missing = []
        rest_entries = [entries[rest] for _, entries in given if rest in entries]
        extended = all(is_finite_number(e) or callable(e) for e in rest_entries)
        if mixture_rest is not None and mixture_rest.is_mixture and len(rest_entries) > 0:
            missing = self._missing_remainders(values[rest])
            if len(missing) > 0 and extended:
                values[rest] = values[rest] + missing
                self.mixture_rest = mixture_rest = mixture_rest._replace(levels=values[rest])
                columns[rest] = mixture_rest

        # Convert every entry into its table
        tables = []
        for (_, comp), (where, entries) in zip(components, given, strict=True):
            comp_tables = {}
            for j, entry in entries.items():
                table, entry_problems = cost_table(entry, values[j], comp.category == "transition")
                problems.extend(f"{where}, factor {names[j]!r}: {p}" for p in entry_problems)
                if table is not None:
                    comp_tables[j] = table
            tables.append(comp_tables)

        # The walk takes the first level within 1e-9 in coded units, and from_dict matches labels within 1e-9 of the
        # factor's largest level in real units, so the costs cannot tell such levels apart: a factor with costs must
        # not have them, nor the mixture factors when the implied component has costs
        costed = {j for comp_tables in tables for j, t in comp_tables.items() if np.any(t != 0)}
        for j in range(len(columns)):
            reason = "its costs cannot tell them apart"
            if j not in costed:
                if not (rest in costed and columns[j].is_mixture):
                    continue
                reason = f"the values they leave mixture_rest {names[rest]!r} cannot be told apart"
            if j == rest:
                coords = np.asarray(values[j], dtype=np.float64)
            elif columns[j].is_continuous:
                coords = np.asarray(columns[j].coords_, dtype=np.float64)[:, 0]
            else:
                continue
            scale = _scale(values[j])
            by_coord = np.argsort(coords, kind="stable")
            by_value = np.argsort(np.asarray(values[j], dtype=np.float64), kind="stable")
            pairs = [(a, b) for a, b in zip(by_coord[:-1], by_coord[1:], strict=True) if coords[b] - coords[a] < 1e-9]
            pairs += [
                (a, b)
                for a, b in zip(by_value[:-1], by_value[1:], strict=True)
                if _same_label(values[j][a], values[j][b], scale)
            ]
            if len(pairs) > 0:
                levels = sorted({int(k) for pair in pairs for k in pair})
                problems.append(
                    f"{'mixture factor' if columns[j].is_mixture and j != rest else 'factor'} {names[j]!r}: the levels "
                    f"{', '.join(f'{values[j][k]:.12g}' for k in levels)} are within rounding of each other (1e-9 in "
                    f"coded units, or 1e-9 of the factor's largest level as labels), so {reason}"
                )

        # Base cost plus the smallest possible factor part must not be negative: the exactly rounded sum, so that a base
        # cost that cancels the factor part passes, and nothing below 0 does
        self.component_min_costs = np.zeros(len(components))
        for i, ((r, comp), comp_tables) in enumerate(zip(components, tables, strict=True)):
            if not is_finite_number(comp.base_cost) or comp.aggregation not in (None, *AGGREGATIONS):
                continue
            mins = [float(t.min()) for t in comp_tables.values()] or [0.0]
            parts = mins if comp.aggregation == "sequential" else ([max(mins)] if comp.aggregation else [])
            self.component_min_costs[i] = math.fsum([comp.base_cost, *parts])
            if self.component_min_costs[i] < 0:
                problems.append(
                    f"resource {resources[r].name!r}, component {comp.name!r}: the base cost plus the smallest "
                    f"possible factor part is {self.component_min_costs[i]:g}, and must not be negative"
                )

        if len(problems) > 0:
            raise ValueError(
                f"The budget constraints have {len(problems)} problem(s):\n" + "\n".join(f"- {p}" for p in problems)
            )

        # Per component its non-zero tables by column, columns ascending: the others cost nothing and are skipped
        self.component_tables = [{j: t[j] for j in sorted(t) if np.any(t[j] != 0)} for t in tables]

        if len(missing) > 0 and not extended and any(rest in t for t in self.component_tables):
            mixture_names = ", ".join(repr(str(f.name)) for f in self.factors if f.is_mixture)
            warnings.warn(
                f"The levels of the mixture factors {mixture_names} leave mixture_rest {names[rest]!r} the values "
                f"{', '.join(f'{v:.12g}' for v in missing)}, which are not its levels and have no cost in its tables: "
                f"a run with such a value stops the optimization with an error, so add them as levels unless a "
                f"constraint rules those runs out",
                stacklevel=2,
            )

        # The arrays of the cost function, all components one after the other
        self.component_names = [str(comp.name) for _, comp in components]
        self.component_resources = np.array([r for r, _ in components], dtype=np.int64)
        self.component_categories = np.array([CATEGORIES.index(c.category) for _, c in components], dtype=np.int64)
        self.component_aggregations = np.array(
            [AGGREGATIONS.get(c.aggregation or "", 0) for _, c in components], dtype=np.int64
        )
        self.base_costs = np.array([float(c.base_cost) for _, c in components], dtype=np.float64)

        # The levels of each column, in the coordinates the cost function sees
        n_levels = np.array([len(v) for v in values], dtype=np.int64)
        max_levels = int(n_levels.max())
        self.n_levels = n_levels
        self.cost_indices = np.zeros((len(columns), max_levels), dtype=np.float64)
        for j, f in enumerate(columns):
            if f is mixture_rest:
                self.cost_indices[j, : n_levels[j]] = np.asarray(values[j], dtype=np.float64)
            elif f.is_continuous:
                self.cost_indices[j, : n_levels[j]] = np.asarray(f.coords_, dtype=np.float64)[:, 0]
            else:
                self.cost_indices[j, : n_levels[j]] = np.arange(n_levels[j])

        # The columns of those tables, -1 terminated
        self.non_zero_costs = np.full((len(components), len(columns)), -1, dtype=np.int64)
        for i, comp_tables in enumerate(self.component_tables):
            self.non_zero_costs[i, : len(comp_tables)] = list(comp_tables)

    def _missing_remainders(self, rest_levels: list) -> list[float]:
        """The remainders (one minus one level per mixture factor) that are not levels of `mixture_rest`."""
        # As the walk computes them: from 1, the levels of the mixture factors subtracted in factor order
        remainders = np.ones(1)
        for f in self.factors:
            if f.is_mixture:
                remainders = np.unique(np.subtract.outer(remainders, np.asarray(f.coords_)[:, 0]))
                remainders = remainders[remainders >= -1e-9]

        # Each tested as the walk tests it, nothing merged before. A missing one within rounding (1e-12) of one kept
        # is covered by it, as the walk takes a level within 1e-9; remainders between 1e-12 and 1e-9 apart are both
        # kept, and the check of the levels reports them
        levels = np.asarray(rest_levels, dtype=np.float64)
        missing: list[float] = []
        for r in remainders:
            if not np.any(np.abs(r - levels) < 1e-9) and (len(missing) == 0 or r - missing[-1] > 1e-12):
                missing.append(float(r))
        return missing

    @staticmethod
    def _budgets(resources: Sequence[Resource], problems: list[str]) -> np.ndarray:
        """The budget of every resource in every partition, nan where it is carried over."""
        entries: list[list] = [
            list(r.budget) if np.iterable(r.budget) and not isinstance(r.budget, str) else [r.budget] for r in resources
        ]
        n_partitions = max([len(e) for e in entries] + [1])
        budgets = np.full((len(resources), n_partitions), np.nan)
        own = np.zeros((len(resources), n_partitions), dtype=np.bool_)
        for r, (resource, e) in enumerate(zip(resources, entries, strict=True)):
            where = f"resource {resource.name!r}"
            if len(e) == 0:
                problems.append(f"{where}: has no budgets")
                own[r] = True  # Reported; no further problems about its partitions
                continue
            if len(e) not in (1, n_partitions):
                problems.append(
                    f"{where}: has {len(e)} budgets, but must have one, or one per partition ({n_partitions})"
                )
                own[r] = True  # Reported; no further problems about its partitions
                continue
            if e[0] is None:
                problems.append(f"{where}: the first budget must be a number, not carried over (None)")
            for p, b in enumerate(e):
                own[r, p] = b is not None
                if b is not None and (not is_finite_number(b) or b <= 0):
                    problems.append(f"{where}: the budget of partition {p} must be a positive number, but is {b!r}")
                elif b is not None:
                    budgets[r, p] = float(b)

        # Every partition after the first needs a budget of its own in some resource
        for p in range(1, n_partitions):
            if not np.any(own[:, p]):
                problems.append(
                    f"partition {p} has no budget of its own in any resource, so nothing decides where it starts"
                )
        return budgets

    def to_dict(self) -> dict:
        """
        A description of the constraints in plain lists and numbers, with the cost
        tables (not the functions or workbooks they came from) and the levels they
        belong to, for JSON.

        Returns
        -------
        data : dict
            The description, read back by
            :py:meth:`from_dict <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints.from_dict>`.
        """
        names = [str(f.name) for f in self.factors] + ([str(self.mixture_rest.name)] if self.mixture_rest else [])
        aggregations = {v: k for k, v in AGGREGATIONS.items()}
        resources = []
        for r, (name, unit) in enumerate(zip(self.resource_names, self.resource_units, strict=True)):
            components = []
            for i in np.flatnonzero(self.component_resources == r):
                costs = {names[j]: table.tolist() for j, table in self.component_tables[i].items()}
                components.append(
                    {
                        "name": self.component_names[i],
                        "category": CATEGORIES[self.component_categories[i]],
                        "base_cost": float(self.base_costs[i]),
                        "aggregation": aggregations.get(int(self.component_aggregations[i])),
                        "costs": costs,
                    }
                )
            budget = [None if np.isnan(b) else float(b) for b in self.budgets[r]]
            resources.append({"name": name, "unit": unit, "budget": budget, "components": components})

        mixture_rest = None
        if self.mixture_rest is not None:
            mixture_rest = {"name": str(self.mixture_rest.name), "levels": level_values(self.mixture_rest)}
        levels = {str(f.name): level_values(f) for f in self.factors}
        return {"resources": resources, "levels": levels, "mixture_rest": mixture_rest}

    @classmethod
    def from_dict(cls, data: dict, factors: Sequence[Factor]) -> "BudgetConstraints":
        """
        Build the constraints from the output of
        :py:meth:`to_dict <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints.to_dict>`.
        The costs are matched to the levels of the factors by the levels they were saved with.

        Parameters
        ----------
        data : dict
            The description.
        factors : list(:py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`)
            The factors of the design, with the same levels in any order.

        Returns
        -------
        budget_constraints : :py:class:`BudgetConstraints <pyoptex.doe.cost_optimal.partition.resources.BudgetConstraints>`
            The constraints.
        """
        levels = dict(data["levels"])
        mixture_rest = None
        if data.get("mixture_rest") is not None:
            name, levels[name] = data["mixture_rest"]["name"], data["mixture_rest"]["levels"]
            mixture_rest = Factor(name, type="mixture", levels=levels[name])

        def labelled(name: str, table: list, category: str) -> pd.Series | pd.DataFrame:
            if category == "transition":
                return pd.DataFrame(table, index=levels[name], columns=levels[name])
            return pd.Series(table, index=levels[name])

        resources = [
            Resource(
                name=r["name"],
                budget=r["budget"],
                unit=r["unit"],
                components=[
                    CostComponent(
                        name=c["name"],
                        category=c["category"],
                        base_cost=c["base_cost"],
                        aggregation=c["aggregation"],
                        costs={f: labelled(f, t, c["category"]) for f, t in c["costs"].items()},
                    )
                    for c in r["components"]
                ],
            )
            for r in data["resources"]
        ]
        return cls(resources, factors, mixture_rest=mixture_rest)
