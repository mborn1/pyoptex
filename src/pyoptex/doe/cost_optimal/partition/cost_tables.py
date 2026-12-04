"""
Module converting the costs of the cost function framework into tables per level,
and reading them from a workbook.
"""

import math
import os
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from ..utils import Factor


def level_values(factor: Factor) -> list:
    """
    The levels of a factor in real units, in the order the cost tables follow,
    as plain numbers and strings.

    Parameters
    ----------
    factor : :py:class:`Factor <pyoptex.doe.cost_optimal.utils.Factor>`
        The factor.

    Returns
    -------
    levels : list
        The categories of a categorical factor, the levels of a continuous
        factor or mixture component (minimum, middle and maximum when none
        are given).
    """
    if factor.is_categorical or factor.levels is not None:
        return [v.item() if isinstance(v, np.generic) else v for v in factor.levels]
    return [float(v) for v in factor.denormalize(np.asarray(factor.coords_)[:, 0])]


def _is_number(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool)


def _scale(values: Sequence) -> float:
    """The largest number in size among the levels of a factor, 0 without numbers."""
    return max((abs(float(v)) for v in values if _is_number(v)), default=0.0)


def _same_label(label: Any, value: Any, scale: float) -> bool:
    """
    Whether a label in a table denotes a level (or two labels the same one): numbers within rounding of the
    factor's levels, the largest of which has size `scale`, anything else by equality. A number and a text are
    the same when the text reads as that number, since Excel stores a typed 1 as a number; two texts only when
    they are equal.
    """
    if isinstance(label, str) != isinstance(value, str):
        try:
            label, value = (float(v) if isinstance(v, str) else v for v in (label, value))
        except ValueError:
            return False
    if _is_number(label) and _is_number(value):
        return math.isclose(label, value, rel_tol=1e-9, abs_tol=1e-9 * scale)
    return bool(label == value)


def _label_order(labels: Sequence, values: Sequence, what: str) -> tuple[list[int] | None, list[str]]:
    """The position of each level among the labels, or the problems with the labels."""
    scale = _scale(values)
    order, missing, repeated = [], [], []
    for v in values:
        matches = [i for i, label in enumerate(labels) if _same_label(label, v, scale)]
        order.append(matches[0] if len(matches) == 1 else -1)
        if len(matches) == 0:
            missing.append(v)
        elif len(matches) > 1:
            repeated.append(v)
    problems = []
    unknown = [label for label in labels if not any(_same_label(label, v, scale) for v in values)]
    if len(missing) > 0:
        problems.append(f"the {what} miss the levels {missing}")
    if len(repeated) > 0:
        problems.append(f"the {what} repeat the levels {repeated}")
    if len(unknown) > 0:
        problems.append(f"the {what} {unknown} are not levels of the factor (levels {list(values)})")
    for label in labels:
        several = [v for v in values if _same_label(label, v, scale)]
        if len(several) > 1:
            problems.append(f"the {what} use {label!r} for several levels: {several}")
    return (order if len(problems) == 0 else None), problems


def cost_table(entry: Any, values: Sequence, transition: bool) -> tuple[np.ndarray | None, list[str]]:
    """
    Convert one cost entry of a factor into its table.

    Parameters
    ----------
    entry : float or np.array(1d or 2d) or pd.Series or pd.DataFrame or func
        A number (the same cost for every level, or for every change of level
        of a transition), an array in level order, a table labelled by the
        levels, or a function of the level (or of the from-level and to-level)
        in real units.
    values : list
        The levels of the factor in real units.
    transition : bool
        Whether the entry belongs to a transition component.

    Returns
    -------
    table : np.array(1d or 2d) or None
        The cost per level, or per from-level (rows) and to-level (columns).
        None if the entry has a problem.
    problems : list(str)
        A description of each problem with the entry.
    """
    k = len(values)
    shape = (k, k) if transition else (k,)

    if _is_number(entry):
        # The same cost for every level, or for every change of level
        table = np.full(shape, float(entry))
        if transition:
            np.fill_diagonal(table, 0.0)

    elif isinstance(entry, pd.DataFrame):
        if not transition:
            return None, ["a table with rows and columns is only for a transition component; give a Series"]
        rows, row_problems = _label_order(list(entry.index), values, "row labels")
        cols, col_problems = _label_order(list(entry.columns), values, "column labels")
        if rows is None or cols is None:
            return None, row_problems + col_problems
        table = np.asarray(entry.to_numpy()[np.ix_(rows, cols)], dtype=object)

    elif isinstance(entry, pd.Series):
        if transition:
            return None, ["a Series has one cost per level; a transition component needs a DataFrame"]
        order, problems = _label_order(list(entry.index), values, "labels")
        if order is None:
            return None, problems
        table = np.asarray(entry.to_numpy()[order], dtype=object)

    elif isinstance(entry, (np.ndarray, list, tuple)):
        table = np.asarray(entry, dtype=object)
        if table.shape != shape:
            return None, [f"the array has shape {table.shape}, but must have shape {shape}, in the order of the levels"]

    elif callable(entry):
        f: Callable = entry
        table = np.empty(shape, dtype=object)
        problems = []
        for idx in np.ndindex(*shape):
            args = [values[i] for i in idx]
            try:
                table[idx] = f(*args)
            except Exception as e:  # Reported with the level it failed on
                problems.append(f"the function raises {type(e).__name__}: {e} at {_at(args)}")
        if len(problems) > 0:
            return None, problems
        bad = [_at([values[i] for i in idx]) for idx in np.ndindex(*shape) if not is_finite_number(table[idx])]
        if len(bad) > 0:
            return None, [f"the function returns a value that is not a finite number at {', '.join(bad)}"]

    else:
        return None, [f"a cost must be a number, an array, a Series or DataFrame, or a function, not {type(entry)}"]

    # Every cost is a finite, non-negative number
    if not all(is_finite_number(v) for v in table.flat):
        return None, ["the costs must be finite numbers"]
    table = table.astype(np.float64)
    if np.any(table < 0):
        return None, [f"the costs must not be negative, but the smallest is {table.min():g}"]
    return table, []


def is_finite_number(v: Any) -> bool:
    """Whether a value is a finite real number (not a boolean)."""
    return _is_number(v) and bool(np.isfinite(float(v)))


def _at(args: list) -> str:
    return f"level {args[0]!r}" if len(args) == 1 else f"levels {args[0]!r} -> {args[1]!r}"


def _is_empty(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v.strip() == "")


def read_workbook(path: str | os.PathLike) -> tuple[dict[str, dict[str, pd.Series | pd.DataFrame]], list[str]]:
    """
    Read the cost tables of one resource from a workbook.

    Every sheet is named after a factor. Its first table has the factor's
    levels in the top row, an empty top-left cell, and one row per startup,
    execution or shutdown component, named in the first column. Every further
    table, separated by an empty row, is the grid of one transition component:
    the component's name in the top-left cell, the to-levels across the top
    and the from-levels down the side.

    Parameters
    ----------
    path : str or os.PathLike
        The workbook.

    Returns
    -------
    tables : dict(str, dict(str, pd.Series or pd.DataFrame))
        Per component name, per sheet name, the table as found: a Series
        indexed by the levels, or a DataFrame with the from-levels as index
        and the to-levels as columns.
    problems : list(str)
        A description of each problem in the workbook.
    """
    if not os.path.isfile(path):
        return {}, [f"the workbook {path} does not exist"]

    tables: dict[str, dict[str, pd.Series | pd.DataFrame]] = {}
    problems = []
    # The cells as stored: text stays text ('1.10', 'None'), and only empty cells are empty. A file that is not a
    # workbook is one more problem, so that the others are still reported
    try:
        read = pd.read_excel(path, sheet_name=None, header=None, index_col=None, dtype=object, na_filter=False)
    except Exception as e:
        return {}, [f"the workbook {path} cannot be read: {type(e).__name__}: {e}"]
    for sheet, df in read.items():
        cells = df.to_numpy(dtype=object)
        where = f"sheet {sheet!r} of {path}"

        # Tables are separated by empty rows
        empty_rows = [all(_is_empty(v) for v in row) for row in cells]
        blocks, start = [], None
        for i, empty in enumerate([*empty_rows, True]):
            if not empty and start is None:
                start = i
            elif empty and start is not None:
                blocks.append(cells[start:i])
                start = None

        for block in blocks:
            # The columns of a table are those with a label in its top row
            cols = [j for j in range(1, block.shape[1]) if not _is_empty(block[0, j])]
            labels = [block[0, j] for j in cols]
            corner = block[0, 0]
            grid = not _is_empty(corner)

            # Every row needs a name, and numbers below the labels
            names = [block[i, 0] for i in range(1, block.shape[0])]
            values = block[1:, cols] if len(cols) > 0 else np.empty((len(names), 0), dtype=object)
            if any(_is_empty(n) for n in names) or len(cols) == 0:
                problems.append(f"{where}: a table without labels in its top row or its first column")
                continue
            if any(not _is_empty(v) for v in block[0:, [j for j in range(1, block.shape[1]) if j not in cols]].flat):
                problems.append(f"{where}: a value in a column without a label")
                continue
            if not all(is_finite_number(v) for v in values.flat):
                kind = f"grid {corner!r}" if grid else "first table"
                problems.append(f"{where}: the {kind} has cells that are not numbers")
                continue

            if grid:
                # A transition grid: the component's name in the corner, from-levels down, to-levels across
                name = str(corner)
                scale = _scale(labels)
                if not (
                    len(names) == len(labels)
                    and all(_same_label(a, b, scale) for a, b in zip(names, labels, strict=True))
                ):
                    problems.append(
                        f"{where}: the grid {name!r} must have the same levels down its side as across its top, "
                        f"but has {names} and {labels}"
                    )
                    continue
                found = [(name, pd.DataFrame(values.astype(np.float64), index=names, columns=labels))]
            else:
                # One row per startup, execution or shutdown component
                found = [(str(n), pd.Series(values[i].astype(np.float64), index=labels)) for i, n in enumerate(names)]

            for name, table in found:
                if sheet in tables.get(name, {}):
                    problems.append(f"{where}: the component {name!r} appears twice")
                tables.setdefault(name, {})[str(sheet)] = table

    return tables, problems
