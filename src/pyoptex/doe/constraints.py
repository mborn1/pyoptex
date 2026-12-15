"""
Module containing the constraints functions.
"""

import ast
import re
from collections.abc import Sequence

import numpy as np

from ..utils.design import encode_design


class ConstraintsFunc:
    """
    Extension of python `functools.partial` with lazy
    evaluation of the function string for the constraints.
    On first call, the function string is evaluated and the
    resulting function is cached.

    Attributes
    ----------
    fn : str or callable
        The function string to evaluate, or a callable function
        if the function has been called before.
    kwargs : dict
        The keyword arguments to pass to the function.
    evaluated : bool
        Whether the function has been evaluated. This determines
        the type of the `fn` attribute.
    script : str or None
        Set by `default_fn`: the user's script without the mixture constraint,
        which rebuilds this constraint with ``parse_constraints_script(script, factors)``;
        "" for none, None for a constraint built in Python. None on a
        `ConstraintsFunc` made elsewhere.
    """

    def __init__(self, fn, **kwargs):
        """
        Creation of the function object.

        Parameters
        ----------
        fn : str
            The function string to evaluate on first call.
        kwargs : dict
            The keyword arguments to pass to the function.
        """
        self.fn = fn
        self._fn = None
        self.kwargs = kwargs
        self.evaluated = False
        self.script = None

    def __call__(self, *args, **kwargs):
        """
        Calls the function and evaluates it if necessary.

        Parameters
        ----------
        \\*args : tuple
            The arguments to pass to the function.
        \\*\\*kwargs : dict
            The keyword arguments to pass to the function.

        Returns
        -------
        result : np.array(1d)
            The result of the function call which is a
            boolean array.
        """
        # Compile the constraints
        if not self.evaluated:
            self._fn = eval(self.fn, {"np": np})
            self.evaluated = True
        return self._fn(*args, **self.kwargs, **kwargs)

    def clear(self):
        """
        Removes the pre-compiled (and cached) function.
        """
        self._fn = None
        self.evaluated = False

    def __getstate__(self):
        """
        The state for pickling, without the compiled function (a lambda cannot be pickled):
        the unpickled object compiles its function string again on its first call.
        """
        state = self.__dict__.copy()
        state["_fn"] = None
        state["evaluated"] = False
        return state


def _check_script(script: str, col_names: Sequence[str]) -> None:
    """
    Raises a ValueError unless the rewritten constraints script only builds a constraint: factor columns,
    numbers, levels compared with == or !=, eps, abs() and the arithmetic, comparison and &, |, ~ operators.
    Python's and, or and not cannot be overridden and a chained comparison is shorthand for and, so these
    would silently give a wrong constraint, as would &, | or ~ inside a comparison, which bind tighter than
    the comparison. Anything else could run any code in the eval of the script. The script as a whole must
    be a comparison, or comparisons combined with &, | and ~, as anything else is not True or False per run.

    Parameters
    ----------
    script : str
        The script after the factor names, levels and numbers have been rewritten to Col objects.
    col_names : list(str)
        The factor names, to show the offending piece as it was written.
    """
    unary = (ast.UAdd, ast.USub, ast.Invert)
    binary = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr)
    compare = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)

    def written(node):
        # Undo the rewriting of factor names, levels, numbers and ^
        text = ast.get_source_segment(script, node)
        text = re.sub(r"Col\((\d+), factors\[\d+\], \d+\)", lambda m: f"`{col_names[int(m.group(1))]}`", text)
        text = re.sub(r"Col\(([^()]*?), None\)", r"\1", text)
        return text.replace("**", "^")

    tree = ast.parse(script, mode="eval")

    # The levels: the strings in a Col(...) on either side of a comparison with == or !=
    levels = {
        side.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        for side in (node.left, *node.comparators)
        if isinstance(side, ast.Call) and isinstance(side.func, ast.Name) and side.func.id == "Col" and side.args
    }

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BoolOp)
            or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))
            or (isinstance(node, ast.Compare) and len(node.ops) > 1)
            or (
                isinstance(node, ast.Compare)
                and any(
                    (isinstance(n, ast.BinOp) and isinstance(n.op, (ast.BitAnd, ast.BitOr)))
                    or (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Invert))
                    for side in (node.left, *node.comparators)
                    for n in ast.walk(side)
                )
            )
        ):
            raise ValueError(
                "write each comparison in parentheses and combine them with &, | or ~, e.g. (`A` > 2) & (`A` < 8)"
            )
        allowed = (
            isinstance(node, (ast.Expression, ast.Load, *unary, *binary, *compare))
            or (
                isinstance(node, ast.Constant)
                and (type(node.value) in (int, float, type(None)) or (type(node.value) is str and node in levels))
            )
            or (isinstance(node, ast.Name) and node.id in ("Col", "factors", "eps", "abs"))
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("Col", "abs")
                and not node.keywords
            )
            or (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "factors"
                and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
            )
            or (isinstance(node, ast.UnaryOp) and isinstance(node.op, unary))
            or (isinstance(node, ast.BinOp) and isinstance(node.op, binary))
            or (isinstance(node, ast.Compare) and isinstance(node.ops[0], compare))
        )
        if not allowed:
            raise ValueError(
                "a constraint script may only contain factor names in backticks, levels in double quotes, numbers, "
                f"eps, abs() and arithmetic, comparison and &, |, ~ operators, not {written(node)}"
            )

    def is_condition(node):
        if isinstance(node, ast.Compare):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            return is_condition(node.left) and is_condition(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return is_condition(node.operand)
        return False

    if not is_condition(tree.body):
        raise ValueError(
            "a constraint script must be a comparison, or comparisons combined with &, | or ~, "
            "e.g. (`A` > 2) & (`A` < 8)"
        )


def parse_constraints_script(script, factors, exclude=True, eps=1e-6):
    """
    Parses a formula of constraints. The function returns an object of type
    :py:class:`Col <pyoptex.doe.constraints.Col>` which can generate a function evaluating
    either the encoded or non-encoded design matrix.
    The generated function returns True where the constraints are violated.

    For example, "(`A` > 0) & (`B` < 0)" specifies that if A is larger than 0, B cannot
    be smaller than 0.

    Another example, "(`A` == "L1") & (`B` < 0)" specifies that if A is "L1", B cannot
    be smaller than 0.

    Combine comparisons with &, | and ~, each in parentheses. and, or, not and chained
    comparisons are refused.

    The constraints are evaluated in the user's units (the factors' own ranges, not the
    normalized -1 to 1), and products of factors work, e.g. "`A` * `B` <= 600". Recipe
    (mixture) components are fractions of the total, between 0 and 1.

    Use constraint.func() to retrieve a function which can evaluate a decoded design matrix,
    use constraint.encode() to retrieve a function which can evaluate an encoded design matrix.

    .. note::
        Parameter `exclude` can invert the function, specifying where the
        constraints are upheld.

    Parameters
    ----------
    script : str
        The script to parse
    factors : list(:py:class:`Factor <pyoptex.utils.factor.Factor>`)
        The list of factors in the design.
    exclude : bool
        Determines whether the presented formula should be excluded
        (= return True when the constraints are violated), or not
        (= return False when the constraints are violated).
    eps : float
        The epsilon parameter to be used in the parsing. this parameter
        can be used to deal with numerical precision. For example, instead of
        "`A` > 0", use "`A` > 0 + eps".

    Returns
    -------
    constraint : :py:class:`Col <pyoptex.doe.constraints.Col>`
        The root constraint which can be converted to a function to evaluate
        either the encoded or decoded design matrix. Its `script` attribute, with
        eps written out as its value, rebuilds the same constraint with
        ``parse_constraints_script(constraint.script, factors)``.
    """
    # Strip leading whitespace, which eval ignores but ast.parse refuses as an indent (also in the kept script)
    script = script.strip()

    # Extract column names
    col_names = [str(f.name) for f in factors]
    effect_types = np.array([1 if f.is_continuous else len(f.levels) for f in factors])
    colstart = np.concatenate(([0], np.cumsum(np.where(effect_types == 1, effect_types, effect_types - 1))))

    # Function to convert name to column object
    def name2col(m):
        i = col_names.index(m.group(1))
        return f"Col({i}, factors[{i}], {colstart[i]})"

    def create_cst_col(m):
        cst = m.group(0)
        if cst != "-":
            cst = f"Col({cst}, None)"
        return cst

    def extract_cst(x):
        # Extract the columns
        closing_brace = x.find(")")
        if closing_brace == -1:
            cst = re.sub(r"[\.\d]+", create_cst_col, x)
        else:
            cst = x[:closing_brace] + re.sub(r"[\.\d]+", create_cst_col, x[closing_brace:])
        return cst

    # The caller's script with eps written out as its value (positional: the parser cannot read 1e-06),
    # so that it rebuilds the same constraint on its own. Factor names and levels are left alone.
    user_script = re.sub(
        r'`.*?`|".*?"|\beps\b',
        lambda m: np.format_float_positional(float(eps)) if m.group(0) == "eps" else m.group(0),
        script,
    )

    # Create the script
    script = re.sub(r'"(.*?)"', lambda m: f'Col("{m.group(1)}", None)', script)
    script = re.sub(r"`(.*?)`", name2col, script)
    script = script.replace("^", "**")
    script = "Col(".join(extract_cst(x) for x in script.split("Col("))
    if not exclude:
        script = f"~({script})"
    _check_script(script, col_names)
    tree = eval(script, {"__builtins__": {"abs": abs}, "Col": Col, "factors": factors, "eps": Col(eps, None)})
    tree.script = user_script if exclude else f"~({user_script})"
    return tree


class Col:
    """
    The base Column object to represent a constraint. If this object
    is contained in a variable called `constraint`, use constraint.func()
    to retrieve a function which can evaluate the specified constraints
    on a decoded design matrix. Use constraint.encode() to retrieve
    a function which can evaluate the specified constraints on an encoded
    design matrix.

    Attributes
    ----------
    col : float or int or string
        Meaning depends on the value of `factor`.
    factor : None or :py:class:`Factor <pyoptex.utils.factor.Factor>`
        If None, this column represents a simple constant and `col`
        represents the constant value. Otherwise, it represents
        the column and the attribute `col` represents the index of the
        factor in the design.
    colstart : int
        The start of the column in the encoded design matrix.
    is_constant : bool
        Whether this column is a constant
    is_categorical : bool
        Whether this is a categorical column
    script : str or None
        The constraints script this constraint was parsed from, or None when there is none, such as
        for `no_constraints`.
    """

    CATEGORICAL_MSG = "Can only perform comparison with categorical columns"

    def __init__(self, col, factor, colstart=0):
        self.col = col
        self.factor = factor
        self.colstart = colstart
        self.is_constant = self.factor is None
        self.is_categorical = (self.factor is not None) and (self.factor.is_categorical)
        self.script = None

        # A string constant is written quoted, so it can never become code in the rendered function
        text = repr(col) if self.is_constant and isinstance(col, str) else col
        self.col_encoded_ = text
        self.col_normalized_ = text
        self.pre_normalized_ = False
        self.pre_normalized_encoded_ = False

    ##############################################
    def __str__(self):
        """
        Retrieves the string representation of a function to evaluate
        the decoded, but normalized design matrix.

        Returns
        -------
        constraint : str
            The string representation of the function.
        """
        if self.is_constant:
            return str(self.col_normalized_)
        elif self.is_categorical:
            if self.pre_normalized_:
                return f"Y__[:,{self.col}]"
            else:
                raise NotImplementedError("This branch has not been implemented yet")
        else:
            if self.pre_normalized_:
                return f"(Y__[:,{self.col}])"
            else:
                return f"(Y__[:,{self.col}] * {self.factor.scale} + {self.factor.mean})"

    def func(self):
        """
        Retrieves a function to evaluate the decoded design matrix.

        Returns
        -------
        constraint : func(Y)
            A function which returns True when the constraints are violated
            for that run. Y is a decoded design, but normalized design matrix.
        """
        return ConstraintsFunc(f"lambda Y__: {self!s}")

    def _encode(self):
        """
        Retrieves the string representation of a function to evaluate
        the encoded design matrix.

        Returns
        -------
        constraint : str
            The string representation of the function.
        """
        if self.is_constant:
            return str(self.col_encoded_)
        elif self.is_categorical:
            if self.pre_normalized_encoded_:
                return f"(Y__[:,{self.colstart}:{self.colstart + len(self.factor.levels) - 1}])"
            else:
                raise NotImplementedError("This branch has not been implemented yet")
        else:
            if self.pre_normalized_encoded_:
                return f"(Y__[:,{self.colstart}])"
            else:
                return f"(Y__[:,{self.colstart}] * {self.factor.scale} + {self.factor.mean})"

    def encode(self):
        """
        Retrieves a function to evaluate the encoded design matrix.

        Returns
        -------
        constraint : func(Y)
            A function which returns True when the constraints are violated
            for that run. Y is a encoded design design matrix.
        """
        return ConstraintsFunc(f"lambda Y__: {self._encode()}")

    ##############################################

    def __validate_unary__(self):
        if self.is_categorical:
            raise ValueError(self.CATEGORICAL_MSG)

    def __validate_binary__(self, other):
        if self.is_categorical or other.is_categorical:
            raise ValueError(self.CATEGORICAL_MSG)

    def __validate_comp__(self, other):
        for level, col in ((self, other), (other, self)):
            if level.is_constant and isinstance(level.col, str) and not col.is_categorical:
                name = f"`{col.factor.name!s}`" if col.factor is not None else "a number, level or expression"
                raise ValueError(f"only a categorical factor can be compared with a level, not {name}")
        if self.is_categorical:
            if not other.is_constant:
                raise ValueError(self.CATEGORICAL_MSG)
            if other.col not in self.factor.levels:
                raise ValueError(f"Categorical comparison unknown: {other.col} not in levels {self.factor.levels}")
        if other.is_categorical:
            if not self.is_constant:
                raise ValueError(self.CATEGORICAL_MSG)
            if self.col not in other.factor.levels:
                raise ValueError(f"Categorical comparison unknown: {self.col} not in levels {other.factor.levels}")

    def _keep_script(self, col, script, other=None):
        """Sets the script on a combination of parsed constraints when every part has one."""
        if self.script is not None and (other is None or other.script is not None):
            col.script = script
        return col

    ##############################################
    def __pos__(self):
        self.__validate_unary__()
        return UnaryCol(self, prefix="+")

    def __neg__(self):
        self.__validate_unary__()
        return UnaryCol(self, prefix="-")

    def __abs__(self):
        self.__validate_unary__()
        return UnaryCol(self, prefix="abs(", suffix=")")

    def __invert__(self):
        self.__validate_unary__()
        return self._keep_script(UnaryCol(self, prefix="~"), f"~({self.script})")

    ##############################################
    def __add__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "+")

    def __sub__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "-")

    def __mul__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "*")

    def __floordiv__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "//")

    def __truediv__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "/")

    def __mod__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "%")

    def __pow__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "**")

    def __eq__(self, other):
        self.__validate_comp__(other)
        return CompCol(self, other, "==")

    def __ne__(self, other):
        self.__validate_comp__(other)
        return CompCol(self, other, "!=")

    def __ge__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, ">=")

    def __gt__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, ">")

    def __le__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "<=")

    def __lt__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "<")

    def __and__(self, other):
        self.__validate_binary__(other)
        return self._keep_script(BinaryCol(self, other, "&"), f"({self.script}) & ({other.script})", other)

    def __or__(self, other):
        self.__validate_binary__(other)
        return self._keep_script(BinaryCol(self, other, "|"), f"({self.script}) | ({other.script})", other)

    def __xor__(self, other):
        self.__validate_binary__(other)
        return BinaryCol(self, other, "^")


class UnaryCol(Col):
    def __init__(self, col, prefix="", suffix=""):
        super().__init__(col, None)
        self.prefix = prefix
        self.suffix = suffix

    def __str__(self):
        return f"{self.prefix}{self.col!s}{self.suffix}"

    def _encode(self):
        return f"{self.prefix}{self.col._encode()}{self.suffix}"


class BinaryCol(Col):
    def __init__(self, left, right, sep):
        super().__init__(left, None)
        self.col2 = right
        self.sep = sep

    def __str__(self):
        return f"({self.col!s} {self.sep} {self.col2!s})"

    def _encode(self):
        return f"({self.col._encode()} {self.sep} {self.col2._encode()})"


class CompCol(BinaryCol):
    def _str(self, col1, col2):
        assert col1.is_categorical and col2.is_constant, "Can only compare constant and categorical column"
        if not col1.pre_normalized_:
            col2.col_normalized_ = col1.factor.levels.index(col2.col)
            col1.pre_normalized_ = True
        return f"({col1!s} {self.sep} {col2!s})"

    def __str__(self):
        if self.col.is_categorical:
            return self._str(self.col, self.col2)
        elif self.col2.is_categorical:
            return self._str(self.col2, self.col)
        else:
            return f"({self.col!s} {self.sep} {self.col2!s})"

    def __encode__(self, col1, col2):
        assert col1.is_categorical and col2.is_constant, "Can only compare constant and categorical column"
        if not col1.pre_normalized_encoded_:
            encoded = encode_design(
                np.array([[col1.factor.normalize(col2.col)]], dtype=np.float64),
                np.array([len(col1.factor.levels)], dtype=np.int64),
                [col1.factor.coords_],
            )[0]
            col2.col_encoded_ = f"np.array({list(encoded)})"
            col1.pre_normalized_encoded_ = True
        return f"np.all({col1._encode()} {self.sep} {col2._encode()}, axis=1)"

    def _encode(self):
        if self.col.is_categorical:
            return self.__encode__(self.col, self.col2)
        elif self.col2.is_categorical:
            return self.__encode__(self.col2, self.col)
        else:
            return f"({self.col._encode()} {self.sep} {self.col2._encode()})"


"""A function always returning False"""
no_constraints = Col("np.zeros(len(Y__), dtype=np.bool_)", None)
# Written as code, not as a quoted string constant
no_constraints.col_normalized_ = no_constraints.col_encoded_ = no_constraints.col


def mixture_constraints(names, factors):
    """
    Create the mixture constraints based on the names of the
    mixture factors.

    .. note::
        The number of names is
        the number of mixture components minus 1. The final mixture
        component is never explicitely specified.

        E.g. if A + B + C = 1, only ('A', 'B'), ('A', 'C'), or
        ('B', 'C') is specified.

    Parameters
    ----------
    names : list(str)
        The names of the mixture components.
    factors : list(:py:class:`Factor <pyoptex.utils.factor.Factor>`)
        The factors of the experiment.

    Returns
    -------
    mixture_constraint : :py:class:`Col <pyoptex.doe.constraints.Col>`
        The mixture constraint.
    """
    script = " + ".join(f"`{name}`" for name in names) + " > 1 + eps"
    return parse_constraints_script(script, factors)
