"""
Module for all utility functions of the generic coordinate-exchange algorithm
"""

from collections import namedtuple

import numpy as np

from ...utils.factor import FactorMixin

FunctionSet = namedtuple("FunctionSet", "metric Y2X constraints constraintso init")
Parameters = namedtuple(
    "Parameters",
    "fn factors nruns effect_types effect_levels grps grp_runs ratios coords prior colstart Zs Vinv"
    " block_effects nprior extra_grps",
)
Parameters.block_effects.__doc__ = "The block effects as given, which Vinv includes but does not keep apart."
Parameters.nprior.__doc__ = "The number of runs of the prior design, before it is padded to nruns (0 without a prior)."
Parameters.extra_grps.__doc__ = "The groups to optimize as given, without the automatically added groups (or None)."
State = namedtuple("State", "Y X metric")

__RandomEffect__ = namedtuple("__RandomEffect__", "Z ratio", defaults=(None, 1))


class RandomEffect(__RandomEffect__):
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        self = super(RandomEffect, cls).__new__(cls, *args, **kwargs)  # noqa: UP008
        # Assert Z
        assert self.Z is not None and len(self.Z) > 0, f"Z must be an array with at least one element, but is {self.Z}"

        # Assert type of Z
        Z = np.array(self.Z)
        max_Z = np.max(Z)
        assert len(Z.shape) == 1, "Z must be a 1-D array"
        assert np.issubdtype(Z.dtype, np.integer), "Z must be an integer array"
        assert np.min(Z) >= 0, "Z must number the groups 0, 1, 2, ..."
        assert np.all(np.any(np.expand_dims(Z, 0) == np.expand_dims(np.arange(max_Z), 1), axis=1)), (
            "The Z array must contain all integers in the interval [0, np.max(Z)]"
        )

        # One distinct random level per run (e.g. Z = np.arange(n)) expands to the identity in obs_var_from_Zs,
        # which is collinear with the observation-level error term already included as I in V.
        if len(Z) == max_Z + 1 and len(np.unique(Z)) == len(Z):
            raise ValueError(
                "Z must not assign a distinct random level to every run (e.g. np.arange(n)), because that "
                "duplicates the observation-level random error already included in the "
                "covariance. Use a coarser grouping or omit this random effect."
            )

        # Assert ratios
        if isinstance(self.ratio, (tuple, list, np.ndarray)):
            assert all(r >= 0 for r in self.ratio), (
                f"Variance ratios must be larger than or equal to zero, but is {self.ratio}"
            )
        else:
            assert self.ratio >= 0, f"Variance ratios must be larger than or equal to zero, but is {self.ratio}"

        return self

    def __eq__(self, other):
        Zeq = np.all(self.Z == other.Z)
        ratioeq = False
        if isinstance(self.ratio, (tuple, list, np.ndarray)):
            if isinstance(other.ratio, (tuple, list, np.ndarray)):
                ratioeq = np.all(np.array(self.ratio) == np.array(other.ratio))
        else:
            if not isinstance(other.ratio, (tuple, list, np.ndarray)):
                ratioeq = self.ratio == other.ratio
        return Zeq and ratioeq


__Factor__ = namedtuple(
    "__Factor__", "name re type min max levels coords", defaults=(None, None, "cont", None, None, None, None)
)


class Factor(FactorMixin, __Factor__):
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        self = super(Factor, cls).__new__(cls, *args, **kwargs)  # noqa: UP008
        return self.validate()
