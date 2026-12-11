"""
Module for the costmap: what a cost function of the cost function framework
tells about each run of a design, besides the costs pyoptex uses.
"""

from collections.abc import Sequence

import numpy as np

from .partition import resources


class Costmap:
    """
    Per run of a design: the partition of the budget it is in, and what it is
    charged per resource, split by category. Its arrays are read-only.

    Attributes
    ----------
    CATEGORIES : tuple(str)
        The categories, in the order of the second axis of `costs`.
    resource_names : list(str)
        The names of the resources, in the order of the first axis of `costs`.
    partition_ids : np.array(1d)
        The partition of every run.
    costs : np.array(3d)
        What every run is charged, per resource (first axis), per category
        (second axis: startup, transition, execution, shutdown) and per run.
    """

    CATEGORIES = resources.CATEGORIES

    def __init__(self, partition_ids: np.ndarray, costs: np.ndarray, resource_names: Sequence[str]) -> None:
        """
        Parameters
        ----------
        partition_ids : np.array(1d)
            The partition of every run.
        costs : np.array(3d)
            What every run is charged, per resource, category and run.
        resource_names : list(str)
            The names of the resources.
        """
        self.resource_names = list(resource_names)
        self.partition_ids = partition_ids
        self.costs = costs
        self.partition_ids.setflags(write=False)
        self.costs.setflags(write=False)

    @property
    def cost(self) -> np.ndarray:
        """
        The cost of every run per resource, the sum over the categories.

        Returns
        -------
        cost : np.array(2d)
            The cost per resource (rows) and run (columns).
        """
        cost: np.ndarray = self.costs.sum(axis=1)
        return cost

    @property
    def start(self) -> np.ndarray:
        """
        Where every run starts per resource: the cost of all earlier runs.

        Returns
        -------
        start : np.array(2d)
            The start per resource (rows) and run (columns).
        """
        # The sum of the earlier runs, not the sum up to the run minus its own cost, which loses a small cost after
        # a large one
        cost = self.cost
        start = np.zeros_like(cost)
        start[:, 1:] = np.cumsum(cost[:, :-1], axis=1)
        return start

    @property
    def partition_start(self) -> np.ndarray:
        """
        Where every run starts within its partition per resource: the cost
        of the earlier runs of the same partition.

        Returns
        -------
        partition_start : np.array(2d)
            The start per resource (rows) and run (columns).
        """
        start = self.start
        if start.shape[1] == 0:
            return start
        runs = np.arange(len(self.partition_ids))
        first = np.concatenate(([True], self.partition_ids[1:] != self.partition_ids[:-1]))
        first_run = np.maximum.accumulate(np.where(first, runs, 0))
        partition_start: np.ndarray = start - start[:, first_run]
        return partition_start
