# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import datetime
import logging
from functools import cached_property
from typing import Any

from numpy.typing import NDArray

from anemoi.datasets.usage.dataset import Dataset, Shape
from anemoi.datasets.usage.debug import Node, Source
from anemoi.datasets.usage.forwards import Forwards

LOG = logging.getLogger(__name__)


class SelectBase(Forwards):
    """Class to select a subset of variables from a dataset."""

    def __init__(self, dataset: Dataset, indices: list[int], reason: dict[str, Any]) -> None:
        """Initialize the Select class.

        Parameters
        ----------
        dataset : Dataset
            The dataset to select from.
        indices : List[int]
            The indices of the variables to select.
        reason : Dict[str, Any]
            The reason for the selection.
        """
        reason = reason.copy()

        while isinstance(dataset, SelectBase):
            indices = [dataset.indices[i] for i in indices]
            reason.update(dataset.reason)
            dataset = dataset.dataset

        self.dataset: Dataset = dataset
        self.indices = list(indices)
        assert len(self.indices) > 0
        self.reason = reason or {"indices": self.indices}

        super().__init__(dataset)

    def clone(self, dataset: Dataset) -> Dataset:
        """Clone the Select object with a new dataset.

        Parameters
        ----------
        dataset : Dataset
            The new dataset.

        Returns
        -------
        SelectBase
            The cloned Select object.
        """
        return self.__class__(dataset, self.indices, self.reason).mutate()

    def mutate(self) -> Dataset:
        """Mutate the dataset.

        Returns
        -------
        Dataset
            The mutated dataset.
        """
        return self.forward.swap_with_parent(parent=self)

    @cached_property
    def shape(self) -> Shape:
        """Get the shape of the dataset."""
        return (len(self), len(self.indices)) + self.dataset.shape[2:]

    @cached_property
    def variables(self) -> list[str]:
        """Get the variables of the dataset."""
        return [self.dataset.variables[i] for i in self.indices]

    @cached_property
    def variables_metadata(self) -> dict[str, Any]:
        """Get the metadata of the variables."""
        return {k: v for k, v in self.dataset.variables_metadata.items() if k in self.variables}

    @cached_property
    def name_to_index(self) -> dict[str, int]:
        """Get the mapping of variable names to indices."""
        return {k: i for i, k in enumerate(self.variables)}

    @cached_property
    def constant_fields(self) -> list[str]:
        """Get the constant fields among the selected variables."""
        variables = set(self.variables)
        return [v for v in self.dataset.constant_fields if v in variables]

    @cached_property
    def statistics(self) -> dict[str, NDArray[Any]]:
        """Get the statistics of the dataset."""
        return {k: v[self.indices] for k, v in self.dataset.statistics.items()}

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        """Get the statistical tendencies of the dataset.

        Parameters
        ----------
        delta : Optional[datetime.timedelta]
            The time delta for the tendencies.

        Returns
        -------
        Dict[str, NDArray[Any]]
            The statistical tendencies.
        """
        if delta is None:
            delta = self.frequency
        return {k: v[self.indices] for k, v in self.dataset.statistics_tendencies(delta).items()}

    def metadata_specific(self, **kwargs: Any) -> dict[str, Any]:
        """Get the specific metadata of the dataset.

        Parameters
        ----------
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        Dict[str, Any]
            The specific metadata.
        """
        return super().metadata_specific(indices=self.indices, **kwargs)

    def source(self, index: int) -> Source:
        """Get the source of the dataset.

        Parameters
        ----------
        index : int
            The index of the source.

        Returns
        -------
        Source
            The source of the dataset.
        """
        return Source(self, index, self.dataset.source(self.indices[index]))

    def tree(self) -> Node:
        """Get the tree representation of the dataset.

        Returns
        -------
        Node
            The tree representation of the dataset.
        """
        return Node(self, [self.dataset.tree()], **self.reason)

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        """Get the metadata specific to the subclass.

        Returns
        -------
        Dict[str, Any]
            The metadata specific to the subclass.
        """
        # return dict(indices=self.indices)
        return dict(reason=self.reason)

    def forward_subclass_origin(self, index):
        assert isinstance(index, tuple) and len(index) == 4 and all(a > b >= 0 for a, b in zip(self.shape, index)), (
            tuple
        )

        return self.dataset.origin((index[0], self.indices[index[1]], index[2], index[3]))

    def project(self, projection) -> Any:
        """Map the projection through this variable selection.

        The selection keeps ``self.indices`` along the variable axis
        (axis 1) of the forward dataset; ``from_indices`` composes that
        mapping with the projection's own variable selection before
        recursing, so only the origins of the selected variables are
        reported.

        Parameters
        ----------
        projection : ProjectionBase
            The projection, in the selection's coordinates.

        Returns
        -------
        ProjectionBase
            The resolved projection(s).
        """
        projection = projection.from_indices(axis=1, indices=self.indices)
        return self.dataset.project(projection)
