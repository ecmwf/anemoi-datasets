# Local patch: enable `number`/`members` selection on trajectories datasets.
#
# Trajectories layout is (base_dates, variables, ensembles, steps, values).
# The gridded Number applies its mask at a fixed axis, which breaks when an
# upstream wrapper (e.g. Select) indexes with ints and drops dimensions.
# This version locates the ensemble axis after int-indexing, and only reads
# the selected members from the underlying store when they are contiguous.
from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.gridded.ensemble import Number as _GriddedNumber

ENSEMBLE_AXIS = 2


def _is_int(i: Any) -> bool:
    return isinstance(i, (int, np.integer))


class Number(_GriddedNumber):
    """Subset of ensemble members from a trajectories dataset."""

    def __getitem__(self, index: Any) -> NDArray[Any]:
        if not isinstance(index, tuple):
            index = (index,)
        if any(i is Ellipsis for i in index):
            raise NotImplementedError("Ellipsis indexing not supported")
        index = index + (slice(None),) * (len(self.forward.shape) - len(index))

        ensemble_index = index[ENSEMBLE_AXIS]
        members = self.members
        contiguous = members == list(range(members[0], members[-1] + 1))

        member_slice = slice(members[0], members[-1] + 1) if contiguous else slice(None)
        result = self.forward[index[:ENSEMBLE_AXIS] + (member_slice,) + index[ENSEMBLE_AXIS + 1 :]]

        # Position of the ensemble axis once leading int indices have dropped their dims
        axis = ENSEMBLE_AXIS - sum(_is_int(i) for i in index[:ENSEMBLE_AXIS])
        if not contiguous:
            result = np.take(result, members, axis=axis)

        return result[(slice(None),) * axis + (ensemble_index,)]


__all__ = ["Number"]
