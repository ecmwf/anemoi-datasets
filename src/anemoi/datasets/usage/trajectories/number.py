from typing import Any

import numpy as np
from numpy.typing import NDArray

from anemoi.datasets.usage.gridded.ensemble import Number as _GriddedNumber

ENSEMBLE_AXIS = 2


def _is_int(index: Any) -> bool:
    return isinstance(index, (int, np.integer))


class Number(_GriddedNumber):
    """Select ensemble members along the trajectory ensemble axis."""

    def __getitem__(self, index: Any) -> NDArray[Any]:
        if not isinstance(index, tuple):
            index = (index,)
        if any(item is Ellipsis for item in index):
            raise NotImplementedError("Ellipsis indexing not supported")
        index = index + (slice(None),) * (len(self.forward.shape) - len(index))

        ensemble_index = index[ENSEMBLE_AXIS]
        members = self.members
        contiguous = members == list(range(members[0], members[-1] + 1))
        member_slice = slice(members[0], members[-1] + 1) if contiguous else slice(None)
        result = self.forward[index[:ENSEMBLE_AXIS] + (member_slice,) + index[ENSEMBLE_AXIS + 1 :]]

        axis = ENSEMBLE_AXIS - sum(_is_int(item) for item in index[:ENSEMBLE_AXIS])
        if not contiguous:
            result = np.take(result, members, axis=axis)

        return result[(slice(None),) * axis + (ensemble_index,)]


__all__ = ["Number"]
