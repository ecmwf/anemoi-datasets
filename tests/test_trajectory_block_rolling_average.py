import numpy as np
import zarr

from anemoi.datasets import open_dataset
from anemoi.datasets.usage.store import ZarrStore


def test_block_average_aligns_to_end_of_four_step_periods():
    group = zarr.group()
    data = np.arange(8, dtype=float).reshape(1, 1, 1, 8, 1)
    group.create_dataset("data", data=data)
    group.create_dataset("base_dates", data=np.array(["2024-01-02"], dtype="datetime64[s]"))
    group.create_dataset("steps", data=np.arange(6, 49, 6).astype("timedelta64[h]"))
    group.create_dataset("latitudes", data=np.array([0.0]))
    group.create_dataset("longitudes", data=np.array([0.0]))
    group.attrs.update(
        layout="trajectories",
        frequency="24h",
        resolution="N320",
        name_to_index={"a": 0},
        variables_metadata={"a": {}},
    )
    dataset = ZarrStore.from_group(group, path="test-trajectory")

    averaged = open_dataset(dataset, block_rolling_average=[0, 3, "frequency"])

    assert averaged.shape == (1, 1, 1, 2, 1)
    np.testing.assert_array_equal(averaged.steps, np.array([24, 48]).astype("timedelta64[h]"))
    np.testing.assert_allclose(averaged[:], np.array([1.5, 5.5]).reshape(1, 1, 1, 2, 1))

    sliding = open_dataset(dataset, rolling_average=[0, 3, "frequency"])
    assert sliding.shape == (1, 1, 1, 5, 1)
    np.testing.assert_array_equal(sliding.steps, np.array([6, 12, 18, 24, 30]).astype("timedelta64[h]"))
