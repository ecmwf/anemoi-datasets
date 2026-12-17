"""Regression checks for trajectory rolling-average semantics."""

import datetime
import unittest

import numpy as np
import zarr

from anemoi.datasets import open_dataset
from anemoi.datasets.usage.store import ZarrStore
from anemoi.datasets.usage.trajectories.rolling_average import RollingAverage
from anemoi.datasets.usage.trajectories.step_rolling_average import StepRollingAverage


class TestTrajectoryRollingAverage(unittest.TestCase):
    def setUp(self):
        self.data = np.arange(2 * 2 * 2 * 37 * 3, dtype=float).reshape(2, 2, 2, 37, 3)
        self.data[0, 0, 0, 1, 0] = np.nan
        group = zarr.group()
        group.create_dataset("data", data=self.data)
        group.create_dataset("base_dates", data=np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[s]"))
        group.create_dataset("steps", data=np.arange(24, 241, 6).astype("timedelta64[h]"))
        group.create_dataset("latitudes", data=np.array([0., 1., 2.]))
        group.create_dataset("longitudes", data=np.array([0., 1., 2.]))
        group.attrs.update(
            layout="trajectories",
            frequency="24h",
            resolution="N320",
            name_to_index={"a": 0, "b": 1},
            variables_metadata={"a": {}, "b": {}},
        )
        self.dataset = ZarrStore.from_group(group, path="test-trajectory")
        self.average = open_dataset(self.dataset, rolling_average=[0, 3, "frequency"])
        self.expected = np.concatenate(
            [np.nanmean(self.data[..., i:i + 4, :], axis=-2, keepdims=True) for i in range(34)],
            axis=-2,
        )

    def test_discovery_and_metadata(self):
        self.assertIs(self.dataset.usage_factory_load("RollingAverage"), RollingAverage)
        self.assertEqual(self.average.shape, (2, 2, 2, 34, 3))
        np.testing.assert_array_equal(self.average.steps, np.arange(24, 225, 6).astype("timedelta64[h]"))
        np.testing.assert_array_equal(self.average.base_dates, self.dataset.base_dates)
        self.assertEqual(self.average.step_frequency, datetime.timedelta(hours=6))
        self.assertEqual(self.average.step_start, datetime.timedelta(hours=24))
        self.assertEqual(self.average.step_end, datetime.timedelta(hours=222))

    def test_values_and_complete_windows(self):
        np.testing.assert_allclose(self.average[:], self.expected)
        np.testing.assert_allclose(self.average[:][..., -1, :], np.nanmean(self.data[..., 33:37, :], axis=-2))

    def test_positive_offset_selects_future_value_but_keeps_anchor_label(self):
        shifted = open_dataset(self.dataset, rolling_average=[4, 4, "frequency"])
        self.assertEqual(shifted.shape, (2, 2, 2, 33, 3))
        np.testing.assert_array_equal(shifted.steps, self.dataset.steps[:33])
        np.testing.assert_allclose(shifted[:], self.data[..., 4:37, :])

    def test_negative_offset_keeps_only_complete_windows(self):
        previous_and_anchor = open_dataset(self.dataset, rolling_average=[-1, 0, "frequency"])
        self.assertEqual(previous_and_anchor.shape, (2, 2, 2, 36, 3))
        np.testing.assert_array_equal(previous_and_anchor.steps, self.dataset.steps[1:])
        expected = np.concatenate(
            [np.nanmean(self.data[..., i:i + 2, :], axis=-2, keepdims=True) for i in range(36)],
            axis=-2,
        )
        np.testing.assert_allclose(previous_and_anchor[:], expected)

    def test_window_longer_than_available_steps_is_empty(self):
        empty = open_dataset(self.dataset, rolling_average=[37, 37, "frequency"])
        self.assertEqual(empty.shape, (2, 2, 2, 0, 3))
        self.assertEqual(empty[:].shape, empty.shape)

    def test_indexing(self):
        indices = [
            0, np.int64(1), -1, slice(None), slice(0, 0), [1, 0],
            (0, 1, 0, 2, 1),
            (slice(None), 1, 0, slice(1, 4), 2),
            (slice(None), slice(None), slice(None), [2, 0], slice(None)),
        ]
        for index in indices:
            with self.subTest(index=index):
                np.testing.assert_allclose(self.average[index], self.expected[index])

    def test_variable_selection(self):
        selected = open_dataset(self.average, select=["b"])
        np.testing.assert_allclose(selected[:], self.expected[:, 1:2])
        np.testing.assert_allclose(selected[0, 0, 1, 3, :], self.expected[0, 1, 1, 3, :])

    def test_invalid_windows(self):
        for window in (None, [], [0, 3], [0, 3, "frequency", 4], [3, 0, "frequency"], [0, 3, "hours"]):
            with self.subTest(window=window):
                with self.assertRaises((ValueError, NotImplementedError)):
                    RollingAverage(self.dataset, window)
        for start, end in ((1.5, 2), (3, 2)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    StepRollingAverage(self.dataset, start, end)


if __name__ == "__main__":
    unittest.main()
