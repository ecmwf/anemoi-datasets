"""Trajectory-specific sliding-window rolling average."""

from anemoi.datasets.usage.trajectories.step_rolling_average import StepRollingAverage


class RollingAverage(StepRollingAverage):
    """Apply inclusive rolling-window offsets along trajectory steps."""

    def __init__(self, dataset, window) -> None:
        if not (isinstance(window, (list, tuple)) and len(window) == 3):
            raise ValueError(f"window must be (int, int, str), got {window!r}")
        if type(window[0]) is not int or type(window[1]) is not int or not isinstance(window[2], str):
            raise ValueError(f"window must be (int, int, str), got {window!r}")
        if window[2] not in ("freq", "frequency"):
            raise NotImplementedError(f"window must be (int, int, 'freq'), got {window!r}")
        super().__init__(dataset, window[0], window[1])
