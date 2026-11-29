from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import xarray as xr
from scipy.stats import poisson

from .marks import mark_distribution as mark_distribution


def count_support(mean: float) -> np.ndarray:
    # Upper bound of the count distribution's numerical support.
    maximum = max(
        1,
        int(poisson.ppf(1 - 1e-10, mean)),
    )

    return np.arange(maximum + 1)


def pmf(mean: float) -> xr.DataArray:
    counts = count_support(mean)

    return xr.DataArray(
        poisson.pmf(counts, mean),
        dims=("count",),
        coords={"count": counts},
    )


def hourly_pmf(
    means: np.ndarray,
    hours: Sequence[datetime],
) -> xr.DataArray:
    counts = count_support(means.sum())

    return xr.DataArray(
        poisson.pmf(counts, means[:, None]),
        dims=("hour", "count"),
        coords={"hour": list(hours), "count": counts},
    )


def waiting_time_cdf(
    means: np.ndarray,
    times: Sequence[datetime],
) -> xr.DataArray:
    cumulative = np.r_[0, np.cumsum(means)]

    return xr.DataArray(
        -np.expm1(-cumulative),
        dims=("time",),
        coords={"time": list(times)},
    )