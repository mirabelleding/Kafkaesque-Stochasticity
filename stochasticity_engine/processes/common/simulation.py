from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import xarray as xr


def count_support(samples: np.ndarray) -> np.ndarray:
    return np.arange(
        max(1, int(samples.sum(axis=1).max())) + 1
    )


def pmf(samples: np.ndarray) -> xr.DataArray:
    counts = count_support(samples)

    return xr.DataArray(
        np.bincount(
            samples.sum(axis=1),
            minlength=len(counts),
        ) / len(samples),
        dims=("count",),
        coords={"count": counts},
    )


def hourly_pmf(
    samples: np.ndarray,
    hours: Sequence[datetime],
) -> xr.DataArray:
    counts = count_support(samples)

    probabilities = np.array([
        np.bincount(sample, minlength=len(counts)) / len(samples)
        for sample in samples.T
    ])

    return xr.DataArray(
        probabilities,
        dims=("hour", "count"),
        coords={"hour": list(hours), "count": counts},
    )