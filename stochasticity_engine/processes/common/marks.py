from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xarray as xr


def mark_distribution(
    marks: xr.DataArray,
    rates: np.ndarray,
    subjects: Sequence[str],
) -> xr.DataArray:
    marks = marks.sel(subject=list(subjects))

    weights = xr.DataArray(
        rates,
        dims=("subject",),
        coords={"subject": list(subjects)},
    )

    return (
        marks / marks.sum("ka_score")
        * (weights / weights.sum())
    )
