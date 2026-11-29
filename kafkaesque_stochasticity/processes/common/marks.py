from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xarray as xr


def mark_distribution(
    marks: xr.DataArray,
    rates: np.ndarray,
    subjects: Sequence[str],
) -> xr.DataArray:
    marks = marks.reindex(
        subject=list(subjects),
        fill_value=0,
    )

    subject_probabilities = marks.sum("ka_score")

    weights = xr.DataArray(
        rates,
        dims=("subject",),
        coords={"subject": list(subjects)},
    )

    conditional_marks = marks / subject_probabilities.where(
        subject_probabilities > 0,
        other=1,
    )

    return conditional_marks * (weights / weights.sum())
