from __future__ import annotations

from datetime import datetime
from typing import Self

import numpy as np
import xarray as xr

from .base import StochasticProcess
from .common import poisson as _poisson
from .common.calendar import hourly_intervals, interval_durations
from .common.marks import mark_distribution


class PoissonProcess(StochasticProcess):
    name = "poisson"

    def fit(self) -> Self:
        exposure = self._observation_exposure()

        counts = dict(
            self._inputs.occurrences
            .group_by("subject")
            .len()
            .iter_rows()
        )

        self._rates = {
            subject: counts[subject] / hours
            for subject, hours in exposure.items()
        }  # instantaneous rate; i.e. occurrences/h

        self._marks = self._empirical_mark_distribution()

        self._temporal_log_likelihood = float(sum(
            counts[subject] * np.log(rate)
            - rate * exposure[subject]
            for subject, rate in self._rates.items()
        ))

        self._joint_log_likelihood = (
            self._temporal_log_likelihood
            + self._mark_log_likelihood()
        )

        return self

    # Expected occurrence count during each forecast interval.
    def _interval_means(
        self,
        start: datetime,
        end: datetime,
    ) -> np.ndarray:
        intervals = hourly_intervals(start, end)

        return (
            sum(self._rates.values())
            * interval_durations(intervals)
        )

    def _pmf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        return _poisson.pmf(
            self._interval_means(start, end).sum()
        )

    def _hourly_pmf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        return _poisson.hourly_pmf(
            self._interval_means(start, end),
            [a for a, _ in hourly_intervals(start, end)],
        )

    def _cdf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        return _poisson.waiting_time_cdf(
            self._interval_means(start, end),
            [start, *(b for _, b in hourly_intervals(start, end))],
        )

    def _forecast_mark_distribution(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        return mark_distribution(
            self._marks,
            np.array(list(self._rates.values())),
            list(self._rates),
        )

    def _intensity(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        times = [
            start,
            *(b for _, b in hourly_intervals(start, end)),
        ]

        return xr.DataArray(
            list(self._rates.values()),
            dims=("subject",),
            coords={"subject": list(self._rates)},
        ).expand_dims(time=times)