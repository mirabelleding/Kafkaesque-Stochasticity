from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Self

import numpy as np
import xarray as xr
from scipy.optimize import minimize
from scipy.special import logsumexp

from .base import StochasticProcess
from .common import poisson as _poisson
from .common.calendar import (
    calendar_exposure,
    calendar_values,
    hourly_intervals,
    interval_durations,
)
from .common.marks import mark_distribution


class CalendarPoissonProcess(StochasticProcess):
    name = "calendar_poisson"
    regularization: ClassVar[float] = 1.0  # L2 regularization coefficient

    def fit(self) -> Self:
        self._subjects = sorted(
            self._inputs.presence["subject"].unique().to_list()
        )

        exposure, counts = self._calendar_data()

        totals = counts.sum(axis=(1, 2))
        observed = counts.sum(axis=0)

        # represent zero exposure as log(0) = -inf
        log_exposure = np.full_like(exposure, -np.inf)

        np.log(
            exposure,
            out=log_exposure,
            where=exposure > 0,
        )

        result = minimize(
            self._objective,
            np.zeros(31),  # initialize parameters; 7 weekday coefficients + 24 hourly coefficients
            args=(totals, observed, log_exposure),
            method="L-BFGS-B",
            jac=True,
        )

        if not result.success:
            raise RuntimeError(
                f"Calendar Poisson estimation failed: {result.message}"
            )

        self._optimization_result = result
        self._day_effects = result.x[:7]
        self._hour_effects = result.x[7:]

        self._calendar = np.exp(
            self._day_effects[:, None]
            + self._hour_effects[None, :]
        )

        exposure_totals = (
            exposure * self._calendar
        ).sum(axis=(1, 2))

        self._rates = totals / exposure_totals

        self._marks = self._empirical_mark_distribution()

        intensities = self._rates[:, None, None] * self._calendar

        self._temporal_log_likelihood = float(
            (
                counts * np.log(intensities)
                - exposure * intensities
            ).sum()
        )

        self._joint_log_likelihood = (
            self._temporal_log_likelihood
            + self._mark_log_likelihood()
        )

        return self

    def _objective(
        self,
        params: np.ndarray,
        totals: np.ndarray,
        observed: np.ndarray,
        log_exposure: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        calendar = params[:7, None] + params[None, 7:]

        log_weights = log_exposure + calendar
        log_totals = logsumexp(log_weights, axis=(1, 2))

        expected = (
            np.exp(log_weights - log_totals[:, None, None])
            * totals[:, None, None]
        )

        residual = expected.sum(axis=0) - observed

        loss = (
            totals @ log_totals
            - (observed * calendar).sum()
            + self.regularization / 2 * (params @ params)
        )

        gradient = (
            np.r_[
                residual.sum(axis=1),
                residual.sum(axis=0),
            ]
            + self.regularization * params
        )

        return loss, gradient

    def _calendar_data(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        exposure = calendar_exposure(
            self._inputs.presence,
            self._subjects,
        )

        subject_index = {
            subject: i
            for i, subject in enumerate(self._subjects)
        }

        counts = np.zeros_like(exposure)  # creating occurrence tensor; shape: (# of subjects, 7, 24)

        for subject, timestamp in (
            self._inputs.occurrences
            .select("subject", "occurred_at")
            .iter_rows()
        ):
            counts[
                subject_index[subject],
                timestamp.weekday(),
                timestamp.hour,
            ] += 1

        return exposure, counts

    def _rates_at(
        self,
        times: list[datetime],
    ) -> np.ndarray:
        return (
            calendar_values(self._calendar, times)[:, None]
            * self._rates
        )

    # Expected occurrence count during each forecast interval.
    def _interval_means(
        self,
        start: datetime,
        end: datetime,
    ) -> np.ndarray:
        intervals = hourly_intervals(start, end)

        rates = self._rates_at([
            a for a, _ in intervals
        ])

        return (
            rates.sum(axis=1)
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
            self._rates,
            self._subjects,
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
            self._rates_at(times),
            dims=("time", "subject"),
            coords={
                "time": times,
                "subject": self._subjects,
            },
        )