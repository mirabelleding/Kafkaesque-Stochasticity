from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Self

import numpy as np
import xarray as xr
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import poisson

from kafkaesque_stochasticity.core.outputs import Outputs

from .base import StochasticProcess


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
        active = totals > 0

        active_exposure = exposure[active]
        log_exposure = np.full_like(
            active_exposure, -np.inf
        )   # represent zero exposure as log(0) = -inf

        np.log(
            active_exposure,
            out=log_exposure,
            where=active_exposure > 0,
        )

        result = minimize(
            self._objective,
            np.zeros(31),   # initialize parameters; 7 weekday coefficients + 24 hourly coefficients
            args=(totals[active], observed, log_exposure),
            method="L-BFGS-B",
            jac=True,
        )

        if not result.success:
            raise RuntimeError(
                f"Calendar Poisson estimation failed: {result.message}"
            )

        self._day_effects = result.x[:7]
        self._hour_effects = result.x[7:]

        self._calendar = np.exp(
            self._day_effects[:, None]
            + self._hour_effects[None, :]
        )

        exposure_totals = (
            exposure * self._calendar
        ).sum(axis=(1, 2))

        self._rates = np.divide(
            totals,
            exposure_totals,
            out=np.zeros_like(totals),
            where=exposure_totals > 0,
        )

        self._marks = self._empirical_mark_distribution()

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
        subject_index = {
            subject: i
            for i, subject in enumerate(self._subjects)
        }

        exposure = np.zeros((len(self._subjects), 7, 24))
        counts = np.zeros_like(exposure)    # creating occurrence tensor; shape: (# of subjects, 7, 24)

        for subject, start, end in (
            self._inputs.presence
            .select("subject", "start", "end")
            .iter_rows()
        ):
            i = subject_index[subject]

            for a, b in self._hourly_intervals(start, end):
                exposure[i, a.weekday(), a.hour] += (
                    (b - a).total_seconds() / 3600
                )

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
        factors = np.array([
            self._calendar[t.weekday(), t.hour]
            for t in times
        ])

        return factors[:, None] * self._rates

    # Expected occurrence count during each forecast interval.
    def _interval_means(
        self,
        start: datetime,
        end: datetime,
    ) -> np.ndarray:
        intervals = self._hourly_intervals(start, end)

        rates = self._rates_at([
            a for a, _ in intervals
        ])

        durations = np.array([
            (b - a).total_seconds() / 3600
            for a, b in intervals
        ])

        return rates.sum(axis=1) * durations

    # Upper bound of the count distribution's numerical support.
    def _max_count(
        self,
        start: datetime,
        end: datetime,
    ) -> int:
        return max(
            1,
            int(poisson.ppf(
                1 - 1e-10,
                self._interval_means(start, end).sum(),
            )),
        )

    def _pmf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        mean = self._interval_means(start, end).sum()
        counts = np.arange(self._max_count(start, end) + 1)

        return xr.DataArray(
            poisson.pmf(counts, mean),
            dims=("count",),
            coords={"count": counts},
        )

    def _hourly_pmf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        intervals = self._hourly_intervals(start, end)
        means = self._interval_means(start, end)
        counts = np.arange(self._max_count(start, end) + 1)

        return xr.DataArray(
            poisson.pmf(counts, means[:, None]),
            dims=("hour", "count"),
            coords={
                "hour": [a for a, _ in intervals],
                "count": counts,
            },
        )

    def _cdf(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        times = [
            start,
            *(b for _, b in self._hourly_intervals(start, end)),
        ]

        means = self._interval_means(start, end)
        cumulative = np.r_[0, np.cumsum(means)]

        return xr.DataArray(
            -np.expm1(-cumulative),
            dims=("time",),
            coords={"time": times},
        )

    def _forecast_mark_distribution(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        marks = self._marks.reindex(
            subject=self._subjects,
            fill_value=0,
        )

        subject_probabilities = marks.sum("ka_score")

        rates = xr.DataArray(
            self._rates,
            dims=("subject",),
            coords={"subject": self._subjects},
        )

        conditional_marks = marks / subject_probabilities.where(
            subject_probabilities > 0,
            other=1,
        )

        return conditional_marks * (rates / rates.sum())

    def _intensity(
        self,
        start: datetime,
        end: datetime,
    ) -> xr.DataArray:
        times = [
            start,
            *(b for _, b in self._hourly_intervals(start, end)),
        ]

        return xr.DataArray(
            self._rates_at(times),
            dims=("time", "subject"),
            coords={
                "time": times,
                "subject": self._subjects,
            },
        )