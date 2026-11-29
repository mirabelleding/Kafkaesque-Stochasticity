from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import ClassVar, Self

import numpy as np
import xarray as xr
from scipy.optimize import minimize

from .base import StochasticProcess
from .common import hawkes as _hawkes
from .common import simulation
from .common.calendar import calendar_exposure, calendar_values
from .common.marks import mark_distribution


class CalendarHawkesProcess(StochasticProcess):
    name = "calendar_hawkes"
    regularization: ClassVar[float] = 1.0  # L2 regularization coefficient
    simulations: ClassVar[int] = 10_000
    random_seed: ClassVar[int] = 7

    def fit(self) -> Self:
        self._subjects = sorted(
            self._inputs.presence["subject"].unique().to_list()
        )
        self._observation_end = self._inputs.presence["end"].max()

        histories = _hawkes.history_data(
            self._inputs, self._subjects, self._observation_end,
        )
        exposure = calendar_exposure(
            self._inputs.presence, self._subjects,
        )

        totals = np.array([
            history.events.size for history in histories
        ], dtype=float)

        baseline = totals / exposure.sum(axis=(1, 2))

        bounds = [
            *[(-30, 30)] * len(baseline),
            *[(-10, 10)] * 31,
            (0, 1 - 1e-6),
            (np.log(1 / (365 * 24)), np.log(3600)),
        ]

        results = [
            minimize(
                self._objective,
                np.r_[
                    np.zeros_like(baseline),
                    np.zeros(31), # 7 weekday coefficients + 24 hourly coefficients
                    0.2,
                    np.log(decay),
                ],
                args=(histories, baseline, exposure),
                method="L-BFGS-B",
                bounds=bounds,
            )
            for decay in (1 / 168, 1 / 24, 1.0)
        ]

        converged = [
            result for result in results
            if result.success and np.isfinite(result.fun)
        ]

        if not converged:
            raise RuntimeError(
                "Calendar Hawkes parameter estimation failed to converge."
            )

        result = min(converged, key=lambda r: r.fun)
        self._optimization_result = result

        coefficients = result.x[-33:-2]
        self._day_effects = coefficients[:7]
        self._hour_effects = coefficients[7:]

        self._calendar = np.exp(
            self._day_effects[:, None] + self._hour_effects[None, :]
        )

        self._eta = float(result.x[-2])
        self._beta = float(np.exp(result.x[-1]))
        self._alpha = self._eta * self._beta

        self._rates = baseline * np.exp(result.x[:-33])

        self._initial_excitation = _hawkes.initial_excitation(
            histories, self._alpha, self._beta,
        )
        self._marks = self._empirical_mark_distribution()

        self._temporal_log_likelihood = float(
            -result.fun
            + self.regularization / 2 * (coefficients @ coefficients)
        )

        self._joint_log_likelihood = (
            self._temporal_log_likelihood
            + self._mark_log_likelihood()
        )

        self._forecast_cache = None

        return self

    def _objective(
        self,
        params: np.ndarray,
        histories: list[_hawkes.History],
        baseline: np.ndarray,
        exposure: np.ndarray,
    ) -> float:
        rates = baseline * np.exp(params[:-33])
        coefficients = params[-33:-2]
        calendar = np.exp(
            coefficients[:7, None] + coefficients[None, 7:]
        )

        eta = params[-2]
        beta = np.exp(params[-1])
        alpha = eta * beta

        loss = self.regularization / 2 * (coefficients @ coefficients)

        for mu, history, observed_exposure in zip(rates, histories, exposure):
            previous, integral = _hawkes.history_terms(
                history.events, history.presence, beta,
            )

            intensity = (
                mu * calendar[history.days, history.hours]
                + alpha * previous
            )

            loss += (
                mu * (observed_exposure * calendar).sum()
                + alpha * integral
                - np.log(intensity).sum()
            )

        return float(loss)

    def _baseline_at(
        self,
        times: Sequence[datetime],
    ) -> np.ndarray:
        return (
            calendar_values(self._calendar, times)[:, None]
            * self._rates
        )

    def _forecast_schedule(
        self,
        start: datetime,
        end: datetime,
    ) -> _hawkes.ForecastSchedule:
        return _hawkes.forecast_schedule(
            self._observation_end, start, end, self._baseline_at,
        )

    def _forecast_samples(
        self,
        start: datetime,
        end: datetime,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (start, end, self.simulations, self.random_seed)

        if self._forecast_cache is None or self._forecast_cache[0] != key:
            samples = _hawkes.forecast_samples(
                self._forecast_schedule(start, end),
                self._initial_excitation,
                self._alpha,
                self._beta,
                self.simulations,
                np.random.default_rng(self.random_seed),
            )
            self._forecast_cache = (key, *samples)

        return self._forecast_cache[1:]

    def _pmf(self, start: datetime, end: datetime) -> xr.DataArray:
        samples, _ = self._forecast_samples(start, end)
        return simulation.pmf(samples)

    def _hourly_pmf(self, start: datetime, end: datetime) -> xr.DataArray:
        samples, _ = self._forecast_samples(start, end)
        schedule = self._forecast_schedule(start, end)
        return simulation.hourly_pmf(
            samples, schedule.times[schedule.offset:-1],
        )

    def _cdf(self, start: datetime, end: datetime) -> xr.DataArray:
        _, excitation = self._forecast_samples(start, end)
        return _hawkes.waiting_time_cdf(
            self._forecast_schedule(start, end), excitation, self._beta,
        )

    def _forecast_mark_distribution(
        self, start: datetime, end: datetime,
    ) -> xr.DataArray:
        _, excitation = self._forecast_samples(start, end)
        subject_mass = _hawkes.forecast_subject_mass(
            self._forecast_schedule(start, end), excitation, self._beta,
        )
        return mark_distribution(self._marks, subject_mass, self._subjects)

    def _intensity(self, start: datetime, end: datetime) -> xr.DataArray:
        times, edges, rates, offset = self._forecast_schedule(start, end)
        excitation = _hawkes.expected_excitation(
            edges, rates, self._initial_excitation, self._alpha, self._beta,
        )
        expected = self._baseline_at(times) + excitation

        return xr.DataArray(
            expected[offset:],
            dims=("time", "subject"),
            coords={"time": times[offset:], "subject": self._subjects},
        )