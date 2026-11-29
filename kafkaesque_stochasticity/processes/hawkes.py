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
from .common.marks import mark_distribution


class HawkesProcess(StochasticProcess):
    name = "hawkes"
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

        totals = np.array([
            history.events.size for history in histories
        ], dtype=float)

        exposure = np.array([
            np.diff(history.presence, axis=1).sum()
            for history in histories
        ])

        baseline = totals / exposure
        active = totals > 0
        active_histories = [
            history for history, include in zip(histories, active)
            if include
        ]

        bounds = [
            *[(-30, 0)] * active.sum(),
            (0, 1 - 1e-6),
            (np.log(1 / (365 * 24)), np.log(3600)),
        ]

        results = [
            minimize(
                self._objective,
                np.r_[np.zeros(active.sum()), 0.2, np.log(decay)],
                args=(active_histories, baseline[active]),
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
                "Hawkes parameter estimation failed to converge."
            )

        result = min(converged, key=lambda r: r.fun)
        self._optimization_result = result

        self._eta = float(result.x[-2])
        self._beta = float(np.exp(result.x[-1]))
        self._alpha = self._eta * self._beta

        self._rates = baseline.copy()
        self._rates[active] *= np.exp(result.x[:-2])

        self._initial_excitation = _hawkes.initial_excitation(
            histories, self._alpha, self._beta,
        )

        self._marks = self._empirical_mark_distribution()
        self._forecast_cache = None

        return self

    @staticmethod
    def _objective(
        params: np.ndarray,
        histories: list[_hawkes.History],
        baseline: np.ndarray,
    ) -> float:
        rates = baseline * np.exp(params[:-2])
        eta = params[-2]
        beta = np.exp(params[-1])
        alpha = eta * beta

        loss = 0.0

        for mu, history in zip(rates, histories):
            previous, integral = _hawkes.history_terms(
                history.events, history.presence, beta,
            )
            exposure = np.diff(history.presence, axis=1).sum()
            intensity = mu + alpha * previous

            loss += (
                mu * exposure
                + alpha * integral
                - np.log(intensity).sum()
            )

        return float(loss)

    def _baseline_at(
        self,
        times: Sequence[datetime],
    ) -> np.ndarray:
        return np.broadcast_to(
            self._rates, (len(times), len(self._rates)),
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