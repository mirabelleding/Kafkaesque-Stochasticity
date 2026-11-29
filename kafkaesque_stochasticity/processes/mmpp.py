from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Self

import numpy as np
import xarray as xr
from scipy.optimize import minimize

from .base import StochasticProcess
from .common import markov as _mmpp
from .common import simulation
from .common.calendar import elapsed_hours, hourly_intervals, interval_durations


class MMPPProcess(StochasticProcess):
    name = "mmpp"
    simulations: ClassVar[int] = 10_000
    random_seed: ClassVar[int] = 7
    mark_regularization: ClassVar[float] = 10.0

    def fit(self) -> Self:
        self._subjects = sorted(
            self._inputs.presence["subject"].unique().to_list()
        )
        self._scores = [*map(str, range(1, 11)), "inf"]

        history = _mmpp.history_data(
            self._inputs, self._subjects, self._scores,
        )
        self._observation_end = history.times[-1]

        totals = history.subject_counts.sum(axis=0)
        exposure = history.durations @ history.presence
        baseline = totals / exposure
        active = totals > 0

        mark_counts = history.mark_counts.sum(axis=0) + 0.5
        reference = mark_counts / mark_counts.sum()
        logits = np.log(reference[:-1] / reference[-1])
        tilt = np.linspace(-1, 1, len(reference))
        tilt = tilt[:-1] - tilt[-1]

        bounds = [
            *[(-30, 20)] * int(active.sum()),
            (0, np.log(1000)),
            *[(np.log(1 / 8760), np.log(1.0))] * 2,
            *[(-20, 20)] * (2 * (len(reference) - 1)),
        ]

        results = [
            minimize(
                self._objective,
                np.r_[
                    np.zeros(active.sum()),
                    np.log(contrast),
                    np.log([1 / low_duration, 1 / high_duration]),
                    logits - direction * tilt,
                    logits + direction * tilt,
                ],
                args=(history, baseline, reference),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-9},
            )
            for contrast, low_duration, high_duration, direction in (
                (4, 168, 24, 0.5),
                (10, 24, 24, -0.5),
                (2, 168, 168, 0),
            )
        ]

        converged = [
            result for result in results
            if result.success and np.isfinite(result.fun)
        ]

        if not converged:
            raise RuntimeError("MMPP parameter estimation failed to converge.")

        result = min(converged, key=lambda r: r.fun)
        self._optimization_result = result

        self._rates, self._transition_rates, log_marks = self._parameters(
            result.x, baseline,
        )
        self._generator = _mmpp.generator(self._transition_rates)
        self._stationary = _mmpp.stationary(self._transition_rates)
        self._state_marks = np.exp(log_marks)
        self._contrast = float(np.exp(result.x[active.sum()]))

        self._log_likelihood, states = _mmpp.filter_history(
            history,
            self._rates,
            self._transition_rates,
            log_marks,
            return_states=True,
        )

        self._filtered_states = xr.DataArray(
            states,
            dims=("time", "state"),
            coords={"time": history.times, "state": [0, 1]},
        )
        self._state_probabilities = states[-1]
        self._forecast_cache = None

        return self

    def _parameters(
        self,
        params: np.ndarray,
        baseline: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        active = baseline > 0
        active_rates, transition_rates, log_marks = _mmpp.unpack_parameters(
            params, baseline[active], len(self._scores),
        )

        rates = np.zeros((2, len(baseline)))
        rates[:, active] = active_rates

        return rates, transition_rates, log_marks

    def _objective(
        self,
        params: np.ndarray,
        history: _mmpp.History,
        baseline: np.ndarray,
        reference: np.ndarray,
    ) -> float:
        rates, transition_rates, log_marks = self._parameters(params, baseline)

        likelihood, _ = _mmpp.filter_history(
            history, rates, transition_rates, log_marks,
        )

        return float(
            -likelihood - self.mark_regularization * (log_marks @ reference).sum()
        )

    def _forecast_state(self, start: datetime) -> np.ndarray:
        if start < self._observation_end:
            raise ValueError(
                "Forecast start cannot precede the end of the observation period."
            )

        gap = (start - self._observation_end).total_seconds() / 3600

        return _mmpp.state_probabilities(
            self._state_probabilities, self._transition_rates, gap,
        )

    def _forecast_samples(
        self, start: datetime, end: datetime,
    ) -> np.ndarray:
        key = (start, end, self.simulations, self.random_seed)

        if self._forecast_cache is None or self._forecast_cache[0] != key:
            samples = _mmpp.simulate_counts(
                self._forecast_state(start),
                self._transition_rates,
                self._rates.sum(axis=1),
                interval_durations(hourly_intervals(start, end)),
                self.simulations,
                np.random.default_rng(self.random_seed),
            )
            self._forecast_cache = (key, samples)

        return self._forecast_cache[1]

    def _pmf(self, start: datetime, end: datetime) -> xr.DataArray:
        return simulation.pmf(self._forecast_samples(start, end))

    def _hourly_pmf(self, start: datetime, end: datetime) -> xr.DataArray:
        return simulation.hourly_pmf(
            self._forecast_samples(start, end),
            [a for a, _ in hourly_intervals(start, end)],
        )

    def _cdf(self, start: datetime, end: datetime) -> xr.DataArray:
        times = [start, *(b for _, b in hourly_intervals(start, end))]

        probabilities = _mmpp.waiting_time_cdf(
            self._forecast_state(start),
            self._transition_rates,
            self._rates.sum(axis=1),
            elapsed_hours(times, start),
        )

        return xr.DataArray(
            probabilities,
            dims=("time",),
            coords={"time": times},
        )

    def _forecast_mark_distribution(
        self, start: datetime, end: datetime,
    ) -> xr.DataArray:
        totals = self._rates.sum(axis=1)
        mass = _mmpp.first_event_state_mass(
            self._forecast_state(start),
            self._transition_rates,
            totals,
            (end - start).total_seconds() / 3600,
        )

        subject_probabilities = self._rates / totals[:, None]
        probabilities = (
            subject_probabilities.T @ (mass[:, None] * self._state_marks)
        ) / mass.sum()

        return xr.DataArray(
            probabilities,
            dims=("subject", "ka_score"),
            coords={"subject": self._subjects, "ka_score": self._scores},
        )

    def _intensity(self, start: datetime, end: datetime) -> xr.DataArray:
        times = [start, *(b for _, b in hourly_intervals(start, end))]

        probabilities = _mmpp.state_probabilities(
            self._forecast_state(start),
            self._transition_rates,
            elapsed_hours(times, start),
        )

        return xr.DataArray(
            probabilities @ self._rates,
            dims=("time", "subject"),
            coords={"time": times, "subject": self._subjects},
        )