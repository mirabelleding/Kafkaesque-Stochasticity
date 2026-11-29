from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Self

import numpy as np
import xarray as xr
from scipy.optimize import minimize

from .base import StochasticProcess
from .common import markov as _markov
from .common import simulation
from .common.calendar import (
    calendar_values,
    elapsed_hours,
    hourly_intervals,
    interval_durations,
)


class CalendarMMPPProcess(StochasticProcess):
    name = "calendar_mmpp"
    regularization: ClassVar[float] = 1.0
    simulations: ClassVar[int] = 10_000
    random_seed: ClassVar[int] = 7
    mark_regularization: ClassVar[float] = 10.0

    def fit(self) -> Self:
        self._subjects = sorted(
            self._inputs.presence["subject"].unique().to_list()
        )
        self._scores = [*map(str, range(1, 11)), "inf"]

        history = _markov.history_data(
            self._inputs, self._subjects, self._scores,
        )
        self._observation_end = history.times[-1]

        plan = _markov.calendar_history(history)

        totals = history.subject_counts.sum(axis=0)
        exposure = history.durations @ history.presence
        baseline = totals / exposure

        mark_counts = history.mark_counts.sum(axis=0) + 0.5
        reference = mark_counts / mark_counts.sum()
        logits = np.log(reference[:-1] / reference[-1])
        tilt = np.linspace(-1, 1, len(reference))
        tilt = tilt[:-1] - tilt[-1]

        bounds = [
            *[(-30, 20)] * 	len(baseline),
            (0, np.log(1000)),
            *[(np.log(1 / 8760), np.log(1.0))] * 2,
            *[(-20, 20)] * (2 * (len(reference) - 1)),
            *[(-10, 10)] * 31,
        ]

        results = [
            minimize(
                self._objective,
                np.r_[
                    np.zeros_like(baseline),
                    np.log(contrast),
                    np.log([1 / low_duration, 1 / high_duration]),
                    logits - direction * tilt,
                    logits + direction * tilt,
                    np.zeros(31),  # 7 weekday coefficients + 24 hourly coefficients
                ],
                args=(plan, baseline, reference),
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
            raise RuntimeError("Calendar MMPP parameter estimation failed to converge.")

        result = min(converged, key=lambda r: r.fun)
        self._optimization_result = result

        self._rates, self._transition_rates, log_marks, self._calendar = (
            self._parameters(result.x, baseline)
        )
        self._day_effects = result.x[-31:-24]
        self._hour_effects = result.x[-24:]
        self._generator = _markov.generator(self._transition_rates)
        self._stationary = _markov.stationary(self._transition_rates)
        self._state_marks = np.exp(log_marks)
        self._contrast = float(np.exp(result.x[len(baseline)]))

        # Expand hourly boundaries only once, after estimation, for state diagnostics.
        history = _markov.history_data(
            self._inputs, self._subjects, self._scores, calendar=True,
        )
        # Survival uses the calendar at the left endpoint; events use their own timestamp.
        self._event_days = np.array([t.weekday() for t in history.times])
        self._event_hours = np.array([t.hour for t in history.times])
        self._interval_days = np.r_[self._event_days[0], self._event_days[:-1]]
        self._interval_hours = np.r_[self._event_hours[0], self._event_hours[:-1]]

        self._joint_log_likelihood, states = _markov.filter_history(
            history,
            self._rates,
            self._transition_rates,
            log_marks,
            return_states=True,
            interval_factors=self._calendar[self._interval_days, self._interval_hours],
            event_factors=self._calendar[self._event_days, self._event_hours],
        )

        self._temporal_log_likelihood, _ = (
            _markov.filter_calendar_history(
                plan,
                self._rates,
                self._transition_rates,
                np.zeros_like(log_marks),
                self._calendar,
            )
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rates, transition_rates, log_marks = _markov.unpack_parameters(
            params[:-31], baseline, len(self._scores),
        )

        coefficients = params[-31:]
        calendar = np.exp(
            coefficients[:7, None] + coefficients[None, 7:]
        )

        return rates, transition_rates, log_marks, calendar

    def _objective(
        self,
        params: np.ndarray,
        plan: _markov.CalendarHistory,
        baseline: np.ndarray,
        reference: np.ndarray,
    ) -> float:
        rates, transition_rates, log_marks, calendar = self._parameters(params, baseline)

        likelihood, _ = _markov.filter_calendar_history(
            plan, rates, transition_rates, log_marks, calendar,
        )

        return float(
            -likelihood
            - self.mark_regularization * (log_marks @ reference).sum()
            + self.regularization / 2 * (params[-31:] @ params[-31:])
        )

    def _forecast_state(self, start: datetime) -> np.ndarray:
        if start < self._observation_end:
            raise ValueError(
                "Forecast start cannot precede the end of the observation period."
            )

        gap = (start - self._observation_end).total_seconds() / 3600

        return _markov.state_probabilities(
            self._state_probabilities, self._transition_rates, gap,
        )

    def _total_rates(self, start: datetime, end: datetime) -> np.ndarray:
        times = [a for a, _ in hourly_intervals(start, end)]
        return calendar_values(self._calendar, times)[:, None] * self._rates.sum(axis=1)

    def _forecast_samples(
        self, start: datetime, end: datetime,
    ) -> np.ndarray:
        key = (start, end, self.simulations, self.random_seed)

        if self._forecast_cache is None or self._forecast_cache[0] != key:
            samples = _markov.simulate_counts(
                self._forecast_state(start),
                self._transition_rates,
                self._total_rates(start, end),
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

        probabilities = _markov.piecewise_waiting_time_cdf(
            self._forecast_state(start),
            self._transition_rates,
            self._total_rates(start, end),
            interval_durations(hourly_intervals(start, end)),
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
        mass = _markov.piecewise_first_event_state_mass(
            self._forecast_state(start),
            self._transition_rates,
            self._total_rates(start, end),
            interval_durations(hourly_intervals(start, end)),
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

        probabilities = _markov.state_probabilities(
            self._forecast_state(start),
            self._transition_rates,
            elapsed_hours(times, start),
        )

        return xr.DataArray(
            calendar_values(self._calendar, times)[:, None] * (probabilities @ self._rates),
            dims=("time", "subject"),
            coords={"time": times, "subject": self._subjects},
        )
