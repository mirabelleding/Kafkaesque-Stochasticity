from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.integrate import quad_vec

from kafkaesque_stochasticity.core.inputs import Inputs

from .calendar import elapsed_hours, hourly_intervals


class History(NamedTuple):
    events: np.ndarray
    presence: np.ndarray
    days: np.ndarray
    hours: np.ndarray


class ForecastSchedule(NamedTuple):
    times: list[datetime]
    edges: np.ndarray
    rates: np.ndarray
    offset: int


def history_data(
    inputs: Inputs,
    subjects: Sequence[str],
    observation_end: datetime,
) -> list[History]:
    timestamps = {subject: [] for subject in subjects}
    presence = {subject: [] for subject in subjects}

    for subject, timestamp in (
        inputs.occurrences.select("subject", "occurred_at").iter_rows()
    ):
        timestamps[subject].append(timestamp)

    for subject, start, end in (
        inputs.presence.select("subject", "start", "end").iter_rows()
    ):
        presence[subject].append((start, end))

    histories = []

    for subject in subjects:
        times = sorted(timestamps[subject])
        histories.append(History(
            events=elapsed_hours(times, observation_end),
            presence=np.array([
                elapsed_hours(interval, observation_end)
                for interval in presence[subject]
            ]),
            days=np.array([t.weekday() for t in times], dtype=int),
            hours=np.array([t.hour for t in times], dtype=int),
        ))

    return histories


def integrated_decay(
    duration: float | np.ndarray,
    beta: float | np.ndarray,
) -> float | np.ndarray:
    return -np.expm1(-beta * duration) / beta


def excitation_terms(  #renamed from historical terms
    events: np.ndarray,
    presence: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, float]:
    timestamps, inverse, counts = np.unique(
        events,
        return_inverse=True,
        return_counts=True,
    )

    previous = np.zeros_like(timestamps)

    for i, gap in enumerate(np.diff(timestamps), start=1):
        previous[i] = np.exp(-beta * gap) * (
            counts[i - 1] + previous[i - 1]
        )

    within = np.arange(events.size) - np.repeat(
        np.cumsum(counts) - counts,
        counts,
    )

    left = np.maximum(presence[:, 0, None] - events, 0)
    right = np.maximum(presence[:, 1, None] - events, 0)

    integral = (
        np.exp(-beta * left)
        * integrated_decay(right - left, beta)
    ).sum()

    return previous[inverse] + within, float(integral)


def initial_excitation(
    histories: Sequence[History],
    alpha: np.ndarray,
    beta: float,
) -> np.ndarray:
    return alpha * np.array([
        np.exp(beta * history.events).sum()
        for history in histories
    ])


def forecast_schedule(
    observation_end: datetime,
    start: datetime,
    end: datetime,
    baseline_at: Callable[[Sequence[datetime]], np.ndarray],
) -> ForecastSchedule:
    if start < observation_end:
        raise ValueError(
            "Forecast start cannot precede "
            "the end of the observation period."
        )

    intervals = (
        *hourly_intervals(observation_end, start),
        *hourly_intervals(start, end),
    )

    times = [*(a for a, _ in intervals), end]

    return ForecastSchedule(
        times=times,
        edges=elapsed_hours(times, observation_end),
        rates=baseline_at(times[:-1]),
        offset=times.index(start),
    )


def _truncated_exponential(
    remaining: np.ndarray,
    beta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    return -np.log1p(
        rng.random(remaining.size)
        * np.expm1(-beta * remaining)
    ) / beta


def simulate_events(
    mu: float,
    alpha: float,
    beta: float,
    initial: float,
    horizon: float,
    simulations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    return simulate_piecewise_events(
        np.array([0.0, horizon]),
        np.array([mu]),
        alpha,
        beta,
        initial,
        simulations,
        rng,
    )


def simulate_piecewise_events(
    edges: np.ndarray,
    rates: np.ndarray,
    alpha: float,
    beta: float,
    initial: float,
    simulations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    horizon = edges[-1]
    paths = np.arange(simulations)

    means = rates * np.diff(edges)

    immigrants = np.repeat(
        paths,
        rng.poisson(means.sum(), simulations),
    )

    if immigrants.size:
        buckets = rng.choice(
            len(rates),
            size=immigrants.size,
            p=means / means.sum(),
        )

        immigrant_times = rng.uniform(
            edges[buckets],
            edges[buckets + 1],
        )
    else:
        immigrant_times = np.empty(0)

    descendants = np.repeat(
        paths,
        rng.poisson(
            initial * integrated_decay(horizon, beta),
            simulations,
        ),
    )

    indices = np.r_[immigrants, descendants]

    times = np.r_[
        immigrant_times,
        _truncated_exponential(
            np.full(descendants.size, horizon),
            beta,
            rng,
        ),
    ]

    path_batches = [indices]
    time_batches = [times]

    while times.size:
        offspring = rng.poisson(
            alpha * integrated_decay(horizon - times, beta)
        )

        parents = np.repeat(times, offspring)
        indices = np.repeat(indices, offspring)

        times = parents + _truncated_exponential(
            horizon - parents,
            beta,
            rng,
        )

        path_batches.append(indices)
        time_batches.append(times)

    return (
        np.concatenate(path_batches),
        np.concatenate(time_batches),
    )


def forecast_samples(
    schedule: ForecastSchedule,
    initial: np.ndarray,
    alpha: np.ndarray,
    beta: float,
    simulations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    _, edges, rates, offset = schedule
    boundaries = edges[offset:]
    gap = boundaries[0]
    horizon = boundaries[-1]

    counts = np.zeros(
        (simulations, len(boundaries) - 1),
        dtype=np.int64,
    )

    excitation = np.tile(
        initial * np.exp(-beta * gap),
        (simulations, 1),
    )

    for i, state in enumerate(initial):
        paths, events = simulate_piecewise_events(
            edges,
            rates[:, i],
            alpha[i],
            beta,
            state,
            simulations,
            rng,
        )

        past = events < gap
        future = (events >= gap) & (events < horizon)

        np.add.at(
            excitation[:, i],
            paths[past],
            alpha[i] * np.exp(-beta * (gap - events[past])),
        )

        indices = np.searchsorted(
            boundaries,
            events[future],
            side="right",
        ) - 1

        np.add.at(counts, (paths[future], indices), 1)

    return counts, excitation


def waiting_time_cdf(
    schedule: ForecastSchedule,
    excitation: np.ndarray,
    beta: float,
) -> xr.DataArray:
    times, edges, rates, offset = schedule
    elapsed = edges[offset:] - edges[offset]

    baseline_integral = np.r_[
        0,
        np.cumsum(
            rates[offset:].sum(axis=1) * np.diff(elapsed)
        ),
    ]

    total_excitation = excitation.sum(axis=1)

    probabilities = np.array([
        -np.expm1(
            -integral
            -total_excitation * integrated_decay(t, beta)
        ).mean()
        for t, integral in zip(elapsed, baseline_integral)
    ])

    return xr.DataArray(
        probabilities,
        dims=("time",),
        coords={"time": times[offset:]},
    )


def _weighted_first_event_density(
    t: float,
    rates: np.ndarray,
    excitation: np.ndarray,
    weights: np.ndarray,
    beta: float,
) -> np.ndarray:
    survival = weights * np.exp(
        -rates.sum() * t
        -excitation.sum(axis=1) * integrated_decay(t, beta)
    )

    return (
        rates * survival.sum()
        + np.exp(-beta * t) * (survival @ excitation)
    )


def piecewise_first_event_subject_mass(
    edges: np.ndarray,
    rates: np.ndarray,
    excitation: np.ndarray,
    beta: float,
) -> np.ndarray:
    mass = np.zeros(rates.shape[1])
    weights = np.full(len(excitation), 1 / len(excitation))
    state = excitation.copy()

    for duration, baseline in zip(np.diff(edges), rates):
        hazard = baseline.sum() + state.sum(axis=1).max()

        points = sorted({
            t for t in (
                1 / beta,
                10 / beta,
                1 / hazard if hazard > 0 else np.inf,
                10 / hazard if hazard > 0 else np.inf,
            )
            if 0 < t < duration
        })

        mass += quad_vec(
            _weighted_first_event_density,
            0,
            duration,
            args=(baseline, state, weights, beta),
            points=points,
        )[0]

        weights *= np.exp(
            -baseline.sum() * duration
            -state.sum(axis=1) * integrated_decay(duration, beta)
        )

        state *= np.exp(-beta * duration)

    return mass


def first_event_subject_mass(
    rates: np.ndarray,
    excitation: np.ndarray,
    beta: float,
    duration: float,
) -> np.ndarray:
    return piecewise_first_event_subject_mass(
        np.array([0.0, duration]),
        rates[None, :],
        excitation,
        beta,
    )


def forecast_subject_mass(
    schedule: ForecastSchedule,
    excitation: np.ndarray,
    beta: float,
) -> np.ndarray:
    _, edges, rates, offset = schedule
    edges = edges[offset:] - edges[offset]
    rates = rates[offset:]

    # Merge adjacent intervals with identical baselines before integration.
    indices = np.r_[0, np.flatnonzero(
        np.any(rates[1:] != rates[:-1], axis=1)
    ) + 1]

    return piecewise_first_event_subject_mass(
        edges[np.r_[indices, len(rates)]],
        rates[indices],
        excitation,
        beta,
    )


def expected_excitation(
    edges: np.ndarray,
    rates: np.ndarray,
    initial: np.ndarray,
    alpha: np.ndarray,
    beta: float,
) -> np.ndarray:
    state = np.empty((len(edges), len(initial)))
    state[0] = initial

    delta = beta - alpha

    for i, duration in enumerate(np.diff(edges)):
        state[i + 1] = (
            state[i] * np.exp(-delta * duration)
            + alpha * rates[i] * integrated_decay(duration, delta)
        )

    return state