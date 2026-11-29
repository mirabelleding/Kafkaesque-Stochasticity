from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm
from scipy.special import log_softmax

from kafkaesque_stochasticity.core.inputs import Inputs

from .calendar import elapsed_hours, hourly_intervals


class History(NamedTuple):
    times: list[datetime]
    durations: np.ndarray
    presence: np.ndarray
    subject_counts: np.ndarray
    mark_counts: np.ndarray


def history_data(
    inputs: Inputs,
    subjects: Sequence[str],
    scores: Sequence[str],
    *,
    calendar: bool = False,
) -> History:
    intervals = list(
        inputs.presence.select("subject", "start", "end").iter_rows()
    )
    events = list(
        inputs.occurrences.select(
            "subject", "occurred_at", "ka_score"
        ).iter_rows()
    )

    times = sorted({
        *(t for _, start, end in intervals for t in (start, end)),
        *(t for _, t, _ in events),
    })

    if calendar:
        times = sorted({
            *times,
            *(a for a, _ in hourly_intervals(times[0], times[-1])),
        })

    time_index = {t: i for i, t in enumerate(times)}
    subject_index = {s: i for i, s in enumerate(subjects)}
    score_index = {m: i for i, m in enumerate(scores)}

    changes = np.zeros((len(times), len(subjects)))
    subject_counts = np.zeros_like(changes)
    mark_counts = np.zeros((len(times), len(scores)))

    for subject, start, end in intervals:
        i = subject_index[subject]
        changes[time_index[start], i] += 1
        changes[time_index[end], i] -= 1

    for subject, timestamp, score in events:
        i = time_index[timestamp]
        subject_counts[i, subject_index[subject]] += 1
        mark_counts[i, score_index[str(score)]] += 1

    # Each row represents the interval preceding its timestamp.
    presence = np.vstack((
        np.zeros(len(subjects)),
        changes.cumsum(axis=0)[:-1],
    ))

    return History(
        times,
        np.diff(elapsed_hours(times, times[0]), prepend=0),
        presence,
        subject_counts,
        mark_counts,
    )


def stationary(transition_rates: np.ndarray) -> np.ndarray:
    return transition_rates[::-1] / transition_rates.sum()


def generator(transition_rates: np.ndarray) -> np.ndarray:
    q01, q10 = transition_rates
    return np.array([[-q01, q01], [q10, -q10]])


def state_probabilities(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    elapsed: float | np.ndarray,
) -> np.ndarray:
    equilibrium = stationary(transition_rates)
    decay = np.exp(-transition_rates.sum() * np.asarray(elapsed))

    return equilibrium + decay[..., None] * (initial - equilibrium)


def survival_matrices(
    transition_rates: np.ndarray,
    rates: np.ndarray,
    durations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q01, q10 = transition_rates
    low, high = rates.T

    a = -q01 - low
    d = -q10 - high
    difference = a - d
    gap = np.hypot(difference, 2 * np.sqrt(q01 * q10))
    lower = (a + d - gap) / 2

    # Extract the dominant exponential to avoid underflow on long intervals.
    upper = (q01 * high + q10 * low + low * high) / lower
    scale = upper * durations
    decay = np.exp(-gap * durations)
    factor = -np.expm1(-gap * durations) / gap

    small = 2 * q01 * q10 / (gap + np.abs(difference))
    large = (gap + np.abs(difference)) / 2

    matrices = np.empty((len(durations), 2, 2))
    matrices[:, 0, 0] = decay + factor * np.where(difference >= 0, large, small)
    matrices[:, 1, 1] = decay + factor * np.where(difference >= 0, small, large)
    matrices[:, 0, 1] = factor * q01
    matrices[:, 1, 0] = factor * q10

    return matrices, scale


def filter_history(
    history: History,
    rates: np.ndarray,
    transition_rates: np.ndarray,
    log_marks: np.ndarray,
    *,
    return_states: bool = False,
    interval_factors: np.ndarray | None = None,
    event_factors: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    active = rates[0] > 0
    log_emission = (
        history.subject_counts[:, active] @ np.log(rates[:, active]).T
        + history.mark_counts @ log_marks.T
    )

    total_rates = history.presence @ rates.T

    if interval_factors is not None:
        total_rates *= interval_factors[:, None]

    if event_factors is not None:
        log_emission += (
            history.subject_counts.sum(axis=1) * np.log(event_factors)
        )[:, None]

    matrices, scale = survival_matrices(
        transition_rates, total_rates, history.durations,
    )

    emission_scale = log_emission.max(axis=1)
    emissions = np.exp(log_emission - emission_scale[:, None])
    matrices *= emissions[:, None, :]

    probability = stationary(transition_rates)
    likelihood = float(scale.sum() + emission_scale.sum())
    if not return_states:
        return _forward_product(matrices, probability, likelihood)

    states = []

    for matrix in matrices:
        probability = probability @ matrix
        normalizer = probability.sum()

        if normalizer <= 0 or not np.isfinite(normalizer):
            return -np.inf, probability

        likelihood += np.log(normalizer)
        probability /= normalizer

        states.append(probability.copy())

    return likelihood, np.array(states)


def _forward_product(
    matrices: np.ndarray,
    initial: np.ndarray,
    likelihood: float,
) -> tuple[float, np.ndarray]:
    # Preserve chronological multiplication order while rescaling each product.
    while len(matrices) > 1:
        pairs = len(matrices) // 2
        products = matrices[:2 * pairs:2] @ matrices[1:2 * pairs:2]
        normalizers = products.max(axis=(1, 2))

        if (normalizers <= 0).any() or not np.isfinite(normalizers).all():
            return -np.inf, initial

        likelihood += np.log(normalizers).sum()
        products /= normalizers[:, None, None]
        matrices = (
            np.concatenate((products, matrices[-1:]))
            if len(matrices) % 2 else products
        )

    probability = initial @ matrices[0]
    normalizer = probability.sum()

    if normalizer <= 0 or not np.isfinite(normalizer):
        return -np.inf, probability

    return float(likelihood + np.log(normalizer)), probability / normalizer


def unpack_parameters(
    params: np.ndarray,
    baseline: np.ndarray,
    score_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(baseline)
    low = baseline * np.exp(params[:n])
    rates = np.stack((low, low * np.exp(params[n])))
    transition_rates = np.exp(params[n + 1:n + 3])

    logits = np.column_stack((
        params[n + 3:].reshape(2, score_count - 1),
        np.zeros(2),
    ))

    return rates, transition_rates, log_softmax(logits, axis=1)


def waiting_time_cdf(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    rates: np.ndarray,
    elapsed: np.ndarray,
) -> np.ndarray:
    matrices, scale = survival_matrices(
        transition_rates,
        np.broadcast_to(rates, (len(elapsed), 2)),
        elapsed,
    )

    log_survival = scale + np.log((initial @ matrices).sum(axis=1))

    return -np.expm1(np.minimum(log_survival, 0))


def first_event_state_mass(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    rates: np.ndarray,
    duration: float,
) -> np.ndarray:
    # Absorption into a state-specific first-arrival category.
    killed = generator(transition_rates) - np.diag(rates)
    augmented = np.zeros((4, 4))
    augmented[:2, :2] = killed
    augmented[:2, 2:] = np.diag(rates)

    return initial @ expm(augmented * duration)[:2, 2:]


def simulate_counts(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    rates: np.ndarray,
    durations: np.ndarray,
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    state = (rng.random(simulations) < initial[1]).astype(int)
    waiting = rng.exponential(1 / transition_rates[state])
    counts = np.empty((simulations, len(durations)), dtype=np.int64)

    rates = np.broadcast_to(rates, (len(durations), 2))

    for i, (duration, (low, high)) in enumerate(zip(durations, rates)):
        remaining = np.full(simulations, duration)
        high_exposure = np.zeros(simulations)
        active = np.arange(simulations)

        while active.size:
            residence = np.minimum(waiting[active], remaining[active])
            high_exposure[active] += residence * state[active]
            remaining[active] -= residence
            waiting[active] -= residence

            active = active[remaining[active] > 0]
            state[active] = 1 - state[active]
            waiting[active] = rng.exponential(1 / transition_rates[state[active]])

        mean = low * duration + (high - low) * high_exposure
        counts[:, i] = rng.poisson(np.maximum(mean, 0))

    return counts



def piecewise_waiting_time_cdf(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    rates: np.ndarray,
    durations: np.ndarray,
) -> np.ndarray:
    matrices, scale = survival_matrices(
        transition_rates, rates, durations,
    )

    probability = initial.copy()
    log_survival = 0.0
    probabilities = [0.0]

    for matrix, log_scale in zip(matrices, scale):
        probability = probability @ matrix
        normalizer = probability.sum()
        log_survival += log_scale + np.log(normalizer)
        probability /= normalizer
        probabilities.append(-np.expm1(min(log_survival, 0.0)))

    return np.array(probabilities)


def piecewise_first_event_state_mass(
    initial: np.ndarray,
    transition_rates: np.ndarray,
    rates: np.ndarray,
    durations: np.ndarray,
) -> np.ndarray:
    probability = initial.copy()
    mass = np.zeros(2)
    Q = generator(transition_rates)

    # Reuse transition matrices for identical calendar intensities and durations.
    matrices = {}

    for baseline, duration in zip(rates, durations):
        key = (*baseline, duration)

        if key not in matrices:
            augmented = np.zeros((4, 4))
            augmented[:2, :2] = Q - np.diag(baseline)
            augmented[:2, 2:] = np.diag(baseline)
            matrices[key] = expm(augmented * duration)[:2]

        matrix = matrices[key]
        mass += probability @ matrix[:, 2:]
        probability = probability @ matrix[:, :2]

    return mass