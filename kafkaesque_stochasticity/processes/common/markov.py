from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm
from scipy.special import log_softmax

from kafkaesque_stochasticity.core.inputs import Inputs

from .calendar import elapsed_hours, hourly_intervals, weekly_partition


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
    mark_counts = np.zeros((len(times), len(subjects), len(scores)))

    for subject, start, end in intervals:
        i = subject_index[subject]
        changes[time_index[start], i] += 1
        changes[time_index[end], i] -= 1

    for subject, timestamp, score in events:
        i = time_index[timestamp]
        j = subject_index[subject]
        subject_counts[i, j] += 1
        mark_counts[i, j, score_index[str(score)]] += 1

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
    log_emission = (
        history.subject_counts @ np.log(rates).T
        + np.einsum("tsm,ksm->tk", history.mark_counts, log_marks)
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


class CalendarHistory(NamedTuple):
    history: History
    patterns: np.ndarray
    partial_keys: np.ndarray
    week_powers: tuple[tuple[int, int], ...]
    factor_indices: np.ndarray
    emission_positions: np.ndarray
    event_slots: np.ndarray


def _calendar_slot(t: datetime) -> int:
    return t.weekday() * 24 + t.hour


def _range_nodes(start: int, end: int) -> list[int]:
    # Ordered segment-tree cover of the half-open range [start, end).
    left, right = start + 256, end + 256
    prefix, suffix = [], []

    while left < right:
        if left % 2:
            prefix.append(left)
            left += 1
        if right % 2:
            right -= 1
            suffix.append(right)
        left //= 2
        right //= 2

    return [*prefix, *reversed(suffix)]


def calendar_history(history: History) -> CalendarHistory:
    patterns, inverse = np.unique(
        history.presence, axis=0, return_inverse=True,
    )
    partials = {}
    powers = {}
    factors = []
    emission_positions = []
    hour = timedelta(hours=1)

    def partial(pattern: int, start: datetime, end: datetime) -> None:
        key = (pattern, _calendar_slot(start), (end - start).total_seconds() / 3600)
        factors.append((1, partials.setdefault(key, len(partials))))

    def span(pattern: int, start: datetime, end: datetime) -> None:
        if start >= end:
            return

        boundary = start.replace(minute=0, second=0, microsecond=0)
        if boundary < start:
            boundary = min(boundary + hour, end)
            partial(pattern, start, boundary)
            start = boundary

        hours = (end - start) // hour
        while hours:
            slot = _calendar_slot(start)
            length = min(hours, 168 - slot)
            factors.extend((0, pattern * 512 + node) for node in _range_nodes(slot, slot + length))
            start += length * hour
            hours -= length

        if start < end:
            partial(pattern, start, end)

    for i, (end, pattern) in enumerate(zip(history.times, inverse)):
        pattern = int(pattern)
        start = history.times[max(0, i - 1)]

        if start == end or not patterns[pattern].any():
            partial(pattern, start, end)
        else:
            first, weeks, last = weekly_partition(start, end)
            span(pattern, start, first)
            if weeks == 1:
                factors.append((0, pattern * 512 + 1))
            elif weeks > 1:
                key = (pattern, weeks)
                factors.append((2, powers.setdefault(key, len(powers))))
            span(pattern, last, end)

        emission_positions.append(len(factors) - 1)

    tree_size = len(patterns) * 512
    offsets = (0, tree_size, tree_size + len(partials))

    return CalendarHistory(
        history,
        patterns,
        np.array(list(partials), dtype=float).reshape(-1, 3),
        tuple(powers),
        np.array([offsets[kind] + index for kind, index in factors], dtype=int),
        np.array(emission_positions, dtype=int),
        np.array([_calendar_slot(t) for t in history.times], dtype=int),
    )


def _scaled_multiply(
    left: np.ndarray,
    left_scale: np.ndarray | float,
    right: np.ndarray,
    right_scale: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    product = left @ right
    normalizer = product.max(axis=(-2, -1))
    return product / normalizer[..., None, None], left_scale + right_scale + np.log(normalizer)


def _scaled_power(
    matrix: np.ndarray,
    scale: float,
    exponent: int,
) -> tuple[np.ndarray, float]:
    product = np.eye(2)
    log_scale = 0.0

    # Exponentiation by squaring, retaining the logarithmic normalization.
    while exponent:
        if exponent % 2:
            product, log_scale = _scaled_multiply(product, log_scale, matrix, scale)
        exponent //= 2
        if exponent:
            matrix, scale = _scaled_multiply(matrix, scale, matrix, scale)

    return product, float(log_scale)


def _weekly_products(
    patterns: np.ndarray,
    rates: np.ndarray,
    transition_rates: np.ndarray,
    calendar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(patterns)
    totals = patterns @ rates.T
    hourly = totals[:, None, :] * calendar.reshape(1, 168, 1)
    leaves, scale = survival_matrices(
        transition_rates, hourly.reshape(-1, 2), np.ones(count * 168),
    )

    # Pad to 256 leaves with identity matrices; these add zero elapsed time.
    matrices = np.broadcast_to(np.eye(2), (count, 512, 2, 2)).copy()
    scales = np.zeros((count, 512))
    matrices[:, 256:424] = leaves.reshape(count, 168, 2, 2)
    scales[:, 256:424] = scale.reshape(count, 168)

    width = 128
    while width:
        matrices[:, width:2 * width], scales[:, width:2 * width] = _scaled_multiply(
            matrices[:, 2 * width:4 * width:2], scales[:, 2 * width:4 * width:2],
            matrices[:, 2 * width + 1:4 * width:2], scales[:, 2 * width + 1:4 * width:2],
        )
        width //= 2

    return matrices, scales


def filter_calendar_history(
    plan: CalendarHistory,
    rates: np.ndarray,
    transition_rates: np.ndarray,
    log_marks: np.ndarray,
    calendar: np.ndarray,
) -> tuple[float, np.ndarray]:
    matrices, scales = _weekly_products(plan.patterns, rates, transition_rates, calendar)
    partial_patterns, slots, durations = plan.partial_keys.T
    partial_rates = (
        (plan.patterns[partial_patterns.astype(int)] @ rates.T)
        * calendar.ravel()[slots.astype(int), None]
    )
    partial_matrices, partial_scales = survival_matrices(transition_rates, partial_rates, durations)

    powered = [
        _scaled_power(matrices[pattern, 1], scales[pattern, 1], weeks)
        for pattern, weeks in plan.week_powers
    ]
    all_matrices = np.concatenate((
        matrices.reshape(-1, 2, 2),
        partial_matrices,
        np.array([matrix for matrix, _ in powered]).reshape(-1, 2, 2),
    ))
    all_scales = np.concatenate((
        scales.ravel(), partial_scales, np.array([scale for _, scale in powered]),
    ))

    factors = all_matrices[plan.factor_indices]
    likelihood = float(all_scales[plan.factor_indices].sum())

    history = plan.history
    log_emission = (
        history.subject_counts @ np.log(rates).T
        + np.einsum("tsm,ksm->tk", history.mark_counts, log_marks)
        + (history.subject_counts.sum(axis=1) * np.log(calendar.ravel()[plan.event_slots]))[:, None]
    )
    emission_scale = log_emission.max(axis=1)
    factors[plan.emission_positions] *= np.exp(log_emission - emission_scale[:, None])[:, None, :]

    return _forward_product(
        factors, stationary(transition_rates), likelihood + float(emission_scale.sum()),
    )


def unpack_parameters(
    params: np.ndarray,
    baseline: np.ndarray,
    score_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(baseline)
    low = baseline * np.exp(params[:n])
    rates = np.stack((low, low * np.exp(params[n])))
    transition_rates = np.exp(params[n + 1:n + 3])

    coefficients = params[n + 3:].reshape(n + 1, score_count - 1)
    subject_logits = coefficients[:-1]
    state_effect = coefficients[-1]

    logits = np.stack((subject_logits, subject_logits + state_effect))
    logits = np.pad(logits, ((0, 0), (0, 0), (0, 1)))

    return rates, transition_rates, log_softmax(logits, axis=-1)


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