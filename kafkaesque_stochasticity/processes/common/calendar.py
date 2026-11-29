from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import polars as pl


def hourly_intervals(
    start: datetime,
    end: datetime,
) -> tuple[tuple[datetime, datetime], ...]:
    intervals = []
    current = start

    while current < end:
        next_hour = current.replace(
            minute=0,
            second=0,
            microsecond=0,
        ) + timedelta(hours=1)

        boundary = min(next_hour, end)
        intervals.append((current, boundary))
        current = boundary

    return tuple(intervals)


def interval_durations(
    intervals: Sequence[tuple[datetime, datetime]],
) -> np.ndarray:
    return np.array([
        (b - a).total_seconds() / 3600
        for a, b in intervals
    ])


def elapsed_hours(
    times: Sequence[datetime],
    origin: datetime,
) -> np.ndarray:
    return np.array([
        (t - origin).total_seconds() / 3600
        for t in times
    ], dtype=float)


def calendar_exposure(
    presence: pl.DataFrame,
    subjects: Sequence[str],
) -> np.ndarray:
    subject_index = {
        subject: i
        for i, subject in enumerate(subjects)
    }

    exposure = np.zeros((len(subjects), 7, 24))

    for subject, start, end in (
        presence.select("subject", "start", "end").iter_rows()
    ):
        i = subject_index[subject]

        for a, b in hourly_intervals(start, end):
            exposure[i, a.weekday(), a.hour] += (
                (b - a).total_seconds() / 3600
            )

    return exposure


def calendar_values(
    calendar: np.ndarray,
    times: Sequence[datetime],
) -> np.ndarray:
    return np.array([
        calendar[t.weekday(), t.hour]
        for t in times
    ])