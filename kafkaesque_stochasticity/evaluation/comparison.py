from __future__ import annotations

from collections.abc import Sequence
from inspect import isabstract

import polars as pl

from kafkaesque_stochasticity.core._types import RecordsInput
from kafkaesque_stochasticity.model import KafkaesqueModel
from kafkaesque_stochasticity.processes.base import StochasticProcess


def compare_models(
    occurrences: RecordsInput,
    presence: RecordsInput | None = None,
    *,
    processes: Sequence[str] | None = None,
) -> pl.DataFrame:
    processes = (
        tuple(
            cls.name
            for cls in StochasticProcess.__subclasses__()
            if not isabstract(cls)
        )
        if processes is None
        else processes
    )

    results = [
        KafkaesqueModel(
            occurrences=occurrences,
            presence=presence,
            process=process,
        ).fit().summary().sections["Model Statistics"]
        for process in processes
    ]

    return (
        pl.DataFrame(results, infer_schema_length=None)
        .select(
            "process",
            "nominal_temporal_parameters",
            "nominal_mark_parameters",
            "nominal_joint_parameters",
            "temporal_log_likelihood",
            "joint_log_likelihood",
            "nominal_joint_aic",
        )
        .sort("nominal_joint_aic")
    )