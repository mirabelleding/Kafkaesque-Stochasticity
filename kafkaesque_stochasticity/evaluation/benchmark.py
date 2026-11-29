from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from inspect import isabstract
from pprint import pprint
from time import perf_counter

from kafkaesque_stochasticity.core._types import RecordsInput
from kafkaesque_stochasticity.model import KafkaesqueModel
from kafkaesque_stochasticity.processes.base import StochasticProcess


def benchmark_models(
    records: RecordsInput,
    presence: RecordsInput | None = None,
    *,
    start: str | datetime,
    end: str | datetime,
    processes: Sequence[str] | None = None,
    verbose: bool = False,
) -> dict:
    processes = (
        tuple(
            cls.name
            for cls in StochasticProcess.__subclasses__()
            if not isabstract(cls)
        )
        if processes is None
        else processes
    )

    results = {}

    for process in processes:
        model = KafkaesqueModel(
            records=records,
            presence=presence,
            process=process,
        )

        t = perf_counter()
        model.fit()
        fit_time = perf_counter() - t

        t = perf_counter()
        model.predict(start=start, end=end)
        predict_time = perf_counter() - t

        result = getattr(
            model.process,
            "_optimization_result",
            None,
        )

        results[process] = {
            "fit_s": round(fit_time, 4),
            "predict_s": round(predict_time, 4),
            **({
                "iterations": result.nit,
                "objective_evaluations": result.nfev,
                "gradient_evaluations": result.njev,
                "converged": result.success,
                "message": str(result.message),
            } if result is not None else {}),
        }

        if verbose:
            print(f"\n{process}")
            pprint(results[process], sort_dicts=False)

    return results