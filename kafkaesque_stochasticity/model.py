from __future__ import annotations

from datetime import datetime
from inspect import isabstract
from typing import Self

from . import processes  # noqa: F401
from .core._types import RecordsInput
from .core.inputs import Inputs
from .core.outputs import Outputs
from .core.summary import Summary, build_summary
from .processes.base import StochasticProcess


class KafkaesqueModel:

    def __init__(
        self,
        occurrences: RecordsInput,
        presence: RecordsInput | None = None,
        *,
        process: str,
    ) -> None:
        cls = next(
            (
                cls
                for cls in StochasticProcess.__subclasses__()
                if not isabstract(cls) and cls.name == process
            ),
            None,
        )

        if cls is None:
            raise ValueError(f"Unknown process: {process}")

        self.inputs = Inputs(occurrences, presence)
        self.process = cls(self.inputs)
        self._fitted = False

    def fit(self) -> Self:
        self._fitted = False
        self.process.fit()
        self._fitted = True

        return self

    def predict(
        self,
        start: str | datetime,
        end: str | datetime,
    ) -> Outputs:
        if not self._fitted:
            raise RuntimeError("Model has not been fitted.")

        start, end = (
            datetime.fromisoformat(value)
            if isinstance(value, str)
            else value
            for value in (start, end)
        )

        if start < self.inputs.presence["end"].max():
            raise ValueError(
                "Forecast start cannot precede "
                "the end of the observation period."
            )

        if start >= end:
            raise ValueError("Forecast start must precede end.")

        return self.process.predict(start, end)

    def summary(self) -> Summary:
        if not self._fitted:
            raise RuntimeError("Model has not been fitted.")

        return build_summary(self.process)