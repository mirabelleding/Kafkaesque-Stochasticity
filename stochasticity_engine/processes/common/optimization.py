from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import OptimizeResult


def select_result(
    results: Sequence[OptimizeResult],
    process: str,
) -> OptimizeResult:
    converged = [
        result for result in results
        if result.success and np.isfinite(result.fun)
    ]

    if not converged:
        raise RuntimeError(
            f"{process} parameter estimation failed to converge:\n"
            + "\n".join(
                f"Initialization {i}: {result.message}"
                for i, result in enumerate(results, start=1)
            )
        )

    return min(converged, key=lambda r: r.fun)


def optimization_options(
    dimensions: int,
    maxiter: int = 1000,
    ftol: float = 1e-9,
) -> dict[str, int | float]:
    return {
        "maxiter": maxiter,
        "maxfun": 2 * maxiter * (dimensions + 1),
        "ftol": ftol,
    }