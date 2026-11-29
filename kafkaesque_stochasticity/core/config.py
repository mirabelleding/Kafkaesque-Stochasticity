from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# heatmap palette
MAGMA_INFERNO = [
    "#180f3d",
    "#350f63",
    "#51127c",
    "#752080",
    "#982d80",
    "#b83370",
    "#ce375c",
    "#df4144",
    "#ed5030",
    "#f77332",
    "#ff963e",
]

def _colorscale(
    colors: Sequence[str],
    *,
    zero_color: str = "#000000",
    threshold: float = 1e-10,
) -> list[tuple[float, str]]:
    return [
        (0, zero_color),
        *zip(np.linspace(threshold, 1, len(colors)), colors),
    ]