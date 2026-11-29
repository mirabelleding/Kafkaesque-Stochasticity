from __future__ import annotations

from dataclasses import dataclass
from html import escape

import polars as pl


@dataclass(frozen=True)
class Summary:
    tables: dict[str, pl.DataFrame]

    def __repr__(self) -> str:
        with pl.Config(
            tbl_rows=-1,
            tbl_cols=-1,
            tbl_hide_dataframe_shape=True,
            tbl_hide_column_data_types=True,
        ):
            return "\n\n".join(
                f"{name}\n{table}"
                for name, table in self.tables.items()
            )

    def _repr_html_(self) -> str:
        with pl.Config(
            tbl_rows=-1,
            tbl_cols=-1,
            tbl_hide_dataframe_shape=True,
            tbl_hide_column_data_types=True,
        ):
            return "\n".join(
                f"<h4>{escape(name)}</h4>{table._repr_html_()}"
                for name, table in self.tables.items()
            )