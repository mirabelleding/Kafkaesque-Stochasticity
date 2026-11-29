from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import plotly.express as px
import plotly.graph_objects as go
import xarray as xr

from .config import MAGMA_INFERNO, _colorscale


@dataclass(frozen=True)
class Outputs:
    pmf: xr.DataArray
    hourly_pmf: xr.DataArray
    cdf: xr.DataArray
    mark_distribution: xr.DataArray
    intensity: xr.DataArray

    def plot(
        self,
        output: str | Sequence[str] | None = None,
    ) -> None:
        names = tuple(vars(self))

        selected = (
            names if output is None
            else (output,) if isinstance(output, str)
            else tuple(output)
        )

        if unknown := set(selected) - set(names):
            raise ValueError(
                f"Unknown outputs: {sorted(unknown)}. "
                f"Available outputs: {', '.join(names)}."
            )

        for name in selected:
            fig = getattr(self, f"_plot_{name}")()

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#1a1a1a",
                plot_bgcolor="#1a1a1a",
                font_color="#E6E6E6",
            )

            fig.show()

    def _plot_pmf(self) -> go.Figure:
        return _pmf_figure(
            self.pmf,
            title="Probability Mass Function",
        )

    def _plot_hourly_pmf(self) -> go.Figure:
        data = (
            self.hourly_pmf
            .to_dataframe(name="probability")
            .reset_index()
        )

        data["hour"] = data["hour"].dt.strftime("%Y-%m-%d %H:%M")

        fig = px.bar(
            data,
            x="count",
            y="probability",
            animation_frame="hour",
            animation_group="count",
            range_y=[0, 1.1],
            labels={
                "count": "Occurrence Count",
                "probability": "Probability",
                "hour": "Forecast Hour",
            },
        )

        fig.update_xaxes(dtick=1, showgrid=False)
        fig.update_yaxes(tickformat=".0%")

        fig.update_traces(
            marker_color="#818cf8",
            texttemplate="%{y:.2%}",
            textposition="outside",
            textangle=0,
            cliponaxis=False,
            hovertemplate=(
                "Occurrence Count: %{x}<br>"
                "Probability: %{y:.4%}<extra></extra>"
            ),
        )

        animation = fig.layout.updatemenus[0].buttons[0].args[1]
        animation["transition"]["duration"] = 0
        animation["frame"]["duration"] = max(1, 10_000 // len(fig.frames))
        animation["frame"]["redraw"] = True

        return fig.update_layout(
            title="Hourly Probability Mass Function",
            bargap=0.5,
            showlegend=False,
        )

    def _plot_cdf(self) -> go.Figure:
        data = (
            self.cdf
            .to_dataframe(name="probability")
            .reset_index()
        )

        fig = go.Figure()

        fig.add_scatter(
            x=data["time"],
            y=data["probability"],
            name="Occurrence Probability",
            mode="lines",
            line_color="#81c8f8",
            line_width=3,
            hovertemplate="%{y:.4%}<extra>CDF</extra>",
        )

        fig.add_scatter(
            x=data["time"],
            y=1 - data["probability"],
            name="Survival Probability",
            mode="lines",
            line_color="#B84886",
            line_width=3,
            hovertemplate="%{y:.4%}<extra>Survival</extra>",
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%",
            title="Probability",
        )

        return fig.update_layout(
            title="Cumulative Distribution and Survival Functions",
            xaxis_title="Time",
            hovermode="x unified",
        )

    def _plot_mark_distribution(self) -> go.Figure:
        distribution = self.mark_distribution.transpose(
            "subject", "ka_score"
        )

        fig = px.imshow(
            distribution.values,
            x=distribution.ka_score.values,
            y=distribution.subject.values,
            aspect="auto",
            zmin=0,
            color_continuous_scale=_colorscale(MAGMA_INFERNO),
            title="Mark Distribution of Next Occurrence",
            labels={
                "x": "Kafkaesque Absurdity Score",
                "y": "Subject",
                "color": "Probability",
            },
        )

        fig.update_coloraxes(colorbar_tickformat=".1%")

        return fig.update_xaxes(type="category")

    def _plot_intensity(self) -> go.Figure:
        data = (
            self.intensity
            .to_dataframe(name="rate")
            .reset_index()
        )

        fig = px.line(
            data,
            x="time",
            y="rate",
            color="subject",
            color_discrete_sequence=px.colors.qualitative.Dark24,
            labels={
                "time": "Time",
                "rate": "Intensity (occurrences/hour)",
                "subject": "Subject",
            },
        )

        fig.update_traces(
            line_shape="hv",
            line_width=3,
        )

        return fig.update_layout(
            title="Forecasted Kafkaesque Occurrence Intensity",
            hovermode="x unified",
        )


def _pmf_figure(
    data: xr.DataArray,
    *,
    title: str,
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=data["count"].values,
            y=data.values,
            marker_color="#818cf8",
            texttemplate="%{y:.2%}",
            textposition="outside",
            textangle=0,
            cliponaxis=False,
            hovertemplate=(
                "Count: %{x}<br>"
                "Probability: %{y:.4%}<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(dtick=1, showgrid=False)
    fig.update_yaxes(
        range=[0, 1.1],
        tickformat=".0%",
    )

    return fig.update_layout(
        title=title,
        xaxis_title="Occurrence Count",
        yaxis_title="Probability",
        bargap=0.5,
        showlegend=False,
    )