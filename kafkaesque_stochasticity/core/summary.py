from __future__ import annotations

from dataclasses import dataclass
from html import escape

import numpy as np
import polars as pl

from kafkaesque_stochasticity.processes.base import StochasticProcess

from ._types import KA_SCORE


@dataclass(frozen=True)
class Summary:
    sections: dict[str, dict]

    @property
    def tables(self) -> dict[str, pl.DataFrame]:
        return {
            name: (
                pl.DataFrame(values)
                if all(
                    isinstance(value, (list, tuple, np.ndarray))
                    for value in values.values()
                )
                else _statistics(values)
            )
            for name, values in self.sections.items()
        }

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


def _statistics(values: dict) -> pl.DataFrame:
    return pl.DataFrame({
        "statistic": list(values),
        "value": [
            f"{value:.6g}" if isinstance(value, float)
            else str(value)
            for value in values.values()
        ],
    })


def _calendar_effects(
    coefficients: np.ndarray,
    labels: list[str],
) -> dict:
    return {
        "parameter": ["coefficient", "multiplier"],
        **{
            label: [coefficient, np.exp(coefficient)]
            for label, coefficient in zip(labels, coefficients)
        },
    }


def build_summary(process: StochasticProcess) -> Summary:
    occurrences = process._inputs.occurrences
    presence = process._inputs.presence

    exposure = process._observation_exposure()
    counts = dict(
        occurrences.group_by("subject").len().iter_rows()
    )

    rates = process._rates

    if isinstance(rates, dict):
        subjects = sorted(rates)
        rates = np.array([rates[subject] for subject in subjects])
    else:
        subjects = process._subjects

    is_calendar = hasattr(process, "_calendar")
    is_hawkes = hasattr(process, "_eta")
    is_markov = rates.ndim == 2

    result = getattr(process, "_optimization_result", None)

    n_subjects = len(subjects)
    n_occurrences = occurrences.height

    n_temporal_parameters = (
        n_subjects
        + 29 * is_calendar
        + (n_subjects + 1) * is_hawkes
        + 3 * is_markov
    )

    n_mark_parameters = (
        (len(KA_SCORE.categories) - 1)
        * (n_subjects + is_markov)
    )

    n_parameters = n_temporal_parameters + n_mark_parameters

    sections = {
        "Model Statistics": {
            "process": process.name,
            "observation_start": presence["start"].min(),
            "observation_end": presence["end"].max(),
            "occurrences": n_occurrences,
            "subjects": n_subjects,
            "exposure_hours": sum(exposure.values()),
            "estimation_method": (
                "Analytical" if result is None else "L-BFGS-B"
            ),
            "optimization_dimensions": (
                0 if result is None else result.x.size
            ),
            "nominal_temporal_parameters": n_temporal_parameters,
            "nominal_mark_parameters": n_mark_parameters,
            "nominal_joint_parameters": n_parameters,
            "temporal_log_likelihood": process._temporal_log_likelihood,
            "joint_log_likelihood": process._joint_log_likelihood,
            "nominal_joint_aic": 2 * (
                n_parameters - process._joint_log_likelihood
            ),
            **({
                "calendar_regularization": process.regularization,
            } if is_calendar else {}),
            **({
                "mark_regularization": process.mark_regularization,
            } if is_markov else {}),
        },

        "Subject Parameters": {
            "subject": subjects,
            "occurrences": [counts[s] for s in subjects],
            "exposure_hours": [exposure[s] for s in subjects],
            "empirical_rate": [
                counts[s] / exposure[s] for s in subjects
            ],
            **({
                "state_0_rate": rates[0],
                "state_1_rate": rates[1],
                "stationary_reference_rate": process._stationary @ rates,
            } if is_markov else {
                "baseline_rate": rates,
            }),
        },
    }

    if is_calendar:
        sections.update({
            "Weekday Effects": _calendar_effects(
                process._day_effects,
                ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            ),
            "Hourly Effects": _calendar_effects(
                process._hour_effects,
                [f"{hour:02d}:00" for hour in range(24)],
            ),
        })

    if is_hawkes:
        sections["Excitation Parameters"] = {
            "subject": subjects,
            "excitation_amplitude": process._alpha,
            "decay_rate": np.full(n_subjects, process._beta),
            "branching_ratio": process._eta,
            "excitation_half_life_hours": np.full(
                n_subjects, np.log(2) / process._beta,
            ),
            "expected_cluster_size": 1 / (1 - process._eta),
            "expected_descendants": (
                process._eta / (1 - process._eta)
            ),
        }

    if is_markov:
        sections.update({
            "Latent State Parameters": {
                "state": [0, 1],
                "intensity_multiplier": [1.0, process._contrast],
                "stationary_probability": process._stationary,
                "filtered_probability": process._state_probabilities,
                "expected_holding_hours": 1 / process._transition_rates,
            },

            "Transition Rate Matrix": {
                "state": [0, 1],
                "state_0": process._generator[:, 0],
                "state_1": process._generator[:, 1],
            },
        })

        for state in range(2):
            sections[f"Mark Distribution — State {state}"] = {
                "ka_score": process._scores,
                **{
                    subject: process._state_marks[state, i]
                    for i, subject in enumerate(subjects)
                },
            }

    else:
        marks = process._marks / process._marks.sum("ka_score")

        sections["Mark Distribution"] = {
            "ka_score": marks["ka_score"].values.tolist(),
            **{
                subject: marks.sel(subject=subject).values
                for subject in subjects
            },
        }

    if result is not None:
        sections["Optimization Diagnostics"] = {
            "objective": float(result.fun),
            "iterations": result.nit,
            "objective_evaluations": result.nfev,
            "gradient_evaluations": result.njev,
            "converged": result.success,
            "message": result.message,
        }

    return Summary(sections)