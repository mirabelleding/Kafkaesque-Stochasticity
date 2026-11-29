# Statistical Analysis Methodology

The analysis examines calendar dependence, event history, and `ka_score` through parameter estimation, statistical inference, and out-of-sample validation.

## Parameter Estimation

Model parameters are estimated from historical occurrence timestamps, subjects, and marks.

| `process` | Temporal parameters | `ka_score` parameters | Estimation method |
|---|---|---|---|
| `"poisson"` | Constant intensity $\lambda_0$ | Score distribution, potentially by subject | Exposure-based estimation |
| `"calendar_poisson"` | Day-of-week and hourly coefficients $\beta$ | Conditional score distribution | Poisson regression or point-process likelihood |
| `"hawkes"` | Baseline $\mu$, excitation $\alpha$, decay $\beta$ | Score distribution and mark-dependent excitation $\alpha(m)$ | Marked point-process likelihood |
| `"calendar_hawkes"` | Calendar baseline, excitation, and decay | Score distribution and mark-dependent excitation $\alpha(m)$ | Marked point-process likelihood with calendar baseline |
| `"mmpp"` | State intensities $\lambda_k$, transition rates $q_{ij}$ | State-conditional score distributions $f_k(m)$ | Latent-state likelihood and filtering |

For a homogeneous Poisson process with $n$ occurrences over observed exposure $T$:

```math
\hat{\lambda}_0=\frac{n}{T}
```

Exposure accounts for observation periods and applicable subject-presence constraints.

For a marked point process, the conditional log-likelihood incorporates event timing and marks:

```math
\ell
=
\sum_i\log\lambda(t_i\mid\mathcal H_{t_i})
-
\int_0^T\lambda(t\mid\mathcal H_t)\,dt
+
\sum_i\log f(m_i\mid t_i,\mathcal H_{t_i})
```

Subject-specific and latent-state models require their corresponding likelihood formulations. The ordinal nature of `ka_score` must be respected.

## Calendar Dependence

Calendar-dependent models incorporate systematic temporal variation
in occurrence intensity through day-of-week and hourly effects.

Subject-specific intensities are expressed as:

```math
\lambda_s(t)=
\exp\left(
\beta_{0,s}
+\beta_{\mathrm{day\_of\_week}(t)}
+\beta_{\mathrm{hour}(t)}
\right)
```

The initial specification assumes:

- Subject-specific baseline intensities.
- Shared calendar effects across subjects.
- Additive calendar effects on the log-intensity scale.
- No interaction between day-of-week and hourly effects.

Calendar dependence is investigated by comparing `"poisson"` with
`"calendar_poisson"`, and `"hawkes"` with `"calendar_hawkes"`.

Parameter estimation accounts for unequal observation exposure across
subjects and calendar periods, distinguishing periods without occurrences
from periods without observation.

Calendar effects on **occurrence intensity** and **`ka_score` distributions**
are investigated separately; selecting a calendar-dependent process
does not establish either relationship.

## Regularization

Calendar-dependent intensity is specified through a log-linear model
with subject-specific baseline intensities and shared calendar effects:

```math
\lambda_s(t)=
\exp\left(
\beta_{0,s}
+\beta_{\mathrm{day\_of\_week}(t)}
+\beta_{\mathrm{hour}(t)}
\right)
```

### Calendar Coefficient Regularization

Sparse observations may lead to unstable maximum likelihood estimates,
particularly when certain calendar periods contain few or no occurrences
despite positive observation exposure.

To mitigate overfitting and improve numerical stability, L2 regularization
is applied to the calendar coefficients.

The penalized negative profile log-likelihood is:

```math
\mathcal{L}(\boldsymbol{\beta})
=
-\ell_{\mathrm{profile}}(\boldsymbol{\beta})
+
\frac{\alpha}{2}
\left(
\sum_{d=0}^{6}\beta_d^2
+
\sum_{h=0}^{23}\beta_h^2
\right)
```

Where:

- $\boldsymbol{\beta}$: Vector of 31 calendar coefficients.
- $\ell_{\mathrm{profile}}$: Profile log-likelihood obtained by
  analytically estimating subject-specific baseline intensities
  conditional on the calendar coefficients.
- $\alpha$: Non-negative regularization hyperparameter controlling
  the strength of the penalty.

Subject-specific baseline intensities are not penalized.

L2 regularization shrinks calendar coefficients towards zero, corresponding
to multiplicative intensity adjustments approaching one:

```math
\beta_j\to0
\implies
e^{\beta_j}\to1
```

This discourages extreme calendar effects unsupported by sufficient
historical observations.

| Regularization strength | Interpretation |
|---|---|
| $\alpha=0$ | Unregularized maximum likelihood estimation |
| Small $\alpha$ | Weak shrinkage of calendar coefficients |
| Large $\alpha$ | Strong shrinkage of calendar coefficients |
| $\alpha\to\infty$ | Convergence towards homogeneous Poisson intensity |

### Hyperparameter Selection

The regularization coefficient is a hyperparameter rather than a
parameter estimated directly through maximum likelihood.

The initial implementation uses $\alpha=1.0$ as a provisional default.

The appropriate regularization strength is determined through chronological
cross-validation, evaluating predictive performance on observations not
used during parameter estimation.

Candidate regularization strengths may include:

```math
\alpha\in\{0.01,0.1,1,10,100\}
```

Model evaluation is based on out-of-sample predictive metrics rather
than the penalized training objective alone.

Regularization introduces a bias–variance trade-off: stronger shrinkage
reduces estimation variance but may suppress genuine calendar effects.

## Mark Dependence and Severity

The `ka_score` is treated as an ordinal discrete random mark associated with each occurrence.

Mark modelling distinguishes between two statistical objectives:

- **Mark prediction:** Estimating the conditional distribution of future `ka_score` values.
- **Mark-dependent intensity:** Investigating whether historical `ka_score` values influence subsequent occurrence intensity.

### Conditional Mark Distribution

The conditional mark distribution depends on the model specification:

| Process | Mark distribution |
|---|---|
| `"poisson"` | Subject-specific empirical distribution |
| `"calendar_poisson"` | Subject-specific empirical distribution |
| `"hawkes"` | Potentially history-dependent distribution |
| `"calendar_hawkes"` | Potentially calendar- and history-dependent distribution |
| `"mmpp"` | Latent-state-dependent distribution |

Under independent marking, the severity of an occurrence does not influence subsequent occurrence intensity.

### Mark-Dependent Excitation

In marked Hawkes processes, the excitation amplitude may depend on the observed mark:

```math
\lambda(t\mid\mathcal H_t)
=
\mu(t)
+
\sum_{t_i\lt t}
\alpha(m_i)e^{-\beta(t-t_i)}
```

The relationship between `ka_score` and subsequent excitation is estimated from historical observations rather than imposed a priori.

### State-Dependent Severity

In Markov-modulated Poisson processes, mark distributions may depend on the underlying latent state:

```math
P(M_i=m\mid Z(t_i)=k)=f_k(m)
```

Observed marks may provide additional information for latent-state inference and future severity prediction.

The ordinal nature of `ka_score` must be respected. Relationships between severity, calendar effects, excitation, and latent states are estimated rather than imposed.

Statistical association does not establish causation.

## Model Comparison and Validation

Models are evaluated using chronological training and validation periods
to prevent future-information leakage.

### Statistical Inference

| Method | Objective |
|---|---|
| Parameter estimates | Quantify the magnitude and direction of model effects |
| Confidence intervals | Assess parameter estimation uncertainty |
| Likelihood-ratio test | Compare nested models under appropriate statistical assumptions |
| Hypothesis testing | Assess evidence supporting model-specific relationships |

### Goodness of Fit and Model Selection

| Method | Objective |
|---|---|
| Log-likelihood | Measure the agreement between the fitted model and observed occurrences |
| AIC | Compare model fit while penalizing model complexity |
| BIC | Compare model fit with a sample-size-dependent complexity penalty |
| Residual diagnostics | Identify systematic deviations from model assumptions |
| Time-rescaling diagnostics | Assess the adequacy of fitted conditional intensities |

Likelihood-based comparisons must account for differences in model
specification, parameter constraints, regularization, and effective
model complexity.

### Out-of-Sample Predictive Performance

| Metric | Objective |
|---|---|
| Predictive log-likelihood | Evaluate probabilistic predictions on unseen observations |
| Log loss | Evaluate predicted occurrence and mark probabilities |
| Brier score | Evaluate binary occurrence probability accuracy |
| Calibration | Assess agreement between predicted probabilities and observed frequencies |
| Count prediction error | Evaluate predicted occurrence counts |
| Mark-distribution log loss | Evaluate conditional `ka_score` predictions |

Hyperparameters are selected through chronological cross-validation
rather than in-sample goodness of fit alone.

Statistical significance, goodness of fit, and predictive performance
are evaluated separately. Sparse observations may limit reliable
estimation of calendar effects, mark dependence, excitation mechanisms,
and latent-state dynamics.