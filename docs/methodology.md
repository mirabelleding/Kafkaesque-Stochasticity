# Statistical Analysis Methodology

Statistical evaluation, inference and interpretation of Kafkaesque occurrences. For mathematical specifications, estimation and forecasting computations, see [Model Implementation](implementation.md).

## Analytical Objectives

| Objective | Analytical question |
|---|---|
| Baseline intensity | How does occurrence frequency differ across subjects after accounting for observation exposure? |
| Calendar dependence | Do weekday and hourly effects explain systematic variation in occurrence intensity? |
| Self-excitation | Does occurrence history provide predictive information beyond baseline and calendar effects? |
| Latent intensity regimes | Can persistent latent states explain temporal clustering? |
| Severity dependence | How do subject-specific severity distributions differ, and does a shared regime effect provide additional information about latent intensity states? |
| Probabilistic forecasting | How accurately are occurrence counts, waiting times, subjects, and severity predicted? |

## Observation and Exposure Analysis

| Quantity | Purpose |
|---|---|
| Occurrence count | Establish the amount of observed event information |
| Observation period | Establish the chronological scope of analysis |
| Subject-specific exposure | Distinguish non-presence from occurrence-free exposure |
| Exposure-adjusted occurrence frequency | Compare subjects with unequal exposure |
| Weekday and hourly frequencies | Investigate temporal patterns relative to calendar-specific exposure |
| Interarrival durations | Examine temporal clustering and waiting-time behaviour |
| Timestamp multiplicities | Assess the prevalence of grouped or tied occurrences |
| Subject and severity frequencies | Assess sample sparsity and mark-distribution support |

Exposure-adjusted empirical intensity for subject $s$ is

```math
\widehat r_s=\frac{n_s}{T_s}.
```

Calendar frequencies are likewise adjusted for exposure. Tied timestamps are retained without artificial ordering; inference accounts for the limitations of the continuous-time likelihood approximation. Environment-specific analyses use corresponding occurrence and presence records rather than pooled observations.

## Model Summary

`KafkaesqueModel.summary()` displays descriptive DataFrames for an individual fitted model.

| Summary table | Statistical content |
|---|---|
| Model statistics | Process, observation period, occurrence count, subject count, exposure, parameter dimensionality, unpenalized likelihood and applicable information criteria |
| Subject parameters | Baseline intensities and applicable state-dependent or derived intensities |
| Calendar parameters | Weekday and hourly coefficients and intensity multipliers |
| Excitation parameters | Subject-specific excitation amplitudes, branching ratios, expected cluster sizes and descendants; shared decay rate and kernel half-life |
| Latent-state parameters | State intensity contrast, transition rates, stationary state probabilities and expected holding times |
| Mark parameters | Subject-specific severity probabilities for Poisson and Hawkes; subject-specific probabilities separately for each shared latent state in MMPP |
| Optimization diagnostics | Objective value, iteration count, function and gradient evaluations, termination message |

Only applicable tables are displayed. Estimated parameters, derived quantities, optimization dimensions, independent parameter counts, penalized objectives and unpenalized likelihoods are distinguished.

## Statistical Inference

Statistical significance, effect magnitude and predictive usefulness are assessed separately.

### Parameter Interpretation

| Parameter group | Interpretation |
|---|---|
| Baseline intensities | Differences in occurrence frequency across subjects |
| Calendar coefficients | Relative changes in baseline intensity associated with weekdays and hours |
| Excitation parameters | Subject-specific magnitude and cumulative influence of preceding occurrences; common kernel decay and subject-specific effective relaxation |
| Latent-state parameters | Contrast and persistence of latent intensity regimes |
| Mark distributions | Subject-specific severity profiles and shared state-dependent log-odds effects in MMPP |

Uncertainty is assessed using justified covariance estimates, profile likelihood or simulation-based bootstrap intervals. Sparse observations, boundary estimates, non-identifiability and regularization may invalidate standard asymptotic intervals. Bootstrap procedures preserve exposure, the observation scheme and temporal dependence.

### Hypothesis Testing

For nested models satisfying the required regularity conditions:

```math
\mathrm{LR}=2\left(\ell_1-\ell_0\right).
```

Under the null, $\mathrm{LR}$ is asymptotically chi-squared with degrees of freedom equal to the difference in independent parameter counts.

This approximation may fail under zero Hawkes excitation (boundary and unidentified decay), indistinguishable MMPP states (unidentified transitions), or regularization. Use justified nonstandard tests or parametric bootstrap procedures; compare non-nested models primarily through predictive evaluation.

## Goodness of Fit and Model Selection

### Log-Likelihood

Higher historical log-likelihood indicates better fit under equivalent observations and likelihood conventions. Restore any omitted parameter-independent terms where required.

Temporal likelihood covers occurrence times and subjects; joint marked likelihood additionally includes severity. Compare like with like. For MMPP, marginalize marks throughout the temporal filtering recursion rather than removing mark terms after conditioning on them.

The penalized training objective

```math
\mathcal J(\theta)=-\ell(\theta)+\mathcal R(\theta)
```

differs from the unpenalized likelihood; `-result.fun` is not generally comparable across models.

### Information Criteria

The conventional Akaike and Bayesian information criteria are

```math
\mathrm{AIC}=2k-2\ell(\widehat\theta),
\qquad
\mathrm{BIC}=k\log n-2\ell(\widehat\theta).
```

Here, $k$ denotes independently estimated parameters and $n$ the justified BIC sample-size convention. Lower comparable values are preferred.

Use consistent likelihoods, fitting procedures and parameter counts: joint marked criteria include mark parameters, while temporal likelihood evaluated at jointly fitted MMPP parameters need not be maximized. Raw optimization dimensions may overstate independent parameter counts because of calendar redundancies and probability constraints.

#### Nominal parameter counts

Let $S$ denote the number of retained subjects with historical occurrences and $K=11$ the number of severity categories. Poisson and Hawkes estimate $S(K-1)$ independent categorical mark parameters; MMPP estimates $(S+1)(K-1)$ through subject-specific baseline logits and a shared state effect. Hawkes estimates $S$ branching ratios and one common decay rate. Calendar effects contribute 29 nominal independent temporal parameters (31 coefficients less two additive shift redundancies).

| Process | Nominal temporal parameters | Nominal mark parameters | Numerical optimization dimensions |
|---|---:|---:|---:|
| Poisson | $S$ | $S(K-1)$ | 0 |
| Calendar Poisson | $S+29$ | $S(K-1)$ | 31 |
| Hawkes | $2S+1$ | $S(K-1)$ | $2S+1$ |
| Calendar Hawkes | $2S+30$ | $S(K-1)$ | $2S+32$ |
| MMPP | $S+3$ | $(S+1)(K-1)$ | $S+3+(S+1)(K-1)$ |
| Calendar MMPP | $S+32$ | $(S+1)(K-1)$ | $S+34+(S+1)(K-1)$ |

For five subjects, the nominal joint parameter counts are 55, 84, 61, 90, 68 and 97, respectively. Calendar Poisson profiles out subject baseline intensities analytically; Poisson and Hawkes mark probabilities are estimated empirically outside the numerical temporal optimizer. `compare_models()` uses the joint unpenalized likelihood and nominal joint parameter count. Compare temporal and joint likelihoods together to distinguish improvements in event timing from improvements in the severity specification.

AIC and BIC at penalized estimates are nominal diagnostics; boundary estimates and latent-state degeneracy further limit their interpretation. BIC requires a point-process-specific sample-size convention, not automatically the number of records.

### Residual Diagnostics

For a correctly specified simple point process, time-rescaling gives

```math
z_i=\int_{t_{i-1}}^{t_i}\lambda^*(u\mid\mathcal H_u)\,du,
\qquad
u_i=1-e^{-z_i}.
```

Under the theorem's assumptions, $z_i$ are independent unit-exponential variables and $u_i$ are independent uniform variables on $[0,1]$. Assess both distributional fit and residual dependence.

Use presence-adjusted, history-conditioned intensity (predictive filtering for MMPP, not retrospective state estimates). Tied timestamps require grouped-observation diagnostics or another justified adjustment.

## Out-of-Sample Validation

### Chronological Partitioning

Use expanding or rolling chronological windows with common forecast origins and horizons, retaining occurrence-free periods. At each origin, fit parameters, mark references and latent-state initialization using training information only; truncate presence intervals and fix ongoing endpoints at the training cutoff.

Forecast evaluation requires exposure compatible with continuous future availability, or an explicit qualification of the mismatch. Conditioning on future presence schedules requires separate model support.

### Predictive Log-Likelihood

Evaluate the conditional likelihood of unseen histories using only information available before each event. Sequential forecasts may update latent-state probabilities with newly observed validation events and marks; fixed-origin multi-step forecasts must not. Specify the evaluation information set.

### Occurrence Probability

For an evaluation interval $j$, define $y_j=\mathbf1_{\{N_j\gt 0\}}$ and let $p_j$ denote the forecast probability of at least one occurrence.

Binary log loss is

```math
\mathrm{LogLoss}=-\frac1J\sum_{j=1}^{J}
\left[y_j\log p_j+(1-y_j)\log(1-p_j)\right].
```

The Brier score is

```math
\mathrm{BS}=\frac1J\sum_{j=1}^{J}(p_j-y_j)^2.
```

Lower scores are preferred. Assess calibration through predicted versus empirical occurrence frequencies, with reliability diagrams and uncertainty intervals where data permit.

### Count Forecasts

Given a predicted count distribution $p_j(n)$ and an observed count $n_j$, the count log score is

```math
-\frac1J\sum_{j=1}^{J}\log p_j(n_j).
```

Point errors use the expected count $\widehat n_j=\sum_n np_j(n)$:

```math
\mathrm{MAE}=\frac1J\sum_j|n_j-\widehat n_j|,
\qquad
\mathrm{RMSE}=\sqrt{\frac1J\sum_j(n_j-\widehat n_j)^2}.
```

Log scores assess the full count distribution; MAE and RMSE assess point predictions. Document and consistently apply scoring conventions for truncated support and zero Monte Carlo probabilities (including any smoothing or clipping).

### Subject and Severity Forecasts

For intervals containing at least one occurrence, the predicted joint distribution of the next occurrence's subject and mark can be assessed against the first realized occurrence:

```math
\mathrm{MarkLogLoss}=-\frac1{J_+}\sum_{j:y_j=1}\log q_j(s_j,m_j).
```

Here, $q_j(s,m)$ is conditional on a nonempty interval, and $J_+$ counts such evaluated intervals. Empty intervals use occurrence or count scores; tied first timestamps require an explicit scoring convention.

Subject and severity marginals may be scored separately. Ordinal scores respect category ordering without assuming equal severity distances or treating `inf` as numerical infinity.

## Regularization and Hyperparameter Selection

Calendar coefficients use L2 regularization; MMPP subject- and state-dependent mark distributions are regularized towards their respective subject-specific smoothed empirical references. The mark cross-entropy penalty is averaged across subjects and summed across states. The shared effect imposes a common relative log-odds change rather than a common probability distribution.

Select regularization strengths through chronological cross-validation, balancing predictive performance and parameter stability. Candidate values include $\{0.01,0.1,1,10,100\}$ and unregularized fits where identifiable. Construct mark references from training data only and reserve the final test period for evaluation. Assess sensitivity to penalties, initializations and parameter bounds. Inspect sparse severity categories, subject-specific branching ratios near zero or one, and weakly identified shared decay or latent-state effects.

## Computational Performance

`evaluation.benchmark_models()` reports fitting and prediction runtimes and optimizer diagnostics.

| Metric | Interpretation |
|---|---|
| `fit_time` | Parameter estimation runtime |
| `predict_time` | Forecast computation runtime |
| `iterations` | Optimizer iteration count |
| `objective_evaluations` | Number of objective function evaluations |
| `gradient_evaluations` | Number of gradient evaluations |
| `message` | Optimizer termination explanation |

Construction and plotting are excluded. Multi-start runtime covers all starts; optimizer diagnostics describe the selected run. Failed estimation raises an exception rather than returning an unconverged result. Termination messages distinguish projected-gradient convergence, relative objective reduction and computational limits. Convergence does not establish global optimality or identifiability. Numerical-gradient cost scales with the optimization dimensionality; compare objective and gradient evaluation counts as well as elapsed runtime. See [Model Implementation](implementation.md#convergence-criteria-and-computational-budgets) for the dimension-dependent evaluation budget.

Use repeated timings with fixed observations, cutoffs, forecast horizons, simulation settings and comparable environments. Verify numerical optimizations against likelihoods, fitted parameters and forecasts.

### Monte Carlo Precision

For an empirical probability estimate from $M$ independent simulated trajectories, the approximate Monte Carlo standard error is

```math
\mathrm{SE}(\widehat p)=\sqrt{\frac{p(1-p)}{M}}.
```

This quantifies simulation uncertainty, not parameter uncertainty. Rare-event estimation may require larger samples. PMF–CDF consistency is assessed using simulation-aware tolerances, alongside normalization, limiting cases and repeated-seed checks.

## Comparative Analysis of Stochastic Mechanisms

| Comparison | Mechanism investigated |
|---|---|
| `poisson` vs. `calendar_poisson` | Calendar dependence |
| `hawkes` vs. `calendar_hawkes` | Calendar dependence conditional on self-excitation |
| `mmpp` vs. `calendar_mmpp` | Calendar dependence conditional on latent regimes |
| `poisson` vs. `hawkes` | Self-excitation |
| `calendar_poisson` vs. `calendar_hawkes` | Self-excitation beyond calendar effects |
| `poisson` vs. `mmpp` | Persistent latent intensity regimes |
| `calendar_poisson` vs. `calendar_mmpp` | Latent regimes beyond calendar effects |
| `hawkes` vs. `mmpp` | Event-history dependence versus latent-regime dependence |
| `calendar_hawkes` vs. `calendar_mmpp` | Event-history dependence versus latent-regime dependence after calendar adjustment |

Calendar effects, unequal exposure, self-excitation and latent regimes may produce similar observable patterns. Comparative analysis assesses their relative explanatory and predictive value without establishing causation. Hawkes estimates subject-specific within-subject excitation with shared decay, independent of severity. MMPP estimates subject-specific severity profiles with a shared latent-state effect; marks inform state inference without directly triggering transitions. These specifications separate individual characteristics from common stochastic mechanisms, but sparse observations, tied timestamps and weakly identified parameters limit inference. Additional model complexity is justified by statistical evidence and predictive performance. Use matched exposure, validation periods and predictive metrics across comparisons.