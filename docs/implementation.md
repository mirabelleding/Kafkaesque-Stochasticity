# Stochastic Process Model Specifications

## 1. Observation Framework

The models describe the timing, subject association, and severity of discrete occurrences. Time is measured in hours on a consistent timestamp basis. Six processes are implemented: homogeneous Poisson, Calendar Poisson, exponential Hawkes, Calendar Hawkes, the two-state marked Markov-modulated Poisson process (MMPP), and Calendar MMPP.

| Notation | Meaning |
|---|---|
| $s,r\in\{1,\ldots,S\}$ | Subject indices |
| $N_s(t)$ | Counting process for subject $s$ |
| $N(t)=\sum_s N_s(t)$ | Aggregate counting process |
| $t_i,s_i,m_i$ | Timestamp, subject, and `ka_score` of occurrence $i$ |
| $\mathcal H_t$ | Occurrence history strictly before $t$ |
| $\lambda_s(t\mid\mathcal H_t)$ | Instantaneous intensity for subject $s$, in occurrences/hour |
| $P_s(t)$ | Indicator of subject presence |
| $d(t),h(t)$ | Weekday (0–6, Monday = 0) and hour (0–23) |
| $t_0$ | Historical observation cutoff |
| $[a,b)$ | Forecast horizon |
| $\mathcal M=\{1,\ldots,10,\mathrm{inf}\}$ | Ordered discrete severity categories |

Intensity is a rate, not a probability. In an infinitesimal interval, for a simple point process, $P(dN_s(t)=1\mid\mathcal H_t)=\lambda_s(t\mid\mathcal H_t)dt+o(dt)$.

### Historical presence and exposure

The observable historical intensity is

```math
\lambda_s^*(t\mid\mathcal H_t)=P_s(t)\lambda_s(t\mid\mathcal H_t),\qquad
T_s=\int P_s(t)\,dt.
```

Supplied presence intervals represent the complete historical exposure record, with occurrences required to fall within the corresponding subject's intervals. Without supplied presence, the implementation infers exposure from the first and last occurrence timestamps (with a one-second extension of the final boundary). Ongoing intervals are closed at the input preparation time. Forecasts assume continuous future availability; explicit future presence schedules are not yet supported. In Hawkes models, excitation decays in elapsed wall-clock time even during historical absence. No unobserved events are assumed to occur during absence. Initial pre-observation excitation is zero.

The temporal likelihood (conditional on presence and initial history) is

```math
\ell(\theta)=\sum_i\log\lambda_{s_i}(t_i\mid\mathcal H_{t_i};\theta)
-\sum_s\int P_s(t)\lambda_s(t\mid\mathcal H_t;\theta)\,dt.
```

For Poisson and Hawkes models, likelihoods from multiple subject histories are combined under the assumed independent subject-process specification. In MMPP, subject processes are independent conditional on a shared latent state trajectory; the marginal likelihood integrates over this trajectory using a joint forward filter. Environment is not an explicit model dimension: a fit pools all supplied environments. To interpret pooled parameters as environment-specific, fit separate models to appropriately scoped occurrence and presence records.

### Objective functions and numerical optimization

An objective function is the mathematical quantity to be minimized or maximized during parameter estimation. A loss function measures disagreement with observations; a cost function often denotes an aggregated loss. These terms overlap, but an objective may also include regularization or other penalties. A likelihood function measures the support that the observed data provide for candidate parameters; it is not a probability distribution over the parameters.

| Term | Interpretation |
|---|---|
| Likelihood $L(\theta;\mathcal D)$ | Probability mass or density of the observed data $\mathcal D$, evaluated as a function of the parameters |
| Log-likelihood $\ell(\theta)$ | Logarithm of the likelihood |
| Negative log-likelihood $-\ell(\theta)$ | Data-fitting loss used in minimization |
| Penalty $\mathcal R(\theta)$ | Regularization of selected model parameters or distributions |
| Objective $\mathcal J(\theta)$ | Complete criterion evaluated by the optimizer |

Maximum likelihood estimation is equivalent to minimizing the negative log-likelihood:

```math
\widehat\theta_{\mathrm{MLE}}
=\operatorname*{arg\,max}_{\theta\in\Theta} L(\theta;\mathcal D)
=\operatorname*{arg\,max}_{\theta\in\Theta} \ell(\theta)
=\operatorname*{arg\,min}_{\theta\in\Theta}[-\ell(\theta)].
```

Here, $\Theta$ denotes the feasible parameter space. With regularization, the estimation criterion becomes

```math
\mathcal J(\theta)=-\ell(\theta)+\mathcal R(\theta),\qquad
\widehat\theta=\operatorname*{arg\,min}_{\theta\in\Theta}\mathcal J(\theta).
```

The penalized estimate generally differs from the unpenalized maximum likelihood estimate. A penalty is not itself part of the observed-data log-likelihood. Parameter bounds restrict the feasible space rather than adding a penalty to the objective.

#### Model-specific objectives

| Process | Objective minimized | Estimation method |
|---|---|---|
| Poisson | $-\ell(\boldsymbol\mu)$ | Analytical maximum likelihood estimate |
| Calendar Poisson | $-\ell_{\mathrm{profile}}(\boldsymbol\beta,\boldsymbol\gamma)+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2)$ | L-BFGS-B, analytical gradient |
| Hawkes | $-\ell(\theta)$ | L-BFGS-B, numerical gradient |
| Calendar Hawkes | $-\ell(\theta)+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2)$ | L-BFGS-B, numerical gradient |
| MMPP | $-\ell(\theta)-\rho_m\sum_k\sum_m f_{\mathrm{ref}}(m)\log f_k(m)$ | L-BFGS-B, numerical gradient |
| Calendar MMPP | $-\ell(\theta)-\rho_m\sum_k\sum_m f_{\mathrm{ref}}(m)\log f_k(m)+\frac{\rho}{2}(\|\boldsymbol\beta\|^2+\|\boldsymbol\gamma\|^2)$ | L-BFGS-B, numerical gradient |

Calendar Poisson eliminates the baseline rates analytically before numerical optimization, yielding a profile likelihood. The other numerically fitted processes optimize their temporal parameters jointly; MMPP additionally estimates state-dependent mark probabilities. For MMPP, the cross-entropy penalty shown above is equivalent to a KL-divergence penalty up to an additive constant independent of the fitted parameters.

#### Objective evaluation and optimization

The objective and optimizer have distinct responsibilities. The objective evaluates a candidate parameter vector; the optimizer searches the feasible parameter space. For a differentiable objective, the gradient is

```math
\nabla_\theta\mathcal J(\theta)=
\left(\frac{\partial\mathcal J}{\partial\theta_1},\ldots,
\frac{\partial\mathcal J}{\partial\theta_p}\right)^\top.
```

At an unconstrained differentiable interior minimum, the gradient vanishes. For a constrained minimum, the gradient need not vanish at active bounds. L-BFGS-B is a limited-memory quasi-Newton optimization method supporting box constraints. Calendar Poisson supplies an analytical gradient, while the current Hawkes and MMPP implementations use finite-difference gradients. Multiple initializations are used for the latter models to reduce sensitivity to the starting point; convergence does not guarantee a global optimum.

#### Finite-difference gradient estimation

For a parameter vector $\theta\in\mathbb R^p$, let $e_i$ be the $i$-th standard basis vector (one in coordinate $i$, zero elsewhere), and let $\epsilon>0$ be a small numerical perturbation. Forward finite differences approximate a partial derivative by

```math
\frac{\partial\mathcal J}{\partial\theta_i}(\theta)
\approx
\frac{\mathcal J(\theta+\epsilon e_i)-\mathcal J(\theta)}{\epsilon}.
```

The other $p-1$ coordinates are held fixed. For example, with three parameters, $e_2=(0,1,0)^\top$, so $\theta+\epsilon e_2=(\theta_1,\theta_2+\epsilon,\theta_3)^\top$. Repeating the approximation for every coordinate constructs the numerical gradient. At active parameter bounds the perturbation direction or size may be adjusted to remain feasible.

A Taylor expansion explains the approximation, assuming sufficient differentiability:

```math
\mathcal J(\theta+\epsilon e_i)
=\mathcal J(\theta)+\epsilon\frac{\partial\mathcal J}{\partial\theta_i}
+\frac{\epsilon^2}{2}\frac{\partial^2\mathcal J}{\partial\theta_i^2}
+O(\epsilon^3).
```

After subtracting $\mathcal J(\theta)$ and dividing by $\epsilon$, the forward approximation has truncation error $O(\epsilon)$. A central finite difference uses perturbations on both sides:

```math
\frac{\partial\mathcal J}{\partial\theta_i}(\theta)
\approx
\frac{\mathcal J(\theta+\epsilon e_i)-\mathcal J(\theta-\epsilon e_i)}{2\epsilon}.
```

Its truncation error is $O(\epsilon^2)$ under sufficient smoothness. Central differences require both perturbed evaluations to be feasible. A smaller perturbation reduces truncation error only until floating-point cancellation becomes important: subtraction of nearly equal objective values and division by a very small $\epsilon$ amplify rounding errors. A useful simplified error model for forward differences is $O(\epsilon)+O(u/\epsilon)$, where $u$ is machine precision and constants depend on objective and parameter scales.

| Gradient method | Typical objective evaluations for $p$ coordinates | Truncation error |
|---|---:|---|
| Forward finite difference | $p+1$ including the shared unperturbed evaluation | $O(\epsilon)$ |
| Central finite difference | $2p$ for the gradient, plus an objective evaluation if separately required | $O(\epsilon^2)$ |
| Analytical gradient | No coordinate-wise finite-difference perturbations | No finite-difference truncation error |

Analytical gradients may share computations with the objective and can be returned jointly to SciPy using `jac=True`. They still involve floating-point error, and their computational cost depends on the derivative calculation. The current Calendar Poisson implementation uses this approach; the numerical likelihood optimizations for Hawkes and MMPP use finite differences. Line searches, bound handling and multiple initializations affect total evaluation counts.

#### Optimization diagnostics

In the implementation, `_objective()` denotes the complete minimization criterion, not the optimizer itself. SciPy's `minimize()` searches for a solution and returns an `OptimizeResult`:

| Attribute | Interpretation |
|---|---|
| `x` | Estimated parameter vector in the optimization parameterization |
| `fun` | Objective evaluated at the returned parameters |
| `jac` | Gradient at the returned parameters, when available |
| `success`, `message` | Reported convergence status and termination explanation |
| `nit` | Number of optimizer iterations |
| `nfev` | Number of objective evaluations, including numerical-gradient evaluations |
| `njev` | Number of gradient evaluations, when available |

Optimized coordinates may require transformations before statistical interpretation (e.g., exponentiating log-decay or log-transition rates). The value `fun` is not necessarily the negative unpenalized log-likelihood: it may include regularization and omit parameter-independent terms. Information criteria and likelihood-based comparisons therefore require the appropriate unpenalized likelihood on comparable observations. Training objective values are also distinct from out-of-sample predictive losses used to evaluate forecasts or select regularization hyperparameters.

## 2. Homogeneous Poisson Process

`process="poisson"`

```math
\lambda_s(t)=\mu_s,\qquad \mu_s\geq0.
```

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific constant intensity |

### Estimation

Let $n_s$ be the observed number of occurrences associated with subject $s$. The temporal log-likelihood is

```math
\ell(\boldsymbol\mu)=\sum_s[n_s\log\mu_s-\mu_sT_s].
```

For positive exposure, maximizing this expression yields

```math
\widehat\mu_s=\frac{n_s}{T_s}.
```

When $n_s=0$, the fitted intensity is zero. This is a boundary estimate, not proof that future occurrences are impossible.

### Forecasts

The independent subject processes superpose to a Poisson process with intensity $\lambda=\sum_s\mu_s$. For any forecast interval $[a,t)$,

```math
\Lambda(a,t)=\sum_s\mu_s(t-a),\qquad
N(t)-N(a)\sim\operatorname{Poisson}(\Lambda(a,t)).
```

The first-occurrence waiting time is exponential with rate $\lambda$ when $\lambda>0$. Increments are independent and stationary under uninterrupted availability.

## 3. Calendar Poisson Process

`process="calendar_poisson"`

```math
\lambda_s(t)=\exp(\beta_{0,s}+\beta_{d(t)}+\gamma_{h(t)})
=\mu_s C(t),\qquad C(t)=\exp(\beta_{d(t)}+\gamma_{h(t)}).
```

For positive $\mu_s$, $\beta_{0,s}=\log\mu_s$. The multiplicative parameterization additionally permits $\mu_s=0$.

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific baseline |
| $\beta_d$ | dimensionless | Seven shared weekday log-intensity coefficients |
| $\gamma_h$ | dimensionless | Twenty-four shared hourly log-intensity coefficients |
| $\rho$ | dimensionless | L2 regularization strength (hyperparameter) |

Calendar effects are additive on the log scale and multiplicative on the intensity scale. No weekday–hour interaction is estimated. A coefficient of zero corresponds to a multiplier of one; a coefficient of $\log2$ doubles intensity, holding other terms constant. The two additive shift redundancies can be absorbed into subject baselines. Positive L2 regularization selects centered effects (in the unconstrained parameterization) and resolves these redundancies.

### Exposure tensor and profile likelihood

Let

```math
T_{s,d,h}=\int P_s(t)\mathbf1_{\{d(t)=d,h(t)=h\}}\,dt,
\qquad n_{s,d,h}=\sum_{i:s_i=s}\mathbf1_{\{d(t_i)=d,h(t_i)=h\}}.
```

These arrays have shape $(S,7,24)$. Partial hours contribute their actual exposure duration. Define $n_s=\sum_{d,h}n_{s,d,h}$ and $n_{d,h}=\sum_s n_{s,d,h}$. For fixed calendar coefficients,

```math
Z_s=\sum_{d,h}T_{s,d,h}e^{\beta_d+\gamma_h},\qquad
\widehat\mu_s=\frac{n_s}{Z_s}.
```

Substitution into the likelihood yields, up to terms independent of calendar coefficients, the penalized negative profile log-likelihood:

```math
\mathcal L=\sum_s n_s\log Z_s-\sum_{d,h}n_{d,h}(\beta_d+\gamma_h)
+\frac{\rho}{2}\left(\sum_d\beta_d^2+\sum_h\gamma_h^2\right).
```

Subjects without observed events contribute zero to the profiled objective. They retain their zero baseline intensity. The provisional regularization coefficient is $\rho=1$; its predictive suitability should be assessed by chronological validation. The baseline rates are not penalized.

### Analytical gradient

The expected count in a historical calendar bucket at candidate coefficients is

```math
\widehat n_{s,d,h}=n_s\frac{T_{s,d,h}e^{\beta_d+\gamma_h}}{Z_s},\qquad
r_{d,h}=\sum_s\widehat n_{s,d,h}-n_{d,h}.
```

```math
\frac{\partial\mathcal L}{\partial\beta_d}=\sum_h r_{d,h}+\rho\beta_d,
\qquad
\frac{\partial\mathcal L}{\partial\gamma_h}=\sum_d r_{d,h}+\rho\gamma_h.
```

The optimization uses L-BFGS-B, a zero-initialized 31-element coefficient vector, and the analytical gradient. Weighted exposure normalization is evaluated in logarithmic space using log-sum-exp; zero exposure contributes zero weight. The 31 coefficients are not 31 independent unpenalized degrees of freedom.

### Forecasts

Calendar intensity is piecewise constant within calendar hours. For a partition $a=u_0<\cdots<u_J=b$ at calendar-hour boundaries (including partial hours),

```math
\Lambda(a,b)=\sum_{j=0}^{J-1}\sum_s\mu_s C(u_j)(u_{j+1}-u_j).
```

The integrated count distribution is Poisson with mean $\Lambda(a,b)$. Increments are independent but generally nonstationary. Setting all calendar coefficients to zero recovers homogeneous Poisson.

## 4. Exponential Hawkes Process

`process="hawkes"`

```math
\lambda_s(t\mid\mathcal H_t)=\mu_s+\alpha R_s(t),\qquad
R_s(t)=\sum_{i:s_i=s,\,t_i<t}e^{-\kappa(t-t_i)}.
```

The decay rate $\kappa$ is named `_beta` in the implementation. This notation distinguishes decay from the calendar coefficients.

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific exogenous baseline |
| $\alpha$ | occurrences/hour | Excitation jump per occurrence |
| $\kappa$ (code: `beta`) | 1/hour | Exponential excitation decay rate |
| $\eta=\alpha/\kappa$ | dimensionless | Branching ratio |

The initial specification shares $\alpha$ and $\kappa$ across subjects, but each subject has its own excitation history. Cross-subject excitation is zero. Marks do not affect excitation in the implemented specification.

### Kernel, branching and stability

```math
\phi(u)=\alpha e^{-\kappa u}\mathbf1_{\{u>0\}},\qquad
\eta=\int_0^\infty\phi(u)\,du=\frac{\alpha}{\kappa}.
```

The branching representation treats baseline occurrences as immigrants and subsequent excited occurrences as offspring, which can generate further offspring. With $0\leq\eta<1$ and $\kappa>0$, the expected total cluster size including its immigrant is $1/(1-\eta)$ under uninterrupted availability. A single event's excitation half-life is $\log 2/\kappa$. The long-run mean intensity with constant baseline and continuous availability is

```math
\overline\lambda_s=\frac{\mu_s}{1-\eta}.
```

The branching ratio is a model-implied offspring expectation, not a causal attribution established by observational data.

### Historical excitation and tied timestamps

For distinct timestamps $v_1<\cdots<v_K$ within a subject and their multiplicities $c_j$,

```math
R_s(v_1)=0,\qquad R_s(v_j)=e^{-\kappa(v_j-v_{j-1})}[R_s(v_{j-1})+c_{j-1}].
```

All occurrences at the same recorded timestamp receive the same pre-event intensity; the group produces a combined subsequent jump $c_j\alpha$. This preserves interaction-level recording and does not invent within-interaction ordering. Applying the simple-process likelihood to tied events is an approximation, not an exact likelihood for simultaneous batches or interval-censored event times. The continuous-time simulator still produces distinct event times. A batch-arrival or rounded-time observation model would be a separate extension.

For each presence interval $[l,u)$, define $L_i=\max(l-t_i,0)$ and $U_i=\max(u-t_i,0)$. The integrated historical excitation (before multiplication by $\alpha$) is

```math
I_s(\kappa)=\sum_{[l,u)\in\mathcal P_s}\sum_{i:s_i=s}
\frac{e^{-\kappa L_i}-e^{-\kappa U_i}}{\kappa}.
```

Excitation continues to decay during absences, while the observable intensity is zero. The negative temporal log-likelihood is

```math
-\ell=\sum_s\left[\mu_sT_s+\alpha I_s(\kappa)
-\sum_{i:s_i=s}\log(\mu_s+\alpha R_s(t_i))\right].
```

### Numerical estimation

For subjects with events, let $\widetilde\mu_s=n_s/T_s$. Optimize log-baseline multipliers $\xi_s$, branching ratio $\eta$, and log-decay $z$:

```math
\mu_s=\widetilde\mu_s e^{\xi_s},\qquad
\kappa=e^z,\qquad\alpha=\eta\kappa.
```

Subjects without events retain zero baseline and do not contribute to the parameter optimization. L-BFGS-B uses numerical gradients, three initial decay values (1/168, 1/24, 1 per hour), initial branching ratio 0.2, and zero initial log-baseline multipliers. The best converged finite objective is retained. Bounds are $\xi_s\in[-30,0]$, $\eta\in[0,1-10^{-6}]$, and $\kappa\in[1/8760,3600]$ per hour. These are implementation choices, not universal statistical constraints; estimates at bounds warrant examination. When $\eta=0$, decay is unidentified. No L2 penalty is applied to the Hawkes excitation parameters.

## 5. Calendar Hawkes Process

`process="calendar_hawkes"`

```math
\lambda_s(t\mid\mathcal H_t)=\mu_s e^{\beta_{d(t)}+\gamma_{h(t)}}+\alpha R_s(t).
```

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific exogenous baseline |
| $\beta_d,\gamma_h$ | dimensionless | Shared weekday and hour log-intensity effects |
| $\alpha$ | occurrences/hour | Shared excitation jump |
| $\kappa$ | 1/hour | Shared decay rate |
| $\eta=\alpha/\kappa$ | dimensionless | Branching ratio |
| $\rho$ | dimensionless | Calendar L2 penalty strength |

Calendar effects modify the immigrant baseline only, not the offspring kernel. The process combines deterministic temporal variation and history-dependent clustering.

### Joint estimation

The profile-likelihood formula for Calendar Poisson does not carry over directly because the logarithm contains a sum of baseline and excitation terms. The parameters are estimated jointly by minimizing

```math
\mathcal L=\sum_s\left[
\mu_s\sum_{d,h}T_{s,d,h}e^{\beta_d+\gamma_h}
+\alpha I_s(\kappa)
-\sum_{i:s_i=s}\log\left(\mu_s e^{\beta_{d(t_i)}+\gamma_{h(t_i)}}+\alpha R_s(t_i)\right)
\right]+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2).
```

The parameter vector is $(\boldsymbol\xi,\boldsymbol\beta,\boldsymbol\gamma,\eta,z)$ with $S_{\mathrm{active}}+33$ numerical coordinates. L-BFGS-B uses numerical gradients and the same excitation initialization and bounds as Hawkes. Baseline log-multipliers are bounded by $[-30,30]$, calendar coefficients by $[-10,10]$, and the provisional calendar penalty is 1. The upper baseline bound differs from homogeneous Hawkes because calendar-weighted exposure differs from ordinary exposure. The same caveats concerning tied timestamps and conditional historical presence apply.

## 6. Two-State Markov-Modulated Poisson Process

`process="mmpp"`

### Latent intensity regimes

Unlike Hawkes processes, the MMPP does not assume that occurrences directly increase future intensity. Instead, all subjects in the fitted population share an unobserved continuous-time Markov chain $Z(t)\in\{0,1\}$. Conditional on the state trajectory, subject-specific occurrence processes are independent Poisson processes with state-dependent intensities:

```math
\lambda_s(t\mid Z(t)=k)=\mu_s c_k,
\qquad c_0=1,\quad c_1=e^\delta\geq1.
```

The low-state rates $\mu_s$ are subject-specific, while the high-state intensity multiplier $c_1$ is shared. This is a parsimonious alternative to estimating a separate intensity in each state for every subject. State labels are ordered by occurrence intensity, not by severity. At $\delta=0$, the intensity regimes coincide; state-dependent marks may still distinguish them. Calendar effects and event-triggered excitation are not included in this specification.

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific low-state intensity |
| $\delta$ | dimensionless | Log high-to-low intensity ratio |
| $c_1=e^\delta$ | dimensionless | Common high-state multiplier |
| $q_{01}$ | 1/hour | Transition rate from low to high state |
| $q_{10}$ | 1/hour | Transition rate from high to low state |
| $f_k(m)$ | probability | Conditional mark distribution in state $k$, pooled across subjects |
| $\rho_m$ | dimensionless | Mark regularization strength |

### Continuous-time Markov chain

The generator matrix, using row-vector probability conventions, is

```math
Q=\begin{pmatrix}-q_{01}&q_{01}\\q_{10}&-q_{10}\end{pmatrix},
\qquad P(u)=e^{Qu}.
```

The holding time in state $k$ is exponentially distributed with rate $q_{k,1-k}$. Thus the expected regime durations are

```math
\mathbb E[D_0]=\frac{1}{q_{01}},\qquad
\mathbb E[D_1]=\frac{1}{q_{10}}.
```

With positive transition rates, the stationary state distribution is

```math
\boldsymbol\pi=\left(\frac{q_{10}}{q_{01}+q_{10}},\frac{q_{01}}{q_{01}+q_{10}}\right),\qquad \boldsymbol\pi Q=0.
```

For any initial state distribution $p(0)$,

```math
p(u)=p(0)e^{Qu}=\boldsymbol\pi+[p(0)-\boldsymbol\pi]e^{-(q_{01}+q_{10})u}.
```

The relaxation timescale of state probabilities is $1/(q_{01}+q_{10})$. It is distinct from the mean duration of either state. Under continuous availability, the stationary mean subject intensity is $\overline\lambda_s=\mu_s(\pi_0+c_1\pi_1)$.

The shared latent state induces dependence between subject counts marginally, even though subject processes are conditionally independent given the state path. Fitting a single environment makes the regime interpretable as environment-wide in a statistical sense; the state is not a directly observed organizational condition or evidence of causation.

### State-dependent severity and marked intensity

For the ordered score categories $m\in\mathcal M$, define

```math
f_k(m)=P(M_i=m\mid Z(t_i)=k),\qquad \sum_m f_k(m)=1.
```

The marked observable intensity is

```math
\lambda_s^*(t,m\mid Z(t)=k)=P_s(t)\mu_s c_k f_k(m).
```

A single mark distribution per state is estimated across subjects. The mark probabilities enter the likelihood and therefore influence state inference. Marks do not change the transition rates or directly trigger state transitions. The high-intensity state is not constrained to have larger marks. Scores are categorical; the `inf` category is never treated as a numerical infinity. The ordered categories are used to diversify optimizer initializations, not to impose a trend on severity.

### Historical observation schedule and survival propagation

Partition the observed history at every presence boundary and every distinct occurrence timestamp, including the first and final observation boundaries. Let $v_j$ denote a boundary, $\Delta_j=v_j-v_{j-1}$, and $P_{s,j}$ be the presence indicator in the preceding interval. The aggregate intensity in state $k$ within the interval is

```math
r_{j,k}=\sum_s P_{s,j}\mu_s c_k,\qquad D_j=\operatorname{diag}(r_{j,0},r_{j,1}).
```

The matrix

```math
B_j=e^{(Q-D_j)\Delta_j}
```

propagates state probability jointly with the condition that no occurrence has been observed in the interval. This is a substochastic matrix: its row sums are probabilities of surviving the interval without an occurrence, not ordinary transition probabilities. When all subjects are absent, $D_j=0$ and $B_j=e^{Q\Delta_j}$. The latent state still evolves during absence.

Let $n_{j,s}$ and $n_{j,m}$ be the counts by subject and mark at boundary $v_j$. The state-specific event factor is

```math
w_{j,k}=\prod_s(\mu_sc_k)^{n_{j,s}}\prod_m f_k(m)^{n_{j,m}},\qquad W_j=\operatorname{diag}(w_{j,0},w_{j,1}).
```

Presence at occurrence times is guaranteed by input validation. When no events are recorded at a boundary, $W_j=I$. Tied timestamps retain every observed mark and subject, using a common latent state for the group and no artificial within-group transition or ordering. As with Hawkes, this is a grouped-timestamp approximation to the continuous-time marked point-process likelihood, not an exact batch-arrival likelihood.

### Filtering and likelihood

Initialize the state distribution at the first historical boundary using $p_{\mathrm{initial}}=\boldsymbol\pi$. With an initial zero-duration interval, apply the event factor even if an occurrence is recorded at the first boundary. For $J$ ordered interval/event factors, the observed-data likelihood integrates out the latent states:

```math
L(\theta)=\boldsymbol\pi\left[\prod_{j=1}^{J} B_j W_j\right]\mathbf1,
\qquad
\ell(\theta)=\log\left(\boldsymbol\pi\left[\prod_{j=1}^{J}e^{(Q-D_j)\Delta_j}W_j\right]\mathbf1\right).
```

Here $\boldsymbol\pi$ is a $1\times2$ initial probability vector, $B_j$ and $W_j$ are $2\times2$ matrices, and $\mathbf1=(1,1)^\top$ sums the final state probabilities. The product is chronological:

```math
\prod_{j=1}^{J}B_jW_j=B_1W_1B_2W_2\cdots B_JW_J.
```

Matrix multiplication is generally noncommutative ($AB\neq BA$), so the factors cannot be reordered. They may, however, be grouped differently using associativity, $(AB)C=A(BC)$.

Directly multiplying a long sequence of these matrices can cause numerical underflow. An equivalent normalized forward recursion computes, for each successive boundary,

```math
\widetilde p_j=p_{j-1}B_jW_j,\qquad
z_j=\widetilde p_j\mathbf1,\qquad p_j=\frac{\widetilde p_j}{z_j}.
```

The normalized vector $p_j$ gives the filtered state probabilities using information available through $v_j$. The marked temporal log-likelihood is

```math
\ell(\theta)=\sum_j\log z_j.
```

To see the equivalence, write $A_j=B_jW_j$. Because $p_{j-1}A_j=z_jp_j$, repeated substitution gives

```math
\boldsymbol\pi A_1\cdots A_J=\left(\prod_{j=1}^{J}z_j\right)p_J.
```

Since $p_J\mathbf1=1$, taking logarithms yields

```math
\log(\boldsymbol\pi A_1\cdots A_J\mathbf1)
=\log\left(\prod_{j=1}^{J}z_j\right)=\sum_{j=1}^{J}\log z_j.
```

The final no-event interval through the observation cutoff is included. For numerical stability the dominant eigenvalue of $Q-D_j$ is extracted from the two-state matrix exponential and event factors are scaled in log space; the corresponding logarithmic scaling factors are added back to the log-likelihood. When retaining filtered states, the implementation normalizes the forward vector at each boundary. During objective-only evaluation it instead uses vectorized, order-preserving pairwise matrix products, rescaling each product and accumulating its log scale. Both evaluate the same mathematical likelihood. Rescaling limits underflow across long histories and observation gaps.

Filtered probabilities differ from smoothed probabilities, which would use later observations to infer an earlier state. The implementation retains filtered probabilities, including the state distribution at the observation cutoff; it does not implement smoothing or a Viterbi state path.

### Parameter estimation and mark regularization

With historical counts $n_s$ and exposure $T_s$, use $\widetilde\mu_s=n_s/T_s$ as a reference scale. Optimize log-baseline multipliers $\xi_s$, log contrast $\delta$, and log transition rates $u_{01},u_{10}$:

```math
\mu_s=\widetilde\mu_s e^{\xi_s},\qquad c_1=e^\delta,\qquad q_{01}=e^{u_{01}},\quad q_{10}=e^{u_{10}}.
```

Subjects without events retain zero intensity in both states. The mark distributions are parameterized by state-specific softmax logits with one reference logit fixed to zero. If $a_{k,m}$ is a logit,

```math
f_k(m)=\frac{e^{a_{k,m}}}{\sum_{m'}e^{a_{k,m'}}}.
```

Sparse data can otherwise cause state-specific mark probabilities to collapse toward zero. Let $n_m=\sum_j n_{j,m}$ be the pooled historical mark count. Define the smoothed empirical reference distribution

```math
f_{\mathrm{ref}}(m)=\frac{n_m+0.5}{\sum_{m'}n_{m'}+0.5|\mathcal M|}.
```

The optimized objective is

```math
\mathcal L=-\ell(\theta)-\rho_m\sum_{k=0}^{1}\sum_m f_{\mathrm{ref}}(m)\log f_k(m).
```

Up to an additive constant, the penalty is $\rho_m\sum_k D_{\mathrm{KL}}(f_{\mathrm{ref}}\|f_k)$. It shrinks both state mark distributions toward the pooled empirical distribution. The default $\rho_m=10$ is provisional and uses the training data to establish the reference; it is an empirical regularization choice, not a prior specified independently of the observations. No regularization of transition rates or intensity contrast is imposed beyond numerical bounds.

For $S_+$ subjects with positive counts and eleven score categories, the parameter vector has $S_++3+20$ entries. L-BFGS-B with numerical gradients uses three initializations varying state contrast, durations and mark-logit tilts. Retain the best converged finite solution. Bounds are $\xi_s\in[-30,20]$, $\delta\in[0,\log1000]$, $q_{01},q_{10}\in[1/8760,1]$ per hour, and free mark logits in $[-20,20]$. These limits are numerical modelling choices, not universal constraints. In particular, the transition bounds restrict mean holding times to between one hour and one year; estimates at bounds and weakly distinguished regimes require sensitivity analysis.

### Forecast state distribution and expected intensity

Let $t_0$ be the historical cutoff and $p_0$ its filtered state distribution. A forecast starting at $a\geq t_0$ has state distribution

```math
p_a=p_0e^{Q(a-t_0)}.
```

This uses ordinary Markov propagation, not no-event survival, because occurrences between the historical cutoff and forecast start are unobserved, not assumed absent. The state process is exogenous to event arrivals; simulating events during the gap is unnecessary. Forecasts assume continuous availability of all subjects. A forecast beginning before $t_0$ is rejected to prevent future-information leakage.

The expected subject-specific intensity is

```math
\mathbb E[\lambda_s(a+u)\mid\mathcal H_{t_0}]
=\mu_s\left(p_0(a+u)+c_1p_1(a+u)\right),\qquad p(a+u)=p_ae^{Qu},
```

where $p_k(a+u)$ denotes the probability of state $k$ (not the historical cutoff vector). The expected intensity varies continuously as the state probabilities relax toward stationarity. Individual simulated trajectories have abrupt latent-state transitions.

### Count distributions

Write $r_k=\sum_s\mu_sc_k$ for aggregate state intensities during the forecast. Conditional on the state path,

```math
N(b)-N(a)\mid Z\sim\operatorname{Poisson}\left(\int_a^b r_{Z(t)}\,dt\right).
```

Marginally, the count law is a mixed Poisson distribution. A matrix probability-generating function is available:

```math
\mathbb E[z^{N(b)-N(a)}\mid\mathcal H_{t_0}]=p_a e^{[Q+(z-1)D](b-a)}\mathbf1,
\qquad D=\operatorname{diag}(r_0,r_1).
```

The initial implementation estimates the count PMFs by Monte Carlo rather than extracting coefficients of this generating function. For each independent simulation, draw the initial state from $p_a$, then alternate between states with exponential holding times. The state and remaining holding time are carried across hourly boundaries. Given the total high-state residence time $H_j$ in interval $j$ of duration $\Delta_j$, sample

```math
K_j\mid H_j\sim\operatorname{Poisson}(r_0\Delta_j+(r_1-r_0)H_j).
```

Counts are conditionally independent between intervals given the simulated latent path. They are generally dependent marginally. The total and hourly PMFs use the same 10,000 default paths, with seed 7 and the shared simulation-based probability support. The mean count satisfies $\mathbb E[K]=\mathbb E[\Lambda]$, and its variance is $\operatorname{Var}(K)=\mathbb E[\Lambda]+\operatorname{Var}(\Lambda)$; extra-Poisson variance arises from the random integrated intensity $\Lambda$.

### Next-event CDF and joint mark forecast

Set $A=Q-D$. The probability of no occurrence within the next $u$ hours is

```math
S(u)=p_ae^{Au}\mathbf1,\qquad F(a+u)=1-S(u).
```

This integrates over possible state transitions while conditioning on no intervening occurrence. It is exact for the fitted model, not a Monte Carlo approximation. In particular, it is not generally equal to one minus the exponential of the integrated expected intensity.

The unconditional first-event state masses are

```math
\mathbf w(u)=\int_0^u p_ae^{Av}D\,dv,\qquad \sum_k w_k(u)=F(a+u).
```

They can be obtained from the upper-right block of an augmented matrix exponential:

```math
e^{u\begin{pmatrix}A&D\\0&0\end{pmatrix}}
=\begin{pmatrix}e^{Au}&\int_0^u e^{Av}D\,dv\\0&I\end{pmatrix}.
```

The joint subject–severity distribution conditional on an occurrence within the forecast horizon is

```math
P(S=s,M=m\mid N(b)-N(a)>0)
=\frac{\sum_k w_k(b-a)\frac{\mu_sc_k}{r_k}f_k(m)}{\sum_k w_k(b-a)}.
```

With the shared high-state multiplier, the subject proportions $\mu_sc_k/r_k$ are identical across states; the next-event severity distribution still depends on the first-event state mixture. The state mixture is arrival-weighted, not simply the probability of being in each state at the forecast origin. A conditional mark distribution is undefined when the probability of an occurrence is zero.

### Model limitations and diagnostics

The model estimates a shared environmental regime only in the sense that a common latent process drives all supplied subjects. It does not demonstrate that an environmental factor caused the observations. If environments are mixed in a single input, the fitted state is shared across those environments too. State-specific marks are pooled, and subject-specific severity differences may confound regime interpretation. Additional candidate specifications could allow subject-specific intensity contrasts or state-and-subject mark distributions, with appropriate regularization and sufficient data.

Inspect the fitted state intensities, transition rates, stationary state probabilities, expected holding times, state-dependent marks, filtered state probabilities, unpenalized marked log-likelihood and optimizer diagnostics. If the contrast approaches one and the mark distributions coincide, the regimes become unidentified and the temporal model reduces to homogeneous Poisson. If the contrast equals one but marks differ, the timing is Poisson but mark dependence can remain. Near-boundary or weakly identified solutions require sensitivity analysis, matched-likelihood comparisons and out-of-sample validation.

The marked MMPP likelihood is a standard hidden continuous-time Markov model construction; see [LaMa: Markov-modulated (marked) Poisson processes](https://janolefi.github.io/LaMa/articles/MMMPPs.html). The shared multiplier, presence gating, tied-timestamp approximation and empirical mark penalty are the particular specification adopted here.

## 7. Calendar Markov-Modulated Poisson Process

`process="calendar_mmpp"`

Calendar MMPP extends the shared two-state marked MMPP by introducing deterministic weekday and hourly effects into the state-dependent occurrence intensities:

```math
\lambda_s(t\mid Z(t)=k)=\mu_s C(t)c_k,\qquad
C(t)=\exp(\beta_{d(t)}+\gamma_{h(t)}),\qquad c_0=1,\quad c_1=e^\delta.
```

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific low-state baseline at calendar multiplier one |
| $\beta_d,\gamma_h$ | dimensionless | Shared weekday and hourly log-intensity coefficients |
| $\delta$ | dimensionless | Log high-to-low intensity ratio |
| $q_{01},q_{10}$ | 1/hour | Latent-state transition rates |
| $f_k(m)$ | probability | State-specific mark distribution, pooled across subjects |
| $\rho,\rho_m$ | dimensionless | Calendar and mark regularization strengths |

The calendar factor is shared across subjects and states. The transition generator $Q$ is time-homogeneous; calendar effects do not directly alter state transitions. The same latent chain is shared across all subjects in a fit. There is no event-triggered excitation.

### Historical likelihood and calendar boundaries

Partition history at all occurrence timestamps, presence boundaries, and wall-clock hour boundaries. Within each interval $[v_{j-1},v_j)$ the calendar factor $C_j=C(v_{j-1})$ and presence indicators are constant. Define

```math
r_{j,k}=C_j\sum_s P_{s,j}\mu_sc_k,\qquad D_j=\operatorname{diag}(r_{j,0},r_{j,1}),\qquad
B_j=e^{(Q-D_j)\Delta_j}.
```

At the right endpoint $v_j$, the event factor uses the calendar value at the event timestamp, not the calendar factor of the preceding interval:

```math
w_{j,k}=\prod_s[\mu_s C(v_j)c_k]^{n_{j,s}}\prod_m f_k(m)^{n_{j,m}},\qquad W_j=\operatorname{diag}(w_{j,0},w_{j,1}).
```

The forward recursion and normalized likelihood are identical to those of MMPP with these piecewise matrices:

```math
\widetilde p_j=p_{j-1}B_jW_j,\quad z_j=\widetilde p_j\mathbf1,\quad
p_j=\widetilde p_j/z_j,\quad \ell=\sum_j\log z_j.
```

Initialize the state distribution at the first observation boundary to the stationary distribution. In intervals where all subjects are absent, $D_j=0$; state evolution continues. Tied event times retain their multiplicities under the same grouped-timestamp approximation as MMPP.

### Joint parameter estimation

All active subject baselines, 31 calendar coefficients, state contrast, two transition rates, and two state-dependent mark distributions are estimated jointly. With $S_+$ active subjects and $K=11$ score categories, there are $S_++31+1+2+2(K-1)=S_++54$ numerical optimization coordinates. Calendar coefficients have additive shift redundancies without constraints or regularization; the nominal coordinate count is not an effective degrees-of-freedom estimate. Subjects without observed events retain zero fitted rates.

#### Parameter vector and dimensionality

The two Markov-modulated models use the same temporal and mark parameterization. Calendar MMPP appends the 31 calendar coefficients to the homogeneous MMPP optimization vector. For $S_+$ active subjects and $K$ score categories:

```math
\theta_{\mathrm{MMPP}}=(\boldsymbol\xi,\delta,u_{01},u_{10},\mathbf a_0,\mathbf a_1),
\qquad
\theta_{\mathrm{Calendar\ MMPP}}=(\theta_{\mathrm{MMPP}},\boldsymbol\beta,\boldsymbol\gamma).
```

Each $\mathbf a_k$ contains $K-1$ free mark logits. The final category (`inf` in the current score ordering) is the reference with logit fixed to zero. This removes the invariance of softmax under addition of the same constant to every logit in a state. The contrast $c_1$ and the generator $Q$ are derived from the optimized coordinates, not additional free parameters.

| Parameter group | Optimization coordinates | MMPP | Calendar MMPP | MMPP ($S_+=5,K=11$) | Calendar MMPP ($S_+=5,K=11$) |
|---|---|---:|---:|---:|---:|
| Subject baseline intensities | Log-baseline multipliers $\xi_s$ | $S_+$ | $S_+$ | 5 | 5 |
| Weekday effects | $\beta_0,\ldots,\beta_6$ | 0 | 7 | 0 | 7 |
| Hourly effects | $\gamma_0,\ldots,\gamma_{23}$ | 0 | 24 | 0 | 24 |
| State intensity contrast | $\delta=\log c_1$ | 1 | 1 | 1 | 1 |
| Transition rates | $u_{01}=\log q_{01},\ u_{10}=\log q_{10}$ | 2 | 2 | 2 | 2 |
| Mark distribution logits | $a_{k,m}$, excluding reference in each state | $2(K-1)$ | $2(K-1)$ | 20 | 20 |
| **Total** | | **$S_++3+2(K-1)$** | **$S_++34+2(K-1)$** | **28** | **59** |

These counts refer to the numerical optimizer, not effective statistical degrees of freedom. The calendar baseline has two additive shift redundancies in the unpenalized likelihood, resolved in the present parameterization by positive L2 regularization (subject to bounds). The stationary distribution, high-state multiplier, expected holding times, state probabilities and normalized mark probabilities are derived quantities. The calendar and mark regularization strengths, simulation count and random seed are fixed hyperparameters or computational settings and are not optimized coordinates.

With five active subjects and eleven score categories, forward finite differences require 29 objective evaluations per full MMPP gradient or 60 per full Calendar MMPP gradient under ordinary interior evaluation. Calendar MMPP also has a longer observation schedule because it partitions history at calendar-hour boundaries.

#### Penalized objective

The objective is

```math
\mathcal J(\theta)=-\ell(\theta)
+\frac{\rho}{2}\left(\|\boldsymbol\beta\|^2+\|\boldsymbol\gamma\|^2\right)
-\rho_m\sum_k\sum_m f_{\rm ref}(m)\log f_k(m).
```

The final term is equivalent to a KL-divergence penalty up to a parameter-independent constant. The implementation uses provisional defaults $\rho=1$, $\rho_m=10$, the same smoothed empirical mark reference and state parameterization as MMPP, box-constrained L-BFGS-B with numerical gradients, and multiple initializations. These defaults are not calibrated estimates. Inspect convergence and sensitivity to the penalties and parameter bounds.

#### Computational cost and gradient evaluation

The likelihood for Calendar MMPP is the same chronological product introduced in Section 6, now with calendar-dependent $D_j$ and $W_j$:

```math
\ell(\theta)=\log\left(\boldsymbol\pi(\theta)\prod_{j=1}^{J}e^{(Q(\theta)-D_j(\theta))\Delta_j}W_j(\theta)\,\mathbf1\right).
```

Each objective evaluation constructs the interval-specific survival and emission matrices and evaluates their ordered product. For two states, the matrix exponential is evaluated using vectorized closed-form expressions rather than an independent generic matrix exponential per historical interval. The objective-only likelihood uses pairwise matrix multiplication with scaling. For a fixed state count, the number of matrix operations scales linearly in the number of historical boundaries $J$, even though pairwise reduction has logarithmic depth. Forward finite differences multiply this workload by approximately $p+1$ for a $p$-coordinate parameter vector. Calendar MMPP increases both $J$ and $p$ relative to MMPP.

A possible analytical-gradient approach differentiates the chronological product rather than reevaluating the complete likelihood for each parameter perturbation. Define $A_j=B_jW_j$, and the forward and backward products

```math
\mathbf f_{j-1}=\boldsymbol\pi A_1\cdots A_{j-1},\qquad
\mathbf b_j=A_{j+1}\cdots A_J\mathbf1.
```

The derivative of the likelihood is then

```math
\frac{\partial L}{\partial\theta_i}
=\frac{\partial\boldsymbol\pi}{\partial\theta_i}A_1\cdots A_J\mathbf1
+\sum_{j=1}^{J}\mathbf f_{j-1}\frac{\partial A_j}{\partial\theta_i}\mathbf b_j,
\qquad
\frac{\partial\ell}{\partial\theta_i}=\frac{1}{L}\frac{\partial L}{\partial\theta_i}.
```

This includes the derivative of the stationary initial distribution, which depends on the transition rates. The product rule gives $\partial_i A_j=(\partial_i B_j)W_j+B_j(\partial_i W_j)$. If $X_j=(Q-D_j)\Delta_j$, the derivative of $B_j=e^{X_j}$ is the Fréchet derivative of the matrix exponential:

```math
\partial_i B_j=\int_0^1 e^{(1-v)X_j}(\partial_i X_j)e^{vX_j}\,dv.
```

An efficient implementation would reuse the forward and backward products, differentiate the two-state survival formulas and emission terms, account for parameter transformations and regularization, and preserve numerical scaling. This is a proposed optimization, not a feature of the current implementation. Analytical gradients should be checked against finite differences at feasible interior parameter values before being used for estimation.

### Forecasting

The distribution at the forecast start $a$ is $p_a=p_{t_0}e^{Q(a-t_0)}$. With no future observations, the unconditional state probabilities are $p(t)=p_ae^{Q(t-a)}$. Thus expected intensity is

```math
\mathbb E[\lambda_s(t)\mid\mathcal H_{t_0}]=\mu_s C(t)[p_0(t)+c_1p_1(t)].
```

This differs from an individual simulated trajectory $\mu_s C(t)c_{Z(t)}$. A scenario plot may display the latter with the low-state calendar baseline and shaded high-state intervals; it is not a substitute for expected forecast intensity.

For count forecasts, let $H_j$ be the residence time in the high state during forecast interval $j$ of duration $\Delta_j$. Conditional on the simulated state path,

```math
K_j\mid H_j\sim\operatorname{Poisson}\left(C_j\sum_s\mu_s[\Delta_j+(c_1-1)H_j]\right).
```

State and remaining holding time are carried across calendar boundaries. The implementation uses the same Monte Carlo count support and simulation defaults as MMPP.

For next-event forecasts, use the time-ordered matrix product of killed transition matrices. For a forecast ending at boundary $u_n$ with $u_0=a$,

```math
S(u_n)=p_a\left[\prod_{j=1}^{n}e^{(Q-D_j)\Delta_j}\right]\mathbf1,\qquad F(u_n)=1-S(u_n).
```

Here $D_j=\operatorname{diag}(C_j\sum_s\mu_sc_k)$ assumes continuous future availability. Matrix products must retain chronological order: matrices for different calendar factors need not commute.

Define $v_{j-1}=p_a\prod_{i<j}B_i$, the unnormalized surviving state distribution at the beginning of interval $j$. The unconditional next-event state masses are

```math
\mathbf w=\sum_j v_{j-1}\int_0^{\Delta_j}e^{(Q-D_j)t}D_j\,dt.
```

Compute each integral via the augmented matrix exponential described for MMPP. Their total mass is $1-S(b)$. Because the calendar and state multipliers are shared across subjects, the joint conditional mark forecast is

```math
P(S=s,M=m\mid N(b)-N(a)>0)=\frac{\mu_s}{\sum_r\mu_r}\frac{\sum_k w_kf_k(m)}{\sum_kw_k}.
```

### Model relationships and limitations

Setting all calendar coefficients to zero recovers MMPP. Setting $c_1=1$ recovers Calendar Poisson timing, although distinct state-dependent mark distributions may still produce mark dependence. When both state intensities and marks coincide, transition rates are unidentified. Calendar MMPP separates predictable time variation from residual shared latent regimes, but the mechanisms may remain difficult to distinguish on sparse histories. Calendar-dependent transition rates and state-specific calendar patterns are alternative specifications, not included here.

## 8. Common Forecast Quantities

The public forecast outputs are `pmf`, `hourly_pmf`, `cdf`, `mark_distribution`, and `intensity`. Forecasts are conditional on the fitted parameters and observed history, not on the unknown future trajectory; parameter uncertainty is not included.

| Output | Dimensions | Quantity |
|---|---|---|
| `pmf` | count | Distribution of total occurrences in $[a,b)$ |
| `hourly_pmf` | hour × count | Marginal count distribution within each calendar-aligned interval |
| `cdf` | time | Probability of at least one occurrence since $a$ |
| `mark_distribution` | subject × ka_score | Joint mark of the first occurrence, conditional on an occurrence in $[a,b)$ |
| `intensity` | time × subject | Deterministic or expected instantaneous intensity |

### Poisson count and waiting-time distributions

For both Poisson processes, integrated intensity determines all count probabilities:

```math
P(N(b)-N(a)=k)=e^{-\Lambda(a,b)}\frac{\Lambda(a,b)^k}{k!},
\qquad F(t)=1-e^{-\Lambda(a,t)}.
```

The same formula applies separately to each hourly interval. The count support is truncated at the greater of one and the $1-10^{-10}$ Poisson quantile for the total forecast mean. Hourly forecasts use the same count support. Increments are independent; convolution of hourly PMFs is valid up to truncation error.

### Hawkes count distributions by Monte Carlo

Future Hawkes counts are not generally Poisson; future occurrences themselves generate excitation and dependent increments. Simulate the immigrant and offspring generations under the fitted model using continuous event times. For Calendar Hawkes, the immigrant count over each interval is Poisson with integrated baseline mean, and its timestamps are conditionally uniform inside that interval. A child of an occurrence at $v$ has offspring count over the remaining horizon $H-v$ distributed as Poisson with mean

```math
\eta(1-e^{-\kappa(H-v)}).
```

Conditional offspring delays are truncated exponential. At cutoff $t_0$, residual excitation is

```math
q_s(t_0)=\alpha\sum_{i:s_i=s}e^{-\kappa(t_0-t_i)}.
```

This generates first-generation descendants with mean $q_s(t_0)(1-e^{-\kappa(H-t_0)})/\kappa$ over a horizon ending at $H$. All future descendants are simulated recursively. When $a>t_0$, simulation includes the intervening gap; events during the gap influence excitation at $a$ but do not count toward the forecast horizon. If $a<t_0$, the Hawkes implementation rejects the forecast to avoid using future observations.

With $M$ independent simulations and total counts $K_j$,

```math
\widehat p(k)=\frac1M\sum_{j=1}^M\mathbf1_{\{K_j=k\}}.
```

Hourly distributions use the same simulation paths and common count support. The default is 10,000 simulations with seed 7, also used by MMPP. A simulated probability of zero means no sampled paths realized the event, not necessarily impossibility. For an estimated probability, Monte Carlo standard error is approximately $\sqrt{p(1-p)/M}$. Rare-event probabilities may require more paths. Simulation precision does not capture estimation uncertainty. Cumulative count quantiles and selected paths can be useful diagnostics, but are not current forecast outputs.

### Hawkes next-occurrence CDF and subject probabilities

Write $b_s(t)=\mu_s$ for Hawkes or $\mu_sC(t)$ for Calendar Hawkes. Given residual excitation $q_s(a)$ at the forecast origin, along a path with no new occurrence the intensity is

```math
\lambda_s^{(0)}(a+u)=b_s(a+u)+q_s(a)e^{-\kappa u}.
```

The probability of no event until $a+u$, conditional on that state, is

```math
S(u\mid\mathbf q)=\exp\left[-\sum_s\int_0^u b_s(a+v)\,dv
-\frac{1-e^{-\kappa u}}{\kappa}\sum_s q_s(a)\right].
```

The CDF is $F(a+u)=1-\mathbb E[S(u\mid\mathbf q)\mid\mathcal H_{t_0}]$. If the forecast starts at the observation cutoff, $\mathbf q$ is known and this is analytical. For a later origin, average over simulated states at $a$. Integrating expected future intensity instead would generally give the wrong first-event probability.

The unconditional probability that the first forecast occurrence is associated with subject $s$ and occurs before the horizon end is

```math
w_s=\int_0^{b-a}\mathbb E\left[S(u\mid\mathbf q)\lambda_s^{(0)}(a+u)\mid\mathcal H_{t_0}\right]du.
```

Numerical quadrature integrates each constant-baseline interval; survival weights carry across intervals without renormalization. The sum $\sum_s w_s$ equals $F(b)$, up to numerical error. The conditional subject probability is $w_s/F(b)$ when $F(b)>0$.

### Expected Hawkes intensity

Let $Q_s(u)=\mathbb E[q_s(t_0+u)\mid\mathcal H_{t_0}]$, with $q_s$ the excitation component. Then

```math
\frac{dQ_s}{du}=-(\kappa-\alpha)Q_s+\alpha b_s(t_0+u).
```

For constant baseline on an interval of length $\Delta$, define $\delta=\kappa-\alpha>0$. The exact update is

```math
Q_s(u+\Delta)=Q_s(u)e^{-\delta\Delta}
+\frac{\alpha b_s(t_0+u)}{\delta}(1-e^{-\delta\Delta}).
```

Forecast intensity is $b_s(t)+Q_s(t-t_0)$. For homogeneous Hawkes this is equivalently

```math
\mathbb E[\lambda_s(t_0+u)\mid\mathcal H_{t_0}]
=\frac{\mu_s}{1-\eta}+\left(\lambda_s(t_0^+)-\frac{\mu_s}{1-\eta}\right)e^{-\delta u}.
```

Calendar Hawkes uses the interval recursion through calendar changes. Its expected intensity is generally not piecewise constant: it changes continuously within intervals and jumps when the baseline changes. Hourly samples do not capture the entire curve. A step plot is exact only for the deterministic piecewise-constant Calendar Poisson intensity, not for the complete Hawkes intensity curve.

### Independent marks and next-occurrence distribution

Let $n_{s,m}$ be historical occurrence counts by subject and severity. The empirical conditional mark probabilities are

```math
f_s(m)=\frac{n_{s,m}}{n_s},\qquad n_s>0.
```

Poisson and Hawkes timing models are mark-independent: previous severity does not alter future excitation or calendar intensity. MMPP uses the state-dependent mark distributions in Section 6 instead; marks inform latent-state inference without directly changing the state transition mechanism. Marks remain ordinal categories, including `inf`; no numerical arithmetic on this category is required. For an occurrence within the forecast horizon,

```math
P(S=s,M=m\mid N(b)-N(a)>0)=\frac{w_s}{\sum_r w_r}f_s(m).
```

For both Poisson models with shared calendar effects and continuous future availability, $w_s/\sum_r w_r=\mu_s/\sum_r\mu_r$. For Hawkes, use the first-event subject masses above. If the event probability is zero, the conditional mark distribution is undefined. Subjects without historical events have no estimated empirical mark distribution and receive zero subject mass under the current self-excitation model.

## 9. Excitation Scope and Alternative Specifications

The implemented Hawkes models use a diagonal excitation matrix with identical diagonal kernels. Shared parameters and shared histories are distinct assumptions. A general multivariate Hawkes intensity is

```math
\lambda_s(t)=b_s(t)+\sum_r\sum_{i:s_i=r,t_i<t}\alpha_{sr}e^{-\kappa_{sr}(t-t_i)}.
```

The integrated kernel matrix is $G_{sr}=\alpha_{sr}/\kappa_{sr}$. For the standard nonnegative linear model with constant baseline and continuous availability, stationarity requires the spectral radius $\varrho(G)<1$.

| Candidate | Excitation structure | Status |
|---|---|---|
| Pooled self-excitation | $\alpha_{sr}=\alpha\mathbf1_{s=r}$; shared decay | Implemented |
| Individual self-excitation | $\alpha_s$, optionally $\kappa_s$ | Proposed |
| Structured environment-wide excitation | Distinct pooled self- and cross-amplitudes; common decay | Proposed |
| Full multivariate Hawkes | Individual directed interaction kernels | Proposed |

For a single environment with $S$ subjects, a parsimonious extension uses

```math
\alpha_{sr}=\begin{cases}\alpha_{\rm self},&s=r,\\\alpha_{\rm cross},&s\ne r.\end{cases}
```

With common decay $\kappa$, stability requires $(\alpha_{\rm self}+(S-1)\alpha_{\rm cross})/\kappa<1$. A full matrix has $S^2$ amplitudes and potentially $S^2$ decays, motivating structured kernels, regularization or hierarchical partial pooling for sparse histories. Cross-excitation may represent predictive association rather than causation; common calendar patterns and unmeasured environmental states can also produce clustering. A separate model per environment is needed to interpret pooled parameters as environment-specific in the present schema.

## 10. Model Relationships and Validation

| Process | Calendar variation | History dependence | Count law |
|---|---|---|---|
| Poisson | No | No | Poisson |
| Calendar Poisson | Yes | No | Poisson with integrated intensity |
| Hawkes | No | Yes | Simulated count distribution |
| Calendar Hawkes | Yes | Yes | Simulated count distribution |
| MMPP | No | Shared latent-state dependence | Mixed Poisson conditional on random integrated intensity |
| Calendar MMPP | Yes | Shared latent-state dependence | Mixed Poisson conditional on random integrated intensity |

Setting excitation to zero gives the corresponding Poisson model; setting calendar coefficients to zero gives the corresponding non-calendar model. MMPP reduces to homogeneous Poisson timing when state intensities coincide. When both intensities and mark distributions coincide, transition rates are unidentified. Compare marked likelihoods only on equivalent observations and with consistent mark specifications; a marked MMPP likelihood is not directly comparable to an unmarked temporal likelihood. These nesting relationships do not justify naive likelihood-ratio tests: the excitation amplitude is on a boundary at zero and the decay parameter becomes unidentified. Calendar penalties must not be confused with unpenalized likelihood or raw parameter count in AIC/BIC. Use chronological evaluation with matched exposure and forecast information, predictive likelihood, binary event calibration, and appropriate count and mark scoring rules. Investigate optimizer convergence, parameter boundaries, sensitivity to the regularization coefficient and simulation error. The observation scheme, tied-event approximation and assumed presence must remain consistent across comparisons.

### References for multivariate and grouped-event extensions

- Bacry, E., Bompaire, M., Gaïffas, S., & Muzy, J.-F. (2020). [Sparse and low-rank multivariate Hawkes processes](https://www.jmlr.org/papers/v21/15-114.html). *Journal of Machine Learning Research*, 21(50), 1–32.
- Bacry, E., & Muzy, J.-F. (2014). [Hawkes model for price and trades high-frequency dynamics](https://doi.org/10.1080/14697688.2014.897000). *Quantitative Finance*.
- [A parameter estimation method for multivariate binned Hawkes processes](https://doi.org/10.1007/s11222-022-10121-2). *Statistics and Computing* (2022). Relevant to future grouped-observation extensions, not the likelihood implemented here.
