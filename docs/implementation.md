# Stochastic Process Model Specifications

## 1. Observation Framework

The models describe the timing, subject association, and severity of discrete occurrences. Time is measured in hours on a consistent timestamp basis.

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

**Exposure assumptions:**

- Supplied presence is complete; every occurrence must fall within its subject's intervals.
- Without presence, infer exposure from the first to last occurrence, extending the final boundary by one second.
- Close ongoing intervals at input preparation time.
- Exclude subjects without historical occurrences: $S$ counts retained subjects; $K=|\mathcal M|=11$.
- Assume continuous future presence; explicit future schedules are unsupported.
- Hawkes excitation starts at zero and decays through non-presence in elapsed time; no unobserved events are assumed during non-presence.

The temporal likelihood (conditional on presence and initial history) is

```math
\ell(\theta)=\sum_i\log\lambda_{s_i}(t_i\mid\mathcal H_{t_i};\theta)
-\sum_s\int P_s(t)\lambda_s(t\mid\mathcal H_t;\theta)\,dt.
```

**Dependence and scope:**

- Poisson and Hawkes: independent subject histories; combine their likelihoods.
- MMPP: conditional independence given a shared latent path; marginalize it with a joint forward filter.
- Environment is not a model dimension. Fit separate occurrence and presence records for environment-specific inference.

### Objective functions and numerical optimization

An objective is the criterion optimized during estimation. Loss measures disagreement with data; cost often aggregates losses. An objective may also include penalties. Likelihood measures support for candidate parameters, not a probability distribution over them.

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
=\underset{\theta\in\Theta}{\mathrm{arg\,max}} L(\theta;\mathcal D)
=\underset{\theta\in\Theta}{\mathrm{arg\,max}} \ell(\theta)
=\underset{\theta\in\Theta}{\mathrm{arg\,min}}[-\ell(\theta)].
```

Here, $\Theta$ denotes the feasible parameter space. With regularization, the estimation criterion becomes

```math
\mathcal J(\theta)=-\ell(\theta)+\mathcal R(\theta),\qquad
\widehat\theta=\underset{\theta\in\Theta}{\mathrm{arg\,min}}\mathcal J(\theta).
```

Penalization generally changes the estimate, not the observed-data likelihood. Bounds restrict the feasible space rather than penalize the objective.

#### Model-specific objectives

| Process | Objective minimized | Estimation method |
|---|---|---|
| Poisson | $-\ell(\boldsymbol\mu)$ | Analytical maximum likelihood estimate |
| Calendar Poisson | $-\ell_{\mathrm{profile}}(\boldsymbol\beta,\boldsymbol\gamma)+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2)$ | L-BFGS-B, analytical gradient |
| Hawkes | $-\ell(\theta)$ | L-BFGS-B, numerical gradient |
| Calendar Hawkes | $-\ell(\theta)+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2)$ | L-BFGS-B, numerical gradient |
| MMPP | $-\ell(\theta)-\frac{\rho_m}{S}\sum_{k,s,m} f_{\mathrm{ref},s}(m)\log f_{s,k}(m)$ | L-BFGS-B, numerical gradient |
| Calendar MMPP | $-\ell(\theta)-\frac{\rho_m}{S}\sum_{k,s,m} f_{\mathrm{ref},s}(m)\log f_{s,k}(m)+\frac{\rho}{2}(\|\boldsymbol\beta\|^2+\|\boldsymbol\gamma\|^2)$ | L-BFGS-B, numerical gradient |

Calendar Poisson profiles out baseline rates analytically. Other numerical models jointly optimize temporal parameters; MMPP also estimates subject-specific marks with a shared state effect. Its cross-entropy penalty equals a KL penalty up to a parameter-independent constant.

#### Objective evaluation and optimization

The objective evaluates parameters; the optimizer searches the feasible space. For a differentiable objective,

```math
\nabla_\theta\mathcal J(\theta)=
\left(\frac{\partial\mathcal J}{\partial\theta_1},\ldots,
\frac{\partial\mathcal J}{\partial\theta_p}\right)^\top.
```

- Interior minimum: the gradient vanishes; at active bounds it need not.
- L-BFGS-B: limited-memory quasi-Newton optimization with box constraints.
- Calendar Poisson supplies analytical gradients; Hawkes and MMPP use finite differences and multiple starts to reduce initialization sensitivity.
- Convergence does not guarantee global optimality.

#### Finite-difference gradient estimation

For $\theta\in\mathbb R^p$, let $e_i$ be the $i$-th standard basis vector and $\epsilon\gt0$ a small perturbation. Forward difference:

```math
\frac{\partial\mathcal J}{\partial\theta_i}(\theta)
\approx
\frac{\mathcal J(\theta+\epsilon e_i)-\mathcal J(\theta)}{\epsilon}.
```

Hold the other coordinates fixed, e.g., $\theta+\epsilon e_2=(\theta_1,\theta_2+\epsilon,\theta_3)^\top$. Repeat for each coordinate; adjust perturbations at bounds to remain feasible.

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

Central differences have $O(\epsilon^2)$ truncation error under sufficient smoothness and require feasible perturbations on both sides. Excessively small steps amplify cancellation and rounding error. Forward-difference error is approximately $O(\epsilon)+O(u/\epsilon)$, with machine precision $u$ and scale-dependent constants.

| Gradient method | Typical objective evaluations for $p$ coordinates | Truncation error |
|---|---:|---|
| Forward finite difference | $p+1$ including the shared unperturbed evaluation | $O(\epsilon)$ |
| Central finite difference | $2p$ for the gradient, plus an objective evaluation if separately required | $O(\epsilon^2)$ |
| Analytical gradient | No coordinate-wise finite-difference perturbations | No finite-difference truncation error |

Analytical gradients may share objective computations via `jac=True` (Calendar Poisson). They avoid finite-difference truncation, not floating-point error. Cost depends on derivative computation, line searches, bounds and initialization count.

#### Convergence criteria and computational budgets

Numerical optimization generates a sequence of parameter estimates intended to approach a constrained solution. L-BFGS-B may report convergence when the relative decrease in the objective satisfies

```math
\frac{\mathcal J(\theta^{(i)})-\mathcal J(\theta^{(i+1)})}
{\max\{ |\mathcal J(\theta^{(i)})|,|\mathcal J(\theta^{(i+1)})|,1\}}
\leq \varepsilon_f,
```

or when the infinity norm of the projected gradient satisfies

```math
\|\nabla_{\mathrm{proj}}\mathcal J(\theta^{(i)})\|_\infty\leq\varepsilon_g.
```

The projected gradient accounts for active parameter bounds. For box constraints $[l,u]$, it can be expressed as $\theta-\Pi_{[l,u]}(\theta-\nabla\mathcal J(\theta))$, where $\Pi$ denotes coordinate-wise projection onto the feasible box. It may vanish even when the ordinary gradient does not.

| Option | Interpretation |
|---|---|
| `ftol` | Relative objective reduction tolerance |
| `gtol` | Projected-gradient tolerance |
| `maxiter` | Maximum optimizer iterations |
| `maxfun` | Objective evaluation budget |
| `maxls` | Maximum line-search steps per iteration |

| Termination message | Criterion |
|---|---|
| `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` | `ftol = factr * np.finfo(float).eps` |
| `CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL` | `gtol` |

Small objective improvement does not imply a small projected gradient.

For forward finite differences with $p$ optimization coordinates, a full gradient requires approximately $p+1$ objective evaluations including the unperturbed evaluation. A dimension-dependent budget can be specified as

```math
N_{\mathrm{fun}}=\kappa_{\mathrm{budget}}N_{\mathrm{iter}}(p+1),
```

**Budget and result selection:**

- $\kappa_{\mathrm{budget}}=2$ allows extra line-search evaluations; this heuristic is neither a convergence guarantee nor a strict cap (`maxfun` may be exceeded by numerical differentiation).
- Each initialization receives its own budget. Calendar Poisson's analytical gradient avoids coordinate-wise perturbations.
- Retain the successful finite result with the lowest objective; otherwise report all termination messages.
- Exhausting the budget does not establish nonexistence of an optimum. Convergence does not establish global optimality or identifiability.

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

- Transform optimized coordinates (e.g., exponentiate log-rates) before interpretation.
- `fun` may include penalties or omit parameter-independent terms. Use comparable unpenalized likelihoods for information criteria.
- Distinguish training objectives from out-of-sample losses used for forecasting and hyperparameter selection.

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

Zero counts imply a zero analytical rate for positive exposure, not impossibility of future occurrences. Such subjects are excluded during input preparation.

### Forecasts

The independent subject processes superpose to a Poisson process with intensity $\lambda=\sum_s\mu_s$. For any forecast interval $[a,t)$,

```math
\Lambda(a,t)=\sum_s\mu_s(t-a),\qquad
N(t)-N(a)\sim\mathrm{Poisson}(\Lambda(a,t)).
```

The first-occurrence waiting time is exponential with rate $\lambda$ when $\lambda\gt 0$. Increments are independent and stationary under uninterrupted availability.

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

- Calendar effects add on the log scale and multiply intensity; no weekday–hour interaction.
- Zero means no change; $\log 2$ doubles intensity, other terms fixed.
- Two additive shifts can be absorbed into subject baselines. Positive L2 regularization selects centered effects in the unconstrained parameterization.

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

Default $\rho=1$; baseline rates are unpenalized. Assess regularization by chronological validation. Zero-count subjects are excluded.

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

L-BFGS-B uses 31 zero-initialized coefficients and an analytical gradient. Log-sum-exp stabilizes exposure normalization; zero exposure contributes zero weight. The 31 coordinates are not 31 independent unpenalized parameters.

### Forecasts

Calendar intensity is piecewise constant within calendar hours. For a partition $a=u_0\lt \cdots\lt u_J=b$ at calendar-hour boundaries (including partial hours),

```math
\Lambda(a,b)=\sum_{j=0}^{J-1}\sum_s\mu_s C(u_j)(u_{j+1}-u_j).
```

The integrated count distribution is Poisson with mean $\Lambda(a,b)$. Increments are independent but generally nonstationary. Setting all calendar coefficients to zero recovers homogeneous Poisson.

## 4. Exponential Hawkes Process

`process="hawkes"`

```math
\lambda_s(t\mid\mathcal H_t)=\mu_s+\alpha_s R_s(t),\qquad
R_s(t)=\sum_{i:s_i=s,\,t_i\lt t}e^{-\kappa(t-t_i)}.
```

The decay rate $\kappa$ is named `_beta` in the implementation. This notation distinguishes decay from the calendar coefficients.

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific exogenous baseline |
| $\alpha_s$ | occurrences/hour | Subject-specific excitation jump per occurrence |
| $\kappa$ (code: `beta`) | 1/hour | Shared exponential excitation decay rate |
| $\eta_s=\alpha_s/\kappa$ | dimensionless | Subject-specific branching ratio |

Baselines, amplitudes, branching ratios and histories are subject-specific; decay $\kappa$ is shared. No cross-subject or mark-dependent excitation.

### Kernel, branching and stability

```math
\phi_s(u)=\alpha_s e^{-\kappa u}\mathbf1_{\{u\gt 0\}},\qquad
\eta_s=\int_0^\infty\phi_s(u)\,du=\frac{\alpha_s}{\kappa}.
```

Baseline events are immigrants; excited events are offspring that may generate further offspring. Under continuous presence, with $0\leq\eta_s\lt1$ and $\kappa\gt0$:

| Quantity | Value |
|---|---|
| Expected cluster size (including immigrant) | $1/(1-\eta_s)$ |
| Expected descendants | $\eta_s/(1-\eta_s)$ |
| Shared kernel half-life | $\log 2/\kappa$ |

The stationary mean intensity with constant baseline is

```math
\overline\lambda_s=\frac{\mu_s}{1-\eta_s}.
```

The branching ratio is a model-implied offspring expectation, not a causal attribution established by observational data.

### Historical excitation and tied timestamps

For distinct timestamps $v_1\lt\cdots\lt v_J$ within a subject and their multiplicities $c_j$,

```math
R_s(v_1)=0,\qquad R_s(v_j)=e^{-\kappa(v_j-v_{j-1})}[R_s(v_{j-1})+c_{j-1}].
```

All tied events share the pre-event intensity and produce a combined jump $c_j\alpha_s$. No artificial ordering is introduced. This approximates a simple-process likelihood, not an exact batch or interval-censored likelihood. Simulation retains distinct continuous event times; batch or rounded-time models require separate specifications.

For each presence interval $[l,u)$, define $L_i=\max(l-t_i,0)$ and $U_i=\max(u-t_i,0)$. The integrated historical excitation (before multiplication by $\alpha_s$) is

```math
I_s(\kappa)=\sum_{[l,u)\in\mathcal P_s}\sum_{i:s_i=s}
\frac{e^{-\kappa L_i}-e^{-\kappa U_i}}{\kappa}.
```

Excitation continues to decay during non-presence, while the observable intensity is zero. The negative temporal log-likelihood is

```math
-\ell=\sum_s\left[\mu_sT_s+\alpha_s I_s(\kappa)
-\sum_{i:s_i=s}\log(\mu_s+\alpha_s R_s(t_i))\right].
```

### Numerical estimation

For subjects with events, let $\widetilde\mu_s=n_s/T_s$. Optimize log-baseline multipliers $\xi_s$, subject-specific branching ratios $\eta_s$, and shared log-decay $z$:

```math
\mu_s=\widetilde\mu_s e^{\xi_s},\qquad
\kappa=e^z,\qquad\alpha_s=\eta_s\kappa.
```

Optimize $(\boldsymbol\xi,\boldsymbol\eta,z)$: $2S+1$ coordinates. L-BFGS-B uses numerical gradients and retains the best successful finite result.

| Parameter | Initialization | Bounds |
|---|---|---|
| $\xi_s$ | 0 | $[-30,0]$ |
| $\eta_s$ | 0.2 | $[0,1-10^{-6}]$ |
| $\kappa$ (via $z$) | 1/168, 1/24, 1 per hour | $[1/8760,3600]$ per hour |

Bounds are numerical choices; inspect boundary estimates. The shared decay is unidentified if all branching ratios vanish, not merely one. No excitation penalty is applied.

## 5. Calendar Hawkes Process

`process="calendar_hawkes"`

```math
\lambda_s(t\mid\mathcal H_t)=\mu_s e^{\beta_{d(t)}+\gamma_{h(t)}}+\alpha_s R_s(t).
```

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific exogenous baseline |
| $\beta_d,\gamma_h$ | dimensionless | Shared weekday and hour log-intensity effects |
| $\alpha_s$ | occurrences/hour | Subject-specific excitation jump |
| $\kappa$ | 1/hour | Shared decay rate |
| $\eta_s=\alpha_s/\kappa$ | dimensionless | Subject-specific branching ratio |
| $\rho$ | dimensionless | Calendar L2 penalty strength |

Calendar effects modify the immigrant baseline only, not the offspring kernel. The process combines deterministic temporal variation and history-dependent clustering.

### Joint estimation

Unlike Calendar Poisson, the baseline and excitation appear additively inside the logarithm, preventing the same profiling approach. Minimize jointly:

```math
\mathcal L=\sum_s\left[
\mu_s\sum_{d,h}T_{s,d,h}e^{\beta_d+\gamma_h}
+\alpha_s I_s(\kappa)
-\sum_{i:s_i=s}\log\left(\mu_s e^{\beta_{d(t_i)}+\gamma_{h(t_i)}}+\alpha_s R_s(t_i)\right)
\right]+\frac{\rho}{2}(\|\boldsymbol\beta\|_2^2+\|\boldsymbol\gamma\|_2^2).
```

Optimize $(\boldsymbol\xi,\boldsymbol\beta,\boldsymbol\gamma,\boldsymbol\eta,z)$: $2S+32$ coordinates. Use Hawkes excitation bounds, starts and numerical gradients. Baseline log-multipliers use $[-30,30]$ (calendar-weighted exposure differs); calendar coefficients use $[-10,10]$, with default penalty 1. Ties and historical presence follow Hawkes.

## 6. Markov-Modulated Poisson Process

`process="mmpp"`

The model uses a two-state continuous-time Markov chain shared across all subjects.

### Latent intensity regimes

All subjects share an unobserved CTMC $Z(t)\in\{0,1\}$. Given its trajectory, subject processes are independent Poisson processes with intensities:

```math
\lambda_s(t\mid Z(t)=k)=\mu_s c_k,
\qquad c_0=1,\quad c_1=e^\delta\geq1.
```

Low-state baselines $\mu_s$ are subject-specific; the high-state multiplier $c_1$ is shared. States are ordered by intensity, not severity. At $\delta=0$, intensities coincide, but marks may still distinguish states. No calendar effects or event-triggered excitation.

| Parameter | Unit | Interpretation |
|---|---|---|
| $\mu_s$ | occurrences/hour | Subject-specific low-state intensity |
| $\delta$ | dimensionless | Log high-to-low intensity ratio |
| $c_1=e^\delta$ | dimensionless | Common high-state multiplier |
| $q_{01}$ | 1/hour | Transition rate from low to high state |
| $q_{10}$ | 1/hour | Transition rate from high to low state |
| $a_{s,m}$ | dimensionless | Subject-specific baseline severity logit |
| $b_m$ | dimensionless | Shared high-state severity log-odds effect |
| $f_{s,k}(m)$ | probability | Subject- and state-conditional mark distribution |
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

A shared latent path induces marginal count dependence despite conditional independence. A single-environment fit describes a common statistical regime, not an observed organizational condition or causal mechanism.

### Subject- and state-dependent severity and marked intensity

For score categories $m\in\mathcal M$, define the subject- and state-conditional mark distribution

```math
f_{s,k}(m)=P(M_i=m\mid s_i=s,Z(t_i)=k),\qquad \sum_m f_{s,k}(m)=1.
```

The model uses a softmax parameterization with subject-specific baseline logits $a_{s,m}$ and a shared latent-state effect $b_m$:

```math
f_{s,k}(m)=\mathrm{softmax}_m(\mathbf a_s+k\mathbf b)
=\frac{\exp(a_{s,m}+kb_m)}{\sum_{m'\in\mathcal M}\exp(a_{s,m'}+kb_{m'})}.
```

Fix $a_{s,m_0}=b_{m_0}=0$ for reference category $m_0$ (`inf`), for every subject. This removes softmax shift invariance, leaving $(S+1)(K-1)$ free coordinates. Relative to the reference:

```math
\log\frac{f_{s,k}(m)}{f_{s,k}(m_0)}=a_{s,m}+kb_m,
\qquad
\frac{f_{s,1}(m)/f_{s,1}(m_0)}{f_{s,0}(m)/f_{s,0}(m_0)}=e^{b_m}.
```

- The shared effect changes log odds, not absolute probabilities; subjects retain distinct severity distributions.
- Positive $b_m$ increases odds relative to the reference in state 1, but normalization may still reduce the absolute probability.
- Individual state effects would require $2S(K-1)$ parameters; sharing the effect is more parsimonious while retaining one latent chain.

The marked observable intensity is

```math
\lambda_s^*(t,m\mid Z(t)=k)=P_s(t)\mu_s c_k f_{s,k}(m).
```

Marks inform state inference conditional on subject; they do not trigger transitions or change transition rates. High intensity does not imply high severity. Scores (including `inf`) are categorical; ordered tilts diversify starts without constraining the fitted trend.

### Historical observation schedule and survival propagation

Partition at presence boundaries and distinct event timestamps, including both observation endpoints. Let $v_j$ be a boundary, $\Delta_j=v_j-v_{j-1}$ and $P_{s,j}$ the preceding interval’s presence. Aggregate state intensity:

```math
r_{j,k}=\sum_s P_{s,j}\mu_s c_k,\qquad D_j=\mathrm{diag}(r_{j,0},r_{j,1}).
```

The matrix

```math
B_j=e^{(Q-D_j)\Delta_j}
```

propagates state probability conditional on no observed events (joint survival mass). Row sums are no-event probabilities, not ordinary transition probabilities. With all subjects non-present, $D_j=0$ and $B_j=e^{Q\Delta_j}$: state evolution continues.

Let $n_{j,s,m}$ count occurrences of subject $s$ with severity $m$ at boundary $v_j$, and let $n_{j,s}=\sum_m n_{j,s,m}$. The state-specific event factor is

```math
w_{j,k}=\prod_s(\mu_sc_k)^{n_{j,s}}\prod_s\prod_m f_{s,k}(m)^{n_{j,s,m}},\qquad W_j=\mathrm{diag}(w_{j,0},w_{j,1}).
```

The log emission factor is

```math
\log w_{j,k}=\sum_s n_{j,s}\log(\mu_s c_k)+\sum_{s,m}n_{j,s,m}\log f_{s,k}(m).
```

| Array | Dimensions |
|---|---|
| `history.mark_counts` | `boundary × subject × ka_score` |
| `log_marks` | `state × subject × ka_score` |

`np.einsum("tsm,ksm->tk", history.mark_counts, log_marks)` preserves subject–severity pairings, including ties; separate marginal counts would lose them.

Input validation guarantees event-time presence. Without events, $W_j=I$. Ties retain all subject–mark pairs with one common state and no artificial ordering or transition. This is a grouped-timestamp approximation, not an exact batch likelihood.

### Filtering and likelihood

Initialize at the first boundary with $p_{\mathrm{initial}}=\boldsymbol\pi$. The initial interval has zero duration but includes any initial event factor. Marginalize states over $J$ ordered factors:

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

The normalized vector $p_j$ gives the filtered state probabilities using information available through $v_j$. The joint marked log-likelihood is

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

**Numerical stability:**

- Include the final no-event interval through the cutoff.
- Extract the dominant eigenvalue of $Q-D_j$ from two-state exponentials; scale emissions in log space and restore all log scaling factors.
- Diagnostics: normalize forward probabilities at each boundary.
- Objective only: use scaled, order-preserving pairwise matrix products and accumulate log scales.

Both methods compute the same likelihood; scaling limits underflow over long histories and gaps.

Set log mark probabilities to zero (emission factors one) and repeat filtering for temporal likelihood. This marginalizes marks at joint estimates; it is not a separately maximized temporal likelihood.

Retain filtered state probabilities, including the cutoff distribution. Smoothing uses later observations to infer earlier states; neither smoothing nor Viterbi paths are implemented.

### Parameter estimation and mark regularization

With historical counts $n_s$ and exposure $T_s$, use $\widetilde\mu_s=n_s/T_s$ as a reference scale. Optimize log-baseline multipliers $\xi_s$, log contrast $\delta$, and log transition rates $u_{01},u_{10}$:

```math
\mu_s=\widetilde\mu_s e^{\xi_s},\qquad c_1=e^\delta,\qquad q_{01}=e^{u_{01}},\quad q_{10}=e^{u_{10}}.
```

Optimize $S(K-1)$ baseline logits and $K-1$ shared-effect logits. `scipy.special.log_softmax` along the severity axis avoids unstable explicit exponentiation and logarithms.

Let $n_{s,m}=\sum_j n_{j,s,m}$ be the historical mark count for subject $s$ and severity $m$. The subject-specific smoothed empirical reference is

```math
f_{\mathrm{ref},s}(m)=\frac{n_{s,m}+0.5}{n_s+0.5K}.
```

The optimized objective is

```math
\mathcal J=-\ell(\theta)-\frac{\rho_m}{S}\sum_{k=0}^{1}\sum_s\sum_m f_{\mathrm{ref},s}(m)\log f_{s,k}(m).
```

The penalty equals $(\rho_m/S)\sum_{k,s}D_{\mathrm{KL}}(f_{\mathrm{ref},s}\|f_{s,k})$ up to a constant. It shrinks both states toward their subject's reference.

- Average across subjects to control overall penalty scale, not to guarantee equal effective shrinkage across sample sizes.
- Default $\rho_m=10$ is empirical; construct references from training data only.
- Transition rates and intensity contrast are bounded, not penalized.

Initialize baseline logits at smoothed reference log odds, minus $dv_m$; initialize shared effects at $2dv_m$. Here $v_m$ is a linear tilt across ordered categories, centered at `inf`, and $d$ is its initial direction. The two states start on opposite sides of the reference; these are not fitted constraints.

L-BFGS-B optimizes $S+3+(S+1)(K-1)$ coordinates with numerical gradients and three starts varying contrast, holding times and mark tilt. Retain the best converged finite solution.

| Parameter | Bounds |
|---|---|
| $\xi_s$ | $[-30,20]$ |
| $\delta$ | $[0,\log1000]$ |
| $q_{01},q_{10}$ | $[1/8760,1]$ per hour |
| Free severity logits | $[-20,20]$ |

These numerical choices limit holding times to one hour–one year. Inspect active bounds and weakly distinguished regimes.

### Forecast state distribution and expected intensity

Let $t_0$ be the historical cutoff and $p_0$ its filtered state distribution. A forecast starting at $a\geq t_0$ has state distribution

```math
p_a=p_0e^{Q(a-t_0)}.
```

Propagate by the ordinary Markov transition matrix: gap events are unknown, not assumed absent. The exogenous state evolves without simulating gap occurrences. Forecasts assume continuous presence and reject starts before the cutoff.

The expected subject-specific intensity is

```math
\mathbb E[\lambda_s(a+u)\mid\mathcal H_{t_0}]
=\mu_s\left(p_0(a+u)+c_1p_1(a+u)\right),\qquad p(a+u)=p_ae^{Qu},
```

where $p_k(a+u)$ denotes the probability of state $k$ (not the historical cutoff vector). The expected intensity varies continuously as the state probabilities relax toward stationarity. Individual simulated trajectories have abrupt latent-state transitions.

### Count distributions

Write $r_k=\sum_s\mu_sc_k$ for aggregate state intensities during the forecast. Conditional on the state path,

```math
N(b)-N(a)\mid Z\sim\mathrm{Poisson}\left(\int_a^b r_{Z(t)}\,dt\right).
```

Marginally, the count law is a mixed Poisson distribution. A matrix probability-generating function is available:

```math
\mathbb E[z^{N(b)-N(a)}\mid\mathcal H_{t_0}]=p_a e^{[Q+(z-1)D](b-a)}\mathbf1,
\qquad D=\mathrm{diag}(r_0,r_1).
```

Estimate count PMFs by Monte Carlo rather than extracting generating-function coefficients. Draw the initial state from $p_a$, alternate exponential holding times, and carry state and remaining holding time across hourly boundaries. For high-state residence $H_j$ during interval $\Delta_j$, sample

```math
K_j\mid H_j\sim\mathrm{Poisson}(r_0\Delta_j+(r_1-r_0)H_j).
```

Counts are conditionally independent given the latent path, but generally dependent marginally. Total and hourly PMFs share 10,000 default paths, seed 7 and common support. For integrated intensity $\Lambda$, $\mathbb E[K]=\mathbb E[\Lambda]$ and $\mathrm{Var}(K)=\mathbb E[\Lambda]+\mathrm{Var}(\Lambda)$; the latter term is extra-Poisson variance.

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
P(S=s,M=m\mid N(b)-N(a)\gt 0)
=\frac{\sum_k w_k(b-a)\frac{\mu_sc_k}{r_k}f_{s,k}(m)}{\sum_k w_k(b-a)}.
```

Shared intensity multipliers make $\mu_sc_k/r_k$ state-invariant. Severity depends on subject and the arrival-weighted first-event state mixture, not merely the state probabilities at the origin. Conditional marks are undefined if event probability is zero.

### Model limitations and diagnostics

A common latent regime covers all supplied subjects and environments; it does not establish environmental causation. Subject-specific baseline marks account for systematic severity differences. Individual state effects or intensity contrasts are alternative specifications requiring sufficient data and regularization.

**Diagnostics:** inspect state intensities, transitions, stationary and filtered probabilities, holding times, subject/state marks, unpenalized marked likelihood and optimizer diagnostics.

- Equal intensities and equal marks across states for every subject: Poisson timing; transition rates unidentified.
- Equal intensities but distinct marks: Poisson timing with possible mark dependence.
- Weak identification or boundary estimates: sensitivity analysis, matched likelihoods and chronological validation.

The marked MMPP likelihood is a standard hidden continuous-time Markov model construction. The shared multiplier, presence gating, tied-timestamp approximation and empirical mark penalty are the particular specification adopted here.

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
| $a_{s,m},b_m$ | dimensionless | Subject-specific baseline logits and shared state effect |
| $f_{s,k}(m)$ | probability | Subject- and state-conditional mark distribution |
| $\rho,\rho_m$ | dimensionless | Calendar and mark regularization strengths |

The calendar factor is shared across subjects and states. The transition generator $Q$ is time-homogeneous; calendar effects do not directly alter state transitions. The same latent chain is shared across all subjects in a fit. There is no event-triggered excitation.

### Historical likelihood and calendar boundaries

Partition history at all occurrence timestamps, presence boundaries, and wall-clock hour boundaries. Within each interval $[v_{j-1},v_j)$ the calendar factor $C_j=C(v_{j-1})$ and presence indicators are constant. Define

```math
r_{j,k}=C_j\sum_s P_{s,j}\mu_sc_k,\qquad D_j=\mathrm{diag}(r_{j,0},r_{j,1}),\qquad
B_j=e^{(Q-D_j)\Delta_j}.
```

At the right endpoint $v_j$, the event factor uses the calendar value at the event timestamp, not the calendar factor of the preceding interval:

```math
w_{j,k}=\prod_s[\mu_s C(v_j)c_k]^{n_{j,s}}\prod_s\prod_m f_{s,k}(m)^{n_{j,s,m}},\qquad W_j=\mathrm{diag}(w_{j,0},w_{j,1}).
```

The forward recursion and normalized likelihood are identical to those of MMPP with these piecewise matrices:

```math
\widetilde p_j=p_{j-1}B_jW_j,\quad z_j=\widetilde p_j\mathbf1,\quad
p_j=\widetilde p_j/z_j,\quad \ell=\sum_j\log z_j.
```

Initialize the state distribution at the first observation boundary to the stationary distribution. In intervals where all subjects are non-present, $D_j=0$; state evolution continues. Tied event times retain their multiplicities and joint subject–severity counts under the same grouped-timestamp approximation as MMPP.

#### Weekly survival-product compression

The expanded hourly representation defines the likelihood, but estimation need not materialize every hour. For each distinct presence pattern $P$, construct the 168 hourly survival matrices

```math
B_{P,h}=\exp\left(Q-\mathrm{diag}(r_{P,h,0},r_{P,h,1})\right),\qquad r_{P,h,k}=C_h\sum_s P_s\mu_s c_k,
```

**Weekly compression algorithm:**

1. Index the 168 weekly hour slots by $h$; each survival matrix uses $C_h$ and a one-hour interval.
2. Cache chronological products in a 256-leaf segment tree, padding with identities.
3. Split fixed-presence event-free spans into partial hours, within-week ranges and aligned whole weeks.
4. Reuse ordered range products; exponentiate repeated weeks by squaring.
5. Rescale products and retain log normalizations. With no subjects present, propagate directly by $e^{Q\Delta}$.

Attach emissions only at original event/presence boundaries, using actual calendar slots and joint subject–severity counts. Compression is exact up to rounding: no event aggregation or matrix commutativity assumption. Expand hourly history once after fitting for state diagnostics.

### Joint parameter estimation

Jointly estimate subject baselines, 31 calendar coefficients, state contrast, two transitions, baseline severity logits and shared state effects. Two calendar shifts are redundant in the unpenalized likelihood; distinguish optimization dimensions from nominal counts.

#### Parameter vector and dimensionality

Calendar MMPP appends the 31 calendar coefficients to the homogeneous MMPP parameter vector:

```math
\theta_{\mathrm{MMPP}}=(\boldsymbol\xi,\delta,u_{01},u_{10},\mathbf a_1,\ldots,\mathbf a_S,\mathbf b),\qquad
\theta_{\mathrm{Calendar\ MMPP}}=(\theta_{\mathrm{MMPP}},\boldsymbol\beta,\boldsymbol\gamma).
```

Each $\mathbf a_s$ and $\mathbf b$ has $K-1$ free logits. Contrast, generator, stationarity, normalized mark and state probabilities, and holding times are derived, not extra coordinates.

| Parameter group | MMPP | Calendar MMPP | MMPP ($S=5,K=11$) | Calendar MMPP ($S=5,K=11$) |
|---|---:|---:|---:|---:|
| Subject baseline intensities | $S$ | $S$ | 5 | 5 |
| Weekday effects | 0 | 7 | 0 | 7 |
| Hourly effects | 0 | 24 | 0 | 24 |
| State intensity contrast | 1 | 1 | 1 | 1 |
| Transition rates | 2 | 2 | 2 | 2 |
| Baseline severity logits | $S(K-1)$ | $S(K-1)$ | 50 | 50 |
| Shared state severity effect | $K-1$ | $K-1$ | 10 | 10 |
| **Optimization dimensions** | **$S+3+(S+1)(K-1)$** | **$S+34+(S+1)(K-1)$** | **68** | **99** |
| Nominal joint parameters | $S+3+(S+1)(K-1)$ | $S+32+(S+1)(K-1)$ | 68 | 97 |

Positive L2 regularization resolves calendar shift redundancies subject to bounds. Nominal counts are not effective degrees of freedom. Penalty strengths, simulation count and seed are fixed settings.

With five subjects and eleven categories, finite differences require roughly 69 evaluations per MMPP gradient and 100 per Calendar MMPP gradient, including the unperturbed value. Weekly compression avoids repeated hourly expansion.

#### Penalized objective

The objective is

```math
\mathcal J(\theta)=-\ell(\theta)
+\frac{\rho}{2}\left(\|\boldsymbol\beta\|^2+\|\boldsymbol\gamma\|^2\right)
-\frac{\rho_m}{S}\sum_{k,s,m} f_{\mathrm{ref},s}(m)\log f_{s,k}(m).
```

Defaults: $\rho=1$, $\rho_m=10$; the mark penalty is KL-equivalent up to a constant. Use MMPP subject-specific references, shared state effect, multi-start bounded L-BFGS-B and numerical gradients. Defaults are not calibrated; inspect convergence, penalty sensitivity and bounds.

#### Computational cost and gradient evaluation

The likelihood for Calendar MMPP is the same chronological product introduced in Section 6, now with calendar-dependent $D_j$ and $W_j$:

```math
\ell(\theta)=\log\left(\boldsymbol\pi(\theta)\prod_{j=1}^{J}e^{(Q(\theta)-D_j(\theta))\Delta_j}W_j(\theta)\,\mathbf1\right).
```

**Cost per objective evaluation:**

- Compute survival and emission factors and their chronological product.
- Use vectorized closed-form two-state exponentials and scaled pairwise products; expanded history requires $O(J)$ matrix operations at fixed state count (reduction depth $O(\log J)$).
- Calendar MMPP reuses weekly products. Cost depends on distinct presence patterns, partial intervals and ordered range/week factors, rather than every expanded hour.
- Forward differences multiply objective work by approximately $p+1$; the calendar model adds 31 optimization coordinates and calendar survival factors.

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

An analytical-gradient strategy can reuse forward/backward products, differentiate two-state survival and emission formulas, include parameter transformations and penalties, and preserve scaling. Current optimization uses finite differences. Validate analytical gradients against feasible interior finite differences before use.

### Forecasting

The distribution at the forecast start $a$ is $p_a=p_{t_0}e^{Q(a-t_0)}$. With no future observations, the unconditional state probabilities are $p(t)=p_ae^{Q(t-a)}$. Thus expected intensity is

```math
\mathbb E[\lambda_s(t)\mid\mathcal H_{t_0}]=\mu_s C(t)[p_0(t)+c_1p_1(t)].
```

This differs from an individual simulated trajectory $\mu_s C(t)c_{Z(t)}$. A scenario plot may display the latter with the low-state calendar baseline and shaded high-state intervals; it is not a substitute for expected forecast intensity.

For count forecasts, let $H_j$ be the residence time in the high state during forecast interval $j$ of duration $\Delta_j$. Conditional on the simulated state path,

```math
K_j\mid H_j\sim\mathrm{Poisson}\left(C_j\sum_s\mu_s[\Delta_j+(c_1-1)H_j]\right).
```

State and remaining holding time are carried across calendar boundaries. The implementation uses the same Monte Carlo count support and simulation defaults as MMPP.

For next-event forecasts, use the time-ordered matrix product of killed transition matrices. For a forecast ending at boundary $u_n$ with $u_0=a$,

```math
S(u_n)=p_a\left[\prod_{j=1}^{n}e^{(Q-D_j)\Delta_j}\right]\mathbf1,\qquad F(u_n)=1-S(u_n).
```

Here $D_j=\mathrm{diag}(C_j\sum_s\mu_sc_k)$ assumes continuous future availability. Matrix products must retain chronological order: matrices for different calendar factors need not commute.

Define $v_{j-1}=p_a\prod_{i\lt j}B_i$, the unnormalized surviving state distribution at the beginning of interval $j$. The unconditional next-event state masses are

```math
\mathbf w=\sum_j v_{j-1}\int_0^{\Delta_j}e^{(Q-D_j)t}D_j\,dt.
```

Compute each integral via the augmented matrix exponential described for MMPP. Their total mass is $1-S(b)$. Because the calendar and state multipliers are shared across subjects, the joint conditional mark forecast is

```math
P(S=s,M=m\mid N(b)-N(a)\gt 0)=\frac{\mu_s}{\sum_r\mu_r}\frac{\sum_k w_k f_{s,k}(m)}{\sum_kw_k}.
```

### Model relationships and limitations

- Zero calendar coefficients recover MMPP.
- $c_1=1$ recovers Calendar Poisson timing; distinct state-dependent marks may retain dependence.
- Coincident state intensities and marks leave transitions unidentified.
- Sparse histories may confound calendar and latent effects. Calendar-dependent transitions and state-specific calendar effects are alternative specifications.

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

Hawkes counts are generally not Poisson: future events generate offspring and dependent increments. Simulate immigrants and descendants at continuous times. Calendar Hawkes immigrants have Poisson counts with integrated baseline means and conditionally uniform times within constant-baseline intervals. For a subject-$s$ event at $v$, its offspring count over the remaining horizon $H-v$ is Poisson with mean

```math
\eta_s(1-e^{-\kappa(H-v)}).
```

Conditional offspring delays are truncated exponential. At cutoff $t_0$, residual excitation is

```math
q_s(t_0)=\alpha_s\sum_{i:s_i=s}e^{-\kappa(t_0-t_i)}.
```

Residual excitation generates first-generation descendants with mean $q_s(t_0)(1-e^{-\kappa(H-t_0)})/\kappa$. Simulate all further descendants recursively. For $a\gt t_0$, include gap events in excitation at $a$, but not forecast counts. Reject $a\lt t_0$ to avoid leakage.

With $M$ independent simulations and total counts $K_j$,

```math
\widehat p(k)=\frac1M\sum_{j=1}^M\mathbf1_{\{K_j=k\}}.
```

Hourly and total PMFs share paths and count support (10,000 simulations, seed 7, also used by MMPP). Zero sampled probability is not impossibility; rare events may need more paths. Monte Carlo error is approximately $\sqrt{p(1-p)/M}$, excluding parameter uncertainty. Path and count-quantile diagnostics are not forecast outputs.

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

Numerical quadrature integrates each constant-baseline interval; survival weights carry across intervals without renormalization. The sum $\sum_s w_s$ equals $F(b)$, up to numerical error. The conditional subject probability is $w_s/F(b)$ when $F(b)\gt 0$.

### Expected Hawkes intensity

Let $Q_s(u)=\mathbb E[q_s(t_0+u)\mid\mathcal H_{t_0}]$, with $q_s$ the excitation component. Then

```math
\frac{dQ_s}{du}=-(\kappa-\alpha_s)Q_s+\alpha_s b_s(t_0+u).
```

For constant baseline on an interval of length $\Delta$, define $\delta_s=\kappa-\alpha_s\gt 0$. The exact update is

```math
Q_s(u+\Delta)=Q_s(u)e^{-\delta_s\Delta}
+\frac{\alpha_s b_s(t_0+u)}{\delta_s}(1-e^{-\delta_s\Delta}).
```

Expected excitation relaxes at $\delta_s=\kappa(1-\eta_s)$, with half-life $\log 2/\delta_s$, distinct from shared kernel half-life $\log 2/\kappa$. Forecast intensity is $b_s(t)+Q_s(t-t_0)$. For homogeneous Hawkes:

```math
\mathbb E[\lambda_s(t_0+u)\mid\mathcal H_{t_0}]
=\frac{\mu_s}{1-\eta_s}+\left(\lambda_s(t_0^+)-\frac{\mu_s}{1-\eta_s}\right)e^{-\delta_s u}.
```

Calendar Hawkes recursively crosses calendar boundaries: expected intensity varies continuously within intervals and jumps at baseline changes. Hourly samples omit within-hour variation; step plots are exact only for deterministic piecewise-constant Calendar Poisson intensity.

### Independent marks and next-occurrence distribution

Let $n_{s,m}$ be historical occurrence counts by subject and severity. The empirical conditional mark probabilities are

```math
f_s(m)=\frac{n_{s,m}}{n_s},\qquad n_s\gt 0.
```

Poisson and Hawkes timing is mark-independent. MMPP marks instead inform latent-state inference without changing transition rates (Section 6). Treat scores as ordinal categories, including `inf`, not numerical infinity. Conditional on a forecast occurrence:

```math
P(S=s,M=m\mid N(b)-N(a)\gt 0)=\frac{w_s}{\sum_r w_r}f_s(m).
```

For both Poisson models with shared calendar effects and continuous future availability, $w_s/\sum_r w_r=\mu_s/\sum_r\mu_r$. For Hawkes, use the first-event subject masses above. If the event probability is zero, the conditional mark distribution is undefined. Subjects without historical events are excluded from the fitted population.

## 9. Excitation Scope and Alternative Specifications

The implemented Hawkes models use a diagonal excitation matrix with subject-specific amplitudes and a common decay rate: $G_{ss}=\eta_s$ and $G_{sr}=0$ for $s\ne r$. The spectral radius is $\max_s\eta_s\lt1$. Shared parameters and shared histories are distinct assumptions. A general multivariate Hawkes intensity is

```math
\lambda_s(t)=b_s(t)+\sum_r\sum_{i:s_i=r,t_i\lt t}\alpha_{sr}e^{-\kappa_{sr}(t-t_i)}.
```

The integrated kernel matrix is $G_{sr}=\alpha_{sr}/\kappa_{sr}$. For the standard nonnegative linear model with constant baseline and continuous availability, stationarity requires the spectral radius $\varrho(G)\lt 1$.

| Candidate | Excitation structure | Status |
|---|---|---|
| Pooled self-excitation | $\alpha_{sr}=\alpha\mathbf1_{s=r}$; shared decay | Restricted specification |
| Individual self-excitation | $\alpha_{sr}=\alpha_s\mathbf1_{s=r}$; shared decay | Implemented |
| Individual excitation and decay | $\alpha_s,\kappa_s$ | Alternative specification |
| Structured environment-wide excitation | Distinct pooled self- and cross-amplitudes; common decay | Proposed |
| Full multivariate Hawkes | Individual directed interaction kernels | Proposed |

For a single environment with $S$ subjects, a parsimonious extension uses

```math
\alpha_{sr}=\begin{cases}\alpha_{\rm self},&s=r,\\\alpha_{\rm cross},&s\ne r.\end{cases}
```

With common decay, stability requires $(\alpha_{\rm self}+(S-1)\alpha_{\rm cross})/\kappa\lt1$. A full matrix has $S^2$ amplitudes and potentially $S^2$ decays: structured kernels, regularization or partial pooling can address sparsity. Cross-excitation is predictive association, not causation; calendars and latent states may also induce clustering. Fit separate environments for environment-specific pooled parameters.

## 10. Model Relationships and Validation

| Process | Calendar variation | History dependence | Count law |
|---|---|---|---|
| Poisson | No | No | Poisson |
| Calendar Poisson | Yes | No | Poisson with integrated intensity |
| Hawkes | No | Yes | Simulated count distribution |
| Calendar Hawkes | Yes | Yes | Simulated count distribution |
| MMPP | No | Shared latent-state dependence | Mixed Poisson conditional on random integrated intensity |
| Calendar MMPP | Yes | Shared latent-state dependence | Mixed Poisson conditional on random integrated intensity |

**Model relationships:**

- Zero excitation: corresponding Poisson model; zero calendar coefficients: non-calendar model.
- Coincident state intensities: Poisson timing. If marks also coincide for every subject, transitions are unidentified.
- Nesting does not justify naive likelihood-ratio tests: zero excitation is a boundary, with shared decay unidentified.

**Comparison requirements:**

- Compare like-for-like marked or temporal likelihoods on identical observations; distinguish penalties, unpenalized likelihood and nominal parameter counts.
- Use chronological validation with matched exposure and information: predictive likelihood, binary calibration, count and mark scores.
- Inspect convergence, parameter boundaries, regularization sensitivity and simulation error.
- Keep observation scheme, tied-event approximation and presence assumptions consistent.

### References

- Bacry, E., Bompaire, M., Gaïffas, S., & Muzy, J.-F. (2020). [Sparse and low-rank multivariate Hawkes processes](https://www.jmlr.org/papers/v21/15-114.html). *Journal of Machine Learning Research*, 21(50), 1–32.
- Bacry, E., & Muzy, J.-F. (2014). [Hawkes model for price and trades high-frequency dynamics](https://doi.org/10.1080/14697688.2014.897000). *Quantitative Finance*.
- [A parameter estimation method for multivariate binned Hawkes processes](https://doi.org/10.1007/s11222-022-10121-2). *Statistics and Computing* (2022). Relevant to future grouped-observation extensions, not the likelihood implemented here.