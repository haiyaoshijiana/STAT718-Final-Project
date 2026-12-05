# Logistic Regression: Switching from SGD to SVRG

## 1. Research Question

### 1.1 Objective

This experiment investigates whether an online estimate of the gradient noise-to-signal ratio (NSR) can identify a switch from mini-batch SGD to SVRG that reduces the total gradient cost of reaching a target accuracy. The comparison includes pure SGD, pure SVRG, Tuned Fixed, Grid Oracle, and Corrected NSR for L2-regularized logistic regression, across different sample sizes, dimensions, and signal strengths.

> This report describes the Logistic regression experiment implemented in [`logistic_regression.py`](logistic_regression.py), including its methods, settings, results, and conclusions. Running the script saves CSV tables to `results/logistic/tables/`, PNG figures to `results/logistic/figures/`, and an output manifest to `results/logistic/run_summary.json`. See [README](README.md) for setup and execution instructions.

### 1.2 Logistic Objective and Gradients

For $`n`$ observations and $`d`$ features, the L2-regularized logistic objective and component gradient are

```math
f(w)=\frac{1}{n}\sum_{i=1}^{n}\log(1+\exp(-y_i x_i^\top w))+\frac{\lambda}{2}\|w\|^2,
\qquad
g_i(w)=-\frac{y_i x_i}{1+\exp(y_i x_i^\top w)}+\lambda w.
```

Here $`X\in\mathbb{R}^{n\times d}`$ is the feature matrix with rows $`x_i^\top`$, $`y_i\in\{-1,1\}`$ is the binary label, $`w\in\mathbb{R}^d`$ is the coefficient vector, and $`\lambda>0`$ controls regularization. The simulated intercept is zero, and no separate intercept is fitted.

The full gradient and mini-batch gradient are

```math
g(w)=\nabla f(w)=\frac{1}{n}\sum_{i=1}^{n}g_i(w),
\qquad
g_B(w)=\frac{1}{b}\sum_{j=1}^{b}g_{i_j}(w).
```

The batch $`B=(i_1,\ldots,i_b)`$ is sampled uniformly with replacement, so $`\mathbb{E}[g_B(w)\mid w]=g(w)`$ for a fresh batch. The regularized objective is $`\lambda`$-strongly convex and has a unique minimizer $`w^*=\arg\min_w f(w)`$.

### 1.3 Numerical Reference Solution

Since regularized logistic regression generally has no closed-form solution, L-BFGS-B (Byrd et al., 1995) computes a high-accuracy reference solution $`w_{\mathrm{ref}}`$. The objective gap is defined as

```math
\operatorname{gap}(w)=f(w)-f_{\mathrm{ref}},
\qquad f_{\mathrm{ref}}=f(w_{\mathrm{ref}}).
```

By $`\lambda`$-strong convexity,

```math
0\leq f(w_{\mathrm{ref}})-f(w^*)
\leq \frac{\|\nabla f(w_{\mathrm{ref}})\|^2}{2\lambda}.
```

The experiment requires this upper bound to be less than $`10^{-8}\epsilon`$, where $`\epsilon=10^{-4}`$ is the target accuracy. Thus the reference gap approximates the true optimality gap to within $`10^{-12}`$ in objective value.

The reference solution is used for calibration, convergence evaluation, and target attainment, not for gradient updates or the NSR trigger. Reference-solution computation and objective scoring are excluded from the gradient-cost measure.

## 2. Method

### 2.1 Pure SGD and Pure SVRG

Mini-batch SGD uses

```math
w_{t+1}=w_t-\alpha_t g_{B_t}(w_t),
\qquad \alpha_t=\frac{\alpha_0}{1+\gamma C_t/n},
```

where $`\alpha_0`$ is the initial learning rate, $`\gamma`$ is the decay parameter, and $`C_t=tb`$ counts SGD component gradient evaluations before update $`t+1`$, excluding diagnostic cost.

SVRG (Johnson and Zhang, 2013) computes a full gradient at a snapshot $`\tilde w`$. Its inner updates use the same batch $`B_t`$ in both component-gradient terms:

```math
v_t=g_{B_t}(w_t)-g_{B_t}(\tilde w)+g(\tilde w),
\qquad w_{t+1}=w_t-\eta v_t.
```

The learning rate $`\eta`$ is constant. Each outer round has at most $`m=\lceil n/b\rceil`$ inner updates, and the final iterate becomes the next snapshot. Pure SGD and pure SVRG start at $`w_0=0`$ and sample with replacement.

### 2.2 Fixed Switch

A fixed-switch run starts with SGD and switches to SVRG after the prescribed $`k`$th SGD update, using $`w_k`$ as the SVRG starting point. The switch time in SGD passes is

```math
\tau_k=\frac{kb}{n}.
```

Let $`k_c=\max\{1,\operatorname{round}(0.25n/b)\}`$ be the diagnostic interval in SGD updates. The candidate set is

```math
\mathcal{K}=\{jk_c:j\in\mathbb{N}_{+},\ jk_c\leq\operatorname{round}(3n/b)\}
\cup\{\operatorname{round}(tn/b):t\in\{1,5,10\}\}.
```

Calibration selects one candidate (see Section 3.2), which remains fixed during evaluation. This method incurs no online diagnostic cost. If SGD reaches the target before or at the scheduled switch, the run stops without switching.

### 2.3 Corrected NSR Switch

At a fixed iterate $`w`$, define the trace of the component-gradient covariance and the mini-batch gradient NSR as

```math
V(w)=\frac{1}{n}\sum_{i=1}^{n}\|g_i(w)-g(w)\|^2,
\qquad \mathrm{NSR}_b(w)=\frac{V(w)/b}{\|g(w)\|^2}.
```

This is the simple gradient noise scale in McCandlish et al. (2018, Eq. 2.9) divided by the batch size $`b`$. For full-data NSR evaluation, $`10^{-12}`$ is added to the denominator as a numerical safeguard.

Each diagnostic draws $`q`$ additional component gradients $`G_1,\ldots,G_q`$ independently and uniformly with replacement. Their sample mean and covariance trace estimate are

```math
\bar G=\frac{1}{q}\sum_{j=1}^{q}G_j,
\qquad \widehat V=\frac{1}{q-1}\sum_{j=1}^{q}\|G_j-\bar G\|^2.
```

Since $`\mathbb{E}[\|\bar G\|^2\mid w]=\|g(w)\|^2+V(w)/q`$, the correction in McCandlish et al. (2018, Appendix A.1) gives

```math
\widehat N=\frac{\widehat V}{b},
\qquad \widehat S=\|\bar G\|^2-\frac{\widehat V}{q}.
```

At fixed $`w`$, these are unbiased estimators of $`V(w)/b`$ and $`\|g(w)\|^2`$, respectively. Their ratio is not necessarily unbiased.

To smooth diagnostic fluctuations, average the noise and corrected signal estimates separately over the most recent three checks:

```math
\overline N_t=\frac{1}{3}\sum_{j=0}^{2}\widehat N_{t-j},
\qquad \overline S_t=\frac{1}{3}\sum_{j=0}^{2}\widehat S_{t-j},
```

where $`t`$ indexes diagnostic checks, which generally occur at different iterates. Starting at the third check, switch from SGD to SVRG at the first time that

```math
\boxed{\overline N_t>r\overline S_t},\qquad r>0.
```

Signed signal estimates are retained. A nonpositive average signal with positive average noise therefore triggers a switch even when a positive NSR ratio cannot be plotted. The threshold $`r`$ is calibrated and then held fixed. The three-check window, switching criterion, and treatment of nonpositive signal are project heuristics, not a theoretical guarantee of a cost-optimal switch.

### 2.4 Grid Oracle

For seed $`s`$, let $`T_s(k)`$ be the total first-hit gradient cost of switching at candidate $`k\in\mathcal K`$, with failures assigned $`+\infty`$. The Grid Oracle selects

```math
k_s^{\mathrm{oracle}}=\arg\min_{k\in\mathcal K}T_s(k),
\qquad \tau_s^{\mathrm{oracle}}=\frac{k_s^{\mathrm{oracle}}b}{n}.
```

Ties are resolved in favor of the earliest candidate. The selected time is a scheduled switch; no actual switch occurs if SGD reaches the target first. Candidates branch from a shared SGD trajectory. The reported cost is that of the selected path alone, excluding the offline search over other candidates.

Unlike Tuned Fixed, the Grid Oracle selects a path separately for each evaluation seed using its observed cost. It is a retrospective benchmark, optimal only within the specified candidate set, rather than an implementable online policy.

### 2.5 Gradient Accounting

An SGD update costs $`b`$ component gradient evaluations, an SVRG snapshot gradient costs $`n`$, an SVRG inner update costs $`2b`$, and each online diagnostic costs $`q`$. Total equivalent gradient passes are

```math
C_{\mathrm{total}}=C_{\mathrm{SGD}}+C_{\mathrm{SVRG}}+C_{\mathrm{diag}},
\qquad P=\frac{C_{\mathrm{total}}}{n}.
```

Online checks are charged even if no switch follows. A check is skipped when the remaining budget cannot cover the check, a full gradient, and one SVRG inner update. Updates and diagnostics use separate random streams. SGD paths are shared across switching policies for a given seed, and SVRG continuations use seed + 1.

Reference-solution computation, calibration, objective scoring, offline diagnostics along pure SGD, and full-data NSR evaluation are excluded from the reported per-run cost. The comparison therefore measures gradient evaluations rather than wall-clock time.

## 3. Experiment Setting

### 3.1 Data Simulation

The experiment uses all eight combinations of sample size $`n\in\{2000,10000\}`$, dimension $`d\in\{50,200\}`$, and coefficient norm $`\|\beta\|\in\{1,3\}`$. Data are generated as

```math
x_i\sim N(0,I_d),\qquad p_i=\frac{1}{1+\exp(-x_i^\top\beta)},
\qquad z_i\mid x_i\sim\operatorname{Bernoulli}(p_i).
```

The binary labels are converted to $`y_i=2z_i-1`$ for the logistic objective. For each $`(n,d)`$ pair, data seed 42 generates the same feature matrix and coefficient direction at both signal strengths. A smaller coefficient norm produces probabilities closer to 0.5, while a larger norm produces probabilities closer to 0 or 1.

Low Signal and High Signal refer to $`\|\beta\|=1`$ and $`\|\beta\|=3`$, respectively, not to the magnitude of NSR. The initial gradient NSR is measured at $`w_0=0`$:

```math
\mathrm{NSR}_b(w_0)=\frac{V(w_0)/b}{\|g(w_0)\|^2}.
```

Changing signal strength can also change the initial gap and local curvature. Each scenario uses one fixed simulated dataset, and all settings have $`d<n`$.

### 3.2 Common Settings and Calibration

All runs use $`b=64`$, $`\lambda=10^{-3}`$, zero initialization, uniform sampling with replacement, a 50-pass budget, and target accuracy $`\epsilon=10^{-4}`$. Diagnostics occur approximately every quarter pass of SGD work, using $`q=256`$ component gradients and a three-check window.

1. **Learning rate calibration.** Seeds 901–902 select SGD parameters $`\alpha_0\in\{0.05,0.1,0.2\}`$ and $`\gamma\in\{0,0.1\}`$, and SVRG step size $`\eta\in\{0.05,0.1,0.2,0.4\}`$. Candidates are ranked by the mean final objective gap under a five-pass budget. Runs continue after reaching the target; divergent candidates receive infinite scores.
2. **Switching calibration.** With the selected learning rates fixed, seeds 401–405 select $`k\in\mathcal K`$ and $`r\in\{0.25,0.5,1,2,4,8,16,32,64,128,256,512\}`$. Selection first maximizes target hits and then minimizes the mean first-hit cost among successful runs. Ties follow candidate order.
3. **Evaluation.** Seeds 601–608 evaluate the five methods with the calibrated parameters locked. The Grid Oracle remains a retrospective, seed-specific benchmark.

Calibration is performed separately for each scenario. All methods in a scenario share the selected SGD and SVRG learning rates, and the underlying dataset remains fixed across calibration and evaluation seeds. Shared SGD paths and SVRG continuations are reused during calibration. Direct online execution verifies the cached scores for the selected threshold on all five calibration seeds. Numerical checks also verify gradients, reference-solution accuracy, the correction identity, and cost accounting.

|  | scenario | n | d | beta_norm | initial_nsr | initial_gap | condition | ref_bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | n2000_d50_LowSignal | 2000 | 50 | 1.0 | 4.39791 | 0.09745 | 2.09003 | 0.0 |
| 1 | n2000_d50_HighSignal | 2000 | 50 | 3.0 | 1.57052 | 0.34352 | 5.65428 | 0.0 |
| 2 | n2000_d200_LowSignal | 2000 | 200 | 1.0 | 11.65905 | 0.14738 | 4.12553 | 0.0 |
| 3 | n2000_d200_HighSignal | 2000 | 200 | 3.0 | 5.47902 | 0.38006 | 11.94009 | 0.0 |
| 4 | n10000_d50_LowSignal | 10000 | 50 | 1.0 | 4.94147 | 0.08754 | 1.63072 | 0.0 |
| 5 | n10000_d50_HighSignal | 10000 | 50 | 3.0 | 1.67453 | 0.32548 | 4.40412 | 0.0 |
| 6 | n10000_d200_LowSignal | 10000 | 200 | 1.0 | 17.84196 | 0.09574 | 2.01124 | 0.0 |
| 7 | n10000_d200_HighSignal | 10000 | 200 | 3.0 | 6.47460 | 0.33417 | 5.58767 | 0.0 |

```text
All eight scenarios generated successfully.
Gradient and reference solution checks passed.
```

### Interpretation of Simulation Settings

**Initial NSR.** For all four $`(n,d)`$ pairs, Low Signal has a higher initial NSR than High Signal. Increasing $`d`$ from 50 to 200 also increases the initial NSR at each fixed sample size and signal strength.

**Initial gap and condition number.** High Signal has a larger initial gap and a larger Hessian condition number at the reference solution in every matched pair. The scenarios therefore differ in more than initial gradient noise alone.

**Numerical validation.** All eight scenarios pass the gradient and reference-solution checks. The reference objective-error bound is below $`10^{-12}`$, well below the target gap of $`10^{-4}`$.

```text
Calibrated n2000_d50_LowSignal
Calibrated n2000_d50_HighSignal
Calibrated n2000_d200_LowSignal
Calibrated n2000_d200_HighSignal
Calibrated n10000_d50_LowSignal
Calibrated n10000_d50_HighSignal
Calibrated n10000_d200_LowSignal
Calibrated n10000_d200_HighSignal
```

|  | scenario | alpha | gamma | eta | fixed_tau | threshold | calibration_hits | calibration_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | n2000_d50_LowSignal | 0.10 | 0.1 | 0.4 | 0.2560 | 0.25 | 5 | 6.54400 |
| 1 | n2000_d50_HighSignal | 0.20 | 0.0 | 0.4 | 9.9840 | 8.00 | 5 | 23.12800 |
| 2 | n2000_d200_LowSignal | 0.10 | 0.1 | 0.4 | 1.5360 | 64.00 | 5 | 11.07200 |
| 3 | n2000_d200_HighSignal | 0.20 | 0.0 | 0.4 | 9.9840 | 256.00 | 5 | 34.77280 |
| 4 | n10000_d50_LowSignal | 0.05 | 0.1 | 0.2 | 1.4976 | 32.00 | 5 | 3.85856 |
| 5 | n10000_d50_HighSignal | 0.10 | 0.1 | 0.4 | 0.4992 | 0.25 | 5 | 5.31136 |
| 6 | n10000_d200_LowSignal | 0.05 | 0.1 | 0.1 | 0.4992 | 0.25 | 5 | 5.45984 |
| 7 | n10000_d200_HighSignal | 0.10 | 0.1 | 0.2 | 2.7456 | 128.00 | 5 | 8.98688 |

|  | scenario | r | hits | mean |
| --- | --- | --- | --- | --- |
| 0 | n2000_d50_LowSignal | 0.25 | 5 | 6.54400 |
| 1 | n2000_d50_LowSignal | 0.50 | 5 | 6.54400 |
| 2 | n2000_d50_LowSignal | 1.00 | 5 | 6.54400 |
| 3 | n2000_d50_LowSignal | 2.00 | 5 | 6.54400 |
| 4 | n2000_d50_LowSignal | 4.00 | 5 | 6.54400 |
| 5 | n2000_d50_LowSignal | 8.00 | 5 | 6.72320 |
| 6 | n2000_d50_LowSignal | 16.00 | 5 | 7.28640 |
| 7 | n2000_d50_LowSignal | 32.00 | 5 | 7.61920 |
| 8 | n2000_d50_LowSignal | 64.00 | 5 | 8.34880 |
| 9 | n2000_d50_LowSignal | 128.00 | 5 | 8.89920 |
| 10 | n2000_d50_LowSignal | 256.00 | 5 | 8.89920 |
| 11 | n2000_d50_LowSignal | 512.00 | 5 | 9.02720 |
| 12 | n2000_d50_HighSignal | 0.25 | 5 | 23.83360 |
| 13 | n2000_d50_HighSignal | 0.50 | 5 | 23.83360 |
| 14 | n2000_d50_HighSignal | 1.00 | 5 | 23.83360 |
| 15 | n2000_d50_HighSignal | 2.00 | 5 | 23.83360 |
| 16 | n2000_d50_HighSignal | 4.00 | 5 | 23.73600 |
| 17 | n2000_d50_HighSignal | 8.00 | 5 | 23.12800 |
| 18 | n2000_d50_HighSignal | 16.00 | 5 | 23.43520 |
| 19 | n2000_d50_HighSignal | 32.00 | 5 | 23.19840 |
| 20 | n2000_d50_HighSignal | 64.00 | 5 | 23.32640 |
| 21 | n2000_d50_HighSignal | 128.00 | 5 | 23.33920 |
| 22 | n2000_d50_HighSignal | 256.00 | 5 | 23.28000 |
| 23 | n2000_d50_HighSignal | 512.00 | 5 | 23.28000 |
| 24 | n2000_d200_LowSignal | 0.25 | 5 | 11.51360 |
| 25 | n2000_d200_LowSignal | 0.50 | 5 | 11.51360 |
| 26 | n2000_d200_LowSignal | 1.00 | 5 | 11.51360 |
| 27 | n2000_d200_LowSignal | 2.00 | 5 | 11.51360 |
| 28 | n2000_d200_LowSignal | 4.00 | 5 | 11.51360 |
| 29 | n2000_d200_LowSignal | 8.00 | 5 | 11.51360 |
| 30 | n2000_d200_LowSignal | 16.00 | 5 | 11.57760 |
| 31 | n2000_d200_LowSignal | 32.00 | 5 | 11.35680 |
| 32 | n2000_d200_LowSignal | 64.00 | 5 | 11.07200 |
| 33 | n2000_d200_LowSignal | 128.00 | 5 | 11.83200 |
| 34 | n2000_d200_LowSignal | 256.00 | 5 | 11.78080 |
| 35 | n2000_d200_LowSignal | 512.00 | 5 | 12.21600 |
| 36 | n2000_d200_HighSignal | 0.25 | 5 | 35.08000 |
| 37 | n2000_d200_HighSignal | 0.50 | 5 | 35.08000 |
| 38 | n2000_d200_HighSignal | 1.00 | 5 | 35.08000 |
| 39 | n2000_d200_HighSignal | 2.00 | 5 | 35.08000 |
| 40 | n2000_d200_HighSignal | 4.00 | 5 | 35.08000 |
| 41 | n2000_d200_HighSignal | 8.00 | 5 | 35.08000 |
| 42 | n2000_d200_HighSignal | 16.00 | 5 | 34.87200 |
| 43 | n2000_d200_HighSignal | 32.00 | 5 | 35.17120 |
| 44 | n2000_d200_HighSignal | 64.00 | 5 | 35.08640 |
| 45 | n2000_d200_HighSignal | 128.00 | 5 | 34.98080 |
| 46 | n2000_d200_HighSignal | 256.00 | 5 | 34.77280 |
| 47 | n2000_d200_HighSignal | 512.00 | 5 | 34.77280 |
| 48 | n10000_d50_LowSignal | 0.25 | 5 | 4.91968 |
| 49 | n10000_d50_LowSignal | 0.50 | 5 | 4.91968 |
| 50 | n10000_d50_LowSignal | 1.00 | 5 | 4.91968 |
| 51 | n10000_d50_LowSignal | 2.00 | 5 | 4.91968 |
| 52 | n10000_d50_LowSignal | 4.00 | 5 | 4.91968 |
| 53 | n10000_d50_LowSignal | 8.00 | 5 | 4.91968 |
| 54 | n10000_d50_LowSignal | 16.00 | 5 | 4.59296 |
| 55 | n10000_d50_LowSignal | 32.00 | 5 | 3.85856 |
| 56 | n10000_d50_LowSignal | 64.00 | 5 | 3.91104 |
| 57 | n10000_d50_LowSignal | 128.00 | 5 | 4.06592 |
| 58 | n10000_d50_LowSignal | 256.00 | 5 | 4.04928 |
| 59 | n10000_d50_LowSignal | 512.00 | 5 | 4.04928 |
| 60 | n10000_d50_HighSignal | 0.25 | 5 | 5.31136 |
| 61 | n10000_d50_HighSignal | 0.50 | 5 | 5.31136 |
| 62 | n10000_d50_HighSignal | 1.00 | 5 | 5.31136 |
| 63 | n10000_d50_HighSignal | 2.00 | 5 | 5.31136 |
| 64 | n10000_d50_HighSignal | 4.00 | 5 | 5.31136 |
| 65 | n10000_d50_HighSignal | 8.00 | 5 | 5.42272 |
| 66 | n10000_d50_HighSignal | 16.00 | 5 | 5.71584 |
| 67 | n10000_d50_HighSignal | 32.00 | 5 | 6.05376 |
| 68 | n10000_d50_HighSignal | 64.00 | 5 | 6.22752 |
| 69 | n10000_d50_HighSignal | 128.00 | 5 | 6.31456 |
| 70 | n10000_d50_HighSignal | 256.00 | 5 | 6.35936 |
| 71 | n10000_d50_HighSignal | 512.00 | 5 | 6.56672 |
| 72 | n10000_d200_LowSignal | 0.25 | 5 | 5.45984 |
| 73 | n10000_d200_LowSignal | 0.50 | 5 | 5.45984 |
| 74 | n10000_d200_LowSignal | 1.00 | 5 | 5.45984 |
| 75 | n10000_d200_LowSignal | 2.00 | 5 | 5.45984 |
| 76 | n10000_d200_LowSignal | 4.00 | 5 | 5.45984 |
| 77 | n10000_d200_LowSignal | 8.00 | 5 | 5.45984 |
| 78 | n10000_d200_LowSignal | 16.00 | 5 | 5.45984 |
| 79 | n10000_d200_LowSignal | 32.00 | 5 | 5.49440 |
| 80 | n10000_d200_LowSignal | 64.00 | 5 | 5.80288 |
| 81 | n10000_d200_LowSignal | 128.00 | 5 | 5.97824 |
| 82 | n10000_d200_LowSignal | 256.00 | 5 | 6.42368 |
| 83 | n10000_d200_LowSignal | 512.00 | 5 | 6.64128 |
| 84 | n10000_d200_HighSignal | 0.25 | 5 | 9.08640 |
| 85 | n10000_d200_HighSignal | 0.50 | 5 | 9.08640 |
| 86 | n10000_d200_HighSignal | 1.00 | 5 | 9.08640 |
| 87 | n10000_d200_HighSignal | 2.00 | 5 | 9.08640 |
| 88 | n10000_d200_HighSignal | 4.00 | 5 | 9.08640 |
| 89 | n10000_d200_HighSignal | 8.00 | 5 | 9.08640 |
| 90 | n10000_d200_HighSignal | 16.00 | 5 | 9.09792 |
| 91 | n10000_d200_HighSignal | 32.00 | 5 | 9.14912 |
| 92 | n10000_d200_HighSignal | 64.00 | 5 | 9.10144 |
| 93 | n10000_d200_HighSignal | 128.00 | 5 | 8.98688 |
| 94 | n10000_d200_HighSignal | 256.00 | 5 | 9.07904 |
| 95 | n10000_d200_HighSignal | 512.00 | 5 | 9.08032 |

### Interpretation of Calibration Results

**Learning rates.** High Signal selects a larger initial SGD step size than Low Signal in each $`(n,d)`$ pair. Some large-sample scenarios select smaller SVRG step sizes.

**Fixed switching.** The selected switch times range from about 0.25 to 10 SGD passes. Both $`n=2000`$ High Signal scenarios select the upper end of the candidate grid, so later switches might have lower costs but are not tested.

**Corrected NSR.** Every candidate threshold reaches the target on all five calibration seeds in every scenario. Selected thresholds range from 0.25 to 256, with ties in some scenarios. The columns `calibration_hits` and `calibration_mean` refer to the selected Corrected NSR policy. These parameters remain fixed during evaluation.

## 4. Comparison and Conclusion

### 4.1 Evaluation Metrics

The five methods are compared on evaluation seeds 601–608 with the calibrated parameters fixed. A run succeeds when its objective gap first falls to $`10^{-4}`$ or below. The first-hit cost includes online diagnostics and is measured in equivalent gradient passes.

- **Target hits:** Number of successful runs out of eight within the 50-pass budget.
- **Mean, median, and SD:** First-hit cost statistics among successful runs.
- **Diagnostic cost:** Mean online diagnostic cost among successful runs, already included in total cost.
- **Budget-truncated mean cost:** Mean over all runs, using the observed first-hit cost for successes and 50 passes for failures. Failed runs have no observed first-hit cost.
- **Switching time:** SGD passes completed before switching to SVRG, summarized only over runs that actually switch.

Corrected NSR is compared separately with Tuned Fixed, Grid Oracle, and pure SVRG on seeds for which both methods reach the target. For each pair,

```math
\Delta P_s=P_s^{\mathrm{NSR}}-P_s^{\mathrm{reference}}.
```

Negative differences favor Corrected NSR; positive differences favor the reference method. Wins and mean paired differences summarize these comparisons.

```text
Evaluated n2000_d50_LowSignal
Evaluated n2000_d50_HighSignal
Evaluated n2000_d200_LowSignal
Evaluated n2000_d200_HighSignal
Evaluated n10000_d50_LowSignal
Evaluated n10000_d50_HighSignal
Evaluated n10000_d200_LowSignal
Evaluated n10000_d200_HighSignal
```

### Table 5. Mean budget-truncated cost by scenario and method

| method | SGD | SVRG | Tuned fixed | Grid oracle | Corrected NSR |
| --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |
| n10000_d200_HighSignal | 50.0 | 10.1392 | 8.3792 | 8.3296 | 9.0426 |
| n10000_d200_LowSignal | 50.0 | 5.8978 | 5.2688 | 5.2528 | 5.4272 |
| n10000_d50_HighSignal | 50.0 | 7.1776 | 5.0528 | 5.0192 | 5.2688 |
| n10000_d50_LowSignal | 50.0 | 4.4512 | 3.1776 | 3.0720 | 3.5394 |
| n2000_d200_HighSignal | 50.0 | 35.0880 | 26.9840 | 26.9840 | 34.2690 |
| n2000_d200_LowSignal | 50.0 | 10.7120 | 11.0730 | 10.2050 | 12.8160 |
| n2000_d50_HighSignal | 50.0 | 23.3840 | 18.4050 | 18.3700 | 23.3330 |
| n2000_d50_LowSignal | 50.0 | 6.9180 | 6.4820 | 6.1320 | 6.6400 |

Entries are equivalent gradient passes; failures contribute the 50-pass budget. Tuned Fixed has a lower mean cost than Corrected NSR in all eight scenarios. Corrected NSR is less costly than pure SVRG in seven of eight scenarios. The exception is $`n=2000`$, $`d=200`$, Low Signal, where pure SVRG also costs less than Tuned Fixed.

The mean cost differences between Corrected NSR and Tuned Fixed are relatively small at $`n=10000`$, but larger in the two $`n=2000`$ High Signal scenarios. Figure 1 examines whether these differences reflect diagnostic overhead or differences in optimization paths.

### Table 6. Target hits out of eight evaluation runs

| method | SGD | SVRG | Tuned fixed | Grid oracle | Corrected NSR |
| --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |
| n10000_d200_HighSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d200_LowSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d50_HighSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d50_LowSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d200_HighSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d200_LowSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d50_HighSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d50_LowSignal | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |

Table 6 reports target hits within 50 passes for each method and scenario. Pure SGD has no hits on any of the 64 evaluation runs, whereas pure SVRG, Tuned Fixed, Grid Oracle, and Corrected NSR achieve 64/64 hits each. The SGD entries of 50 in Table 5 therefore represent the budget assigned to failures, not observed first-hit costs. Under these experimental settings, all SVRG-based methods reliably attain the target.

### Figure 1. Paired cost difference for each evaluation seed

![Figure 1](figures/logistic/figure_01.png)

Each point compares Corrected NSR with Tuned Fixed on the same evaluation seed. Points below zero favor Corrected NSR. Across scenarios, mean additional cost ranges from 0.1580 to 7.2850 passes, with the largest differences in the two $`n=2000`$ High Signal scenarios.

To separate diagnostic overhead from the remaining gradient-cost difference, write

```math
P_{\mathrm{NSR}}-P_{\mathrm{Fixed}}
=P_{\mathrm{diag}}+(P_{\mathrm{NSR}}-P_{\mathrm{diag}}-P_{\mathrm{Fixed}}).
```

For $`n=2000`$, $`d=50`$, Low Signal, the optimization-path cost of Corrected NSR is lower than that of Tuned Fixed before diagnostic overhead is included. In both $`n=2000`$ High Signal scenarios, the remaining path cost is still higher after subtracting diagnostic cost. Monitoring overhead is therefore not the sole source of the cost gap.

This is a decomposition of observed costs, not a new run with diagnostics removed; it does not change the switch time or the optimization path.

### Figure 2. Corrected and full-data NSR along SGD

![Figure 2](figures/logistic/figure_02.png)

The figure compares the sampled NSR diagnostic with full-data NSR and shows how its trigger aligns with the Grid Oracle switch for seed 601. The full-data curve uses the current iterate, whereas the corrected curve is a ratio of noise and signal estimates averaged over three checks at different iterates.

Full-data NSR generally increases during early SGD, while the corrected estimates fluctuate substantially. In the $`n=2000`$, $`d=200`$, High Signal scenario, the corrected ratio crosses the threshold while full-data NSR is still below it, suggesting that diagnostic fluctuations may contribute to early switching. In the $`n=10000`$, $`d=200`$, Low Signal scenario, the Grid Oracle switches before the three-check window permits an NSR switch, illustrating a structural delay.

Gaps in the corrected curve occur before three checks are available or when the averaged signal is nonpositive. A small positive signal can produce a large ratio, and a nonpositive signal can still trigger a switch under the stated rule. Points after the online switch show the counterfactual pure-SGD diagnostic trajectory. The plotted range is extended when needed to include the switch markers. Full-data NSR uses a $`10^{-12}`$ denominator safeguard.

### Figure 3. Objective gap against total gradient cost

![Figure 3](figures/logistic/figure_03.png)

The curves show objective gap against cumulative gradient cost for seed 601. Total cost includes online checks but excludes objective scoring. Successful curves end at the first target hit; unsuccessful runs continue to the last update allowed by the budget. The objective gap is plotted on a log scale, with a positive floor of $`10^{-15}`$ for display only.

Pure SGD reduces the gap but does not reach the target in any of the eight scenarios within the budget. The four SVRG-based methods reach the target, with several overlapping Tuned Fixed and Grid Oracle paths. Tables 5 and 6 summarize all eight evaluation seeds rather than only the illustrative seed.

### Supporting Cost and Switching-Time Summary

This supplementary table reports paired wins, diagnostic overhead, and mean actual switch times. Switch-time means exclude runs that never switch. Costs are in equivalent passes; switch times count SGD work only.

|  | paired_hits | NSR_wins | mean_cost_difference | mean_diagnostic_cost | mean_tau_fixed | mean_tau_oracle | mean_tau_NSR | mean_path_cost_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |  |  |  |
| n2000_d50_LowSignal | 8 | 2 | 0.1580 | 0.3840 | 0.2560 | 0.5720 | 0.7680 | -0.2260 |
| n2000_d50_HighSignal | 8 | 0 | 4.9280 | 0.7840 | 9.9840 | 9.3600 | 1.5680 | 4.1440 |
| n2000_d200_LowSignal | 8 | 0 | 1.7430 | 1.6320 | 1.5360 | 1.5680 | 3.2640 | 0.1110 |
| n2000_d200_HighSignal | 8 | 0 | 7.2850 | 2.3200 | 9.9840 | 9.9840 | 4.6400 | 4.9650 |
| n10000_d50_LowSignal | 8 | 3 | 0.3618 | 0.1280 | 1.4976 | 1.2480 | 1.2480 | 0.2338 |
| n10000_d50_HighSignal | 8 | 0 | 0.2160 | 0.0768 | 0.4992 | 0.4368 | 0.7488 | 0.1392 |
| n10000_d200_LowSignal | 8 | 0 | 0.1584 | 0.0768 | 0.4992 | 0.3120 | 0.7488 | 0.0816 |
| n10000_d200_HighSignal | 8 | 0 | 0.6634 | 0.1984 | 2.7456 | 2.8080 | 1.9344 | 0.4650 |

### 4.2 Conclusions

- **Target attainment.** All four SVRG-based methods reach the target on every evaluation seed in all eight scenarios. Pure SGD has no hits within the 50-pass budget.
- **Total cost.** Corrected NSR has a lower mean cost than pure SVRG in seven of eight scenarios, but a higher mean cost than Tuned Fixed in every scenario. The current online rule therefore offers no average cost advantage over the calibrated fixed switch in these experiments.
- **Diagnostic cost.** Each check costs 0.128 passes at $`n=2000`$ and 0.0256 passes at $`n=10000`$. Monitoring can offset savings from a favorable optimization path, but the remaining path cost in some scenarios is also higher than that of Tuned Fixed.
- **Switch timing.** Both early and delayed switches relative to the Grid Oracle are observed. Fluctuating corrected signal estimates and the three-check window are plausible contributors. The experiments do not isolate their causal effects. The current NSR threshold rule does not consistently identify a cost-effective switch.
- **Limitations and further work.** Each scenario uses one simulated dataset, and the eight evaluation seeds vary optimization and diagnostic sampling, not data generation. Learning rates, fixed switch times, and thresholds are calibrated separately for each scenario. Findings are conditional on these datasets, the candidate grids, target accuracy, and diagnostic design. Future work should evaluate independent data seeds, vary diagnostic sample size and check frequency, extend the switch-time grid where its upper bound is selected, and test threshold transfer across scenarios.

### References

1. Johnson, R., and Zhang, T. (2013). Accelerating Stochastic Gradient Descent using Predictive Variance Reduction. *Advances in Neural Information Processing Systems*, 26.

   https://proceedings.neurips.cc/paper/2013/hash/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Abstract.html

2. McCandlish, S., Kaplan, J., Amodei, D., and OpenAI Dota Team (2018). An Empirical Model of Large-Batch Training. *arXiv preprint arXiv:1812.06162*.

   https://arxiv.org/abs/1812.06162

3. Dubois-Taine, B., Vaswani, S., Babanezhad, R., Schmidt, M., and Lacoste-Julien, S. (2022). SVRG Meets AdaGrad: Painless Variance Reduction. *Machine Learning*, 111, 4359–4409.

   https://doi.org/10.1007/s10994-022-06265-x

4. Bottou, L., Curtis, F. E., and Nocedal, J. (2018). Optimization Methods for Large-Scale Machine Learning. *SIAM Review*, 60(2), 223–311.

   https://doi.org/10.1137/16M1080173

5. Bollapragada, R., Byrd, R., and Nocedal, J. (2018). Adaptive Sampling Strategies for Stochastic Optimization. *SIAM Journal on Optimization*, 28(4), 3312–3343.

   https://doi.org/10.1137/17M1154679

6. Byrd, R. H., Lu, P., Nocedal, J., and Zhu, C. (1995). A Limited Memory Algorithm for Bound Constrained Optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190–1208.

   https://doi.org/10.1137/0916069
