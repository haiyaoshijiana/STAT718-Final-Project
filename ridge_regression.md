# Ridge Regression: Switching from SGD to SVRG

## 1. Research Question
### 1.1 Objective
We examine whether an online estimate of the gradient noise-to-signal ratio (NSR) can select a switch from mini-batch SGD to SVRG that reduces the gradient cost of reaching a target accuracy. We compare SGD, SVRG, a calibrated fixed switch, a corrected-NSR switch, and a grid oracle.

### 1.2 Ridge objective and gradients
For $`n`$ observations and $`d`$ features, we minimize

```math
f(w)=\frac{1}{2n}\|Xw-y\|^2+\frac{\lambda}{2}\|w\|^2,
\qquad g_i(w)=x_i(x_i^\top w-y_i)+\lambda w.
```

Here $`w`$ is the coefficient vector and $`\lambda>0`$ controls regularization. The full gradient is $`g(w)=n^{-1}\sum_i g_i(w)`$. A mini-batch gradient averages $`b`$ sample gradients drawn uniformly with replacement. The simulated intercept is zero, and we fit no separate intercept.

### 1.3 Analytical reference solution
Let $`H=X^\top X/n+\lambda I`$ and $`h=X^\top y/n`$. The positive-definite matrix $`H`$ gives the unique solution $`Hw_*=h`$. We compute the objective gap using the identity

```math
\mathrm{gap}(w)=f(w)-f(w_*)=\tfrac12(w-w_*)^\top H(w-w_*).
```

This avoids repeated full-data scoring and cancellation between nearby objective values. The reference solution and $`H`$ support offline evaluation. SVRG still computes each full gradient directly from $`X,y`$ and pays $`n`$ component gradient evaluations.

> This report describes the Ridge regression experiment implemented in [`ridge_regression.py`](ridge_regression.py), including its methods, settings, results, and conclusions. Running the script saves CSV tables to `results/ridge/tables/`, PNG figures to `results/ridge/figures/`, and an output manifest to `results/ridge/run_summary.json`. See [README](README.md) for setup and execution instructions.

## 2. Method
### 2.1 Pure SGD and pure SVRG
SGD uses $`w_{t+1}=w_t-\alpha_t g_{B_t}(w_t)`$ with

```math
\alpha_t=\frac{\alpha_0}{1+\gamma C_t/n},
```

where $`C_t`$ counts SGD update gradients. SVRG (Johnson and Zhang, 2013) computes a full gradient at a reference point $`\widetilde w`$ and uses

```math
v_t=g_{B_t}(w_t)-g_{B_t}(\widetilde w)+g(\widetilde w),
\qquad w_{t+1}=w_t-\eta v_t.
```

The same batch enters both sample gradients. Each round has at most $`\lceil n/b\rceil`$ inner updates, with its final iterate serving as the next reference point.

### 2.2 Fixed switch
Let $`k_c=\mathrm{round}(0.25n/b)`$. The candidate set $`\mathcal K`$ contains every $`k_c`$ updates through approximately three passes, together with $`\mathrm{round}(tn/b)`$ for $`t\in\{1,5,10\}`$. Switching follows a complete batch, at

```math
\tau_k=kb/n.
```

Calibration selects one candidate, which remains fixed during evaluation. A run that reaches the target beforehand needs no switch.

### 2.3 Corrected NSR switch
At fixed $`w`$, define

```math
V(w)=n^{-1}\sum_i\|g_i(w)-g(w)\|^2,
\qquad \mathrm{NSR}_b(w)=\frac{V(w)/b}{\|g(w)\|^2}.
```

This is the simple gradient noise scale of McCandlish et al. (2018, Eq. 2.9) divided by $`b`$. From $`q`$ additional sample gradients, compute their mean $`\bar G`$ and sample variance trace

```math
\widehat V=\frac1{q-1}\sum_{j=1}^q\|G_j-\bar G\|^2.
```

Because $`\mathbb E\|\bar G\|^2=\|g\|^2+V/q`$, Appendix A.1, Eqs. (A.1)–(A.2), yields

```math
\widehat N=\widehat V/b,\qquad
\widehat S=\|\bar G\|^2-\widehat V/q.
```

We separately average the last three noise and corrected-signal estimates and switch at the first check satisfying

```math
\overline{\widehat N}>r\overline{\widehat S}.
```

Calibration selects $`r`$. The two component estimates are unbiased at fixed $`w`$; their ratio can remain biased. We retain signed signal estimates, so nonpositive average signal with positive noise triggers a switch even when a positive NSR ratio cannot be plotted. The three-check window, switching action, and treatment of nonpositive signal are project heuristics.

### 2.4 Grid oracle
For seed $`s`$, let $`T_s(k)`$ be the total first-hit cost of switching at candidate $`k`$, with failures assigned $`+\infty`$. The oracle selects

```math
k_s^{\mathrm{oracle}}=\arg\min_{k\in\mathcal K}T_s(k).
```

Candidates branch from a shared SGD path. The reported cost belongs to the selected branch; searching other branches is offline evaluation work. The oracle is optimal only within this candidate set.

### 2.5 Gradient accounting
An SGD update costs $`b`$, a full SVRG gradient costs $`n`$, an SVRG inner update costs $`2b`$, and every online check costs $`q`$. Total equivalent passes are

```math
P=(C_{\mathrm{SGD}}+C_{\mathrm{SVRG}}+C_{\mathrm{diag}})/n.
```

Online checks are charged even when no switch follows. Updates and diagnostics use independent random streams; SVRG starts from seed + 1 across branches. Offline SGD diagnostics do not alter updates or enter baseline costs. A check is skipped if the remaining budget cannot cover it, a full gradient, and one SVRG update.

## 3. Experiment Setting
### 3.1 Data simulation
We use all eight combinations of $`n\in\{2000,10000\}`$, $`d\in\{50,200\}`$, and $`\sigma\in\{0.1,2\}`$:

```math
x_i\sim N(0,I_d),\quad\|\beta\|=1,\quad
z_i\sim N(0,1),\quad y_i=x_i^\top\beta+\sigma z_i.
```

Within each $`(n,d)`$ pair, seed 42 generates the same $`X,\beta,z`$ for both error levels. Increasing $`\sigma`$ increases the dispersion of $`y`$ around $`x^\top\beta`$. We measure the resulting gradient NSR. Lower/Higher labels refer to the measured initial NSR within each pair; NSR changes along optimization. The larger dimension is relative to $`d=50`$, and all settings have $`d<n`$.

### 3.2 Common settings and calibration
We retain $`b=64`$, $`\lambda=0.001`$, zero initialization, replacement sampling, a 50-pass budget, and a target gap of $`10^{-4}`$. Checks occur approximately every quarter pass of SGD work, using $`q=256`$ gradients and a three-check window.

1. Seeds 901–902 select SGD $`\alpha_0\in\{0.05,0.1,0.2\}`$, $`\gamma\in\{0,0.1\}`$ and SVRG $`\eta\in\{0.05,0.1,0.2,0.4\}`$ by mean final gap after five passes. Calibration continues after reaching the target; divergent candidates receive infinite scores.
2. Seeds 401–405 select the fixed switch and $`r\in\{0.25,0.5,1,2,4,8,16,32,64,128,256,512\}`$. We first maximize hits, then minimize mean cost among hits. Ties follow candidate order.
3. Seeds 601–608 evaluate the locked parameters. Each scenario has one dataset and eight optimization/diagnostic sampling runs. Thresholds are calibrated separately by scenario.

We reuse identical SGD paths and SVRG continuations during calibration. The selected online policy is checked against direct execution on all five calibration seeds. Assertions also check gradients, the reference solution, the correction identity, and gradient accounting.

### Table 1. First five observations under each error level

|  | Sigma | Observation | x1 | x2 | x3 | Linear mean | Added error | y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.1 | 1 | 0.2891 | 0.6313 | -1.4572 | -0.3498 | 0.0858 | -0.2640 |
| 1 | 0.1 | 2 | -0.3782 | 1.2992 | -0.3563 | 0.1774 | 0.2069 | 0.3842 |
| 2 | 0.1 | 3 | -0.1586 | -1.0357 | -1.6747 | 1.2366 | 0.1063 | 1.3429 |
| 3 | 0.1 | 4 | 0.3376 | 1.4075 | 0.0906 | -0.0362 | -0.0458 | -0.0820 |
| 4 | 0.1 | 5 | -0.3682 | 0.3416 | 1.7287 | -1.0383 | -0.0736 | -1.1119 |
| 5 | 2.0 | 1 | 0.2891 | 0.6313 | -1.4572 | -0.3498 | 1.7166 | 1.3668 |
| 6 | 2.0 | 2 | -0.3782 | 1.2992 | -0.3563 | 0.1774 | 4.1371 | 4.3145 |
| 7 | 2.0 | 3 | -0.1586 | -1.0357 | -1.6747 | 1.2366 | 2.1257 | 3.3623 |
| 8 | 2.0 | 4 | 0.3376 | 1.4075 | 0.0906 | -0.0362 | -0.9162 | -0.9524 |
| 9 | 2.0 | 5 | -0.3682 | 0.3416 | 1.7287 | -1.0383 | -1.4729 | -2.5112 |

The table previews the first five observations for the paired $`n=2000,d=50`$ datasets, showing three of the 50 features. The features and linear means agree across error levels, while the added errors and responses change. It answers whether the simulation changes the intended part of the data: the pairing isolates the error multiplier $`\sigma`$.

### Table 2. Scenario characteristics

|  | scenario | n | d | sigma | Initial NSR | Initial gap | Condition number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | n2000_d50_Lower | 2000 | 50 | 0.1 | 0.8023 | 0.4973 | 1.8672 |
| 1 | n2000_d50_Higher | 2000 | 50 | 2.0 | 3.8816 | 0.4978 | 1.8672 |
| 2 | n2000_d200_Lower | 2000 | 200 | 0.1 | 3.0076 | 0.4794 | 3.5095 |
| 3 | n2000_d200_Higher | 2000 | 200 | 2.0 | 10.6604 | 0.7226 | 3.5095 |
| 4 | n10000_d50_Lower | 10000 | 50 | 0.1 | 0.8296 | 0.4850 | 1.3040 |
| 5 | n10000_d50_Higher | 10000 | 50 | 2.0 | 4.1289 | 0.4801 | 1.3040 |
| 6 | n10000_d200_Lower | 10000 | 200 | 0.1 | 3.1699 | 0.4896 | 1.7449 |
| 7 | n10000_d200_Higher | 10000 | 200 | 2.0 | 14.8763 | 0.5156 | 1.7449 |

This table checks whether the eight scenarios differ as intended. Initial NSR is higher at $`\sigma=2`$ within every $`(n,d)`$ pair. The condition number stays unchanged within each pair because $`X`$ and $`\lambda`$ are shared. Initial gaps are also reported because a common absolute target can impose different relative accuracy requirements.

### Table 3. Selected parameters

|  | scenario | SGD initial step | SGD decay | SVRG step | Fixed switch (SGD passes) | NSR threshold | NSR calibration hits | NSR calibration mean (passes) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | n2000_d50_Lower | 0.05 | 0.1 | 0.10 | 4.9920 | 2.00 | 5 | 5.2752 |
| 1 | n2000_d50_Higher | 0.05 | 0.1 | 0.10 | 1.0240 | 8.00 | 5 | 6.6464 |
| 2 | n2000_d200_Lower | 0.05 | 0.1 | 0.10 | 4.9920 | 8.00 | 5 | 8.4384 |
| 3 | n2000_d200_Higher | 0.05 | 0.1 | 0.10 | 1.0240 | 16.00 | 5 | 13.3728 |
| 4 | n10000_d50_Lower | 0.05 | 0.1 | 0.05 | 0.9984 | 2.00 | 5 | 0.7872 |
| 5 | n10000_d50_Higher | 0.05 | 0.1 | 0.05 | 0.2496 | 0.25 | 5 | 5.0938 |
| 6 | n10000_d200_Lower | 0.05 | 0.1 | 0.05 | 0.4992 | 0.25 | 5 | 2.0202 |
| 7 | n10000_d200_Higher | 0.05 | 0.1 | 0.05 | 0.4992 | 0.25 | 5 | 8.2314 |

This table answers which parameters were selected before evaluation. SGD selects $`\alpha_0=0.05,\gamma=0.1`$ throughout. SVRG selects $`\eta=0.1`$ for $`n=2000`$ and $`0.05`$ for $`n=10000`$. Fixed times and NSR thresholds vary by scenario, showing that calibration favors different parameter choices across settings. A selected threshold of 0.25 lies at the lower grid boundary, so it is a grid-constrained choice. The fixed switch column gives its planned SGD duration, not its total cost to the target. The last two columns describe the selected NSR threshold on calibration seeds 401–405; they do not report fixed-switch performance.

### Table 4. Threshold calibration costs

| r | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 | 16.00 | 32.00 | 64.00 | 128.00 | 256.00 | 512.00 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |  |  |  |  |  |  |  |
| n10000_d200_Higher | 8.2314 | 8.2314 | 8.2314 | 8.2314 | 8.2314 | 8.2314 | 8.2314 | 8.4541 | 10.3318 | 10.3920 | 10.4368 | 10.4368 |
| n10000_d200_Lower | 2.0202 | 2.0202 | 2.0202 | 2.0202 | 2.0202 | 2.2902 | 2.4003 | 2.6576 | 4.2960 | 4.3536 | 4.4061 | 4.4061 |
| n10000_d50_Higher | 5.0938 | 5.0938 | 5.0938 | 5.0938 | 5.0938 | 5.0938 | 5.1539 | 5.5264 | 5.5264 | 5.5866 | 5.5866 | 5.5866 |
| n10000_d50_Lower | 1.1718 | 1.1718 | 1.1718 | 0.7872 | 0.7872 | 0.7872 | 0.7872 | 0.7872 | 0.7872 | 0.7872 | 0.7872 | 0.7872 |
| n2000_d200_Higher | 13.6496 | 13.6496 | 13.6496 | 13.6496 | 13.6496 | 13.6496 | 13.3728 | 13.8976 | 14.1328 | 14.3424 | 14.3424 | 15.2080 |
| n2000_d200_Lower | 11.6928 | 11.6928 | 11.6928 | 11.6928 | 9.6560 | 8.4384 | 8.5584 | 8.4528 | 9.1488 | 9.2816 | 10.0368 | 10.5616 |
| n2000_d50_Higher | 7.0128 | 7.0128 | 7.0128 | 7.0128 | 7.0128 | 6.6464 | 7.1840 | 7.5552 | 7.7856 | 8.0032 | 8.7456 | 8.7456 |
| n2000_d50_Lower | 6.2880 | 6.2880 | 6.6080 | 5.2752 | 5.6336 | 5.9280 | 6.1328 | 6.4144 | 6.4640 | 6.1408 | 6.1408 | 6.1408 |

Each entry is the mean first-hit cost on calibration seeds 401–405, including diagnostic cost. Every threshold has five hits in this experiment. The table explains the threshold choice by identifying the smallest cost in each row. Different thresholds can lead to the same switch time and therefore the same total cost. For example, at a check with positive averaged signal, the corrected noise-to-signal ratio can exceed several thresholds for the first time. Evaluation uses seeds 601–608 after the threshold has been fixed.

## 4. Comparison and Conclusion
### 4.1 Evaluation metrics
A run reaches the target when its objective gap first falls to $`10^{-4}`$ or below. We record the cumulative gradient cost at that update, including diagnostic cost. All costs are measured in equivalent passes, where one pass equals $`n`$ component gradient evaluations.

For each method and scenario, we report the number of successful runs out of eight. For successful runs, we compare mean total costs. We also state diagnostic costs when discussing the additional cost of online monitoring. Diagnostic cost is already included in total cost. Runs that do not reach the target within 50 passes have no observed first-hit cost. To include these failures in a cost summary, we also report a budget-truncated mean, using the first-hit cost for successful runs and 50 passes for failed runs.

We compare corrected NSR separately with the fixed switch, grid oracle, and pure SVRG. For each pair of methods, we calculate cost differences on seeds where both reach the target. Each difference equals the corrected NSR cost minus the other method’s cost. A negative value means that corrected NSR uses fewer gradient evaluations; a positive value means that it uses more.

### Table 5. Mean budget-truncated cost by scenario and method

| method | SGD | SVRG | Tuned fixed | Grid oracle | Corrected NSR |
| --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |
| n10000_d200_Higher | 50.0000 | 10.1904 | 7.9120 | 7.6856 | 8.8724 |
| n10000_d200_Lower | 20.8776 | 10.1888 | 1.8608 | 1.8584 | 2.0160 |
| n10000_d50_Higher | 50.0000 | 7.1280 | 4.5632 | 4.5632 | 5.1024 |
| n10000_d50_Lower | 0.6976 | 7.1280 | 0.6976 | 0.6976 | 0.7488 |
| n2000_d200_Higher | 50.0000 | 13.8560 | 13.7820 | 12.4640 | 14.5150 |
| n2000_d200_Lower | 21.3080 | 13.6480 | 6.4400 | 6.4400 | 8.2640 |
| n2000_d50_Higher | 50.0000 | 7.8080 | 6.4850 | 6.1760 | 7.0980 |
| n2000_d50_Lower | 4.0440 | 7.8000 | 4.0440 | 4.0100 | 5.2720 |

Entries are equivalent gradient passes; failures contribute the 50-pass budget. It answers which methods require less work under each scenario. The fixed switch has a lower mean cost than corrected NSR in all eight settings and a lower mean than pure SVRG throughout. In the low-error, low-dimensional cases, its selected switch can occur after SGD has already hit the target, so the observed run finishes without switching.

### Table 6. Target hits out of eight evaluation runs

| method | SGD | SVRG | Tuned fixed | Grid oracle | Corrected NSR |
| --- | --- | --- | --- | --- | --- |
| scenario |  |  |  |  |  |
| n10000_d200_Higher | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d200_Lower | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d50_Higher | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n10000_d50_Lower | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d200_Higher | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d200_Lower | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d50_Higher | 0/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| n2000_d50_Lower | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |

Table 6 reports the number of runs that reach the target within 50 passes, out of eight evaluation runs per scenario. Pure SGD reaches the target on all eight seeds when $`\sigma=0.1`$, but on none when $`\sigma=2`$. Pure SVRG, the fixed switch, the grid oracle, and corrected NSR reach the target on all eight seeds in every scenario. Thus, the values of 50 for SGD in Table 5 represent runs that exhausted the budget without reaching the target.

### Figure 1. Paired cost difference for each evaluation seed

![Figure 1](figures/ridge/figure_01.png)

Each point compares the two policies on the same optimization seed. Points below zero favor corrected NSR. The figure shows whether the mean cost difference in Table 5 reflects a consistent pattern or a few costly runs. Almost all differences are positive, with larger variation in the higher-error settings. In $`n=10000,d=50,\sigma=0.1`$, the constant difference of 0.0512 passes equals two diagnostic checks; none of these runs switches before reaching the target. Across scenarios, mean NSR cost exceeds fixed-switch cost by 0.0512–1.8240 passes, including 0.0512–1.2480 passes spent on diagnostics. These are observed cost components; subtracting diagnostic cost does not change the switch times or generate a different optimization run.

### Figure 2. Corrected and full-data NSR along SGD

![Figure 2](figures/ridge/figure_02.png)

The figure asks whether the sampled diagnostic tracks the full-data NSR and whether its trigger aligns with a low-cost candidate switch. The full-data curve measures NSR at each current iterate, whereas the corrected curve uses noise and signal estimates averaged over three iterates. They often increase during early SGD, but the corrected estimate is variable, particularly at higher error. Its curve is blank before three checks or when the averaged signal estimate is nonpositive. Later SGD points show the counterfactual path if SGD continued after the online switch. Only early NSR observations are plotted; a switch line can lie outside that interval. A missing switch line indicates no actual switch before the target was reached. Full-data NSR uses a $`10^{-12}`$ denominator safeguard.

### Figure 3. Objective gap against total gradient cost

![Figure 3](figures/ridge/figure_03.png)

The curves answer how the methods spend computation before reaching the same gap. Total cost includes online checks, while scoring work is excluded. Curves end at their first hit; failures continue to the update-budget limit. In higher-error scenarios, SGD remains above the target while SVRG-based routes reach it. Several fixed and oracle curves overlap because they select the same route, or because SGD reaches the target before either planned switch. The plots show seed 601; Tables 5 and 6 summarize all eight evaluation seeds.

### 4.2 Conclusions

- **Target attainment.** Corrected NSR, the fixed switch, and pure SVRG reach the target on all eight evaluation seeds in every scenario. Pure SGD reaches the target in all four scenarios with $`\sigma=0.1`$ but has no hits within the 50-pass budget in the four scenarios with $`\sigma=2`$.

- **Total cost.** Corrected NSR has a higher mean total cost than the calibrated fixed switch in all eight scenarios. The difference ranges from 0.0512 to 1.8240 passes. At $`d=200`$ and $`\sigma=0.1`$, the difference is 1.8240 passes for $`n=2000`$ and 0.1552 passes for $`n=10000`$. The current online rule therefore provides no average cost saving over the fixed switch in these experiments.

- **Diagnostic cost.** Each check costs 0.128 passes at $`n=2000`$ and 0.0256 passes at $`n=10000`$. With $`n=10000`$, $`d=50`$, and $`\sigma=0.1`$, SGD reaches the target before the earliest permitted NSR switch. The online rule makes no switch and adds 0.0512 passes for two diagnostic checks.

- **Switch timing.** The fixed switch matches or nearly matches the grid oracle in several scenarios. In other scenarios, the difference indicates potential savings from choosing a different switch time for each run. The corrected NSR rule does not consistently achieve those savings after diagnostic cost is included.

- **Limitations and further work.** Each scenario uses one simulated dataset, and the eight evaluation seeds vary optimization and diagnostic sampling on that dataset. Step sizes, fixed switch times, and NSR thresholds are calibrated separately for each scenario. The conclusions are therefore conditional on these datasets, the candidate grids, the target accuracy, and the treatment of nonpositive signal estimates. Further experiments should use new data seeds, vary diagnostic sample size and check frequency, and test thresholds transferred between scenarios.

### References
1. Johnson, R., and Zhang, T. (2013). *Accelerating Stochastic Gradient Descent using Predictive Variance Reduction*. NeurIPS 26. https://proceedings.neurips.cc/paper/2013/hash/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Abstract.html
2. McCandlish, S., Kaplan, J., Amodei, D., and OpenAI Dota Team (2018). *An Empirical Model of Large-Batch Training*. §2.2, Eq. (2.9); Appendix A.1, Eqs. (A.1)–(A.2). https://arxiv.org/abs/1812.06162
