# Extreme Risks in Finance: Rare-Event Simulation for Option Portfolios

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-success)

Applied laboratory project (MODAL *Random Numerical Simulation for Rare Events*, APM_43M02_EP) at **École Polytechnique**, supervised by **Clément Rey**, June 2025.
Authors: **Frank Dzikouk**, Christel Astride Mallo Poundi ([@astride11](https://github.com/astride11)).

📄 **Full report (in French):** [`Rapport_SNA.pdf`](Rapport_SNA.pdf) · 📓 **Code:** [`Notebook.ipynb`](Notebook.ipynb)

---

## TL;DR

How likely is an option portfolio to lose (or gain) an extreme amount, and what is its **Value-at-Risk** at levels like $`10^{-4}`$ or $`10^{-7}`$?
Naive Monte Carlo cannot answer: with $`10^5`$ samples it simply never observes an event of probability $`10^{-7}`$ and returns **0**.
We implement and benchmark the main **rare-event simulation** techniques, **importance sampling** and **splitting** methods, against exact values, and apply them to portfolios of European options on 10 underlyings.

| Method | Strength | Limitation |
|---|---|---|
| Naive Monte Carlo | Simple, reliable for non-rare events | Returns 0 for rare events, empty confidence interval |
| Importance sampling (drift change, Esscher) | Very low variance when the shift is well chosen | Needs a good tilt parameter; ill-suited to symmetric portfolios |
| Splitting by rejection | Conceptually simple | Too slow when the event is very rare |
| MCMC splitting | Reaches very small probabilities at reasonable cost | Tuning of levels; confidence intervals harder (dependent samples) |
| **Last-particle algorithm** | Very efficient for extreme probabilities *and* quantiles, computable confidence interval, few parameters | More involved to implement |

---

## 1. Setting

Each underlying follows a geometric Brownian motion (zero interest rate):

```math
S_t = S_0 \exp\!\left(-\tfrac{1}{2}\sigma^2 t + \sigma W_t\right).
```

An **unhedged portfolio** of European options on $`I_0`$ underlyings is worth

```math
V_t = \sum_{i=1}^{I_0} \alpha_i\, \mathrm{Call}_i(t, S^i_t) + \beta_i\, \mathrm{Put}_i(t, S^i_t),
```

with Black-Scholes prices. We estimate:

- **rare-event probabilities** $`\mathbb{P}(V_T \ge s)`$ or $`\mathbb{P}(V_T \le s)`$ for extreme thresholds $`s`$;
- **extreme quantiles** $`q_\alpha`$ such that $`\mathbb{P}(V_T \ge q_\alpha) = \alpha`$, i.e. Value-at-Risk at levels $`\alpha = 10^{-4}`$ to $`10^{-7}`$.

**Portfolios studied** ($`I_0 = 10`$, $`S_0 = K = 100`$, $`\sigma = 0.5`$, $`T = 1`$):

| Portfolio | Composition |
|---|---|
| Long | $`\alpha_i = 10`$, $`\beta_i = 5`$ on all 10 assets |
| Short | $`\alpha_i = -10`$, $`\beta_i = -5`$ on all 10 assets |
| Mixed | short on assets 1 to 5, long on assets 6 to 10 |

The law of $`V_T`$ is unknown for these portfolios. To **validate** the estimators we also build a **test portfolio** (one long call, one short put) whose terminal value is $`V_T = S_T - K`$, so that every probability and quantile is known in closed form.

![Distribution of the mixed portfolio](figures/portfolio_distribution.png)

## 2. Methods

**Importance sampling.** Simulate under a tilted measure that makes the rare event frequent, then reweight by the likelihood ratio. Two tilts are implemented: a **drift change** $`W_t \to W_t + \mu t`$ (Girsanov) and an **Esscher transform** of the log-return. The tilt is chosen so that $`\mathbb{E}^{\mathbb{Q}}[V_T] = s`$, which centres the simulated distribution on the threshold:

![Importance sampling shifts the distribution onto the threshold](figures/importance_sampling_shift.png)

**Splitting.** Write the rare event as a sequence of nested, less rare events $`\{V_T \ge L_1\} \supset \{V_T \ge L_2\} \supset \dots`$ and estimate each conditional probability. Three variants are implemented:
- splitting **by rejection**;
- **MCMC splitting**, where particles are moved by a reversible Gaussian kernel $`W \mapsto \rho W + \sqrt{1-\rho^2}\, W'`$ that preserves the Brownian law;
- the **last-particle algorithm** (adaptive multilevel splitting): at each step the lowest particle is killed and resampled above the current level. The number of steps $`J_n`$ follows a Poisson law, which yields the unbiased estimator $`\hat p = (1 - 1/n)^{J_n}`$ and an explicit confidence interval. The same algorithm returns extreme **quantiles**.

## 3. Results

### Validation on the test portfolio (exact values known)

| Event | Exact | Naive MC | IS (drift) | IS (Esscher) | Last particle |
|---|---|---|---|---|---|
| $`\mathbb{P}(V_T \ge 0)`$ | $`4.01 \times 10^{-1}`$ | $`4.03 \times 10^{-1}`$ | $`3.98 \times 10^{-1}`$ | $`3.99 \times 10^{-1}`$ | $`3.98 \times 10^{-1}`$ |
| $`\mathbb{P}(V_T \ge 200)`$ | $`7.20 \times 10^{-3}`$ | $`7.12 \times 10^{-3} \pm 5.2 \times 10^{-4}`$ | $`7.12 \times 10^{-3} \pm 7.8 \times 10^{-5}`$ | $`7.18 \times 10^{-3} \pm 7.9 \times 10^{-5}`$ | $`8.38 \times 10^{-3} \pm 1.1 \times 10^{-3}`$ |
| $`\mathbb{P}(V_T \ge 900)`$ | $`6.01 \times 10^{-7}`$ | | | | $`7.50 \times 10^{-7} \pm 1.7 \times 10^{-7}`$ |
| $`\mathbb{P}(V_T \ge 1000)`$ | $`2.26 \times 10^{-7}`$ | **0** | $`2.258 \times 10^{-7} \pm 3.5 \times 10^{-9}`$ | $`2.266 \times 10^{-7} \pm 3.5 \times 10^{-9}`$ | |

(IS and naive MC with $`10^5`$ samples; ± are 95% half-widths. At the 900 threshold, MCMC splitting gives $`4.86 \times 10^{-7}`$ with 95% CI $`[2.9, 8.2] \times 10^{-7}`$, while splitting by rejection had to be stopped after 2 minutes.)

At $`\mathbb{P} \approx 10^{-7}`$, naive Monte Carlo returns 0, whereas importance sampling recovers the exact value **within 0.1%** (95% confidence half-width of 1.5%), using the same budget.

### Extreme quantile with the last-particle algorithm

On the test portfolio at level $`\alpha = 10^{-7}`$, the algorithm estimates $`q_\alpha = 1102`$ (95% CI $`[1077, 1102]`$) against an exact value of **1087.8**. Each point below is one adaptive level $`L_j`$:

![Last-particle quantile estimation](figures/last_particle_quantile.png)

On the 10-asset portfolios, it gives the upper $`10^{-4}`$ quantile of $`V_T`$ in about 9,200 iterations with 1,000 particles:

| Portfolio | $`q_{10^{-4}}`$ | 95% CI |
|---|---|---|
| Long | 10,327 | [10,178; 10,327] |
| Short | −737 | [−752; −737] |
| Mixed | 6,519 | [6,380; 6,519] |

### Takeaways

1. Naive Monte Carlo is useless beyond probabilities of order $`1/n`$: a variance-reduction or splitting method is mandatory for VaR at extreme levels.
2. **Importance sampling** is the most accurate method when a good tilt exists (one-directional exposure), but it struggles on **symmetric portfolios**, where the risk does not come from a single direction of the underlyings.
3. **Adaptive splitting** (last particle) needs almost no tuning, handles any portfolio structure, and returns both probabilities and quantiles with confidence intervals.

## Repository structure

```
.
├── Notebook.ipynb     # all implementations and experiments
├── Rapport_SNA.pdf    # full report with derivations (French)
├── figures/           # figures used in this README
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/FrankDZIKOUK/Extreme-Risks-in-Finance.git
cd Extreme-Risks-in-Finance
pip install -r requirements.txt
jupyter notebook Notebook.ipynb
```

Results are reproducible: the notebook fixes the NumPy seed when `will = True` (default). Set `will = False` to draw new samples at each run.

## References

1. A. Guyader, N. Hengartner, E. Matzner-Løber. *Simulation and Estimation of Extreme Quantiles and Extreme Probabilities.* Applied Mathematics & Optimization, 2011.
2. D. Egloff, M. Leippold. *Quantile estimation with adaptive importance sampling.* The Annals of Statistics, 2010.
3. T. Lelièvre. *Splitting methods for rare event simulations* and *Méthodes adaptatives multi-niveaux*, lecture notes.
