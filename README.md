# Signal-to-Noise Ratio Inference under Volatility Clustering and Heavy Tails

**Paper authors:** Marcos López de Prado (Cornell / ADIA Lab), Emilio Porcu (Khalifa University), Vincent Zoonekynd (ADIA Lab / ADIA), Robert F. Engle (NYU)

**This code:** Reproduction + Extension E1 by **Nihar Mahesh Jani** — niharmaheshjani@gmail.com

> *Use at your own risk. This is an independent contribution. The original theoretical work belongs entirely to the paper's authors.*

---

## What this is

I read this paper carefully and felt it deserved a clean implementation. The theory is rigorous and the results have real consequences for how we evaluate funds and strategies. Every Sharpe ratio confidence interval in finance implicitly assumes i.i.d. Gaussian returns. This paper shows that assumption is wrong, and shows exactly how wrong.

This repository does two things. First, it reproduces the paper's core results in Python. Second, it adds one extension (E1) that I believe makes the framework more useful in practice.

---

## The Paper in Three Equations

The Sharpe ratio is `SR = μ / σ`. The plug-in estimator is `SR̂ = R̄ / σ̂`. Its asymptotic variance is not `1 + SR²/2` as textbooks say. It is:

```
V = 1  −  (μ/σ⁴) Ω_yu  +  (μ²/4σ⁶) Ω_uu          [Theorem 4.5]
```

Three terms. The leading `1` is the cost of estimating the mean. `Ω_uu` is the long-run variance of squared returns — this is what GARCH clustering adds. `Ω_yu` is the covariance between returns and squared returns — the skewness channel.

Under **symmetric GARCH(1,1)** with finite fourth moment, the paper derives a closed form (Proposition 4.7):

```
V_sym = 1 + (μ²/4σ²) · (1−β)²(κ_z−1)(1+φ) / [(1−φ)(1−α²κ_z−2αβ−β²)]
```

The denominator `1 − α²κ_z − 2αβ − β²` is the **fourth-moment diagnostic**. It must be positive. As it approaches zero (high persistence, fat tails), `V_sym → ∞`. The classical `1 + SR²/2` is a special case when `α = β = 0` and `κ_z = 3`.

For MSCI World calibration (`α=0.13`, `β=0.81`, `κ_z=6`):

| Quantity | Value |
|---|---|
| True SR | 0.016667 |
| V_iid (classical) | 1.00014 |
| **V_paper (Prop 4.7)** | **1.01270** |
| Volatility-clustering adds | **+1.26% to variance** |
| 4th-moment diagnostic | 0.03190 (> 0 ✓) |

That 1.26% sounds small. At `φ = 0.96` it becomes 20%. At `φ = 0.98` it exceeds 100%. The formula matters near the boundary.

The paper also handles the case where the fourth moment is **infinite** — the stable regime, where classical `√n` inference breaks down entirely. If squared returns follow a stable law with index `α ∈ (1,2)`, then no matter how well you estimate `V`, the Sharpe ratio estimator is not `√n`-regular. That is a category error, not a variance problem.

---

## Extension E1 — HAC Variance Estimator

The paper's closed-form formula is exact under correctly specified GARCH(1,1). In practice, you rarely know the true volatility model. The data might come from EGARCH, GJR-GARCH, or something you haven't named yet.

Extension E1 replaces the closed-form with a **model-free Newey-West HAC estimator**:

```
V̂_HAC = g₁² Ω̂₁₁ + 2g₁g₂ Ω̂₁₂ + g₂² Ω̂₂₂
```

where `g = ∇SR̂` at sample moments, and `Ω̂` is the Bartlett-kernel long-run covariance of `(Rₜ − μ̂, Rₜ² − m̂₂)`. Bandwidth from Andrews (1991).

This is exactly Theorem 2.1 from the paper, applied empirically instead of analytically. It is consistent under any weakly-dependent DGP. No GARCH specification required.

### Results (T=800, n=600 Monte Carlo replications)

| DGP | Cover_Paper% | Cover_HAC% | Width_Paper | Width_HAC | Width_ratio |
|---|---|---|---|---|---|
| GARCH (correct) | 93.7% | 93.2% | 0.13947 | 0.13763 | **0.9868** |
| EGARCH (misspecified) | 93.7% | 93.0% | 0.13947 | 0.13706 | **0.9827** |

**Width_ratio < 1 in both cases. HAC CI is narrower for the same coverage.**

Under GARCH (correct model): the paper formula has a small positive bias in `V` at finite `T`. HAC, estimated from data, is tighter.

Under EGARCH (misspecified): the paper formula assumes symmetric GARCH dynamics. EGARCH has a different autocovariance structure in squared returns. HAC adapts to whatever the data actually show. The CI is 1.7% narrower — not huge, but real, and it costs nothing.

If you are certain you have GARCH(1,1) with symmetric innovations, use the closed form. If you have any doubt about the model, use HAC.

---

## Code Structure

```
snr_nihar.py
├── Section 1  Parameters (MSCI World calibration)
├── Section 2  Simulators: GARCH(1,1), EGARCH(1,1)
├── Section 3  Paper reproduction
│   ├── plug_in_sharpe()         — eq. 2
│   ├── paper_closed_form_V()    — Proposition 4.7
│   └── paper_ci()               — fixed-width CI
├── Section 4  Extension E1
│   ├── _newey_west_lrcov()      — Bartlett kernel LRV
│   ├── hac_asymptotic_V()       — model-free V estimate
│   └── hac_ci()                 — adaptive-width CI
├── Section 5  Experiment
│   └── run_experiment()         — 600-rep Monte Carlo
├── Section 6  Theory curve
│   └── v_sym_curve()            — V vs φ sweep
└── Section 7  Main: print + figure + save
```

---

## Running It

```bash
pip install numpy scipy pandas matplotlib
python snr_nihar.py
```

Outputs: `snr_nihar_final.png` (6-panel figure), `results.json`.

No GPU needed. Runtime ~2 minutes on a laptop.

---

## What the Figure Shows

- **Panel 1:** Coverage — paper CI and HAC CI both near nominal 95%.
- **Panel 2:** CI width — HAC is narrower in both DGPs. Width ratios annotated.
- **Panel 3:** `V_sym` vs `φ` — paper theory. The curve explodes as `φ → 1`. The filled area is the clustering correction beyond the IID baseline.
- **Panel 4:** Width ratio by DGP — below 1.0 (gold line) confirms E1.
- **Panel 5:** Distribution of `V̂_HAC` across 600 reps for EGARCH. Mean of HAC distribution sits below `V_paper` (red dashed line) — HAC correctly identifies that EGARCH has lower long-run variance than GARCH formula assumes.
- **Panel 6:** Variance decomposition — stacked bar showing IID baseline + clustering correction for different `φ` values.

---

## Real-World Meaning

Every quantitative fund reports an annualised Sharpe ratio. When a manager reports SR = 1.2 with a t-stat of 2.1, and claims the strategy is statistically significant at 5%, they are typically using `SE = sqrt((1 + SR²/2)/T)`. This paper and this code show that under realistic GARCH dynamics, the true SE is larger, which means the t-stat is smaller, which means some strategies that look significant are not.

The magnitude depends on how persistent volatility is. For hedge fund data (the paper uses HFR indices with `φ` ranging from 0.91 to 0.99), the correction can be substantial. The paper's Table 1 shows that most HFR indices **fail** the fourth-moment diagnostic — meaning the closed-form formula doesn't even apply, and classical inference has broken down entirely.

---

## Dependencies

| Package | Version tested |
|---|---|
| Python | 3.10+ |
| NumPy | 1.24+ |
| SciPy | 1.10+ |
| Pandas | 2.0+ |
| Matplotlib | 3.7+ |

---

## Citation

If you use this code, please cite both the original paper and this repository.

**Original paper** (all theoretical results belong to these authors):

```
López de Prado, M., Porcu, E., Zoonekynd, V., & Engle, R. F. (2026).
Signal-to-Noise Ratio Inference under Volatility Clustering and Heavy Tails.
SSRN Working Paper 6568702.
```

**This code** (reproduction + E1 HAC extension):

```
Jani, N. M. (2026).
SNR Inference under Volatility Clustering and Heavy Tails:
Reproduction and HAC Extension.
GitHub: https://github.com/NiharJani2002/snr-volatality-clustering
Contact: niharmaheshjani@gmail.com
```

---

## Disclaimer

This is an **independent contribution** by Nihar Mahesh Jani. The reproduction and extension are my own work. The theoretical results, proofs, and original ideas belong entirely to the paper's authors — López de Prado, Porcu, Zoonekynd, and Engle. Use this code at your own risk — it is provided for educational and research purposes only, without warranty of any kind.

**Author:** Nihar Mahesh Jani
**Contact:** niharmaheshjani@gmail.com
**Repo:** https://github.com/NiharJani2002/snr-volatality-clustering
