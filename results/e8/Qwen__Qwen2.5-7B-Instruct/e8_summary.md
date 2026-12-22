# Experiment E8 — Intra-Pass Nonlinear Ignition (`Qwen/Qwen2.5-7B-Instruct`)

- **Layers:** 28 | **Items per tier:** 60 (total 240)

## Summary by Conflict Difficulty Tier

| Tier | Final Margin (logits) | Probe $\Delta\text{BIC}$ (Sig vs Lin) | Probe $\ell_0$ | Lens Group $\Delta\text{BIC}$ | Items Sig > Lin ($\Delta\text{BIC}>2$) | Items Strong ($\Delta\text{BIC}>10$) | Per-Item $\ell_0$ Median [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| **routine** | 20.32 | +15.3 | 18.7 | +93.7 | 55.0% | 0.0% | **20.38** [20.30, 20.74] |
| **easy** | 21.46 | -6.7 | 9.4 | +76.3 | 50.0% | 15.0% | **20.39** [19.91, 20.76] |
| **medium** | 8.88 | -6.7 | 9.4 | +5.1 | 93.3% | 0.0% | **20.88** [20.87, 20.89] |
| **hard** | 14.23 | -6.7 | 9.4 | +98.1 | 50.0% | 0.0% | **20.81** [20.80, 20.82] |

## H8b — Difficulty-Dependent Transition Delay
- **Spearman $\rho$ (tier vs. per-item $\ell_0$):** `+0.509` ($p = 1.65e-10$)
- **Hard − Easy median $\ell_0$ shift:** `+0.42` layers (Mann-Whitney $p = 1.48e-11$)