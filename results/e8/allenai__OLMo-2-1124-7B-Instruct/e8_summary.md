# Experiment E8 — Intra-Pass Nonlinear Ignition (`allenai/OLMo-2-1124-7B-Instruct`)

- **Layers:** 32 | **Items per tier:** 60 (total 240)

## Summary by Conflict Difficulty Tier

| Tier | Final Margin (logits) | Probe $\Delta\text{BIC}$ (Sig vs Lin) | Probe $\ell_0$ | Lens Group $\Delta\text{BIC}$ | Items Sig > Lin ($\Delta\text{BIC}>2$) | Items Strong ($\Delta\text{BIC}>10$) | Per-Item $\ell_0$ Median [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| **routine** | 4.19 | +52.8 | 9.7 | +37.3 | 78.3% | 76.7% | **15.76** [15.61, 16.05] |
| **easy** | 5.18 | -6.9 | 10.8 | +8.2 | 56.7% | 50.0% | **15.74** [15.73, 15.76] |
| **medium** | 3.44 | -6.9 | 10.8 | +7.4 | 100.0% | 50.0% | **20.86** [16.11, 25.60] |
| **hard** | 1.96 | -6.9 | 10.8 | +28.7 | 75.0% | 75.0% | **15.95** [15.93, 15.96] |

## H8b — Difficulty-Dependent Transition Delay
- **Spearman $\rho$ (tier vs. per-item $\ell_0$):** `+0.085` ($p = 2.31e-01$)
- **Hard − Easy median $\ell_0$ shift:** `+0.20` layers (Mann-Whitney $p = 8.13e-01$)