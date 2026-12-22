# Experiment E8 — Intra-Pass Nonlinear Ignition (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

- **Layers:** 32 | **Items per tier:** 60 (total 240)

## Summary by Conflict Difficulty Tier

| Tier | Final Margin (logits) | Probe $\Delta\text{BIC}$ (Sig vs Lin) | Probe $\ell_0$ | Lens Group $\Delta\text{BIC}$ | Items Sig > Lin ($\Delta\text{BIC}>2$) | Items Strong ($\Delta\text{BIC}>10$) | Per-Item $\ell_0$ Median [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| **routine** | 7.57 | +22.9 | 13.2 | +30.8 | 73.3% | 31.7% | **16.67** [15.31, 16.71] |
| **easy** | 7.35 | -6.9 | 10.8 | +66.6 | 75.0% | 0.0% | **14.48** [14.43, 16.77] |
| **medium** | 2.03 | -6.9 | 10.8 | -5.6 | 0.0% | 0.0% | **14.45** [14.40, 14.47] |
| **hard** | 2.74 | -6.9 | 10.8 | +17.7 | 71.7% | 25.0% | **14.85** [14.74, 14.96] |

## H8b — Difficulty-Dependent Transition Delay
- **Spearman $\rho$ (tier vs. per-item $\ell_0$):** `-0.413` ($p = 9.46e-08$)
- **Hard − Easy median $\ell_0$ shift:** `+0.37` layers (Mann-Whitney $p = 3.98e-01$)