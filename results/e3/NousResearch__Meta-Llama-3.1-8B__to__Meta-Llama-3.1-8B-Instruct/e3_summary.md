# E3 Recruitment Results — `NousResearch/Meta-Llama-3.1-8B` → `NousResearch/Meta-Llama-3.1-8B-Instruct`

- **Layers:** 32 | **Hidden dim:** 4096 | **Phase 0 pairs:** 160
- **Random baseline (k=5 in R^4096):** angle = `88.00°`, R² = `0.122%`

## Pre-registered Metrics (Mid-to-Late Layers)
| Metric | Observed | Pre-registered Threshold | Falsifier |
|---|---:|---|---|
| Min angle `V_1p(Inst)` vs `Base V_3p (k=5)` | **72.23°** (L18) / mean 75.20° | `< 30°` | `>= 60°` |
| Explained variance `R²` in `Base V_3p (k=5)` | **9.3%** (L18) / mean 6.6% | `> 50%` | `< 20%` |
| Angle `V_1p(Inst)` vs `V_1p(Base)` (mean) | **74.38°** | — | — |
| Angle `V_1p_orth(Inst)` vs `Base V_3p (k=5)` (mean) | **81.96°** | — | — |
| Transfer `Instruct V_1p → Base 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |
| Transfer `Base V_3p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |
| Transfer `Base V_1p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |