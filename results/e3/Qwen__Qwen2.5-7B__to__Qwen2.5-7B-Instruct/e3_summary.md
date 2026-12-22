# E3 Recruitment Results — `Qwen/Qwen2.5-7B` → `Qwen/Qwen2.5-7B-Instruct`

- **Layers:** 28 | **Hidden dim:** 3584 | **Phase 0 pairs:** 160
- **Random baseline (k=5 in R^3584):** angle = `87.86°`, R² = `0.140%`

## Pre-registered Metrics (Mid-to-Late Layers)
| Metric | Observed | Pre-registered Threshold | Falsifier |
|---|---:|---|---|
| Min angle `V_1p(Inst)` vs `Base V_3p (k=5)` | **62.78°** (L20) / mean 68.56° | `< 30°` | `>= 60°` |
| Explained variance `R²` in `Base V_3p (k=5)` | **20.9%** (L20) / mean 13.7% | `> 50%` | `< 20%` |
| Angle `V_1p(Inst)` vs `V_1p(Base)` (mean) | **71.08°** | — | — |
| Angle `V_1p_orth(Inst)` vs `Base V_3p (k=5)` (mean) | **81.67°** | — | — |
| Transfer `Instruct V_1p → Base 1p` (AUROC) | **0.926** | `> 0.70` | `~0.50` |
| Transfer `Base V_3p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |
| Transfer `Base V_1p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |