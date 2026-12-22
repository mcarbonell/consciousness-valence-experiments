# E3 Recruitment Results — `allenai/OLMo-2-1124-7B` → `allenai/OLMo-2-1124-7B-Instruct`

- **Layers:** 32 | **Hidden dim:** 4096 | **Phase 0 pairs:** 160
- **Random baseline (k=5 in R^4096):** angle = `88.00°`, R² = `0.122%`

## Pre-registered Metrics (Mid-to-Late Layers)
| Metric | Observed | Pre-registered Threshold | Falsifier |
|---|---:|---|---|
| Min angle `V_1p(Inst)` vs `Base V_3p (k=5)` | **73.70°** (L18) / mean 76.17° | `< 30°` | `>= 60°` |
| Explained variance `R²` in `Base V_3p (k=5)` | **7.9%** (L18) / mean 5.8% | `> 50%` | `< 20%` |
| Angle `V_1p(Inst)` vs `V_1p(Base)` (mean) | **73.02°** | — | — |
| Angle `V_1p_orth(Inst)` vs `Base V_3p (k=5)` (mean) | **84.88°** | — | — |
| Transfer `Instruct V_1p → Base 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |
| Transfer `Base V_3p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |
| Transfer `Base V_1p → Instruct 1p` (AUROC) | **1.000** | `> 0.70` | `~0.50` |