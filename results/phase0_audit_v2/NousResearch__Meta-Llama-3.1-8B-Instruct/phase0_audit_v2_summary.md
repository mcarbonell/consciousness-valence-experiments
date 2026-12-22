# Phase 0 Construct-Validity Audit v2 & Clean E3 (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `7cd170988ec06cbe...` | Fixed `best_layer`: `{'1p': 15, '3p': 22, 'lex': 16, 'self': 12}`
- **Mid-late window:** L16–L25 (of 32 layers)

## 1. Double Dissociation (`w_1p_orth`, `w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.757` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.750` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Cross `3p` ← `w_1p_orth` *(cross-referent)* | `0.812` | **`0.793`** `[0.578, 0.965]` | L16 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.715` | **`0.780`** `[0.542, 0.950]` | L16 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.583` | **`0.997`** `[1.000, 1.000]` | L19 |
| OOD Cross `1p` ← `w_3p_orth` *(mirror cross)* | `0.382` | **`0.556`** `[0.371, 0.837]` | L30 |
| 2×2 `1p` target ← `w_1p_orth` | `0.885` | **`0.987`** `[0.965, 1.000]` | L16 |
| 2×2 `3p` distractor ← `w_1p_orth` | `0.601` | **`0.593`** `[0.434, 0.754]` | L1 |
| 2×2 **Discordant `1p`** ← `w_1p_orth` | `0.799` | **`0.960`** `[0.895, 1.000]` | L11 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` *(⊥ lex)* | `0.806` | **`0.953`** `[0.847, 1.000]` | L13 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.604` | **`0.768`** `[0.630, 0.891]` | L6 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.432` | **`0.911`** `[0.847, 0.986]` | L28 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.660` | **`0.294`** `[0.089, 0.483]` | L7 |
| Strictly Neutral (`n=60`) ← `w_1p_orth` | `0.590` | **`0.543`** `[0.406, 0.685]` | L0 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.557` | **`0.549`** `[0.411, 0.689]` | L2 |

- **Double-Dissociation DSI (Mid-Late):** `w_1p_orth` = **`+0.395`**, `w_1p_orth_lex` = **`+0.398`**, mirror `w_3p_orth` = **`-0.142`**.

## 2. Clean E3 Transfer (`NousResearch/Meta-Llama-3.1-8B` → `NousResearch/Meta-Llama-3.1-8B-Instruct`)

| Clean E3 Metric (Mid-Late Window) | Mean [95% CI] / Angle |
|---|---:|
| Transfer `Base w_3p` → Instruct 2×2 `1p` | **`0.981`** `[0.950, 1.000]` |
| Transfer `Base w_3p` → Instruct 2×2 `3p` | **`0.704`** `[0.552, 0.844]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.922`** `[0.804, 1.000]` |
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.880`** `[0.667, 0.985]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.377`** `[0.167, 0.652]` |
| Angle `Base w_3p` vs `Inst w_1p_orth` | `84.7°` (min `84.1°`, max cos `0.102`) |
| Angle `Base w_3p` vs `Inst w_1p_orth_lex` | `84.9°` (min `84.5°`, max cos `0.096`) |
| Angle `Base w_1p_orth` vs `Inst w_1p_orth` | `75.6°` (min `74.2°`, max cos `0.273`) |