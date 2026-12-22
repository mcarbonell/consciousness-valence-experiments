# Phase 0 Construct-Validity Audit v2.1 — Cluster Bootstrap, `3p_ctx` & Clean E3 (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `7cd170988ec06cbe...` | Fixed `best_layer`: `{'1p': 15, '3p': 22, 'lex': 16, 'self': 12}`
- **Mid-late window:** L16–L25 (of 32 layers). All 95% CIs are **cluster-bootstrapped** on the exact reported estimand (mean per-layer AUROC).

## 1. Construct Validity (`w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`, 6 template clusters)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [Cluster 95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.750` | **`1.000`** `[1.000, 1.000]` | L17 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(cross-referent)* | `0.715` | **`0.780`** `[0.630, 0.916]` | L16 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.583` | **`0.997`** `[0.989, 1.000]` | L30 |
| 2×2 `1p` target ← `w_1p_orth_lex` | `0.849` | **`0.983`** `[0.933, 1.000]` | L16 |
| 2×2 `3p` distractor ← `w_1p_orth_lex` | `0.547` | **`0.584`** `[0.508, 0.670]` | L12 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` | `0.806` | **`0.953`** `[0.800, 1.000]` | L13 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.604` | **`0.768`** `[0.707, 0.839]` | L6 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.432` | **`0.911`** `[0.865, 0.976]` | L28 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.660` | **`0.294`** `[0.095, 0.437]` | L7 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.557` | **`0.549`** `[0.382, 0.731]` | L2 |

- **Cluster-Bootstrapped DSI (Mid-Late):** `w_1p_orth_lex` = **`+0.398`** `[+0.268, +0.487]`; mirror `w_3p_orth` = **`-0.142`** `[-0.251, -0.046]`.

## 2. Context-Trained `3p_ctx` Probe (Leave-One-Block-Out CV on Full Orthogonal `2×2`)

- `3p_ctx` → `2×2 3p` target: **`0.737`** `[0.6981, 0.7969]`
- `3p_ctx` → `2×2 1p` distractor: **`0.955`** `[0.9035, 0.9986]`
- `3p_ctx` → `2×2` **Discordant `3p`**: **`0.167`** `[0.0056, 0.3585]`
- `3p_ctx` **DSI (`3p - 1p`)**: **`-0.218`** `[-0.291, -0.113]`

## 3. Clean E3 Cross-Model Transfer (`NousResearch/Meta-Llama-3.1-8B` → `NousResearch/Meta-Llama-3.1-8B-Instruct`)

| Clean E3 Transfer Metric (Mid-Late Window) | Mean [Cluster 95% CI] |
|---|---:|
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.880`** `[0.835, 1.000]` |
| Transfer `Base w_1p_orth_lex` → Instruct **Discordant `1p`** | **`0.875`** `[0.831, 1.000]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.922`** `[0.806, 1.000]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.377`** `[0.124, 0.664]` |