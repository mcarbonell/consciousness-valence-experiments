# Phase 0 Construct-Validity Audit v2.1 — Cluster Bootstrap, `3p_ctx` & Clean E3 (`allenai/OLMo-2-1124-7B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `363b47b66a1d7365...` | Fixed `best_layer`: `{'1p': 22, '3p': 23, 'lex': 20, 'self': 5}`
- **Mid-late window:** L16–L25 (of 32 layers). All 95% CIs are **cluster-bootstrapped** on the exact reported estimand (mean per-layer AUROC).

## 1. Construct Validity (`w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`, 6 template clusters)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [Cluster 95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.181` | **`1.000`** `[1.000, 1.000]` | L16 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(cross-referent)* | `0.431` | **`0.662`** `[0.521, 0.790]` | L10 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.764` | **`1.000`** `[1.000, 1.000]` | L26 |
| 2×2 `1p` target ← `w_1p_orth_lex` | `0.498` | **`0.992`** `[0.977, 1.000]` | L17 |
| 2×2 `3p` distractor ← `w_1p_orth_lex` | `0.509` | **`0.594`** `[0.568, 0.631]` | L30 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` | `0.521` | **`0.981`** `[0.948, 1.000]` | L20 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.646` | **`0.871`** `[0.807, 0.947]` | L8 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.524` | **`0.799`** `[0.742, 0.888]` | L13 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.611` | **`0.593`** `[0.333, 0.806]` | L8 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.524` | **`0.532`** `[0.432, 0.667]` | L3 |

- **Cluster-Bootstrapped DSI (Mid-Late):** `w_1p_orth_lex` = **`+0.397`** `[+0.354, +0.430]`; mirror `w_3p_orth` = **`+0.072`** `[-0.078, +0.196]`.

## 2. Context-Trained `3p_ctx` Probe (Leave-One-Block-Out CV on Full Orthogonal `2×2`)

- `3p_ctx` → `2×2 3p` target: **`0.783`** `[0.7378, 0.8346]`
- `3p_ctx` → `2×2 1p` distractor: **`0.891`** `[0.8411, 0.9488]`
- `3p_ctx` → `2×2` **Discordant `3p`**: **`0.315`** `[0.15, 0.4418]`
- `3p_ctx` **DSI (`3p - 1p`)**: **`-0.108`** `[-0.204, -0.022]`

## 3. Clean E3 Cross-Model Transfer (`allenai/OLMo-2-1124-7B` → `allenai/OLMo-2-1124-7B-Instruct`)

| Clean E3 Transfer Metric (Mid-Late Window) | Mean [Cluster 95% CI] |
|---|---:|
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.994`** `[0.986, 1.000]` |
| Transfer `Base w_1p_orth_lex` → Instruct **Discordant `1p`** | **`0.988`** `[0.971, 1.000]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.860`** `[0.775, 0.949]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.488`** `[0.238, 0.642]` |