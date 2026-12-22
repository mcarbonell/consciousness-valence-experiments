# Phase 0 Construct-Validity Audit v2.1 — Cluster Bootstrap, `3p_ctx` & Clean E3 (`Qwen/Qwen2.5-7B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `0e92c83bb3510bee...` | Fixed `best_layer`: `{'1p': 20, '3p': 20, 'lex': 19, 'self': 4}`
- **Mid-late window:** L14–L22 (of 28 layers). All 95% CIs are **cluster-bootstrapped** on the exact reported estimand (mean per-layer AUROC).

## 1. Construct Validity (`w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`, 6 template clusters)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [Cluster 95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.785` | **`1.000`** `[1.000, 1.000]` | L21 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(cross-referent)* | `0.681` | **`0.674`** `[0.505, 0.802]` | L13 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.681` | **`0.988`** `[0.968, 1.000]` | L23 |
| 2×2 `1p` target ← `w_1p_orth_lex` | `0.821` | **`0.987`** `[0.942, 1.000]` | L21 |
| 2×2 `3p` distractor ← `w_1p_orth_lex` | `0.571` | **`0.577`** `[0.546, 0.627]` | L1 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` | `0.771` | **`0.972`** `[0.888, 1.000]` | L13 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.724` | **`0.801`** `[0.738, 0.856]` | L21 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.550` | **`0.881`** `[0.826, 0.953]` | L24 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.688` | **`0.370`** `[0.148, 0.541]` | L0 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.532` | **`0.520`** `[0.463, 0.656]` | L6 |

- **Cluster-Bootstrapped DSI (Mid-Late):** `w_1p_orth_lex` = **`+0.410`** `[+0.316, +0.454]`; mirror `w_3p_orth` = **`-0.080`** `[-0.222, +0.027]`.

## 2. Context-Trained `3p_ctx` Probe (Leave-One-Block-Out CV on Full Orthogonal `2×2`)

- `3p_ctx` → `2×2 3p` target: **`0.726`** `[0.69, 0.7826]`
- `3p_ctx` → `2×2 1p` distractor: **`0.931`** `[0.8821, 0.9875]`
- `3p_ctx` → `2×2` **Discordant `3p`**: **`0.204`** `[0.0501, 0.3526]`
- `3p_ctx` **DSI (`3p - 1p`)**: **`-0.205`** `[-0.275, -0.103]`

## 3. Clean E3 Cross-Model Transfer (`Qwen/Qwen2.5-7B` → `Qwen/Qwen2.5-7B-Instruct`)

| Clean E3 Transfer Metric (Mid-Late Window) | Mean [Cluster 95% CI] |
|---|---:|
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.997`** `[0.986, 1.000]` |
| Transfer `Base w_1p_orth_lex` → Instruct **Discordant `1p`** | **`0.996`** `[0.984, 1.000]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.924`** `[0.802, 1.000]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.177`** `[0.021, 0.366]` |