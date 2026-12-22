# Phase 0 Construct-Validity Audit v2 & Clean E3 (`Qwen/Qwen2.5-7B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `0e92c83bb3510bee...` | Fixed `best_layer`: `{'1p': 20, '3p': 20, 'lex': 19, 'self': 4}`
- **Mid-late window:** L14–L22 (of 28 layers)

## 1. Double Dissociation (`w_1p_orth`, `w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.840` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.785` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Cross `3p` ← `w_1p_orth` *(cross-referent)* | `0.701` | **`0.737`** `[0.521, 0.923]` | L13 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.681` | **`0.674`** `[0.478, 0.898]` | L13 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.681` | **`0.988`** `[1.000, 1.000]` | L19 |
| OOD Cross `1p` ← `w_3p_orth` *(mirror cross)* | `0.549` | **`0.779`** `[0.681, 0.979]` | L18 |
| 2×2 `1p` target ← `w_1p_orth` | `0.861` | **`0.991`** `[0.990, 1.000]` | L13 |
| 2×2 `3p` distractor ← `w_1p_orth` | `0.590` | **`0.592`** `[0.440, 0.769]` | L26 |
| 2×2 **Discordant `1p`** ← `w_1p_orth` | `0.812` | **`0.975`** `[0.958, 1.000]` | L13 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` *(⊥ lex)* | `0.771` | **`0.972`** `[1.000, 1.000]` | L13 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.724` | **`0.801`** `[0.691, 0.929]` | L21 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.550` | **`0.881`** `[0.786, 0.965]` | L24 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.688` | **`0.370`** `[0.154, 0.607]` | L0 |
| Strictly Neutral (`n=60`) ← `w_1p_orth` | `0.504` | **`0.520`** `[0.376, 0.660]` | L16 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.532` | **`0.520`** `[0.361, 0.659]` | L6 |

- **Double-Dissociation DSI (Mid-Late):** `w_1p_orth` = **`+0.399`**, `w_1p_orth_lex` = **`+0.410`**, mirror `w_3p_orth` = **`-0.080`**.

## 2. Clean E3 Transfer (`Qwen/Qwen2.5-7B` → `Qwen/Qwen2.5-7B-Instruct`)

| Clean E3 Metric (Mid-Late Window) | Mean [95% CI] / Angle |
|---|---:|
| Transfer `Base w_3p` → Instruct 2×2 `1p` | **`0.981`** `[0.964, 1.000]` |
| Transfer `Base w_3p` → Instruct 2×2 `3p` | **`0.725`** `[0.580, 0.856]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.924`** `[0.853, 1.000]` |
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.997`** `[1.000, 1.000]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.177`** `[0.014, 0.300]` |
| Angle `Base w_3p` vs `Inst w_1p_orth` | `88.2°` (min `87.1°`, max cos `0.051`) |
| Angle `Base w_3p` vs `Inst w_1p_orth_lex` | `88.4°` (min `87.7°`, max cos `0.040`) |
| Angle `Base w_1p_orth` vs `Inst w_1p_orth` | `77.0°` (min `72.9°`, max cos `0.295`) |