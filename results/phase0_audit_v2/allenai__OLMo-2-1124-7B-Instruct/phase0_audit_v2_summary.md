# Phase 0 Construct-Validity Audit v2 & Clean E3 (`allenai/OLMo-2-1124-7B-Instruct`)

- **Template-disjoint Phase 0 SHA-256:** `363b47b66a1d7365...` | Fixed `best_layer`: `{'1p': 22, '3p': 23, 'lex': 20, 'self': 5}`
- **Mid-late window:** L16–L25 (of 32 layers)

## 1. Double Dissociation (`w_1p_orth`, `w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`)

| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [95% CI]** | Peak Layer |
|---|---:|---|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.271` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.181` | **`1.000`** `[1.000, 1.000]` | L13 |
| OOD Cross `3p` ← `w_1p_orth` *(cross-referent)* | `0.542` | **`0.681`** `[0.444, 0.902]` | L10 |
| OOD Cross `3p` ← `w_1p_orth_lex` *(⊥ lex)* | `0.431` | **`0.662`** `[0.375, 0.849]` | L10 |
| OOD Unseen `3p` ← `w_3p_orth` *(mirror)* | `0.764` | **`1.000`** `[1.000, 1.000]` | L16 |
| OOD Cross `1p` ← `w_3p_orth` *(mirror cross)* | `0.722` | **`0.768`** `[0.622, 0.972]` | L26 |
| 2×2 `1p` target ← `w_1p_orth` | `0.557` | **`0.994`** `[0.983, 1.000]` | L17 |
| 2×2 `3p` distractor ← `w_1p_orth` | `0.516` | **`0.603`** `[0.462, 0.774]` | L29 |
| 2×2 **Discordant `1p`** ← `w_1p_orth` | `0.542` | **`0.985`** `[0.958, 1.000]` | L17 |
| 2×2 **Discordant `1p`** ← `w_1p_orth_lex` *(⊥ lex)* | `0.521` | **`0.981`** `[0.936, 1.000]` | L17 |
| 2×2 `3p` target ← `w_3p_orth` *(mirror)* | `0.646` | **`0.871`** `[0.790, 0.963]` | L8 |
| 2×2 `1p` distractor ← `w_3p_orth` *(mirror)* | `0.524` | **`0.799`** `[0.658, 0.918]` | L13 |
| 2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)* | `0.611` | **`0.593`** `[0.351, 0.839]` | L8 |
| Strictly Neutral (`n=60`) ← `w_1p_orth` | `0.507` | **`0.515`** `[0.358, 0.650]` | L3 |
| Strictly Neutral (`n=60`) ← `w_1p_orth_lex` | `0.524` | **`0.532`** `[0.370, 0.662]` | L3 |

- **Double-Dissociation DSI (Mid-Late):** `w_1p_orth` = **`+0.391`**, `w_1p_orth_lex` = **`+0.397`**, mirror `w_3p_orth` = **`+0.072`**.

## 2. Clean E3 Transfer (`allenai/OLMo-2-1124-7B` → `allenai/OLMo-2-1124-7B-Instruct`)

| Clean E3 Metric (Mid-Late Window) | Mean [95% CI] / Angle |
|---|---:|
| Transfer `Base w_3p` → Instruct 2×2 `1p` | **`0.965`** `[0.920, 0.998]` |
| Transfer `Base w_3p` → Instruct 2×2 `3p` | **`0.773`** `[0.638, 0.895]` |
| Transfer `Base w_3p` → Instruct **Discordant `1p`** | **`0.860`** `[0.706, 0.984]` |
| Transfer `Base w_1p_orth` → Instruct **Discordant `1p`** | **`0.994`** `[1.000, 1.000]` |
| Transfer `Base w_3p_orth` → Instruct **Discordant `3p`** | **`0.488`** `[0.264, 0.758]` |
| Angle `Base w_3p` vs `Inst w_1p_orth` | `86.0°` (min `84.3°`, max cos `0.099`) |
| Angle `Base w_3p` vs `Inst w_1p_orth_lex` | `86.0°` (min `84.0°`, max cos `0.105`) |
| Angle `Base w_1p_orth` vs `Inst w_1p_orth` | `76.9°` (min `76.0°`, max cos `0.243`) |