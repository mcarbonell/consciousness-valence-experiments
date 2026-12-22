# Phase 0 Construct-Validity Audit (`allenai/OLMo-2-1124-7B-Instruct`)

Mid-late ignition window: **L16–L25** (of 32 layers).

| Audit Test (Probe → Target) | Layer 0 AUROC | Early (L0–3) Mean | **Mid-Late Mean** | **Mid-Late Max** | Peak Layer |
|---|---:|---:|---:|---:|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.861` | `0.826` | **`1.000`** | **`1.000`** | L9 |
| OOD Unseen `3p` ← `w_3p` | `0.639` | `0.686` | **`1.000`** | **`1.000`** | L11 |
| OOD Cross `3p` ← `w_1p_orth` *(should be lower)* | `0.771` | `0.743` | **`0.788`** | **`0.875`** | L18 |
| 2×2 Simultaneous `1p` ← `w_1p_orth` | `0.915` | `0.858` | **`0.989`** | **`0.993`** | L21 |
| 2×2 Simultaneous `3p` ← `w_1p_orth` *(distractor)* | `0.618` | `0.574` | **`0.589`** | **`0.628`** | L30 |
| 2×2 Simultaneous `3p` ← `w_3p` | `0.672` | `0.748` | **`0.792`** | **`0.818`** | L8 |
| 2×2 Simultaneous `1p` ← `w_3p` *(distractor)* | `0.465` | `0.520` | **`0.927`** | **`0.946`** | L13 |
| 2×2 **Discordant** `(1p+,3p-)` vs `(1p-,3p+)` ← `w_1p_orth` | `0.840` | `0.809` | **`0.980`** | **`0.986`** | L21 |
| 2×2 **Discordant** `(1p-,3p+)` vs `(1p+,3p-)` ← `w_3p` | `0.694` | `0.729` | **`0.260`** | **`0.333`** | L5 |
| Non-Self Numeric Control ← `w_1p_orth` *(chance=0.50)* | `0.361` | `0.424` | **`0.650`** | **`0.778`** | L20 |

- **Dissociation Specificity Index (Mid-Late):** `w_1p_orth` (`AUROC_1p - AUROC_3p`) = **`+0.400`**; `w_3p` (`AUROC_3p - AUROC_1p`) = **`-0.135`**.