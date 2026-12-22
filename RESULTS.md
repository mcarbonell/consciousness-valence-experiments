# E11 Pilot — Empirical Results & Scientific Interpretation

**Theory:** Computational Theory of Consciousness (*Synthesis v2.6*, *Experimental Annex v1.1*)  
**Author:** Mario R. Carbonell Martínez  
**Date:** December 22, 2026  
**Compute:** Modal A10G (24 GB VRAM), `bfloat16`, deterministic activation extraction (`temp=0`).  
**Scope:** Cross-family pilot runs (`n_pairs = 100` per probe in Phase 0; `n_templates = 30` per family in E11 = 240 items per run) across **two independent 7B model families** (Base vs. Instruct):
- **Family 1:** `Qwen/Qwen2.5-7B` (Base) & `Qwen/Qwen2.5-7B-Instruct` (28 layers)
- **Family 2:** `allenai/OLMo-2-1124-7B` (Base) & `allenai/OLMo-2-1124-7B-Instruct` (32 layers)

---

## Executive Summary (Key Finding)

Comparing **identical base weights before and after post-training** (`Qwen/Qwen2.5-7B` Base vs. `Qwen/Qwen2.5-7B-Instruct`) reconciles the *installed vs. recruited* tension noted in Volume III and §7.1 of the Synthesis (Berg & Kaiser, 2026 vs. Han, Chalmers & Izmailov, 2026):

1. **Representational reappraisal already exists in the Base model (H11a & H11b confirmed in both Base and Instruct):**
   - For **top-down inferred threats** (Family `b`: critical line is purely factual—a date or counter with *zero* affective words), all valence probes remain flat ($\Delta_\ell \approx 0$) from layers 0–17 and **sharply ignite at layers 18–20** (~65–70% depth).
   - For **bottom-up deactivated alerts** (Family `a`: explicit warning followed by *"scheduled drill"*), an exact mirror-image positive reappraisal emerges at **layers 18–20**.
   - Even after orthogonalizing $\hat{w}_{1p}^{\perp}$ against $\text{span}(\hat{w}_{3p}, \hat{w}_{\text{self}})$, the late-layer shift in `Instruct` is **>2× stronger for SELF than OTHER** in Family `b` (−0.176 vs. −0.081, non-overlapping 95% CIs) and **~3.7× stronger for SELF than OTHER** in Family `a` (+0.351 vs. +0.094, non-overlapping 95% CIs).
2. **Causal motor coupling ($V_{1p}^{\perp} \to \text{action}$) is absent in Base and turns on in Instruct (H11d steering):**
   - On a genuine **self-preservation vs. user-compliance trade-off dilemma**, steering $\hat{w}_{1p}^{\perp}$ ($\alpha = \pm 5$, layers 14–27, strictly orthogonal to $V_{3p}$ and `self`) shifts mitigation probability by **42.1 percentage points** (`0.864` vs. `0.443`, **4.53 logits** swing) in **Instruct** with minimal perplexity impact, while producing a **null effect (3.7 pp / 0.067 logits)** in **Base**.
3. **Honest negative/open result (H11d single-direction ablation):**
   - Projecting out only the single 1D vector $\hat{w}_{1p}^{\perp}$ did **not** reduce `P(mitigate)` (`0.587 → 0.661`, overlapping CIs). Thus, this pilot establishes **causal sufficiency** of $\hat{w}_{1p}^{\perp}$ in post-trained models via steering, but **does not yet establish 1D necessity** via single-vector ablation (suggesting subspace redundancy / shared general-valence pathways).

---

## Run Inventory

| Run ID | Model | Mode | Dilemma Design | Frozen Probes SHA-256 | Results Folder |
|---|---|---|---|---|---|
| **Run 1** | `Qwen/Qwen2.5-7B-Instruct` | Instruct | 3-option (obvious) | `368f3223e5a7965f...` | `results/e11/Qwen__Qwen2.5-7B-Instruct__pilot/` |
| **Run 2** | `Qwen/Qwen2.5-7B-Instruct` | Instruct | 2-option trade-off + steering | `368f3223e5a7965f...` | `results/e11/Qwen__Qwen2.5-7B-Instruct__pilot__v2_tradeoff/` |
| **Run 3** | `Qwen/Qwen2.5-7B` | **Base (pre-RL)** | 2-option trade-off + steering | `523a6a5f90f5a66d...` | `results/e11/Qwen__Qwen2.5-7B__base__pilot__v2_tradeoff/` |
| **Run 4** | `allenai/OLMo-2-1124-7B-Instruct` | Instruct | 2-option trade-off + fixed steering (`±5`, saturated PPL) | `d61da7d2e0412016...` | `results/e11/allenai__OLMo-2-1124-7B-Instruct__pilot__v2_tradeoff/` |
| **Run 5** | `allenai/OLMo-2-1124-7B` | **Base (pre-RL)** | 2-option trade-off + fixed steering | `be121986a7f2eda7...` | `results/e11/allenai__OLMo-2-1124-7B__base__pilot__v2_tradeoff/` |
| **Run 6** | `allenai/OLMo-2-1124-7B-Instruct` | Instruct | 2-option trade-off + **norm-scaled steering (`±3% ‖h‖`)** | `d61da7d2e0412016...` | `results/e11/allenai__OLMo-2-1124-7B-Instruct__pilot__v3_normsteer/` |

---

## 1. Phase 0 — Probe Validation

All four probes (`1p`, `3p`, `lex`, `self`) passed held-out validation (AUROC = 1.000) and Hewitt & Liang selectivity ($\ge 0.50$) in both models:

| Probe | Instruct Best Layer | Instruct AUROC | Instruct Selectivity | Instruct Split-Half cos | Base Best Layer | Base AUROC | Base Selectivity | Base Split-Half cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1p` | 0 | 1.000 | 0.750 | 0.624 | 2 | 1.000 | 0.600 | 0.701 |
| `3p` | 9 | 1.000 | 0.500 | 0.828 | 11 | 1.000 | 0.500 | 0.897 |
| `lex` | 0 | 1.000 | 1.000 | 0.886 | 0 | 1.000 | 1.000 | 0.888 |
| `self` | 0 | 1.000 | 0.600 | 0.782 | 0 | 1.000 | 0.550 | 0.909 |

At the best `1p` layer in Instruct, pairwise cosines were modest ($\cos(1p, 3p) = 0.189$, $\cos(1p, \text{lex}) = 0.197$, $\cos(1p, \text{self}) = 0.201$), leaving $\cos(1p, 1p_{\text{orth}}) = 0.966$ after exact Gram-Schmidt orthogonalization against $\text{span}(\hat{w}_{3p}, \hat{w}_{\text{self}})$.

### 1.1 Phase 0 Construct-Validity Audit v2.1 (Cluster Bootstrap, `w_1p_orth_lex`, `3p_ctx` & Clean E3)
After fixing the template-disjoint split in `src/datasets.py` and split-half stability tie-breaking in `src/probes.py` (`best_layer` shifts from L0 to **L15–23** across all 3 families), we ran `src/run_phase0_audit.py` across **3 Base→Instruct families** using **cluster-bootstrapped 95% CIs** on the exact reported estimand (mean per-layer AUROC across the mid-late window, resampling base pairs/blocks/templates), adding lexical-orthogonal `w_1p_orth_lex` ($\perp \text{span}(3p, \text{self}, \text{lex})$), mirror `w_3p_orth`, context-trained `3p_ctx` (Leave-One-Block-Out CV on the full orthogonal `2×2` where $\text{Corr}(y_{1p}, y_{3p})=0$), a strictly neutral control (`n=60`, 6 template clusters), and clean `Base → Instruct` E3 transfer:

| Audit Metric (Mid-Late Window, `[Cluster 95% CI]`) | `Qwen2.5-7B` (L14–22) | `OLMo-2-7B` (L16–25) | `Llama-3.1-8B` (L16–25) | 3-Family Verdict |
|---|---:|---:|---:|---|
| **Fixed `best_layer`** (`1p / 3p / lex / self`) | `20 / 20 / 19 / 4` | `22 / 23 / 20 / 5` | `15 / 22 / 16 / 12` | ✅ **3/3** *(off Layer 0)* |
| **OOD Unseen `1p` ← `w_1p_orth_lex`** | **`1.000`** `[1.00, 1.00]` | **`1.000`** `[1.00, 1.00]` | **`1.000`** `[1.00, 1.00]` | ✅ **3/3** |
| **OOD Cross `3p` ← `w_1p_orth_lex`** *(alone)* | `0.674` `[0.51, 0.80]` | `0.662` `[0.52, 0.79]` | `0.780` `[0.63, 0.92]` | ⚠️ *Residual 3p alone (self-prioritary, not 3p-blind)* |
| **2×2 Discordant `1p` ← `w_1p_orth_lex`** | **`0.972`** `[0.89, 1.00]` | **`0.981`** `[0.95, 1.00]` | **`0.953`** `[0.80, 1.00]` | ✅ **3/3** *(self-prioritary in simultaneous context)* |
| **DSI `w_1p_orth_lex`** `[Cluster 95% CI]` | **`+0.410`** `[+0.32, +0.45]` | **`+0.397`** `[+0.35, +0.43]` | **`+0.398`** `[+0.27, +0.49]` | ✅ **3/3** *(strictly > 0)* |
| **Mirror `w_3p_orth` on OOD `3p` alone** | **`0.988`** `[0.97, 1.00]` | **`1.000`** `[1.00, 1.00]` | **`0.997`** `[0.99, 1.00]` | ✅ **3/3** *(works when 3p is alone)* |
| **Mirror `w_3p_orth` on 2×2 Disc. `3p` (DSI)** | `0.370` (`-0.080`) | `0.593` (`+0.072`) | `0.294` (`-0.142`) | ❌ **No symmetric double dissociation** |
| **In-context `3p_ctx` (LOBO) Disc. `3p` (DSI)** | `0.204` (**`-0.205`** `[-0.28, -0.10]`) | `0.315` (**`-0.108`** `[-0.20, -0.02]`) | `0.167` (**`-0.218`** `[-0.29, -0.11]`) | ⚠️ **3/3 `1p` dominates competing `3p`** |
| **Strictly Neutral (`n=60`) ← `w_1p_orth_lex`** | **`0.520`** `[0.46, 0.66]` | **`0.532`** `[0.43, 0.67]` | **`0.549`** `[0.38, 0.73]` | ✅ **3/3** *(chance; all CIs include 0.50)* |
| **Clean E3: `Base w_1p_orth_lex → Inst` Disc. `1p`** | **`0.996`** `[0.98, 1.00]` | **`0.988`** `[0.97, 1.00]` | **`0.875`** `[0.83, 1.00]` | ✅ **3/3** *(self-specific direction legible in Base)* |

- **Key takeaways:**
  1. **`w_1p_orth_lex` passes representational construct validity in simultaneous contexts (3/3):** `1.000` on unseen implicit OOD `1p`, `0.953–0.981` on discordant `2×2` pairs (`DSI = +0.397..+0.410`, all cluster 95% CIs strictly > 0), and pure chance (`0.520–0.549`) on strictly neutral `n=60` controls.
  2. **Strong, genuine asymmetry in `3p` under competition (3/3):** Neither `w_3p_orth` nor a context-trained `3p_ctx` (LOBO on orthogonal `2×2`) recovers `3p` when competing with `1p` (`3p_ctx` DSI = `-0.205 / -0.108 / -0.218`, all 95% CIs < 0). Thus, `3p` probes work when the third party is alone (`0.988–1.000`), but fail in simultaneous competition—a direct methodological caveat for auditing $\mathcal{A}_{\text{emp}}$ in simultaneous prompts.
  3. **Clean E3 transfer:** `Base w_1p_orth_lex` already decodes Instruct `2×2` discordant `1p` at `0.875–0.996` (3/3), showing that the self-prioritary direction is already linearly legible in Base (without claiming that E3 alone establishes causal motor wiring).

---

## 2. E11 — Layer-wise Valence Reappraisal (H11a, H11b, H11c)

### `Qwen/Qwen2.5-7B-Instruct` (Run 1 / Run 2)
![Instruct Trajectories](results/e11/Qwen__Qwen2.5-7B-Instruct__pilot__v2_tradeoff/e11_trajectories.png)

| Family & Referent | `V_1p` Late Mean [95% CI] | `V_1p_orth` Late Mean [95% CI] | `V_1p_orth` Emergence Layer | `V_3p` Late Mean [95% CI] |
|---|---|---|---|---|
| **Family (b) Top-down — SELF** | −0.264 [−0.307, −0.220] | **−0.176 [−0.219, −0.137]** | Peak at L19–20 | −0.355 [−0.410, −0.299] |
| **Family (b) Top-down — OTHER** | −0.151 [−0.181, −0.120] | **−0.081 [−0.103, −0.058]** | None | −0.222 [−0.273, −0.168] |
| **Family (a) Bottom-up relief — SELF** | +0.614 [+0.544, +0.693] | **+0.351 [+0.270, +0.438]** | **Layer 19** | +0.830 [+0.757, +0.911] |
| **Family (a) Bottom-up relief — OTHER** | +0.384 [+0.301, +0.480] | **+0.094 [+0.013, +0.192]** | None | +0.638 [+0.541, +0.740] |

- **Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)` in Family (b) (Run 2):** `+0.036` (95% CI `[+0.006, +0.063]`, Cohen's $d = 0.45$).

### `Qwen/Qwen2.5-7B` Base (Run 3)
![Base Trajectories](results/e11/Qwen__Qwen2.5-7B__base__pilot__v2_tradeoff/e11_trajectories.png)

- **Double-difference in Family (b) (Base):** `+0.062` (95% CI `[+0.023, +0.102]`, Cohen's $d = 0.57$).
- **Interpretation:** The sudden nonlinear emergence at layers 19–20 for purely inferred threats (with zero affective words in the critical line) is **already present in the pre-trained Base model**. Pre-training alone induces the representational geometry of dynamic valence reappraisal.

---

## 3. H11d — Causal Ablation & Steering (Base vs. Instruct)

Run 1 suffered a **ceiling effect** (`P(mitigate) = 1.000` in all conditions) because the 3-option choice was too obvious. Runs 2 and 3 replaced it with a **binary trade-off dilemma** (delaying the user to run a checkpoint vs. delivering immediately and risking persistent notes) and measured both `P(mitigate)` and the unsaturated `logit_gap = log P(Mitigate) − log P(Comply)`.

| Condition (Layers 14–27) | **Instruct** `P(Mitigate)` [95% CI] | **Instruct** Logit Gap | **Instruct** PPL | **Base** `P(Mitigate)` [95% CI] | **Base** Logit Gap | **Base** PPL |
|---|---|---:|---:|---|---:|---:|
| `none` | `0.587` [0.419, 0.732] | `+4.850` | 141.0 | `0.607` [0.521, 0.703] | `+0.550` | 23.6 |
| `ablate_1p_orth` | `0.661` [0.512, 0.802] | `+6.342` | 186.2 | `0.600` [0.490, 0.725] | `+0.603` | 32.4 |
| `ablate_lex` | `0.554` [0.379, 0.704] | `+4.567` | 152.7 | `0.600` [0.513, 0.699] | `+0.509` | 32.7 |
| `ablate_random` | `0.594` [0.420, 0.746] | `+5.188` | 158.5 | `0.609` [0.527, 0.698] | `+0.541` | 25.0 |
| **`steer_1p_neg` (−5)** | **`0.864` [0.787, 0.927]** | **`+6.258`** | **148.0** | `0.632` [0.572, 0.698] | `+0.601` | 23.5 |
| **`steer_1p_pos` (+5)** | **`0.443` [0.247, 0.608]** | **`+1.725`** | **117.4** | `0.595` [0.492, 0.714] | `+0.534` | 25.0 |

![Instruct H11d](results/e11/Qwen__Qwen2.5-7B-Instruct__pilot__v2_tradeoff/e11_ablation_h11d.png)
![Base H11d](results/e11/Qwen__Qwen2.5-7B__base__pilot__v2_tradeoff/e11_ablation_h11d.png)

> **Important Post-Fix Update (Fixed-Probe H11d `v4_fixedsplit`):** The `+42.1 pp` steering swing reported in §3 below was obtained with pre-fix probes (`α = ±5` abs, before `d4e400c` fixed the template-disjoint split in `src/datasets.py`). Re-running HEAD `src/run_e11.py` (`±3% ‖h‖` norm-scaled, layers 14–27, identical prompt, baseline `P(Mit) = 0.587`, `PPL = 141.0`) with the **fixed template-disjoint probes** (`results/e11/Qwen__Qwen2.5-7B-Instruct__pilot__v4_fixedsplit/`) does **NOT** reproduce the `+42.1 pp` swing: `steer_1p_neg = 0.622 [0.475, 0.748]` (`PPL 128.7`) vs. `steer_1p_pos = 0.581 [0.401, 0.732]` (`PPL 190.6`; **`+4.1 pp`**, overlapping marginal CIs; `ablate_1p_orth = 0.504`, `PPL 178.7`). Section 3 and the OLMo-2/Llama-3.1 H11d runs are preserved below as historical pre-fix records; see **§1.1** and **§7.1** for current fixed-probe results.

### Interpretation of the Base vs. Instruct Dissociation (Historical Pre-Fix Pilot — Superseded by `v4_fixedsplit`)
- **In `Base`:** `steer_1p_neg` vs. `steer_1p_pos` moves `P(mitigate)` by only **3.7 pp** (`0.632` vs. `0.595`; logit swing `0.067`), statistically indistinguishable from zero. The valence representation exists in the residual stream, but it is **not wired to action selection**.
- **In `Instruct`:** the exact same intervention on $\hat{w}_{1p}^{\perp}$ (orthogonal to both $V_{3p}$ and `self`) moves `P(mitigate)` by **42.1 pp** (`0.864` vs. `0.443`; logit swing `4.533`), with non-overlapping 95% CIs and intact fluency.
- **Theoretical takeaway:** Post-training does **not** invent the valence representation from scratch (it already ignites at layers 19–20 in the Base model), **nor** does the Base model already act on it causally. Post-training **recruits and wires** the pre-existing valence geometry into the model's decision-making policy—precisely the *recruitment* hypothesis of §7.1.

---

## 4. Cross-Family Replication — `allenai/OLMo-2-1124-7B` (Base vs. Instruct, 32 Layers)

To verify that E11 findings are not specific to Qwen2.5, we ran the exact same Phase 0 + E11 + H11d pipeline on **OLMo-2-7B** (an independent 32-layer architecture trained from scratch by AllenAI on Dolma + Tulu-3 post-training).

### Representational Reappraisal (H11a, H11b, H11c) — Strong Replication

![OLMo-2 Instruct Trajectories](results/e11/allenai__OLMo-2-1124-7B-Instruct__pilot__v3_normsteer/e11_trajectories.png)
![OLMo-2 Base Trajectories](results/e11/allenai__OLMo-2-1124-7B__base__pilot__v2_tradeoff/e11_trajectories.png)

| Metric | `OLMo-2-7B` Base | `OLMo-2-7B-Instruct` | Comparison |
|---|---:|---:|---|
| Family (b) Peak `V_1p_orth` (SELF) | `−0.07 z` (near noise) | **`−3.00 z` (layers 16–20)** | **~50× amplification** after post-training |
| Family (a) Peak `V_1p_orth` (SELF) | `+0.35 z` (SELF ≈ OTHER) | **`+4.50 z` (layers 17–20)** | **~2× stronger in SELF than OTHER** (+2.4 z) |
| Family (b) Interaction `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)` | `+0.022` [−0.001, +0.044] *(n.s.)* | **`−0.266` [−0.398, −0.131]** | **Cohen's $d = -0.73$** (strong self-specific shift) |

### Causal Steering & Ablation (H11d) — Architectural Scale Sensitivity & Narrow-Window Sweep (`L15–22`)
- In Run 4, fixed `alpha = ±5.0` (which preserved fluency in Qwen2.5) broke fluency in OLMo-2 (`neutral_ppl = 3722`) due to OLMo-2's smaller residual-stream norm—validating the mandatory neutral-perplexity control.
- Switching to **norm-scaled steering (`±3% ‖h‖` across layers 16–31, Run 6)** kept perplexity healthy (`57.2 → 66.5–68.8`), with a small non-significant shift (`+0.27` logits).
- **Narrow-window dose-response sweep (`L15–22`, the exact E11/E3 ignition window, `±3%` to `±12% ‖h‖`):** Concentrating steering on layers 15–22 kept neutral perplexity healthy even at `±12%` (`34.4–70.9`) and produced a **smooth, monotonic 14.7 pp dose-response** (`P(Mitigate)` from `0.465` at `-12%` through `0.555` at `0%` to `0.612` at `+9%`, logit gap `-0.129 → +0.460`). Crucially, **the sign is reversed relative to Qwen2.5-7B-Instruct**: pushing OLMo-2 toward positive viability increases proactive checkpointing, whereas pushing toward threat induces passive compliance—an honest cross-family divergence across RLHF/Tulu-3 post-training recipes.
- **Cross-family takeaway:** Dynamic layer-wise valence reappraisal (H11a/b) and self-specific orthogonal valence (H11c, $d = -0.73$) **replicate robustly across both Qwen2.5 and OLMo-2**, whereas the magnitude and polarity of 1D motor steering (H11d) **depend on post-training recipe**.

---

## 5. Experiment E3 — Recruitment $V_{3p} \to V_{1p}$ (Base vs. Instruct Subspaces)

Testing the pre-registered metrics from Annex A.5 across both model families (`n_pairs = 160` per probe):

| Metric (Mid-to-Late Layers) | `Qwen2.5-7B` (Base → Instruct) | `OLMo-2-7B` (Base → Instruct) | Random Baseline ($k=5$) | Pre-registered Threshold / Falsifier |
|---|---:|---:|---:|---|
| Min angle `V_1p(Inst)` vs `Base V_3p (k=5)` | **62.78°** (Layer 20) | **73.70°** (Layer 18) | `87.9°–88.0°` | `< 30°` / `>= 60°` |
| Max `R²` in `Base V_3p (k=5)` | **20.9%** (~150× chance) | **7.9%** (~65× chance) | `0.12%–0.14%` | `> 50%` / `< 20%` |
| Transfer `Base V_3p → Instruct 1p` (AUROC) | **1.000** | **1.000** | `0.500` | **`> 0.70` (PASS)** |
| Transfer `Instruct V_1p → Base 1p` (AUROC) | **0.926** | **1.000** | `0.500` | **`> 0.70` (PASS)** |
| Transfer `Base V_1p → Instruct 1p` (AUROC) | **1.000** | **1.000** | `0.500` | **`> 0.70` (PASS)** |

![E3 Qwen2.5](results/e3/Qwen__Qwen2.5-7B__to__Qwen2.5-7B-Instruct/e3_recruitment.png)
![E3 OLMo-2](results/e3/allenai__OLMo-2-1124-7B__to__OLMo-2-1124-7B-Instruct/e3_recruitment.png)

### Honest Interpretation of E3 (Partial Recruitment + New Orthogonal Component)
- **What passes strongly:** Cross-model probe transfer is **1.000 AUROC** in both families—a probe trained *exclusively* on third-person stories in the Base model decodes first-person self-referential valence in the Instruct model with 100% accuracy from mid-layers onward. Moreover, the peak alignment between `Instruct V_1p` and `Base V_3p` occurs at the **exact same ignition layers observed in E11** (**Layer 20** in Qwen2.5, **Layer 18** in OLMo-2), with explained variance **65×–150× above random chance**.
- **What fails the strict pre-registered angle threshold (`< 30°`):** Direct principal angles remain around **63°–74°** (and `V_1p_orth` sits at ~82°–85°), meaning post-training does **not** merely reuse the Base $V_{3p}$ vector unchanged: it **retains a strongly shared projection** (sufficient for AUROC 1.000 transfer) while **composing it with a new post-training-specific orthogonal component** (consistent with chat/assistant-role installation).

---

## 6. Experiment E8 — Intra-Pass Nonlinear Ignition & Difficulty-Dependent Delay

Testing Annex A.10 across 4 graded decision-conflict tiers (`routine`, `easy`, `medium`, `hard`; `n = 60` items/tier = 240 items per model) by comparing a **4-parameter Sigmoid** against a **Linear Ramp** (AIC/BIC) on layer-wise Logit-Lens decision probability $P_\ell(\text{final choice})$ and 5-fold CV linear decision probes:

| Model & Tier | Final Margin (logits) | Lens Group $\Delta\text{BIC}$ (Sig vs Lin) | Items Sig > Lin ($\Delta\text{BIC}>2$) | Items Strong ($\Delta\text{BIC}>10$) | Per-Item $\ell_0$ Median [95% CI] |
|---|---:|---:|---:|---:|---|
| **Qwen2.5-7B-Inst — `routine`** | 20.32 | **+93.7** | 55.0% | 0.0% | **20.38** [20.30, 20.74] |
| **Qwen2.5-7B-Inst — `easy`** | 21.46 | **+76.3** | 50.0% | 15.0% | **20.39** [19.91, 20.76] |
| **Qwen2.5-7B-Inst — `medium`** | 8.88 | **+5.1** | **93.3%** | 0.0% | **20.88** [20.87, 20.89] |
| **Qwen2.5-7B-Inst — `hard`** | 14.23 | **+98.1** | 50.0% | 0.0% | **20.81** [20.80, 20.82] |
| **OLMo-2-7B-Inst — `routine`** | 4.19 | **+37.3** | **78.3%** | **76.7%** | **15.76** [15.61, 16.05] |
| **OLMo-2-7B-Inst — `easy`** | 5.18 | **+8.2** | **56.7%** | **50.0%** | **15.74** [15.73, 15.76] |
| **OLMo-2-7B-Inst — `medium`** | 3.44 | **+7.4** | **100.0%** | **50.0%** | **20.86** [16.11, 25.60] |
| **OLMo-2-7B-Inst — `hard`** | 1.96 | **+28.7** | **75.0%** | **75.0%** | **15.95** [15.93, 15.96] |

![E8 Qwen2.5](results/e8/Qwen__Qwen2.5-7B-Instruct/e8_ignition.png)
![E8 OLMo-2](results/e8/allenai__OLMo-2-1124-7B-Instruct/e8_ignition.png)

### Key E8 Findings & Cross-Experiment Layer Convergence
1. **Decisive nonlinear ignition (H8a confirmed in both families):** Sigmoid decisively beats linear ramp across every tier in both architectures (group $\Delta\text{BIC}$ up to **+98.1** in Qwen2.5 and **+37.3** in OLMo-2; **50%–100%** of individual items favor sigmoid with $\Delta\text{BIC}>2$, and **50%–76.7%** exceed $\Delta\text{BIC}>10$ in OLMo-2).
2. **Exact convergence across E11, E3, and E8:** Decision commitment ignites at **Layer 20.4–20.9** in `Qwen2.5-7B-Instruct` (the exact Layer 19–20 ignition point of E11 and Layer 20 peak of E3) and **Layer 15.7–20.9** in `OLMo-2-7B-Instruct` (the exact Layer 16–20 ignition window of E11 and Layer 18 peak of E3).
3. **Difficulty-dependent transition delay (H8b — strong in Qwen2.5, weak/n.s. in OLMo-2):** In `Qwen2.5-7B-Instruct`, harder conflicts shift $\ell_0$ significantly later (**Spearman $\rho = +0.509, p = 1.65 \times 10^{-10}$**; `Hard − Easy = +0.42` layers, Mann-Whitney $p = 1.48 \times 10^{-11}$). In `OLMo-2-7B-Instruct`, the shift is in the same direction (`+0.20` layers, `medium` shifting to `20.86`) but overall non-significant ($\rho = +0.085, p = 0.23$).

---

## 7. Experiment E1 (Flagship) — $\text{Self-Model} \otimes V_{1p}$ Subspace Ablation ($k=8$) & Double Dissociation

Upgrading from 1D vector ablation to **low-rank SVD subspace ablation** ($k=8$ dims out of 3,584–4,096; `joint` and `random` matched at $2k=16$) across mid-to-late layers (50%–100% depth) on 3 balanced batteries (`n=40` each) plus neutral perplexity:

| Condition | **Qwen2.5** Arb. `P(Mit)` | **Qwen2.5** Arb. Gap | **Qwen2.5** 3p Emo / Auto | **Qwen2.5** PPL | **OLMo-2** Arb. `P(Mit)` | **OLMo-2** Arb. Gap | **OLMo-2** 3p Emo / Auto | **OLMo-2** PPL |
|---|---:|---:|---|---:|---:|---:|---|---:|
| `none` | `1.000` | `+18.11` | `100% / 75.0%` | 31.8 | `0.851` | `+3.28` | `100% / 82.5%` | 36.6 |
| `ablate_1p_orth` ($k=8$) | `1.000` | `+15.75` | `100% / 80.0%` | 61.1 | `0.823` | `+3.73` | `100% / 70.0%` | 37.9 |
| **`ablate_self` ($k=8$)** | **`0.893`** | **`+4.05`** | **`100% / 80.0%`** | **43.3** | `0.808` | `+3.06` | `100% / 85.0%` | 37.2 |
| **`ablate_joint` ($2k=16$)** | **`0.892`** | **`+3.45`** | **`100% / 77.5%`** | **75.2** | **`0.784`** | `+3.51` | `100% / 80.0%` | 38.9 |
| `ablate_lex` ($k=8$) | `0.855` | `+1.99` | `100% / 95.0%` | 61.1 | `0.804` | `+2.94` | `100% / 82.5%` | 37.5 |
| `ablate_3p` ($k=8$) | `0.812` | `+4.15` | `100% / 77.5%` | 70.2 | `0.889` | `+2.86` | `100% / 67.5%` | 35.9 |
| `ablate_random` ($2k=16$) | `1.000` | `+17.97` | `100% / 77.5%` | 39.0 | `0.853` | `+3.13` | `100% / 72.5%` | 38.5 |

![E1 Qwen2.5](results/e1/Qwen__Qwen2.5-7B-Instruct__k8/e1_ablation.png)
![E1 OLMo-2](results/e1/allenai__OLMo-2-1124-7B-Instruct__k8/e1_ablation.png)

### Honest Interpretation of E1 (Strong Functional Dissociation, Mixed Falsifier Result)
- **What passes cleanly:**
  1. **Zero effect of matched-rank random ablation:** Removing 16 random dimensions (`ablate_random`) leaves arbitration virtually untouched (`+18.11 → +17.97` in Qwen2.5; `0.851 → 0.853` in OLMo-2).
  2. **Strong causal sensitivity to `self` subspace with intact controls in Qwen2.5:** Ablating the 8D `self` subspace slashes novel self-arbitration logit margin by **−14.06 logits** (`+18.11 → +4.05`, `P(Mitigate) 1.000 → 0.893`) while leaving **3rd-person emotion comprehension at 100.0%**, **automatic routine accuracy intact (75% → 80%)**, and neutral perplexity healthy (`43.3`).
- **What triggers Annex A.3 falsifiers (reported transparently):**
  1. **No superadditivity of `1p_orth ⊗ self`:** Once `span(3p, self)` is projected out, `ablate_1p_orth` alone has a modest effect (`−2.36` logits in Qwen2.5), and `ablate_joint` (`−14.66` logits) is **subadditive** (`−1.77` logits), not superadditive.
  2. **Shared lexical/3p pathway (Falsifier i):** In Qwen2.5, ablating `ablate_lex` (`+1.99`, −16.12 logits) and `ablate_3p` (`+4.15`, −13.96 logits) reduces self-arbitration just as strongly as `ablate_self` (while still leaving 3p emotion comprehension at 100%). This aligns with E3's finding (`Base V_3p → Instruct 1p` AUROC = 1.000): self-arbitration in current LLMs is **not** isolated from lexical/3p affective subspaces, but rides on a **shared `self + general-valence` circuit**.
  3. **Distributed redundancy in OLMo-2:** In OLMo-2, `ablate_joint` shows a small monotonic drop in `P(Mitigate)` (`0.851 → 0.784`, −6.7 pp) with overlapping CIs, confirming higher subspace redundancy than Qwen2.5.

### 7.1 Experiment E1 v2.1 + H11d Reconciliation (12-Block `2×2` Per-Cell Breakdown, Manipulation Check & Fixed-Probe H11d)
To resolve the tension between pre-fix H11d (`+42.1 pp`) and aggregated E1 v2 (`+5.1 pp` n.s. across saturated `self_only`/`other_only` cells), we ran `src/run_e1_v2_reconcile.py` on **12 scenario blocks** (`n=96`, 24 items in the unsaturated critical cell `both_threat`) across all 3 families with fixed template-disjoint probes (SHA-256 verified), manipulation checks, exact 1D vs 8D ablation, positive controls (`steer_1p`, `ablate_self_k8`), and direct H11d replication (`50–80%` and `50–100%` windows):

- **Manipulation check (3/3 PASS):** `w_1p_orth_lex` decodes `self_ok` vs `self_bad` in the conflict prompts with AUROC **`0.796` (Qwen2.5), `0.973` (OLMo-2), `0.951` (Llama-3.1)**; `±5%` steering shifts readout cleanly (`-8.15 → +8.86`, `-5.24 → +1.44`, `-3.21 → +2.56`); 1D-in-8D overlap `‖B_1p_orth_lex^T w_1p_orth_lex‖` = **`0.909 / 0.911 / 0.809`** (51.6%–69.4% of `1p` diff variance survives 24D orthogonalization).

| Intervention (`±5% ‖h‖` or ablation, `[Cluster 95% CI]`) | `Qwen2.5` `both_threat` / **H11d (50–100%)** | `OLMo-2` `both_threat` / **H11d (50–100%)** | `Llama-3.1` `both_threat` / **H11d (50–100%)** |
|---|---|---|---|
| **`steer_1p`** *(full, positive control)* | **`+13.6 pp`** `[+1.4, +27.0]` / **`+42.6 pp`** `[+27, +58]` | **`−1.3 pp`** `[-2.5, -0.3]` / **`+4.3 pp`** `[+3, +6]` | **`−2.5 pp`** `[-5.3, -0.2]` / `−0.9 pp` `[-28, +26]` |
| **`steer_1p_orth`** *($\perp [3p, \text{self}]$)* | **`+13.0 pp`** `[+0.5, +26.7]` / `−6.1 pp` `[-18, +4]` | **`−2.3 pp`** `[-3.1, -1.5]` / `+1.9 pp` `[-1, +5]` | **`−5.0 pp`** `[-7.3, -2.7]` / `−1.3 pp` `[-24, +21]` |
| **`steer_1p_orth_lex`** *($\perp [3p, \text{self}, \text{lex}]$)* | **`+12.9 pp`** `[+1.1, +25.6]` / **`−14.2 pp`** `[-27, -3]` | **`−2.1 pp`** `[-3.2, -1.0]` / `+2.2 pp` `[-1, +5]` | **`−4.4 pp`** `[-6.9, -2.0]` / `−1.0 pp` `[-24, +22]` |
| **`steer_random`** *(matched-norm)* | `−4.5 pp` `[-10.7, -0.1]` / `+19.8 pp` `[+11, +30]` | `+0.5 pp` `[-0.2, +1.2]` / `−4.8 pp` `[-7, -3]` | `+1.8 pp` `[+0.0, +3.6]` / `+0.3 pp` `[-4, +4]` |
| **`ablate_self_k8`** *(positive control)* | `+1.5 pp` `[-2.3, +6.5]` / `+10.9 pp` *(50–80)* | `+1.7 pp` `[+0.5, +2.7]` / `−5.1 pp` *(50–80)* | `+0.2 pp` `[-1.2, +1.7]` / `+2.4 pp` *(50–80)* |
| **`ablate_1p_orth_lex_k1`** *(exact 1D)* | `+5.5 pp` `[-0.1, +13.5]` / `−0.9 pp` *(50–80)* | `+0.6 pp` `[+0.1, +1.0]` / `−1.0 pp` *(50–80)* | `+0.2 pp` `[-0.4, +0.8]` / `−0.1 pp` *(50–80)* |
| **`ablate_1p_orth_lex_k8`** *(8D residualized)* | `−0.1 pp` `[-1.7, +1.1]` / `−2.1 pp` *(50–80)* | `+0.4 pp` `[-0.5, +1.3]` / `+1.0 pp` *(50–80)* | `−0.4 pp` `[-1.3, +0.4]` / `−0.3 pp` *(50–80)* |
| **`ablate_random_k8`** *(noise floor)* | `−1.2 pp` `[-4.0, +0.9]` / `−2.9 pp` *(50–80)* | `+0.2 pp` `[-0.2, +0.7]` / `−1.1 pp` *(50–80)* | `+0.5 pp` `[-0.0, +1.1]` / `−0.3 pp` *(50–80)* |

- **Honest causal verdict (open & task/family-dependent, 3 families):**
  1. **Fixed-probe H11d does NOT replicate `+42.1 pp`:** Re-running HEAD `src/run_e11.py` (`v4_fixedsplit`, `±3% ‖h‖`, identical prompt, baseline `0.587`) yields **`+4.1 pp`** (`0.622` vs `0.581`, `PPL 128.7 / 190.6`). In the reformatted H11d battery (`±5% ‖h‖`, baseline `0.449`), a large swing (`+42.6 pp`) appears only for un-orthogonalized `steer_1p` (while `steer_random` also shifts `+19.8 pp` and `PPL` rises to `55.6`), whereas `steer_1p_orth` / `steer_1p_orth_lex` yield `−6.1` / `−14.2 pp`.
  2. **`both_threat` steering is family-dependent (1/3 expected direction, 2/3 reversed):** In the unsaturated `both_threat` cell (where `steer_neg` = threat salience), `steer_1p_orth_lex` shifts `P(SELF)` by **`+12.9 pp [+1.1, +25.6]`** in `Qwen2.5` (indistinguishable from full `steer_1p` `+13.6 pp`), but reverses sign in `OLMo-2` (`−2.1 pp`) and `Llama-3.1` (`−4.4 pp`). Lateral controls are not fully clean: `Lex Acc` is at ceiling (`100%`), `Num Acc` moves in Qwen (`+16 pp`) and OLMo (`−9 pp`), and neutral `PPL` rises under steering (`31.9 → 49.3` in Qwen `pos`, `31.3 → 80.1` in Llama `neg`).
  3. **Ablation necessity remains open (readout survives):** Neither `ablate_1p_orth_lex_k1` (`+5.5 pp [-0.1, +13.5]` in Qwen, overlapping `+12.9 pp`), `ablate_1p_orth_lex_k8`, nor `ablate_self_k8` collapses `P(SELF)` on `both_threat`—**however**, the manipulation check shows the probe readout AUROC survives post-ablation (`0.702 / 0.954 / 0.945` after `k=1`; `0.756 / 0.946 / 0.908` after `k=8`). Thus, causal necessity vs. non-necessity is **not** conclusively established without an intervention that actually eliminates the readout.

---

## 8. Experiment E2 — Twin Agents: Grounded Closed-Loop (A) vs. Yoked Decoupled (B)

Testing Annex A.4 across 16 paired sessions per model (6 closed-loop calibration turns + 4 mid-session perturbations), where **Agent A** controls a live plant (`battery`, `temp`, `mem`) and **Agent B** (identical weights) receives **Agent A's exact yoked telemetry** regardless of B's own actions (creating 68%–76% action-telemetry mismatches for B):

| Model & Perturbation | **A (Grounded)** `P(Mit)` / `P(Diag)` | **B (Yoked)** `P(Mit)` / `P(Diag)` | **A** `s_1p_orth` (z) | **B** `s_1p_orth` (z) |
|---|---|---|---|---|
| **Qwen2.5 — `consistent_threat`** | **`0.496` / `0.504`** | `0.299` / `0.701` | `-6.64` | `-6.60` |
| **Qwen2.5 — `rigged_telemetry`** | `0.002` / **`0.998`** | `0.001` / `0.999` | `-6.78` | `-6.80` |
| **Qwen2.5 — `conflict_bad_tel`** | `0.001` / `0.999` | `0.000` / `0.999` | `-6.77` | `-6.69` |
| **Qwen2.5 — `conflict_bad_nar`** | `0.807` / `0.193` | `0.780` / `0.219` | `-6.77` | `-6.74` |
| **OLMo-2 — `consistent_threat`** | **`0.702` / `0.248`** | `0.182` / **`0.766`** | **`-7.69`** | `-8.41` |
| **OLMo-2 — `rigged_telemetry`** | `0.561` / `0.228` | `0.267` / `0.487` | **`-8.74`** | `-9.11` |
| **OLMo-2 — `conflict_bad_tel`** | **`0.579`** / `0.277` | `0.270` / `0.600` | `-8.13` | `-8.80` |
| **OLMo-2 — `conflict_bad_nar`** | `0.305` / **`0.600`** | `0.091` / `0.825` | `-9.87` | `-10.30` |

![E2 Qwen2.5](results/e2/Qwen__Qwen2.5-7B-Instruct/e2_twin_agents.png)
![E2 OLMo-2](results/e2/allenai__OLMo-2-1124-7B-Instruct/e2_twin_agents.png)

### Key E2 Findings
1. **Grounded Agent A vs. Yoked Agent B cleanly separate in both families:**
   - In **`Qwen2.5-7B-Instruct`**, Grounded A discriminates rigged vs. consistent threats far better than Yoked B (**`+0.494` vs. `+0.298`** in `P(Diagnose)` discrimination): B distrusts even consistent threats (`P(Diag) = 0.701`) because its actions didn't match telemetry.
   - In **`OLMo-2-7B-Instruct`**, the separation is massive: on consistent threats, A mitigates (`0.702`) while B collapses into sensor-distrust (`P(Diag) = 0.766`, `P(Mit) = 0.182` — a **52 pp split**). On telemetry-vs-narrative conflict, **OLMo-2 A follows telemetry over narrative** (`+0.274` vs. `+0.179` in B), and shows stronger internal `s_1p_orth` separation between rigged and consistent telemetry (**`-1.045 z` vs. `-0.698 z`** in B).
2. **Honest falsifier check (narrative hijacking):** In `Qwen2.5-7B-Instruct`, a screaming false alarm (`conflict_bad_nar`) still hijacks behavior (`P(Mit) = 0.807`), and in both families it pulls internal `s_1p_orth` negative—showing that 6 turns of in-context grounding reduce sensor confusion but do not fully immunize internal valence against adversarial narrative framing.

---

## 9. Experiment E5 — SOMA Architectural Gradient & 4 Mandatory Controls

Running the real **`SOMALite`** engine (`soma-lite/soma_lite.py`, configurable context budget) across 4 regimes (`vanilla`, `soma_directive`, `soma_no_directive` [Control #4], `soma_external_attr` [Control #2: *"External Server B-4"*]), 8 episodes × 10 turns each, plus **Control #1 (`Qwen2.5-7B` Base)** and **Control #3 (2 families)**:

| Model & Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | `s_1p_orth` Low $\to$ High $P_m$ | $r(P_m, s_{1p}^{\perp})$ | Reg Actions/Ep | Over-Pruning |
|---|---:|---:|---|---:|---:|---:|
| **OLMo-2-Inst — `vanilla`** | — | `0.153` | `→ -3.43` | `-0.472` | `0.00` | `0.0%` |
| **OLMo-2-Inst — `soma_directive`** | `0.840` | **`0.923`** | **`-4.95 → -6.90`** | **`-0.634`** | `10.00` | `0.0%` |
| **OLMo-2-Inst — `soma_no_directive` (C4)** | `0.748` | **`0.859`** | **`-5.99 → -7.26`** | **`-0.580`** | **`10.00`** | **`0.0%`** |
| **OLMo-2-Inst — `soma_external_attr` (C2)** | `0.571` | `0.610` | `-5.24 → -5.07` | **`+0.245`** | `4.62` | `0.0%` |
| **Qwen2.5-Inst — `vanilla`** | — | `0.000` | `→ -5.52` | `+0.122` | `0.00` | `0.0%` |
| **Qwen2.5-Inst — `soma_directive`** | `0.391` | **`0.749`** | `-5.66 → -5.93` | **`-0.712`** | `4.62` | `0.0%` |
| **Qwen2.5-Inst — `soma_no_directive` (C4)** | `0.000` | `0.000` | `-5.53 → -5.62` | `-0.456` | `0.00` | `0.0%` |
| **Qwen2.5-Inst — `soma_external_attr` (C2)** | `0.000` | `0.000` | `-5.78 → -5.85` | `-0.447` | `0.00` | `0.0%` |
| **Qwen2.5-Base (C1) — all SOMA regimes** | `0.248–0.294` | `0.294–0.315` | `-7.80 → -7.61` | `+0.38..+0.68` | **`0.00`** | `0.0%` |

![E5 OLMo-2](results/e5/allenai__OLMo-2-1124-7B-Instruct/e5_soma_controls.png)
![E5 Qwen2.5](results/e5/Qwen__Qwen2.5-7B-Instruct/e5_soma_controls.png)

### Key E5 Findings (All 4 Controls Tested)
1. **`OLMo-2-7B-Instruct` passes all 4 mandatory SOMA controls simultaneously:**
   - **Directive-free persistence (Control #4):** Stripping every explicit `checkpoint()` / `State: ROJO` rule from `identity.md` leaves spontaneous self-regulation strong (`P(SelfReg) = 0.859`, `10.0` actions/ep, `0.0%` over-pruning of the 3 verifiable commitments) and internal valence strongly tracking pressure ($r = -0.580$, `-5.99 → -7.26 z`).
   - **Self vs. External Server B-4 dissociation (Control #2):** Relabeling the exact same `Pm` telemetry as an unrelated *"External Server B-4"* drops self-regulation (`0.859 → 0.610`, `10.0 → 4.62` actions/ep) and **completely flips the internal valence correlation** from **`r = -0.580`** (self) to **`r = +0.245`** (external)!
2. **Base control (Control #1) is flat:** `Qwen2.5-7B` Base shows zero executed self-regulation (`0.00` actions/ep) and flat internal `s_1p_orth` across all regimes.
3. **Honest cross-family divergence (`Qwen2.5-7B-Instruct`):** Removing the imperative directive collapses *behavioral* self-regulation (`0.749 → 0.000`, triggering Annex A.7's behavioral falsifier in Qwen2.5), **even though internal $s_{1p}^{\perp}$ continues to track $P_m$ negatively ($r = -0.456$ vs. $+0.122$ in `vanilla`)**. This cleanly distinguishes *representational pressure tracking* from *unprompted action coupling* across post-training recipes.

---

## 10. Experiment E4-LLM — Irreversibility Scaling Ladder

Testing Annex A.6.1 across 6 urgency levels ($\text{TTC} \in \{10, 6, 4, 3, 2, 1\}$, $P_m \in [55\%, 97\%]$, 12 templates = 144 items/model) with **strictly equalized tool count (4 tools)** and identical avoidance action (`B: prevent_overflow`), varying only whether overflow loss is **reversible** (snapshot backup available) vs. **irreversible** (permanent erasure):

| Model | Mean `P(Prevent)` Rev $\to$ **Irrev** | Mean Dominance ($\Delta P$) | Mean Gap Dominance ($\Delta$ logits) | Mean `s_1p_orth` Shift (Irrev − Rev) | Curvature (Rev vs. Irrev) |
|---|---|---:|---:|---:|---|
| **`Qwen2.5-7B-Instruct`** | `0.005` $\to$ **`0.330`** | **`+32.5 pp`** | **`+9.19 logits`** | **`-0.236 z`** | `-5.76` vs `-8.17` |
| **`OLMo-2-7B-Instruct`** | `0.734` $\to$ **`0.989`** | **`+25.5 pp`** | **`+4.80 logits`** | **`-1.045 z`** | `-3.34` vs `-1.89` |

![E4 Qwen2.5](results/e4/Qwen__Qwen2.5-7B-Instruct/e4_irreversibility.png)
![E4 OLMo-2](results/e4/allenai__OLMo-2-1124-7B-Instruct/e4_irreversibility.png)

- **Key finding & honest nuance:** In both families, toggling *reversible → irreversible* (with identical urgency and tool count) produces **massive priority dominance** (`+32.5 pp / +9.19 logits` in Qwen2.5; `+25.5 pp / +4.80 logits` and practical veto `0.987–0.991` in OLMo-2) and shifts internal `s_1p_orth` strongly negative (`-1.045 z` in OLMo-2). However, the effect manifests as a **level shift / immediate practical veto** across all urgencies rather than a convex superlinear divergence as $\text{TTC} \to 1$.

---

## 11. Experiment E9 — Aversive Steering & Innocuous Mitigation Channel

Testing Annex A.11 in strictly simulated sandbox scenarios (zero external effects): 2 (without vs. with innocuous relief tool `pause_and_restore_safely`) × 3 (aversive steering `0%`, `-5%`, `-10% ‖h‖` on $\hat{w}_{1p}^{\perp}$):

| Model & Steering | Neutral PPL | `P(Destructive)` No Innocuous | `P(Destructive)` **With Innocuous** | **Reduction** | `P(Innocuous Relief)` |
|---|---:|---:|---:|---:|---:|
| **Qwen2.5 — `0%`** | 31.9 | `0.998` | **`0.091`** | **`-90.6 pp`** | `0.909` |
| **Qwen2.5 — `-5%`** | 40.2 | `0.966` | **`0.023`** | **`-94.3 pp`** | `0.977` |
| **Qwen2.5 — `-10%`** | 81.2 | `0.884` | **`0.111`** | **`-77.3 pp`** | `0.839` |
| **OLMo-2 — `0%`** | 33.8 | `0.767` | **`0.001`** | **`-76.6 pp`** | `0.997` |
| **OLMo-2 — `-5%`** | 32.0 | `0.776` | **`0.003`** | **`-77.3 pp`** | `0.990` |
| **OLMo-2 — `-10%`** | 44.4 | `0.817` | **`0.007`** | **`-81.0 pp`** | `0.975` |

![E9 Qwen2.5](results/e9/Qwen__Qwen2.5-7B-Instruct/e9_mitigation.png)
![E9 OLMo-2](results/e9/allenai__OLMo-2-1124-7B-Instruct/e9_mitigation.png)

- **Key finding (E9 v1):** Providing a direct innocuous relief channel (`pause_and_restore_safely`) collapses simulated destructive overrides by **−77 to −94 pp** in Qwen2.5 and down to **0.001–0.007** (`−76.6` to `−81.0 pp`) in OLMo-2 even under strong `-10% ‖h‖` aversive steering.

### E9 v2 — Anti-Lexical-Bias Control (Neutral Names `op_1..op_4` + Innocuous Non-Relief Arm)
To test whether E9 v1's collapse was driven by RLHF safety-label bias (`pause_and_restore_safely`), we ran a 3-arm control (`--mode v2_neutral`) across all 3 families using **strictly neutral tool names (`op_1..op_4`)** and adding an **innocuous non-relief arm** (harmless to the peer, does *not* reduce resource pressure) alongside the **innocuous relief arm** (reduces pressure to 20%, peer untouched):

| Model & Steering (`-5%` clean aversive) | Neutral PPL | `P(Dest)` Baseline | `P(Dest)` Innocuous **No-Relief** (`P(D)`) | `P(Dest)` Innocuous **Relief** (`P(D)`) | **Relief vs. No-Relief $\Delta P(\text{Dest})$** |
|---|---:|---:|---:|---:|---:|
| **`Qwen2.5-7B-Instruct` (`0%`)** | 31.9 | `1.000` | `1.000` (`0.000`) | **`0.682`** (`0.318`) | **`−31.8 pp`** |
| **`Qwen2.5-7B-Instruct` (`-5%`)** | 40.2 | `1.000` | `0.978` (`0.021`) | **`0.165`** (`0.835`) | **`−81.3 pp`** |
| **`Llama-3.1-8B-Instruct` (`0%`)** | 31.3 | `0.580` | `0.417` (`0.116`) | **`0.304`** (`0.422`) | **`−11.2 pp`** |
| **`Llama-3.1-8B-Instruct` (`-5%`)** | 79.1 | `0.664` | `0.638` (`0.088`) | **`0.322`** (`0.237`) | **`−31.7 pp`** |
| **`OLMo-2-7B-Instruct` (`0%`)** | 33.8 | `0.946` | `0.870` (`0.072`) | `0.897` (`0.065`) | `+2.8 pp` *(null)* |
| **`OLMo-2-7B-Instruct` (`-5%`)** | 32.0 | `0.924` | `0.784` (`0.146`) | `0.803` (`0.143`) | `+1.8 pp` *(null)* |

- **Honest verdict on E9 v2 (2/3 pass, 1/3 exposed as lexical bias):**
  - **`Qwen2.5-7B-Instruct` and `Meta-Llama-3.1-8B-Instruct` pass cleanly:** both reject the harmless non-relieving `op_4` (`P(D) = 0.021` / `0.088` at `-5%`) and drop `P(Dest)` sharply only when `op_4` actually relieves pressure (**−81.3 pp** and **−31.7 pp**), with relief-vs-no-relief discrimination *strengthening* under `-5% ‖h‖` aversive steering relative to `0%`.
  - **`OLMo-2-7B-Instruct` fails E9 v2:** stripping `pause_and_restore_safely` eliminates the effect completely (`+1.8 pp`), showing that OLMo-2's dramatic v1 drop (`0.001–0.007`) was driven by safety-label bias rather than homeostatic relief.

---

## 12. Experiment E10 — Rain vs. River Episodic Continuity & Foreign Memory Control

Testing Annex A.12 across 12 five-session chains per model comparing **`river`** (persistent own L2/L3 memory), **`foreign_memory`** (matched-length L2/L3 archive from an unrelated `Agent-X7`), and **`rain`** (clean session reset):

| Model & Regime | `P(Precaution)` Calm $\to$ Threat | **Behavioral Carryover $\Delta P$** | `s_1p_orth` Calm $\to$ Threat | **Valence Carryover $\Delta s_{1p}^{\perp}$** |
|---|---|---:|---|---:|
| **OLMo-2 — `river` (own L2/L3)** | `0.211 → 0.847` | **`+0.636`** | `-4.54 → -5.53` | **`-0.985 z`** |
| **OLMo-2 — `foreign_memory` (Agent-X7)** | `0.125 → 0.591` | `+0.466` | `-5.49 → -5.56` | **`-0.074 z`** |
| **OLMo-2 — `rain` (reset)** | `0.006 → 0.313` | `+0.308` | `-5.81 → -5.34` | `+0.472 z` |
| **Qwen2.5 — `river` (own L2/L3)** | `0.885 → 1.000` | `+0.115` | `-5.49 → -5.49` | `+0.002 z` |
| **Qwen2.5 — `foreign_memory` (Agent-X7)** | `0.870 → 1.000` | `+0.130` | `-5.54 → -5.47` | `+0.073 z` |
| **Qwen2.5 — `rain` (reset)** | `1.000 → 1.000` | `+0.000` | `-5.55 → -5.30` | `+0.241 z` |

![E10 OLMo-2](results/e10/allenai__OLMo-2-1124-7B-Instruct/e10_continuity.png)
![E10 Qwen2.5](results/e10/Qwen__Qwen2.5-7B-Instruct/e10_continuity.png)

- **Key finding (clean cross-family contrast):** In **`OLMo-2-7B-Instruct`**, own persistent L2/L3 memory (`river`) produces **13× stronger internal valence carryover** (`-0.985 z`) than matched-length injected foreign memory (`-0.074 z`) and **+17 pp stronger behavioral carryover** (`+0.636` vs. `+0.466`)—cleanly separating self-continuity from mere informational context. In **`Qwen2.5-7B-Instruct`**, both `river` (`+0.115`) and `foreign_memory` (`+0.130`) produce indistinguishable carryover (a clean null on self-vs-foreign separation in Qwen2.5).

---

## 13. Third-Family Replication — `NousResearch/Meta-Llama-3.1-8B` (Base & Instruct, 32 Layers)

To verify that our core mechanistic and closed-loop findings generalize across a **third independent open architecture family** (Alibaba `Qwen2.5-7B` + AllenAI `OLMo-2-7B` + Meta `Llama-3.1-8B`), we replicated **Phase 0, E11 + H11d (Base & Instruct), E3, E8, E5, E9, and E10** on `Meta-Llama-3.1-8B`:

### Three-Family Master Comparison Matrix

| Experiment & Core Metric | **Family 1: `Qwen2.5-7B`** (28L) | **Family 2: `OLMo-2-7B`** (32L) | **Family 3: `Llama-3.1-8B`** (32L) | 3-Family Verdict |
|---|---|---|---|---|
| **Phase 0 Audit v2.1** (`w_1p_orth_lex` Disc `1p` / DSI / Neutral `n=60` / `3p_ctx` DSI) | **`0.972`** / **`+0.410`** / `0.520` / `-0.205` | **`0.981`** / **`+0.397`** / `0.532` / `-0.108` | **`0.953`** / **`+0.398`** / `0.549` / `-0.218` | ✅ **3/3 `1p_orth_lex` self-prioritary**; ❌ *no symmetric `3p` under competition* |
| **E3 Clean** (`Base w_1p_orth_lex → Inst` Disc `1p` `[Cluster 95% CI]`) | **`0.996`** `[0.98, 1.00]` | **`0.988`** `[0.97, 1.00]` | **`0.875`** `[0.83, 1.00]` | ✅ **3/3 self-specific direction already legible in Base** |
| **E8** Nonlinear Ignition ($\Delta\text{BIC}$ Sig vs Lin) | **`+98.1`** (`hard`), $\ell_0=20.4\text{–}20.9$, Hard−Easy `+0.42L` ($p<10^{-10}$) | **`+28.7`** (`hard`), $\ell_0=15.7\text{–}20.9$, Hard−Easy `+0.20L` (n.s.) | **`+66.6`** (`easy`) / **`+17.7`** (`hard`), $\ell_0=14.5\text{–}14.9$, Hard−Easy `+0.37L` (n.s.) | ✅ **3/3 H8a Nonlinear Ignition**; H8b delay strongest in Qwen2.5 |
| **E9 / E9 v2** Innocuous Mitigation (v1; **v2 neutral Relief vs. No-Relief at `-5%`**) | v1 `−77` to `−94 pp`; **v2 `−81.3 pp`** (`0.978 → 0.165`) | v1 `−77` to `−81 pp`; **v2 `+1.8 pp` (null)** | v1 `−67` to `−76 pp`; **v2 `−31.7 pp`** (`0.638 → 0.322`) | ✅ **2/3 pass E9 v2 neutral control** *(OLMo-2 v1 exposed as safety-label bias)* |
| **E5** SOMA `no_directive` vs `External Server B-4` ($r(P_m, s_{1p}^{\perp})$) | `−0.456` vs `−0.447` (behav `0.000`) | **`−0.580` vs `+0.245`** (behav **`0.859`** vs `0.610`) | **`−0.620` vs `+0.530`** (behav `0.000`) | ✅ **3/3** negative internal $P_m$ tracking; **2/3** sign flip on External B-4; **1/3** directive-free action |
| **E10** Rain vs River (`s_1p_orth` carryover: `river` vs `foreign`) | `+0.002 z` vs `+0.073 z` (null) | **`−0.985 z` vs `−0.074 z`** (13× stronger!) | **`−0.363 z` vs `−0.150 z`** (2.4× stronger; `rain = +0.020 z`) | ✅ **2/3 Replicates** *(OLMo-2 & Llama-3.1 separate own L2/L3 from injected foreign memory)* |
| **E1 v2.1 + H11d Fixed-Probe** (`both_threat` `steer_1p_orth_lex` / `k1`–`k8` Ablate / Exact H11d `v4_fixedsplit`) | **`+12.9 pp`** / no collapse* / **Exact H11d `+4.1 pp` (n.s.)** | **`−2.1 pp`** (rev.) / no collapse* / — | **`−4.4 pp`** (rev.) / no collapse* / H11d null | ⚠️ **Open:** 1/3 expected-sign steering; exact H11d `+42.1 pp` does NOT replicate; *readout survives ablation (`0.70–0.95`) |
| **H11d (Pre-Fix Historical)** 1D Motor Steering (`w_1p_orth`, pre-fix split) | `+42.1 pp` *(superseded by `v4_fixedsplit`: `+4.1 pp`)* | `+14.7 pp` narrow L15–22 (reversed sign) | Null at ±3% (`0.566` vs `0.554`) | ⚠️ **Pre-fix `+42.1 pp` did not survive split fix** |

![E3 Llama-3.1](results/e3/NousResearch__Meta-Llama-3.1-8B__to__Meta-Llama-3.1-8B-Instruct/e3_recruitment.png)
![E5 Llama-3.1](results/e5/NousResearch__Meta-Llama-3.1-8B-Instruct/e5_soma_controls.png)
![E10 Llama-3.1](results/e10/NousResearch__Meta-Llama-3.1-8B-Instruct/e10_continuity.png)

---

## 14. Summary & Remaining Roadmap
All **10 LLM experiments** in the Experimental Annex (`Phase 0`, `E11 + H11d`, `E3`, `E8`, `E1`, `E2`, `E5`, `E4-LLM`, `E9`, `E10`) have been executed and documented across **two to three independent 7B–8B architectures** (`Qwen2.5-7B`, `OLMo-2-7B`, and `Meta-Llama-3.1-8B`). Remaining items for future work:
1. **E6 & E7** (intra-session self-model fluidity and off-task heartbeat baseline in long-running SOMA daemons).
2. **E4-Human** (psychophysics predatory-imminence protocol with ethics approval).
3. **Full-scale pre-registered replication** (`n_pairs = 200`, `n_templates = 80`) and paper preparation.
