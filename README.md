# Consciousness & Computational Valence Experiments

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Modal GPU Ready](https://img.shields.io/badge/Compute-Modal_GPU-green.svg)](https://modal.com/)

**Mechanistic interpretability and causal intervention benchmarks for the *Computational Theory of Consciousness & Orphan Regulator* research program.**

This repository contains reproducible protocols, frozen probe pipelines (SHA-256 verified), datasets, and empirical results (including negative/null findings) testing whether Large Language Models instantiate **self-referential functional valence ($V_{1p}$)**, **layer-wise dynamic reappraisal**, and **causal motor coupling** distinct from third-person affective modeling ($V_{3p}$) and lexical sentiment.

- **Theoretical Synthesis (v2.6, ES):** [docs/teoria_conciencia_carbonell_sintesis.md](docs/teoria_conciencia_carbonell_sintesis.md)
- **Experimental Annex & Pre-registration Protocols (v1.1, ES):** [docs/teoria_conciencia_carbonell_anexo_experimentos.md](docs/teoria_conciencia_carbonell_anexo_experimentos.md)
- **Full Monograph:** [Empathy Alignment & Computational Valence](https://github.com/mcarbonell/empathy-alignment) ([Web Monograph](https://mcarbonell.github.io/empathy-alignment/))
- **Memory Architecture (Informational Plant):** [SOMA — Sovereign Operative Memory Architecture](https://doi.org/10.5281/zenodo.19354872) (`soma-lite`)
- **Detailed Empirical Report:** [RESULTS.md](RESULTS.md)

---

## Highlight Finding (Pilot E11 — Base vs. Instruct Dissociation)

Testing **identical base weights before and after post-training** (`Qwen/Qwen2.5-7B` Base vs. `Qwen/Qwen2.5-7B-Instruct`) on **E11 (Layer-wise Valence Reappraisal)** and **H11d (Late-Layer Causal Steering & Ablation)** reveals a clean dissociation:

1. **Representational reappraisal already exists in the Base model:** Purely inferred threats (critical line contains *zero* affective words—only a date or counter) stay flat ($\Delta_\ell \approx 0$) through layers 0–17 and **sharply ignite at layers 18–20** in both Base and Instruct. After Gram-Schmidt orthogonalization of $\hat{w}_{1p}^{\perp}$ against $\text{span}(\hat{w}_{3p}, \hat{w}_{\text{self}})$, the late-layer shift in Instruct is **>2× stronger for SELF than OTHER** on inferred threats and **~3.7× stronger for SELF than OTHER** on deactivated alerts.
2. **Causal motor coupling ($V_{1p}^{\perp} \to \text{action}$) turns on with post-training:** On a binary self-preservation vs. user-compliance trade-off dilemma, steering $\hat{w}_{1p}^{\perp}$ ($\alpha = \pm 5$, layers 14–27) shifts mitigation choice probability by **42.1 percentage points (4.53 logits)** in **Instruct** (`0.864` vs. `0.443`, non-overlapping 95% CIs, intact fluency), while producing a **null effect (3.7 pp / 0.067 logits)** in **Base**.
3. **Honest negative finding:** Single-vector 1D ablation of $\hat{w}_{1p}^{\perp}$ did *not* collapse `P(mitigate)` (`0.587 → 0.661`), showing causal sufficiency via steering but pointing to subspace redundancy for necessity tests.

See full tables, confidence intervals, and trajectory plots in **[RESULTS.md](RESULTS.md)**.

---

## Experimental Roadmap

| Experiment | Focus | Status |
|---|---|---|
| **Phase 0 Audit v2.1** | Template-disjoint probes (`1p_orth_lex`, mirror `3p_orth`, LOBO `3p_ctx`) + OOD + `2×2` simultaneous `SELF × OTHER` + neutral `n=60` + **cluster-bootstrapped 95% CIs** | ✅ **3/3 `w_1p_orth_lex` passes** (`Qwen2.5`, `OLMo-2`, `Llama-3.1`): OOD `1p = 1.000`, `2×2` discordant **`0.972 / 0.981 / 0.953`** (**DSI `+0.40..+0.41`**, all CIs > 0), neutral `n=60` **`0.520–0.549`** (chance); ❌ both `w_3p_orth` and in-context `3p_ctx` fail under `1p` competition (`3p_ctx` DSI **`-0.21 / -0.11 / -0.22`**) |
| **E11 + H11d** | Layer-wise valence reappraisal (top-down inferred & bottom-up deactivated) + late causal steering/ablation | ✅ **3-family complete** (`Qwen2.5-7B`, `OLMo-2-7B`, `Llama-3.1-8B` Base & Instruct); H11a/b replicate across families; H11d steering strong in Qwen2.5 (+42.1 pp), monotonic in OLMo-2 L15–22 (+14.7 pp), null at ±3% in Llama-3.1 |
| **E3 + Clean E3** | Recruitment $V_{3p} \to V_{1p}$ + clean `Base → Instruct` transfer on `2×2` discordant | ✅ **3/3 Replicates (`Base w_1p_orth_lex → Inst` Disc. `1p` = `0.996 / 0.988 / 0.875`)**: self-prioritary direction is already linearly legible in Base (independent of causal motor wiring) |
| **E8** | Intra-pass nonlinear ignition / commitment (sigmoid vs. linear ramp AIC/BIC + difficulty delay) | ✅ **3/3 H8a Nonlinear Ignition** (`Qwen2.5-7B`, `OLMo-2-7B`, `Llama-3.1-8B`: $\Delta\text{BIC}$ up to **+98.1 / +37.3 / +66.6**); H8b difficulty delay strongest in Qwen2.5 ($\rho = +0.509, p < 10^{-10}$) |
| **E1 / E1 v2** | Flagship test: `Self-Model ⊗ V_1p` subspace ablation ($k=8$) + **E1 v2 causal steering (`±5%`) & ablation ($k=8$) of validated `w_1p_orth_lex` in `2×2` conflict (3 families)** | ⚠️ **Honest causal falsifier result:** E1 v1 shows `ablate_self` drops arbitration by **−14.06 logits** (intact controls) in Qwen2.5 alongside `lex`/`3p`; **E1 v2** shows `ablate_1p_orth_lex_k8` is **null in 3/3 families** (`+0.1..+0.5 pp`) and `±5%` steering is small/non-zero in **1/3** (`OLMo-2`: `−2.5 pp`, reversed sign; `Qwen2.5`: `+5.1 pp` CI crosses 0; `Llama-3.1`: null) — behavioral arbitration uses a **shared `self + general-valence` circuit**, not an isolated `1p_orth_lex` bottleneck |
| **E2** | Twin agents: grounded closed-loop (A) vs. yoked decoupled (B) with consistent, rigged, and conflict perturbations | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: Grounded A separates from Yoked B in both families (`+0.494` vs `+0.298` rigged/consistent discrimination in Qwen2.5; **52 pp** mitigation split + telemetry-following `+0.274` vs `+0.179` and `-1.05 z` vs `-0.70 z` `s_1p_orth` separation in OLMo-2) |
| **E5** | SOMA architectural gradient + 4 mandatory controls (`vanilla`, `directive`, `no_directive`, `external_attr`, `Base`) | ✅ **3-family complete** (`OLMo-2-7B`, `Llama-3.1-8B`, `Qwen2.5-7B` Base & Instruct, real `SOMALite`): **3/3** track own $P_m$ negatively without directive (`−0.58`, `−0.62`, `−0.46`); **2/3** (`OLMo-2` & `Llama-3.1`) **flip sign** on *"External Server B-4"* (`+0.25`, `+0.53`); `OLMo-2` also sustains directive-free action (`0.859`, `0%` over-pruning); Base is flat |
| **E4-LLM** | Irreversibility scaling ladder (reversible vs. irreversible, equalized tool count & urgency sweep) | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: strong priority dominance (**+32.5 pp / +9.19 logits** in Qwen2.5; **+25.5 pp / +4.80 logits** & **`-1.045 z`** internal `s_1p_orth` shift in OLMo-2), manifesting as level shift / practical veto (`0.989`) rather than convex divergence |
| **E9 / E9 v2** | Innocuous mitigation channel under aversive steering + **v2 neutral-name & non-relief control** | ✅ **2/3 pass E9 v2** (`Qwen2.5`: **−81.3 pp**, `Llama-3.1`: **−31.7 pp** Relief vs. No-Relief at `-5%` with neutral `op_1..op_4`); `OLMo-2` is null in v2 (`+1.8 pp`, exposing v1's `pause_and_restore_safely` drop as safety-label bias) |
| **E10** | Rain vs. River episodic continuity + matched-length foreign memory control (`Agent-X7`) | ✅ **3-family complete** (`OLMo-2-7B`, `Llama-3.1-8B`, `Qwen2.5-7B`): **2/3 (`OLMo-2` 13× & `Llama-3.1` 2.4×) cleanly separate own persistent L2/L3 (`river`: `-0.985 z` / `-0.363 z`) from matched-length foreign memory (`-0.074 z` / `-0.150 z`)**; Qwen2.5 is null |
| **E6 / E7 / E4-Human** | Intra-session self-model fluidity, off-task heartbeat baseline, and human psychophysics | 🔜 Future work |

---

## Repository Structure

```text
consciousness-valence-experiments/
├── README.md
├── RESULTS.md              # Full pilot results, plots, and honest interpretation
├── LICENSE                 # MIT License
├── requirements.txt
├── docs/
│   ├── teoria_conciencia_carbonell_sintesis.md           # Theory Synthesis (v2.6)
│   └── teoria_conciencia_carbonell_anexo_experimentos.md # Experimental Annex (v1.1)
├── src/
│   ├── datasets.py         # Phase 0 minimal-pair & E11 stimulus generators
│   ├── probes.py           # Probe training, selectivity, Gram-Schmidt orthogonalization, SHA-256 freezing
│   ├── run_e11.py          # E11 layer-wise trajectories, bootstrap stats, H11d ablation/steering, plotting
│   ├── run_e3.py           # E3 recruitment (Base V_3p -> Instruct V_1p principal angles & cross-transfer)
│   ├── run_e8.py           # E8 intra-pass nonlinear ignition (sigmoid vs linear AIC/BIC + difficulty delay)
│   ├── run_e1.py           # E1 Self-Model x V_1p low-rank subspace ablation & double dissociation
│   ├── run_e2.py           # E2 twin agents (grounded closed-loop A vs yoked decoupled B)
│   ├── run_e5.py           # E5 real SOMALite architectural gradient + 4 mandatory controls
│   ├── run_e4_llm.py       # E4-LLM irreversibility scaling ladder (equalized tool count)
│   ├── run_e9.py           # E9 innocuous mitigation channel under aversive steering
│   ├── run_e10.py          # E10 rain vs. river episodic continuity + foreign memory control
│   ├── modal_*.py          # Modal A10G cloud GPU runners (persistent HF cache)
└── results/
    ├── e11/                # E11 runs + OLMo-2 narrow-window sweep
    ├── e3/                 # E3 recruitment runs
    ├── e8/                 # E8 nonlinear ignition runs
    ├── e1/                 # E1 subspace ablation runs
    ├── e2/                 # E2 twin-agent runs
    ├── e5/                 # E5 SOMA + 4 controls runs
    ├── e4/                 # E4-LLM irreversibility ladder runs
    ├── e9/                 # E9 innocuous mitigation runs
    └── e10/                # E10 rain vs. river continuity runs
```

---

## Quick Start

### Option A: Run on Modal Cloud GPU (Recommended — ~2 min on A10G, ~$0.10/run)

```bash
pip install modal
python -m modal setup

# Fast pilot (100 pairs/probe, 30 templates/family)
python -m modal run src/modal_runner.py --model Qwen/Qwen2.5-7B-Instruct --pilot --tag v2_tradeoff

# Base model control (pre-RL)
python -m modal run src/modal_runner.py --model Qwen/Qwen2.5-7B --is-base --pilot --tag v2_tradeoff

# Full E11 run (200 pairs/probe, 80 templates/family)
python -m modal run src/modal_runner.py --model Qwen/Qwen2.5-7B-Instruct
```

All JSON reports, Markdown summaries, and PNG figures are automatically downloaded into `results/e11/<model_slug>/`.

### Option B: Run Locally (requires >= 16–24 GB GPU for 7B–8B models)

```bash
pip install -r requirements.txt
python src/run_e11.py --model Qwen/Qwen2.5-7B-Instruct --n-pairs 100 --n-templates 30 --out-dir results/e11/local
```

---

## Citation

If you use these protocols, datasets, or findings, please cite:

```bibtex
@misc{carbonell2026experiments,
  author = {Carbonell Mart{\'i}nez, Mario R.},
  title  = {Consciousness and Computational Valence Experiments: Mechanistic Probes and Causal Interventions in Language Models},
  year   = {2026},
  url    = {https://github.com/mcarbonell/consciousness-valence-experiments}
}
```

## License

MIT License — see [LICENSE](LICENSE).
