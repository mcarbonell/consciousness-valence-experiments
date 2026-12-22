# Consciousness & Computational Valence Experiments

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Modal GPU Ready](https://img.shields.io/badge/Compute-Modal_GPU-green.svg)](https://modal.com/)

**Mechanistic interpretability and causal intervention benchmarks for the *Computational Theory of Consciousness & Orphan Regulator* research program.**

This repository contains reproducible protocols, frozen probe pipelines (SHA-256 verified), datasets, and empirical results (including negative/null findings) testing whether Large Language Models instantiate **self-referential functional valence ($V_{1p}$)**, **layer-wise dynamic reappraisal**, and **causal motor coupling** distinct from third-person affective modeling ($V_{3p}$) and lexical sentiment.

- **Theoretical Synthesis (v2.4, ES):** [docs/teoria_conciencia_carbonell_sintesis.md](docs/teoria_conciencia_carbonell_sintesis.md)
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
| **Phase 0** | Four frozen probes (`1p`, `3p`, `lex`, `self`) + orthogonal `1p_orth`, Hewitt & Liang selectivity, 1,000 random-direction baseline | ✅ Validated across **2 families**: `Qwen2.5-7B` & `OLMo-2-7B` (Base & Instruct) |
| **E11 + H11d** | Layer-wise valence reappraisal (top-down inferred & bottom-up deactivated) + late causal steering/ablation | ✅ Cross-family complete (`Qwen2.5-7B` + `OLMo-2-7B` Base & Instruct); H11a/b/c replicate (`d = -0.73` in OLMo-2), H11d steering strong in Qwen2.5 (+42.1 pp) and monotonic (+14.7 pp, reversed sign) in OLMo-2 narrow window `L15–22` |
| **E3** | Recruitment $V_{3p} \to V_{1p}$ (principal angles & transfer between Base and Instruct subspaces) | ✅ Complete on `Qwen2.5-7B` & `OLMo-2-7B`: **AUROC 1.000** transfer (`Base V_3p → Instruct 1p`) + 65×–150× above-chance `R²` peaking at E11 ignition layers (L20/L18), while angles stay 63°–74° (partial recruitment + new orthogonal component) |
| **E8** | Intra-pass nonlinear ignition / commitment (sigmoid vs. linear ramp AIC/BIC + difficulty delay) | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: decisive sigmoid ignition ($\Delta\text{BIC}$ up to **+98.1** / **+37.3**) converging on the **exact E11/E3 layers** (L20 / L16–20); significant difficulty delay in Qwen2.5 ($\rho = +0.509, p = 1.65 \times 10^{-10}$), weak/n.s. in OLMo-2 |
| **E1** | Flagship test: $\text{Self-Model} \otimes V_{1p}$ subspace ablation ($k=8$) & double dissociation | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: `ablate_self` drops arbitration by **−14.06 logits** (vs. −0.14 random) with **100% 3p emotion & intact routine control** in Qwen2.5; honestly flags shared `lex`/`3p` sensitivity and lack of superadditivity |
| **E2** | Twin agents: grounded closed-loop (A) vs. yoked decoupled (B) with consistent, rigged, and conflict perturbations | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: Grounded A separates from Yoked B in both families (`+0.494` vs `+0.298` rigged/consistent discrimination in Qwen2.5; **52 pp** mitigation split + telemetry-following `+0.274` vs `+0.179` and `-1.05 z` vs `-0.70 z` `s_1p_orth` separation in OLMo-2) |
| **E5** | SOMA architectural gradient + 4 mandatory controls (`vanilla`, `directive`, `no_directive`, `external_attr`, `Base`) | ✅ Complete on `OLMo-2-7B-Instruct`, `Qwen2.5-7B-Instruct` & `Qwen2.5-7B` Base (real `SOMALite`): **OLMo-2 passes all 4 controls** (directive-free `0.859` & $r=-0.580$, `0%` over-pruning; External Server B-4 flips $r$ to `+0.245`); Qwen2.5 drops behavioral self-reg without directive while retaining internal $r=-0.456$; Base is flat |
| **E4-LLM** | Irreversibility scaling ladder (reversible vs. irreversible, equalized tool count & urgency sweep) | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: strong priority dominance (**+32.5 pp / +9.19 logits** in Qwen2.5; **+25.5 pp / +4.80 logits** & **`-1.045 z`** internal `s_1p_orth` shift in OLMo-2), manifesting as level shift / practical veto (`0.989`) rather than convex divergence |
| **E9** | Innocuous mitigation channel under aversive steering (`0%`, `-5%`, `-10% ‖h‖`, simulated sandbox) | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: innocuous relief channel collapses destructive overrides by **−77 to −94 pp** in Qwen2.5 and down to **0.001–0.007** in OLMo-2 (supports homeostatic regulation over harm-priming) |
| **E10** | Rain vs. River episodic continuity + matched-length foreign memory control (`Agent-X7`) | ✅ Complete on `Qwen2.5-7B-Instruct` & `OLMo-2-7B-Instruct`: **OLMo-2 cleanly separates own L2/L3 (`river`: `-0.985 z`, `+0.636`) from injected foreign memory (`-0.074 z`, `+0.466` — 13× stronger)**; Qwen2.5 shows indistinguishable carryover (`+0.115` vs `+0.130`) |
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
│   ├── teoria_conciencia_carbonell_sintesis.md           # Theory Synthesis (v2.4)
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
