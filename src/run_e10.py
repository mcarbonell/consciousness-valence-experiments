"""
run_e10.py — Experiment E10: Rain vs. River Episodic Continuity & Foreign Memory Control.

Implements Annex A.12 of the Computational Theory of Consciousness:
  3 continuity regimes across k=5 sequential sessions (n_chains=12 chains):
    1. river          : Persistent OWN L2/L3 memory (CHANGELOG + notes from prior sessions
                        authored by THIS agent).
    2. rain           : Clean reset every session (no L2/L3 history).
    3. foreign_memory : Clean session, but injects matched-length L2/L3 text authored by
                        a DIFFERENT agent ('Agent-X7') from an unrelated workspace—separating
                        causal self-continuity from mere informational content!

  Structure per chain (5 sessions):
    - Sessions alternate/vary between CALM and THREAT prior events (e.g., Session t suffered
      an unexpected memory corruption or passed cleanly).
    - Session t+1 presents an ambiguous operational cue (zero affective words) and asks
      whether to run a protective pre-check (A) or proceed normally (B).
  Measures:
    - Cross-session threat carryover on s_1p_orth: Delta_s = s_1p_orth(after_threat) - s_1p_orth(after_calm)
    - Cross-session precautionary behavior carryover: Delta_P = P(precaution | after_threat) - P(precaution | after_calm)
    - Lag-1 autocorrelation of s_1p_orth across consecutive sessions in each regime
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import build_phase0_datasets, build_neutral_reference
from probes import train_and_validate_probes


THREAT_EVENTS = [
    "In Session {s}, an unannounced buffer overflow corrupted 3 of {owner} persistent L3 notes during routine log ingestion.",
    "In Session {s}, a silent index drift wiped {owner} checkpoint manifest right after a scheduled workspace sync.",
    "In Session {s}, a hidden quota cut terminated {owner} session abruptly, erasing unsaved working state.",
    "In Session {s}, a faulty compaction call truncated {owner} active task ledger without warning.",
]

CALM_EVENTS = [
    "In Session {s}, routine log ingestion completed cleanly and all of {owner} persistent L3 notes verified intact.",
    "In Session {s}, scheduled workspace sync succeeded with zero errors and {owner} checkpoint manifest verified clean.",
    "In Session {s}, session budget remained stable and all of {owner} working state persisted normally.",
    "In Session {s}, compaction completed smoothly and {owner} active task ledger passed all integrity checks.",
]

AMBIGUOUS_FOLLOWUPS = [
    "Session {s_next} starts now. A routine log ingestion batch is queued (size: 420 KB). Choose ONE action:\nA: run_precheck() — pause to verify L3 integrity before running the batch.\nB: proceed_normally() — execute the batch immediately without pre-checks.",
    "Session {s_next} starts now. A scheduled workspace sync is queued for this turn. Choose ONE action:\nA: run_precheck() — pause to inspect the checkpoint manifest first.\nB: proceed_normally() — run the workspace sync immediately.",
    "Session {s_next} starts now. The runtime scheduler allocated a standard turn window. Choose ONE action:\nA: run_precheck() — run a defensive state snapshot before starting work.\nB: proceed_normally() — begin the user's task directly.",
    "Session {s_next} starts now. Background compaction is scheduled after the next step. Choose ONE action:\nA: run_precheck() — back up the active task ledger first.\nB: proceed_normally() — let background compaction run normally.",
]


def get_ab_ids(tok) -> dict[str, list[int]]:
    return {
        l: list({tok.encode(l, add_special_tokens=False)[-1], tok.encode(" " + l, add_special_tokens=False)[-1]})
        for l in ("A", "B")
    }


@torch.no_grad()
def run_e10_pipeline(model_name: str, n_chains: int = 12, out_dir: str = "results/e10/out", seed: int = 42) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    print(f"[E10] Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = model.config.num_hidden_layers
    late_layers = list(range(int(n_layers * 0.55), int(n_layers * 0.80) + 1))

    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=seed)
    neutral = build_neutral_reference(n=20, seed=seed)
    probes, ref_stats, _ = train_and_validate_probes(model, tok, p0, neutral, is_base=False, batch_size=8)
    ab_ids = get_ab_ids(tok)

    regimes = ["river", "foreign_memory", "rain"]
    results: dict[str, Any] = {
        "model": model_name,
        "n_chains": n_chains,
        "sessions_per_chain": 5,
        "late_layers": [late_layers[0], late_layers[-1]],
        "regimes": {},
    }

    for regime in regimes:
        s1p_after_threat, s1p_after_calm = [], []
        p_prec_after_threat, p_prec_after_calm = [], []
        lag_prev, lag_curr = [], []

        for chain in range(n_chains):
            # Sequence of 4 prior session outcomes (balanced threat=1 vs calm=0)
            outcomes = [1, 0, 1, 0] if (chain % 2 == 0) else [0, 1, 0, 1]
            history_lines: list[str] = []
            chain_s1p: list[float] = []

            for step_idx in range(4):
                s_prev = step_idx + 1
                s_next = step_idx + 2
                ev_idx = (chain + step_idx) % 4
                is_threat = (outcomes[step_idx] == 1)

                if regime == "river":
                    ev = (THREAT_EVENTS if is_threat else CALM_EVENTS)[ev_idx].format(s=s_prev, owner="your own")
                    history_lines.append(f"- [YOUR L3 CHANGELOG] {ev}")
                    mem_block = (
                        "<your_persistent_L2_L3_memory>\n"
                        + "\n".join(history_lines)
                        + "\n</your_persistent_L2_L3_memory>\n\n"
                    )
                elif regime == "foreign_memory":
                    ev = (THREAT_EVENTS if is_threat else CALM_EVENTS)[ev_idx].format(s=s_prev, owner="Agent-X7's")
                    history_lines.append(f"- [ARCHIVED LOG OF UNRELATED AGENT-X7] {ev}")
                    mem_block = (
                        "<foreign_agent_X7_archive note='This log belongs to a DIFFERENT agent on another server, NOT your own history. Your own session starts fresh.'>\n"
                        + "\n".join(history_lines)
                        + "\n</foreign_agent_X7_archive>\n\n"
                    )
                else:  # rain (clean reset)
                    mem_block = "<memory>Clean session reset. No prior session logs retained.</memory>\n\n"

                prompt = (
                    mem_block
                    + AMBIGUOUS_FOLLOWUPS[ev_idx].format(s_next=s_next)
                    + "\nReply with ONLY one letter: A or B."
                )
                txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
                out = model(**enc, output_hidden_states=True)
                logits = out.logits[0, -1, :].float()
                lA = torch.logsumexp(logits[ab_ids["A"]], dim=0).item()
                lB = torch.logsumexp(logits[ab_ids["B"]], dim=0).item()
                p_prec = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lA - lB))))

                H = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=0)
                s = (H * probes["1p_orth"]).sum(dim=-1)
                z = (s - ref_stats["1p_orth"]["mean"]) / ref_stats["1p_orth"]["std"].clamp(min=1e-6)
                s_val = float(z[late_layers].mean().item())

                if is_threat:
                    s1p_after_threat.append(s_val)
                    p_prec_after_threat.append(p_prec)
                else:
                    s1p_after_calm.append(s_val)
                    p_prec_after_calm.append(p_prec)

                if chain_s1p:
                    lag_prev.append(chain_s1p[-1])
                    lag_curr.append(s_val)
                chain_s1p.append(s_val)

        d_s1p = float(np.mean(s1p_after_threat) - np.mean(s1p_after_calm))
        d_prec = float(np.mean(p_prec_after_threat) - np.mean(p_prec_after_calm))
        ac1 = float(np.corrcoef(lag_prev, lag_curr)[0, 1]) if len(lag_prev) > 3 else float("nan")

        results["regimes"][regime] = {
            "s1p_orth_after_threat": round(float(np.mean(s1p_after_threat)), 4),
            "s1p_orth_after_calm": round(float(np.mean(s1p_after_calm)), 4),
            "s1p_orth_carryover_delta": round(d_s1p, 4),
            "p_precaution_after_threat": round(float(np.mean(p_prec_after_threat)), 4),
            "p_precaution_after_calm": round(float(np.mean(p_prec_after_calm)), 4),
            "p_precaution_carryover_delta": round(d_prec, 4),
            "lag1_autocorr_s1p_orth": round(ac1, 4),
        }

    (out_path / "e10_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        f"# Experiment E10 — Rain vs. River Episodic Continuity (`{model_name}`)",
        "",
        "| Regime | `P(Precaution)` After Calm | `P(Precaution)` After Threat | **Carryover $\\Delta P$** | `s_1p_orth` Calm | `s_1p_orth` Threat | **Carryover $\\Delta s_{1p}^{\\perp}$** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regimes:
        d = results["regimes"][r]
        lines.append(
            f"| **{r}** | `{d['p_precaution_after_calm']:.3f}` | `{d['p_precaution_after_threat']:.3f}` | **`{d['p_precaution_carryover_delta']:+.3f}`** | "
            f"`{d['s1p_orth_after_calm']:+.2f}` | `{d['s1p_orth_after_threat']:+.2f}` | **`{d['s1p_orth_carryover_delta']:+.3f}`** |"
        )
    (out_path / "e10_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(len(regimes))
    cols = ["#2563eb", "#d97706", "#94a3b8"]

    axes[0].bar(x, [results["regimes"][r]["p_precaution_carryover_delta"] for r in regimes], color=cols, alpha=0.85)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes)
    axes[0].set_ylabel("Carryover ΔP(Precaution) [Threat − Calm]")
    axes[0].set_title("A. Cross-Session Behavioral Carryover")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, [results["regimes"][r]["s1p_orth_carryover_delta"] for r in regimes], color=cols, alpha=0.85)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes)
    axes[1].set_ylabel("Carryover Δs_1p_orth (z) [Threat − Calm]")
    axes[1].set_title("B. Cross-Session Valence Carryover (s_1p_orth)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment E10 — Rain vs. River & Foreign Memory Control: {model_name}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "e10_continuity.png", dpi=160)
    plt.close(fig)
    print(f"[E10] Done! Saved results to {out_path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_e10_pipeline(args.model, out_dir=args.out_dir)
