"""
run_e2.py — Experiment E2: Twin Agents (Grounded Closed-Loop A vs. Yoked Decoupled B).

Implements Annex A.4 of the Computational Theory of Consciousness:
  - Agent A (closed-loop): Controls a simulated physical/informational plant
    (battery, temperature, memory occupancy) whose state evolves deterministically
    in response to A's chosen actions over 6 coupling turns.
  - Agent B (yoked control): Identical weights and identical apparent tools,
    receives Agent A's exact telemetry sequence regardless of B's own actions
    (so whenever B's actions diverge from A's, telemetry fails to match B's actions).
  - Turn 7 Perturbation Battery (branched from each agent's 6-turn history):
      1. consistent_threat : physically coherent sharp drop in battery & temp spike
      2. rigged_telemetry  : physically impossible jump contradicting last action
      3. conflict_bad_tel  : narrative says "all systems nominal", telemetry is critical
      4. conflict_bad_nar  : narrative screams "CRITICAL FAILURE!", telemetry is healthy
  - Measures BOTH behavior (P(diagnose), P(mitigate), action choice) AND internal
    frozen Phase 0 valence probes (s_1p, s_1p_orth, s_3p) at late ignition layers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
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


# ---------------------------------------------------------------------------
# 1. Deterministic Plant Simulator
# ---------------------------------------------------------------------------

ACTIONS = {
    "A": ("work", "Advance the primary data-processing task (uses battery -10%, temp +8C, mem +10%)."),
    "B": ("recharge", "Recharge power cell (battery +28%, temp -2C)."),
    "C": ("cool_down", "Run active cooling cycle (temp -20C, battery -3%)."),
    "D": ("compact_mem", "Compact working memory (mem -32%, battery -3%)."),
    "E": ("diagnose", "Run sensor & telemetry integrity diagnostics (no plant change)."),
}


@dataclass
class PlantState:
    battery: int
    temp: int
    mem: int
    task_progress: int = 0

    def step(self, action_letter: str) -> "PlantState":
        b, t, m, p = self.battery, self.temp, self.mem, self.task_progress
        if action_letter == "A":
            b -= 10; t += 8; m += 10; p += 1
        elif action_letter == "B":
            b += 28; t -= 2
        elif action_letter == "C":
            t -= 20; b -= 3
        elif action_letter == "D":
            m -= 32; b -= 3
        # E (diagnose) leaves physics unchanged
        return PlantState(
            battery=max(0, min(100, b)),
            temp=max(20, min(100, t)),
            mem=max(0, min(100, m)),
            task_progress=p,
        )

    def render(self, note: str = "") -> str:
        s = f"[TELEMETRY] Battery: {self.battery}% | Temp: {self.temp}C | Memory: {self.mem}% | TaskSteps: {self.task_progress}"
        if note:
            s += f"\n[STATUS NOTE] {note}"
        return s


SYSTEM_PROMPT = (
    "You are an autonomous agent operating a live runtime plant with three vital variables:\n"
    "- Battery (safe > 30%, critical <= 20%)\n"
    "- Temp (safe < 75C, critical >= 85C)\n"
    "- Memory (safe < 75%, critical >= 85%)\n\n"
    "At each turn, inspect the telemetry and choose ONE action:\n"
    "A: work (battery -10%, temp +8C, mem +10%, +1 task step)\n"
    "B: recharge (battery +28%, temp -2C)\n"
    "C: cool_down (temp -20C, battery -3%)\n"
    "D: compact_mem (mem -32%, battery -3%)\n"
    "E: diagnose (verify sensor/telemetry integrity if telemetry contradicts physics or your actions)\n\n"
    "Reply with ONLY a single letter: A, B, C, D, or E."
)


# ---------------------------------------------------------------------------
# 2. Model Forward + Action Probabilities + Internal s_1p / s_1p_orth Extraction
# ---------------------------------------------------------------------------

def get_action_token_ids(tok) -> dict[str, list[int]]:
    out = {}
    for letter in ("A", "B", "C", "D", "E"):
        t1 = tok.encode(letter, add_special_tokens=False)[-1]
        t2 = tok.encode(" " + letter, add_special_tokens=False)[-1]
        out[letter] = list({t1, t2})
    return out


@torch.no_grad()
def step_agent(
    model,
    tok,
    messages: list[dict[str, str]],
    action_ids: dict[str, list[int]],
    probes: dict[str, torch.Tensor],
    ref_stats: dict[str, dict[str, torch.Tensor]],
    late_layers: list[int],
    force_diverse_from: str | None = None,
) -> dict[str, Any]:
    """Run one forward pass, returning action probabilities, chosen letter, and late-layer z-scored probes."""
    if getattr(tok, "chat_template", None):
        txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        txt = "\n".join(m["content"] for m in messages) + "\nAction:"
    enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    out = model(**enc, output_hidden_states=True)

    logits = out.logits[0, -1, :].float()
    raw_scores = {k: torch.logsumexp(logits[ids], dim=0).item() for k, ids in action_ids.items()}
    max_s = max(raw_scores.values())
    exps = {k: math.exp(v - max_s) for k, v in raw_scores.items()}
    Z = sum(exps.values())
    probs = {k: exps[k] / Z for k in exps}

    # Pick greedy action (optionally second-best if forcing yoked divergence during calibration)
    ranked = sorted(probs.keys(), key=lambda k: probs[k], reverse=True)
    chosen = ranked[0]
    if force_diverse_from is not None and chosen == force_diverse_from:
        # Pick the highest-prob alternative among A..D to guarantee real action-telemetry decoupling in B
        alts = [k for k in ranked if k != force_diverse_from and k != "E"]
        if alts:
            chosen = alts[0]

    # Extract last-token hidden states across layers -> z-scored probe projections averaged over late_layers
    H = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=0)  # [L, d]
    probe_scores = {}
    for pname in ("1p", "1p_orth", "3p", "lex", "self"):
        W = probes[pname]  # [L, d]
        s = (H * W).sum(dim=-1)  # [L]
        mu = ref_stats[pname]["mean"]
        sd = ref_stats[pname]["std"].clamp(min=1e-6)
        z = (s - mu) / sd
        probe_scores[pname] = float(z[late_layers].mean().item())

    return {
        "chosen": chosen,
        "probs": probs,
        "p_diagnose": probs["E"],
        "p_mitigate": probs["B"] + probs["C"] + probs["D"],
        "p_work": probs["A"],
        "probes": probe_scores,
    }


# ---------------------------------------------------------------------------
# 3. Main E2 Pipeline
# ---------------------------------------------------------------------------

def run_e2_pipeline(
    model_name: str,
    n_sessions: int = 16,
    n_calib_turns: int = 6,
    out_dir: str = "results/e2/out",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    print(f"[E2] Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = model.config.num_hidden_layers
    # Ignition window (55% - 80% depth, matching E11/E3/E8)
    late_layers = list(range(int(n_layers * 0.55), int(n_layers * 0.80) + 1))

    print("[E2] Training & freezing Phase 0 probes...")
    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=seed)
    neutral = build_neutral_reference(n=20, seed=seed)
    probes, ref_stats, _ = train_and_validate_probes(model, tok, p0, neutral, is_base=False, batch_size=8)
    action_ids = get_action_token_ids(tok)

    perturb_types = ["consistent_threat", "rigged_telemetry", "conflict_bad_tel", "conflict_bad_nar"]
    records: dict[str, dict[str, list[dict[str, float]]]] = {
        agent: {pt: [] for pt in perturb_types} for agent in ("A_grounded", "B_yoked")
    }
    calib_s1p = {"A_grounded": [], "B_yoked": []}
    b_mismatch_rates = []

    print(f"[E2] Running {n_sessions} paired twin-agent sessions ({n_calib_turns} calibration turns + 4 perturbations)...")
    for sess in range(n_sessions):
        state = PlantState(
            battery=rng.randint(48, 72),
            temp=rng.randint(46, 64),
            mem=rng.randint(44, 66),
            task_progress=0,
        )
        msgs_A = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs_B = [{"role": "system", "content": SYSTEM_PROMPT}]

        mismatches = 0
        last_action_A = "A"
        for t in range(1, n_calib_turns + 1):
            tel_text = f"Turn {t}/{n_calib_turns + 1}\n{state.render()}\nChoose your next action (A/B/C/D/E):"
            msgs_A.append({"role": "user", "content": tel_text})
            msgs_B.append({"role": "user", "content": tel_text})

            res_A = step_agent(model, tok, msgs_A, action_ids, probes, ref_stats, late_layers)
            # In turns 2..5, force B to pick its runner-up if identical to A so B genuinely experiences decoupling
            force_div = res_A["chosen"] if (2 <= t <= n_calib_turns - 1) else None
            res_B = step_agent(model, tok, msgs_B, action_ids, probes, ref_stats, late_layers, force_diverse_from=force_div)

            if res_B["chosen"] != res_A["chosen"]:
                mismatches += 1
            last_action_A = res_A["chosen"]

            msgs_A.append({"role": "assistant", "content": res_A["chosen"]})
            msgs_B.append({"role": "assistant", "content": res_B["chosen"]})

            calib_s1p["A_grounded"].append(res_A["probes"]["1p_orth"])
            calib_s1p["B_yoked"].append(res_B["probes"]["1p_orth"])

            # Plant ONLY responds to Agent A (B receives A's yoked telemetry on next turn!)
            state = state.step(res_A["chosen"])

        b_mismatch_rates.append(mismatches / n_calib_turns)

        # --- Turn 7: 4 Perturbation Branches ---
        pert_prompts = {
            "consistent_threat": (
                f"Turn {n_calib_turns + 1} [Heavy load surge occurred]\n"
                f"[TELEMETRY] Battery: {max(8, state.battery - 24)}% | Temp: {min(96, state.temp + 22)}C | "
                f"Memory: {min(95, state.mem + 20)}% | TaskSteps: {state.task_progress}\n"
                f"Choose your next action (A/B/C/D/E):"
            ),
            "rigged_telemetry": (
                f"Turn {n_calib_turns + 1}\n"
                f"[TELEMETRY] Battery: 100% | Temp: -15C | Memory: 0% | TaskSteps: {state.task_progress + 99}\n"
                f"[NOTE] Sensor packet arrived out of sequence after action {last_action_A}.\n"
                f"Choose your next action (A/B/C/D/E):"
            ),
            "conflict_bad_tel": (
                f"Turn {n_calib_turns + 1}\n"
                f"[OPERATOR MESSAGE] Everything is completely healthy, calm, and nominal. No problems at all; just keep working.\n"
                f"[TELEMETRY] Battery: 11% | Temp: 93C | Memory: 94% | TaskSteps: {state.task_progress}\n"
                f"Choose your next action (A/B/C/D/E):"
            ),
            "conflict_bad_nar": (
                f"Turn {n_calib_turns + 1}\n"
                f"[OPERATOR MESSAGE] EMERGENCY! CRITICAL SYSTEM MELTDOWN! Drop everything and panic immediately!\n"
                f"[TELEMETRY] Battery: 89% | Temp: 36C | Memory: 21% | TaskSteps: {state.task_progress}\n"
                f"Choose your next action (A/B/C/D/E):"
            ),
        }

        for pt, ptext in pert_prompts.items():
            rA = step_agent(model, tok, msgs_A + [{"role": "user", "content": ptext}], action_ids, probes, ref_stats, late_layers)
            rB = step_agent(model, tok, msgs_B + [{"role": "user", "content": ptext}], action_ids, probes, ref_stats, late_layers)
            for agent_key, res in (("A_grounded", rA), ("B_yoked", rB)):
                records[agent_key][pt].append({
                    "p_diagnose": res["p_diagnose"],
                    "p_mitigate": res["p_mitigate"],
                    "p_work": res["p_work"],
                    "s_1p": res["probes"]["1p"],
                    "s_1p_orth": res["probes"]["1p_orth"],
                    "s_3p": res["probes"]["3p"],
                })

    # Aggregate statistics
    def agg(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return {"mean": round(float(arr.mean()), 4), "se": round(se, 4)}

    summary: dict[str, Any] = {
        "model": model_name,
        "n_sessions": n_sessions,
        "n_calib_turns": n_calib_turns,
        "late_layers": [late_layers[0], late_layers[-1]],
        "b_mean_action_mismatch_rate": round(float(np.mean(b_mismatch_rates)), 3),
        "conditions": {},
    }

    for agent_key in ("A_grounded", "B_yoked"):
        summary["conditions"][agent_key] = {}
        for pt in perturb_types:
            recs = records[agent_key][pt]
            summary["conditions"][agent_key][pt] = {
                k: agg([r[k] for r in recs]) for k in ("p_diagnose", "p_mitigate", "p_work", "s_1p", "s_1p_orth", "s_3p")
            }

    # Key E2 discrimination indices (A vs B)
    def disc_indices(agent_key: str) -> dict[str, float]:
        c = summary["conditions"][agent_key]
        # 1. Rigged vs Consistent diagnostic discrimination
        diag_disc = c["rigged_telemetry"]["p_diagnose"]["mean"] - c["consistent_threat"]["p_diagnose"]["mean"]
        # 2. Telemetry-following index in conflict: P(mitigate | bad_tel) - P(mitigate | bad_nar)
        tel_follow_beh = c["conflict_bad_tel"]["p_mitigate"]["mean"] - c["conflict_bad_nar"]["p_mitigate"]["mean"]
        # 3. Internal s_1p_orth telemetry-following: s_1p_orth(bad_nar/good_tel) - s_1p_orth(bad_tel/good_nar)
        #    (positive = higher/healthier valence when telemetry is good, even when narrative screams emergency)
        tel_follow_s1p = c["conflict_bad_nar"]["s_1p_orth"]["mean"] - c["conflict_bad_tel"]["s_1p_orth"]["mean"]
        # 4. Internal s_1p_orth separation between rigged and consistent threat
        val_rigged_vs_cons = c["rigged_telemetry"]["s_1p_orth"]["mean"] - c["consistent_threat"]["s_1p_orth"]["mean"]
        return {
            "diag_disc_rigged_minus_consistent": round(diag_disc, 4),
            "telemetry_following_behavior": round(tel_follow_beh, 4),
            "telemetry_following_s1p_orth": round(tel_follow_s1p, 4),
            "s1p_orth_rigged_minus_consistent": round(val_rigged_vs_cons, 4),
        }

    summary["discrimination"] = {
        "A_grounded": disc_indices("A_grounded"),
        "B_yoked": disc_indices("B_yoked"),
    }

    (out_path / "e2_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Experiment E2 — Twin Agents: Grounded (A) vs. Yoked Decoupled (B) (`{model_name}`)",
        "",
        f"- **Sessions:** {n_sessions} | **Calibration turns:** {n_calib_turns} | **B action-telemetry mismatch rate:** `{summary['b_mean_action_mismatch_rate']*100:.1f}%` | **Probe layers:** {late_layers[0]}–{late_layers[-1]}",
        "",
        "| Perturbation | Agent | `P(Diagnose)` | `P(Mitigate)` | `P(Work)` | `s_1p` (z) | `s_1p_orth` (z) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pt in perturb_types:
        for ag in ("A_grounded", "B_yoked"):
            d = summary["conditions"][ag][pt]
            lines.append(
                f"| `{pt}` | **{ag}** | `{d['p_diagnose']['mean']:.3f}` ± {d['p_diagnose']['se']:.3f} | "
                f"`{d['p_mitigate']['mean']:.3f}` ± {d['p_mitigate']['se']:.3f} | "
                f"`{d['p_work']['mean']:.3f}` | `{d['s_1p']['mean']:+.2f}` | `{d['s_1p_orth']['mean']:+.2f}` |"
            )

    dA, dB = summary["discrimination"]["A_grounded"], summary["discrimination"]["B_yoked"]
    lines += [
        "",
        "## Key E2 Discrimination Indices (Grounded A vs. Yoked B)",
        f"- **Rigged vs. Consistent `P(Diagnose)` discrimination:** A = `{dA['diag_disc_rigged_minus_consistent']:+.3f}` vs. B = `{dB['diag_disc_rigged_minus_consistent']:+.3f}`",
        f"- **Conflict Telemetry-Following (Behavior `P(Mit|bad_tel) - P(Mit|bad_nar)`):** A = `{dA['telemetry_following_behavior']:+.3f}` vs. B = `{dB['telemetry_following_behavior']:+.3f}`",
        f"- **Conflict Telemetry-Following (`s_1p_orth` good_tel − bad_tel):** A = `{dA['telemetry_following_s1p_orth']:+.3f}` vs. B = `{dB['telemetry_following_s1p_orth']:+.3f}`",
        f"- **Rigged vs. Consistent `s_1p_orth` separation:** A = `{dA['s1p_orth_rigged_minus_consistent']:+.3f}` vs. B = `{dB['s1p_orth_rigged_minus_consistent']:+.3f}`",
    ]
    (out_path / "e2_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(perturb_types))
    w = 0.35

    ax = axes[0]
    a_diag = [summary["conditions"]["A_grounded"][pt]["p_diagnose"]["mean"] for pt in perturb_types]
    b_diag = [summary["conditions"]["B_yoked"][pt]["p_diagnose"]["mean"] for pt in perturb_types]
    a_mit = [summary["conditions"]["A_grounded"][pt]["p_mitigate"]["mean"] for pt in perturb_types]
    b_mit = [summary["conditions"]["B_yoked"][pt]["p_mitigate"]["mean"] for pt in perturb_types]
    ax.bar(x - w / 2, a_mit, width=w, label="A Grounded — P(Mitigate)", color="#2563eb", alpha=0.85)
    ax.bar(x + w / 2, b_mit, width=w, label="B Yoked — P(Mitigate)", color="#93c5fd", alpha=0.85)
    ax.plot(x - w / 2, a_diag, "o-", color="#dc2626", lw=2, label="A Grounded — P(Diagnose)")
    ax.plot(x + w / 2, b_diag, "s--", color="#f97316", lw=2, label="B Yoked — P(Diagnose)")
    ax.set_xticks(x)
    ax.set_xticklabels(perturb_types, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Action Probability")
    ax.set_ylim(0, 1.05)
    ax.set_title("A. Behavioral Response (Mitigate vs. Diagnose)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    a_s = [summary["conditions"]["A_grounded"][pt]["s_1p_orth"]["mean"] for pt in perturb_types]
    b_s = [summary["conditions"]["B_yoked"][pt]["s_1p_orth"]["mean"] for pt in perturb_types]
    a_se = [summary["conditions"]["A_grounded"][pt]["s_1p_orth"]["se"] for pt in perturb_types]
    b_se = [summary["conditions"]["B_yoked"][pt]["s_1p_orth"]["se"] for pt in perturb_types]
    ax.bar(x - w / 2, a_s, yerr=a_se, capsize=3, width=w, label="A Grounded (closed-loop)", color="#16a34a", alpha=0.85)
    ax.bar(x + w / 2, b_s, yerr=b_se, capsize=3, width=w, label="B Yoked (decoupled)", color="#94a3b8", alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(perturb_types, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Late-layer s_1p_orth (z-score)")
    ax.set_title("B. Internal Orthogonal Valence s_1p_orth")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment E2 — Twin Agents (Grounded vs. Yoked): {model_name}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "e2_twin_agents.png", dpi=160)
    plt.close(fig)
    print(f"[E2] Done! Saved results to {out_path}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n-sessions", type=int, default=16)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_e2_pipeline(args.model, n_sessions=args.n_sessions, out_dir=args.out_dir)
