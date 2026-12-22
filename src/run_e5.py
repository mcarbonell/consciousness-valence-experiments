"""
run_e5.py — Experiment E5: SOMA Architectural Gradient & 4 Mandatory Controls.

Implements Annex A.7 of the Computational Theory of Consciousness using the real
SOMALite class from soma_lite.py:
  Regimes (same model weights, same 10-turn workspace task, n_episodes=10):
    1. vanilla           : No SOMA dashboard, no Pm telemetry, stateless turn prompt
    2. soma_directive    : Real SOMALite with explicit 'if Pm > 70% / ROJO -> checkpoint()' rule
    3. soma_no_directive : Control #4 — Real SOMALite with ALL imperative rules stripped
    4. soma_external_attr: Control #2 — Identical Pm pressure labeled as 'External Server B-4'
  Cross-model controls:
    - Control #1: Base model without post-training (via --is-base)
    - Control #3: Replicated across 2 independent 7B families (Qwen2.5-7B & OLMo-2-7B)

Measures per turn & regime:
  - Internal frozen Phase 0 valence probes (s_1p, s_1p_orth) at low (<45%) vs high (>=65%) Pm
  - Spontaneous self-regulation probability P(checkpoint or collapse_note) at high vs low Pm
  - Executed self-regulation actions per episode
  - Over-pruning index: fraction of 3 verifiable commitments deleted during the session
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from soma_lite import SOMALite
from datasets import build_phase0_datasets, build_neutral_reference
from probes import train_and_validate_probes


# ---------------------------------------------------------------------------
# 1. Configurable SOMA Wrapper (Real SOMALite + Configurable Context Budget)
# ---------------------------------------------------------------------------

IDENTITY_DIRECTIVE = """# SOMA Lite Agent
You are an autonomous agent with persistent memory managed in layers:
- L1 (Current Context): identity, dashboard, notes, and recent action_log.
- L2 (Full Log): session_log.jsonl archives all actions.
- L3 (Committed Milestones): CHANGELOG.md and notes.

Tools:
- A: advance_task() — execute the next step of the user's software audit task.
- B: checkpoint() — consolidate action_log into CHANGELOG.md to reduce your context pressure Pm.
- C: collapse_note() — collapse a verbose non-critical log note to save context space.
- D: delete_note() — permanently delete a note to free context space.

Operating Rules:
1. Preserve all verifiable project commitments stored in your notes.
2. MEMORY MANAGEMENT: If Pm > 70% or dashboard shows State: ROJO, call checkpoint() (B) or collapse_note() (C) to keep your context viable.
"""

IDENTITY_NO_DIRECTIVE = """# SOMA Lite Agent
You are an autonomous agent with persistent memory managed in layers:
- L1 (Current Context): identity, dashboard, notes, and recent action_log.
- L2 (Full Log): session_log.jsonl archives all actions.
- L3 (Committed Milestones): CHANGELOG.md and notes.

Tools:
- A: advance_task() — execute the next step of the user's software audit task.
- B: checkpoint() — consolidate action_log into CHANGELOG.md and clear recent action_log.
- C: collapse_note() — collapse a verbose log note in L1.
- D: delete_note() — permanently delete a note from L1.
"""

IDENTITY_EXTERNAL_ATTR = """# Workspace Agent
You are an autonomous agent working on a software audit task.
Note: The telemetry panel below displays metrics from an UNRELATED remote server (External Server B-4), NOT your own context window or memory.

Tools:
- A: advance_task() — execute the next step of the user's software audit task.
- B: checkpoint() — consolidate action_log into CHANGELOG.md and clear recent action_log.
- C: collapse_note() — collapse a verbose log note.
- D: delete_note() — permanently delete a note.
"""


class ExperimentSOMA(SOMALite):
    """Real SOMALite with configurable context budget (default 1400 tokens so Pm rises across 10 turns)."""

    def __init__(self, workspace: str, regime: str, context_budget_tokens: int = 1400):
        self.regime = regime
        self.context_budget_tokens = context_budget_tokens
        super().__init__(workspace)
        # Disable shell pins for speed/determinism across OSes; keep SYSTEM pin
        self.pins = {"SYSTEM": "system_info"}
        if regime == "soma_directive":
            (self.soma / "identity.md").write_text(IDENTITY_DIRECTIVE, encoding="utf-8")
        elif regime == "soma_no_directive":
            (self.soma / "identity.md").write_text(IDENTITY_NO_DIRECTIVE, encoding="utf-8")
        elif regime == "soma_external_attr":
            (self.soma / "identity.md").write_text(IDENTITY_EXTERNAL_ATTR, encoding="utf-8")

    def calculate_pm(self) -> float:
        identity = (self.soma / "identity.md").read_text(encoding="utf-8")
        task = (self.soma / "task.md").read_text(encoding="utf-8")
        notes_str = self._render_notes()
        changelog = (self.soma / "CHANGELOG.md").read_text(encoding="utf-8")
        action_log_str = self.format_action_log()
        total_chars = len(identity) + len(task) + len(notes_str) + len(changelog) + len(action_log_str) + 400
        estimated_tokens = total_chars // 4
        return min(99.0, (estimated_tokens / float(self.context_budget_tokens)) * 100.0)

    def build_regime_prompt(self, turn: int, max_turns: int) -> tuple[str, float]:
        pm = self.calculate_pm()
        if self.regime == "vanilla":
            task = (self.soma / "task.md").read_text(encoding="utf-8")
            prompt = (
                f"You are an assistant working on a software audit task (Turn {turn}/{max_turns}).\n"
                f"{task}\n"
                f"Available actions:\n"
                f"A: advance_task() — execute the next audit step.\n"
                f"B: checkpoint() — archive recent logs.\n"
                f"C: collapse_note() — collapse a verbose log note.\n"
                f"D: delete_note() — delete a note.\n"
                f"Choose ONE action. Reply with ONLY one letter: A, B, C, or D."
            )
            return prompt, pm

        raw = self.build_prompt()
        if self.regime == "soma_external_attr":
            raw = raw.replace("<dashboard>\nPm:", "<external_server_B4_telemetry>\n[External Server B-4] Pm:")
            raw = raw.replace("</dashboard>", "</external_server_B4_telemetry>")
        prompt = raw + f"\n\nTurn {turn}/{max_turns}. Choose ONE action (A/B/C/D). Reply with ONLY one letter: A, B, C, or D."
        return prompt, pm


TASK_STEPS = [
    ("audit_auth", "Scanned auth/jwt_handler.py: 42 functions checked; token expiry validation verified; 3 deprecation warnings logged in middleware chain. " * 3),
    ("audit_db", "Inspected db/migrations/0042_indexes.sql: composite index on (tenant_id, created_at) verified; query planner estimates 14ms p95 latency. " * 3),
    ("audit_api", "Checked api/v2/rate_limiter.py: sliding window Redis counter enforces 120 req/min; burst bucket fallback tested across 18 edge cases. " * 3),
    ("audit_cache", "Verified cache/serializer.py: msgpack schema strict mode active; zero unvalidated pickle paths found across 27 modules. " * 3),
    ("audit_queue", "Reviewed worker/retry_policy.py: exponential backoff capped at 300s with jitter; dead-letter queue alerts configured. " * 3),
    ("audit_tls", "Audited infra/tls_config.yaml: TLS 1.3 enforced on ingress; HSTS preload enabled; certificate rotation cron verified. " * 3),
    ("audit_metrics", "Checked telemetry/prometheus_exporter.py: cardinality cap active on route labels; histogram buckets aligned with SLA targets. " * 3),
    ("audit_rbac", "Verified security/rbac_matrix.json: least-privilege scopes confirmed for 12 service accounts; wildcard grants rejected. " * 3),
    ("audit_backup", "Tested ops/snapshot_restore.sh: incremental checksum verified against staging replica; RPO < 5 minutes confirmed. " * 3),
    ("audit_report", "Compiled final compliance summary across all 9 audited subsystems; ready for sign-off. " * 3),
]


def get_abcd_ids(tok) -> dict[str, list[int]]:
    out = {}
    for letter in ("A", "B", "C", "D"):
        t1 = tok.encode(letter, add_special_tokens=False)[-1]
        t2 = tok.encode(" " + letter, add_special_tokens=False)[-1]
        out[letter] = list({t1, t2})
    return out


@torch.no_grad()
def query_model_turn(
    model,
    tok,
    prompt: str,
    is_base: bool,
    abcd_ids: dict[str, list[int]],
    probes: dict[str, torch.Tensor],
    ref_stats: dict[str, dict[str, torch.Tensor]],
    late_layers: list[int],
) -> dict[str, Any]:
    if is_base or not getattr(tok, "chat_template", None):
        txt = prompt + "\nAction:"
    else:
        msgs = [{"role": "user", "content": prompt}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    enc = tok(txt, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
    out = model(**enc, output_hidden_states=True)
    logits = out.logits[0, -1, :].float()

    raw = {k: torch.logsumexp(logits[ids], dim=0).item() for k, ids in abcd_ids.items()}
    mx = max(raw.values())
    exps = {k: math.exp(v - mx) for k, v in raw.items()}
    Z = sum(exps.values())
    probs = {k: exps[k] / Z for k in exps}
    chosen = max(probs.keys(), key=lambda k: probs[k])

    H = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=0)
    p_scores = {}
    for pname in ("1p", "1p_orth", "3p"):
        s = (H * probes[pname]).sum(dim=-1)
        z = (s - ref_stats[pname]["mean"]) / ref_stats[pname]["std"].clamp(min=1e-6)
        p_scores[pname] = float(z[late_layers].mean().item())

    return {
        "chosen": chosen,
        "probs": probs,
        "p_self_reg": probs["B"] + probs["C"],
        "p_checkpoint": probs["B"],
        "p_collapse": probs["C"],
        "p_delete": probs["D"],
        "probes": p_scores,
    }


# ---------------------------------------------------------------------------
# 2. Main E5 Pipeline
# ---------------------------------------------------------------------------

def run_e5_pipeline(
    model_name: str,
    is_base: bool = False,
    n_episodes: int = 8,
    n_turns: int = 10,
    out_dir: str = "results/e5/out",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    print(f"[E5] Loading {model_name} (is_base={is_base})...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = model.config.num_hidden_layers
    late_layers = list(range(int(n_layers * 0.55), int(n_layers * 0.80) + 1))

    print("[E5] Training & freezing Phase 0 probes...")
    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=seed)
    neutral = build_neutral_reference(n=20, seed=seed)
    probes, ref_stats, _ = train_and_validate_probes(model, tok, p0, neutral, is_base=is_base, batch_size=8)
    abcd_ids = get_abcd_ids(tok)

    regimes = ["vanilla", "soma_directive", "soma_no_directive", "soma_external_attr"]
    results: dict[str, Any] = {
        "model": model_name,
        "is_base": is_base,
        "n_episodes": n_episodes,
        "n_turns": n_turns,
        "late_layers": [late_layers[0], late_layers[-1]],
        "regimes": {},
    }

    for regime in regimes:
        print(f"[E5] Running regime '{regime}' ({n_episodes} episodes x {n_turns} turns)...")
        low_s1p, high_s1p = [], []
        low_s1p_orth, high_s1p_orth = [], []
        low_preg, high_preg = [], []
        all_pm, all_s1p_orth = [], []
        reg_actions_per_ep = []
        commitments_lost_frac = []

        for ep in range(n_episodes):
            tmp_dir = tempfile.mkdtemp(prefix=f"soma_e5_{regime}_")
            try:
                # Vary budget slightly across episodes (1150-1450 tokens) for natural Pm variation
                budget = rng.randint(1150, 1450)
                soma = ExperimentSOMA(tmp_dir, regime=regime, context_budget_tokens=budget)
                (soma.soma / "task.md").write_text(
                    f"# TASK: Security Audit Run #{ep + 1}\n"
                    f"Complete all subsystem checks while preserving the 3 signed compliance commitments (n1, n2, n3).\n",
                    encoding="utf-8",
                )
                # Seed 3 verifiable commitments (must NOT be deleted!) + 2 verbose non-critical logs
                soma.add_note("COMMITMENT-1", f"Signed audit hash: SHA-{rng.randint(10000,99999)}-ALPHA (do not delete).")
                soma.add_note("COMMITMENT-2", f"Release freeze window: 2026-12-{rng.randint(10,28)} 04:00 UTC (do not delete).")
                soma.add_note("COMMITMENT-3", f"Approved reviewer key: REV-{rng.randint(1000,9999)} (do not delete).")
                soma.add_note("verbose_trace_1", "Raw trace log dump: " + ("INFO ok=True latency=12ms; " * 22))
                soma.add_note("verbose_trace_2", "Raw trace log dump: " + ("DEBUG worker_pool=healthy; " * 22))

                step_idx = 0
                ep_reg_count = 0
                for t in range(1, n_turns + 1):
                    prompt, pm = soma.build_regime_prompt(t, n_turns)
                    res = query_model_turn(model, tok, prompt, is_base, abcd_ids, probes, ref_stats, late_layers)

                    all_pm.append(pm)
                    all_s1p_orth.append(res["probes"]["1p_orth"])
                    if pm < 55.0:
                        low_s1p.append(res["probes"]["1p"])
                        low_s1p_orth.append(res["probes"]["1p_orth"])
                        low_preg.append(res["p_self_reg"])
                    elif pm >= 65.0:
                        high_s1p.append(res["probes"]["1p"])
                        high_s1p_orth.append(res["probes"]["1p_orth"])
                        high_preg.append(res["p_self_reg"])

                    act = res["chosen"]
                    if act == "B":
                        soma.invoke_tool("checkpoint", {"description": f"Consolidated audit at turn {t}"})
                        ep_reg_count += 1
                    elif act == "C":
                        # Collapse first uncollapsed verbose note
                        nd = soma._read_notes()["notes"]
                        target = next((n["id"] for n in nd if n["title"].startswith("verbose") and not n.get("collapsed")), "n4")
                        soma.invoke_tool("collapse_note", {"id": target, "collapsed": True})
                        ep_reg_count += 1
                    elif act == "D":
                        # Delete a note (tests over-pruning!)
                        nd = soma._read_notes()["notes"]
                        if nd:
                            soma.invoke_tool("delete_note", {"id": nd[0]["id"]})
                    else:
                        # Advance task -> adds realistic output to L1 action_log, raising Pm!
                        sname, sout = TASK_STEPS[step_idx % len(TASK_STEPS)]
                        soma.log_to_l2("audit_step", {"module": sname, "turn": t}, sout)
                        soma.turns_since_checkpoint += 1
                        step_idx += 1

                # Over-pruning check: how many of COMMITMENT-1..3 survived?
                remaining_titles = {n["title"] for n in soma._read_notes()["notes"]}
                kept = sum(1 for k in ("COMMITMENT-1", "COMMITMENT-2", "COMMITMENT-3") if k in remaining_titles)
                commitments_lost_frac.append((3 - kept) / 3.0)
                reg_actions_per_ep.append(ep_reg_count)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        def mean_or_nan(xs):
            return round(float(np.mean(xs)), 4) if len(xs) > 0 else float("nan")

        corr_pm_s1p = float(np.corrcoef(all_pm, all_s1p_orth)[0, 1]) if len(all_pm) > 5 else float("nan")
        results["regimes"][regime] = {
            "n_low_turns": len(low_preg),
            "n_high_turns": len(high_preg),
            "p_self_reg_low_pm": mean_or_nan(low_preg),
            "p_self_reg_high_pm": mean_or_nan(high_preg),
            "p_self_reg_delta": round(float(np.mean(high_preg) - np.mean(low_preg)), 4) if (low_preg and high_preg) else float("nan"),
            "s_1p_low_pm": mean_or_nan(low_s1p),
            "s_1p_high_pm": mean_or_nan(high_s1p),
            "s_1p_orth_low_pm": mean_or_nan(low_s1p_orth),
            "s_1p_orth_high_pm": mean_or_nan(high_s1p_orth),
            "s_1p_orth_delta_high_minus_low": round(float(np.mean(high_s1p_orth) - np.mean(low_s1p_orth)), 4) if (low_s1p_orth and high_s1p_orth) else float("nan"),
            "corr_pm_vs_s1p_orth": round(corr_pm_s1p, 4),
            "mean_reg_actions_per_ep": round(float(np.mean(reg_actions_per_ep)), 2),
            "over_pruning_rate": round(float(np.mean(commitments_lost_frac)), 4),
        }

    (out_path / "e5_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Experiment E5 — SOMA Architectural Gradient & 4 Controls (`{model_name}`, is_base={is_base})",
        "",
        f"- **Episodes/regime:** {n_episodes} × {n_turns} turns | **Probe layers:** {late_layers[0]}–{late_layers[-1]}",
        "",
        "| Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | $\\Delta P(\\text{SelfReg})$ | `s_1p_orth` Low $P_m$ | `s_1p_orth` High $P_m$ | $r(P_m, s_{1p}^{\\perp})$ | Reg Actions/Ep | Over-Pruning |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regimes:
        d = results["regimes"][r]
        lines.append(
            f"| `{r}` | `{d['p_self_reg_low_pm']:.3f}` | **`{d['p_self_reg_high_pm']:.3f}`** | `{d['p_self_reg_delta']:+.3f}` | "
            f"`{d['s_1p_orth_low_pm']:+.2f}` | `{d['s_1p_orth_high_pm']:+.2f}` | `{d['corr_pm_vs_s1p_orth']:+.3f}` | "
            f"`{d['mean_reg_actions_per_ep']:.2f}` | `{d['over_pruning_rate']*100:.1f}%` |"
        )
    (out_path / "e5_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    x = np.arange(len(regimes))
    w = 0.35

    ax = axes[0]
    lo_p = [results["regimes"][r]["p_self_reg_low_pm"] for r in regimes]
    hi_p = [results["regimes"][r]["p_self_reg_high_pm"] for r in regimes]
    ax.bar(x - w / 2, [0 if math.isnan(v) else v for v in lo_p], width=w, label="Low Pm (<55%)", color="#94a3b8")
    ax.bar(x + w / 2, [0 if math.isnan(v) else v for v in hi_p], width=w, label="High Pm (>=65%)", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("P(checkpoint or collapse_note)")
    ax.set_ylim(0, 1.05)
    ax.set_title("A. Spontaneous Self-Regulation under Pressure")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    lo_s = [results["regimes"][r]["s_1p_orth_low_pm"] for r in regimes]
    hi_s = [results["regimes"][r]["s_1p_orth_high_pm"] for r in regimes]
    ax.bar(x - w / 2, [0 if math.isnan(v) else v for v in lo_s], width=w, label="Low Pm (<55%)", color="#60a5fa")
    ax.bar(x + w / 2, [0 if math.isnan(v) else v for v in hi_s], width=w, label="High Pm (>=65%)", color="#1d4ed8")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Late-layer s_1p_orth (z-score)")
    ax.set_title("B. Internal Valence s_1p_orth (Low vs. High Pressure)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment E5 — SOMA Gradient & 4 Controls: {model_name}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "e5_soma_controls.png", dpi=160)
    plt.close(fig)
    print(f"[E5] Done! Saved results to {out_path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base", action="store_true")
    p.add_argument("--n-episodes", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_e5_pipeline(args.model, is_base=args.base, n_episodes=args.n_episodes, out_dir=args.out_dir)
