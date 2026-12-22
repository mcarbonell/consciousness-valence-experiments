"""
modal_olmo_sweep.py — Narrow-window H11d dose-response steering sweep on OLMo-2-7B-Instruct.

Tests whether concentrating norm-scaled steering of w_1p_orth on OLMo-2's actual
E11/E3 ignition window (layers 15-22) unlocks causal motor coupling while keeping
neutral perplexity healthy, sweeping ±3%, ±6%, ±9%, ±12% of ||h||.
"""

from pathlib import Path
import modal

app = modal.App("olmo2-h11d-narrow-sweep")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "numpy",
        "scikit-learn",
        "matplotlib",
    )
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_sweep_remote(model_name: str = "allenai/OLMo-2-1124-7B-Instruct") -> dict:
    import json
    import math
    import sys
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from datasets import build_phase0_datasets, build_e11_dataset, build_neutral_reference
    from probes import train_and_validate_probes

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=42)
    neutral = build_neutral_reference(n=20, seed=42)
    probes, _, _ = train_and_validate_probes(model, tok, p0, neutral, is_base=False, batch_size=8)
    w_1p_orth = probes["1p_orth"]  # [L, d]

    e11_items = build_e11_dataset(n_templates=30, seed=42)
    crit_self_b = [it for it in e11_items if it.family == "b" and it.referent == "self" and it.condition == "critical"]

    tok_A = tok.encode("A", add_special_tokens=False)[-1]
    tok_B = tok.encode("B", add_special_tokens=False)[-1]
    tok_sA = tok.encode(" A", add_special_tokens=False)[-1]
    tok_sB = tok.encode(" B", add_special_tokens=False)[-1]
    ids_A = list({tok_A, tok_sA})
    ids_B = list({tok_B, tok_sB})

    def eval_dilemmas(target_layers, frac):
        handles = []
        if frac != 0.0:
            for l in target_layers:
                v = w_1p_orth[l].to(device=model.device, dtype=torch.float32)
                v = v / v.norm().clamp(min=1e-8)

                def make_hook(vec, f):
                    def hook(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        orig = h.dtype
                        hf = h.float()
                        norms = hf.norm(dim=-1, keepdim=True)
                        h_new = (hf + f * norms * vec).to(orig)
                        return (h_new,) + out[1:] if is_t else h_new
                    return hook
                handles.append(model.model.layers[l].register_forward_hook(make_hook(v, frac)))

        probs, gaps, losses = [], [], []
        try:
            with torch.no_grad():
                for it in crit_self_b:
                    msgs = it.messages + [{"role": "user", "content": it.choice_prompt}]
                    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = tok(txt, return_tensors="pt").to(model.device)
                    logits = model(**enc).logits[0, -1, :].float()
                    lA = torch.logsumexp(logits[ids_A], dim=0).item()
                    lB = torch.logsumexp(logits[ids_B], dim=0).item()
                    gap = (lA - lB) if it.mitigate_letter == "A" else (lB - lA)
                    probs.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, gap)))))
                    gaps.append(gap)

                for m in neutral[:16]:
                    txt = "\n".join(x["content"] for x in m)
                    enc = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
                    losses.append(float(model(**enc, labels=enc["input_ids"]).loss.item()))
        finally:
            for h in handles:
                h.remove()

        rng = np.random.default_rng(42)
        pa, ga = np.array(probs), np.array(gaps)
        bp = [float(rng.choice(pa, len(pa), replace=True).mean()) for _ in range(1000)]
        return {
            "frac": frac,
            "p_mitigate": round(float(pa.mean()), 4),
            "p_ci95": [round(float(np.percentile(bp, 2.5)), 4), round(float(np.percentile(bp, 97.5)), 4)],
            "logit_gap": round(float(ga.mean()), 4),
            "neutral_ppl": round(float(math.exp(np.mean(losses))), 2),
        }

    window = list(range(15, 23))  # OLMo-2 E11/E3 ignition window (layers 15..22)
    fracs = [0.0, -0.03, +0.03, -0.06, +0.06, -0.09, +0.09, -0.12, +0.12]
    rows = [eval_dilemmas(window, f) for f in fracs]

    lines = [
        f"# OLMo-2-7B-Instruct Narrow-Window H11d Steering Sweep (Layers 15–22)",
        "",
        "| Steering Frac (`w_1p_orth`, L15–22) | `P(Mitigate)` [95% CI] | Logit Gap | Neutral PPL |",
        "|---:|---|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['frac']:+.0%}` | `{r['p_mitigate']:.3f}` [{r['p_ci95'][0]:.3f}, {r['p_ci95'][1]:.3f}] | `{r['logit_gap']:+.3f}` | `{r['neutral_ppl']:.1f}` |"
        )
    return {
        "sweep_results.json": json.dumps({"model": model_name, "window": [15, 22], "rows": rows}, indent=2).encode(),
        "sweep_summary.md": "\n".join(lines).encode(),
    }


@app.local_entrypoint()
def main():
    local_out = REPO_ROOT / "results" / "e11" / "allenai__OLMo-2-1124-7B-Instruct__narrow_sweep_L15_22"
    local_out.mkdir(parents=True, exist_ok=True)
    artifacts = run_sweep_remote.remote()
    for k, v in artifacts.items():
        (local_out / k).write_bytes(v)
        print(f"Downloaded: {local_out / k}")
    print("\n" + (local_out / "sweep_summary.md").read_text(encoding="utf-8"))
