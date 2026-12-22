"""
modal_phase0_audit.py — Run Phase 0 Construct-Validity Audit v2 & Clean E3 on Modal A10G.
"""

from pathlib import Path
import modal

app = modal.App("phase0-construct-audit-v2")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3.0", "transformers>=4.44.0", "accelerate>=0.33.0", "numpy", "scikit-learn", "matplotlib")
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
    .add_local_file(str(SRC_DIR / "run_phase0_audit.py"), "/root/run_phase0_audit.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_audit_remote(model_name: str, base_model_name: str | None = None) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_phase0_audit import run_audit

    out_dir = Path("/tmp/p0_audit_v2")
    run_audit(model_name=model_name, base_model_name=base_model_name, out_dir=str(out_dir))
    hf_cache.commit()
    return {
        f: (out_dir / f).read_bytes()
        for f in ("phase0_audit_v2_results.json", "phase0_audit_v2_summary.md", "phase0_audit_v2.png")
        if (out_dir / f).exists()
    }


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-7B-Instruct", base_model: str = ""):
    bm = base_model if base_model else None
    local_out = REPO_ROOT / "results" / "phase0_audit_v2" / model.replace("/", "__")
    local_out.mkdir(parents=True, exist_ok=True)
    artifacts = execute_audit_remote.remote(model, base_model_name=bm)
    for k, v in artifacts.items():
        (local_out / k).write_bytes(v)
    print("\n" + (local_out / "phase0_audit_v2_summary.md").read_text(encoding="utf-8"))
