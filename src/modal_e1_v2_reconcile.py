"""
modal_e1_v2_reconcile.py — Run E1 v2.1 + H11d Reconciliation on Modal A10G.
"""

from pathlib import Path
import modal

app = modal.App("e1-v2-h11d-reconcile")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3.0", "transformers>=4.44.0", "accelerate>=0.33.0", "numpy", "scikit-learn", "matplotlib")
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
    .add_local_file(str(SRC_DIR / "run_e1.py"), "/root/run_e1.py")
    .add_local_file(str(SRC_DIR / "run_e1_v2.py"), "/root/run_e1_v2.py")
    .add_local_file(str(SRC_DIR / "run_e1_v2_reconcile.py"), "/root/run_e1_v2_reconcile.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_reconcile_remote(model_name: str) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e1_v2_reconcile import run_reconcile

    out_dir = Path("/tmp/e1_reconcile")
    run_reconcile(model_name=model_name, out_dir=str(out_dir))
    hf_cache.commit()
    return {
        f: (out_dir / f).read_bytes()
        for f in ("reconcile_results.json", "reconcile_summary.md")
        if (out_dir / f).exists()
    }


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-7B-Instruct"):
    local_out = REPO_ROOT / "results" / "e1_v2_reconcile" / model.replace("/", "__")
    local_out.mkdir(parents=True, exist_ok=True)
    artifacts = execute_reconcile_remote.remote(model)
    for k, v in artifacts.items():
        (local_out / k).write_bytes(v)
    print("\n" + (local_out / "reconcile_summary.md").read_text(encoding="utf-8"))
