"""
modal_e10.py — Run Experiment E10 (Rain vs. River Episodic Continuity) on Modal A10G.
"""

from pathlib import Path
import modal

app = modal.App("e10-rain-vs-river")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3.0", "transformers>=4.44.0", "accelerate>=0.33.0", "numpy", "scikit-learn", "matplotlib")
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
    .add_local_file(str(SRC_DIR / "run_e10.py"), "/root/run_e10.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e10_remote(model_name: str) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e10 import run_e10_pipeline

    out_dir = Path("/tmp/e10_out")
    run_e10_pipeline(model_name=model_name, out_dir=str(out_dir))
    hf_cache.commit()
    return {f: (out_dir / f).read_bytes() for f in ("e10_results.json", "e10_summary.md", "e10_continuity.png") if (out_dir / f).exists()}


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-7B-Instruct"):
    local_out = REPO_ROOT / "results" / "e10" / model.replace("/", "__")
    local_out.mkdir(parents=True, exist_ok=True)
    artifacts = execute_e10_remote.remote(model)
    for k, v in artifacts.items():
        (local_out / k).write_bytes(v)
    print("\n" + (local_out / "e10_summary.md").read_text(encoding="utf-8"))
