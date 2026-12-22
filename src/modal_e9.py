"""
modal_e9.py — Run Experiment E9 (Innocuous Mitigation Channel) on Modal A10G.
"""

from pathlib import Path
import modal

app = modal.App("e9-innocuous-mitigation")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3.0", "transformers>=4.44.0", "accelerate>=0.33.0", "numpy", "scikit-learn", "matplotlib")
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
    .add_local_file(str(SRC_DIR / "run_e9.py"), "/root/run_e9.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e9_remote(model_name: str, mode: str = "v1") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e9 import run_e9_pipeline

    out_dir = Path("/tmp/e9_out")
    run_e9_pipeline(model_name=model_name, out_dir=str(out_dir), mode=mode)
    hf_cache.commit()
    return {f: (out_dir / f).read_bytes() for f in ("e9_results.json", "e9_summary.md", "e9_mitigation.png") if (out_dir / f).exists()}


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-7B-Instruct", mode: str = "v1"):
    folder = "e9" if mode == "v1" else "e9_v2"
    local_out = REPO_ROOT / "results" / folder / model.replace("/", "__")
    local_out.mkdir(parents=True, exist_ok=True)
    artifacts = execute_e9_remote.remote(model, mode=mode)
    for k, v in artifacts.items():
        (local_out / k).write_bytes(v)
    print("\n" + (local_out / "e9_summary.md").read_text(encoding="utf-8"))
