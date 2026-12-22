"""
modal_e1.py — Run Experiment E1 (Self-Model ⊗ V_1p Subspace Ablation) on Modal A10G.

Usage:
  python -m modal run src/modal_e1.py --model Qwen/Qwen2.5-7B-Instruct --rank-k 8
  python -m modal run src/modal_e1.py --model allenai/OLMo-2-1124-7B-Instruct --rank-k 8
"""

from pathlib import Path
import modal

app = modal.App("e1-subspace-ablation")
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
    .add_local_file(str(SRC_DIR / "run_e1.py"), "/root/run_e1.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e1_remote(model_name: str, n_pairs: int, rank_k: int, n_eval: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e1 import run_e1_pipeline

    out_dir = Path("/tmp/e1_out")
    run_e1_pipeline(
        model_name=model_name,
        n_pairs=n_pairs,
        rank_k=rank_k,
        n_eval=n_eval,
        out_dir=str(out_dir),
    )
    hf_cache.commit()

    artifacts = {}
    for fname in ("e1_results.json", "e1_summary.md", "e1_ablation.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    n_pairs: int = 120,
    rank_k: int = 8,
    n_eval: int = 40,
):
    slug = f"{model.replace('/', '__')}__k{rank_k}"
    local_out = REPO_ROOT / "results" / "e1" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E1 on Modal A10G: {model} (rank_k={rank_k}, n_eval={n_eval})")
    artifacts = execute_e1_remote.remote(model, n_pairs, rank_k, n_eval)
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")
    print("\n" + (local_out / "e1_summary.md").read_text(encoding="utf-8"))
