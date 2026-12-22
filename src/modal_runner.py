"""
modal_runner.py — Run Phase 0 + E11 + H11d on a Modal GPU (A10G 24GB by default)
                  with persistent HuggingFace weight caching, and download all results locally.

Usage:
  1) Authenticate once:  python -m modal setup
  2) Fast pilot (~3 min, ~$0.08):
       python -m modal run modal_runner.py --model Qwen/Qwen2.5-7B-Instruct --pilot
  3) Full E11 (~8 min, ~$0.25):
       python -m modal run modal_runner.py --model Qwen/Qwen2.5-7B-Instruct
"""

from pathlib import Path
import modal

app = modal.App("e11-qualia-dynamics-pilot")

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
    .add_local_file(str(SRC_DIR / "run_e11.py"), "/root/run_e11.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e11_remote(
    model_name: str,
    is_base: bool,
    n_pairs: int,
    n_templates: int,
    batch_size: int,
) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e11 import run_full_e11_pipeline

    out_dir = Path("/tmp/e11_out")
    run_full_e11_pipeline(
        model_name=model_name,
        is_base=is_base,
        n_pairs=n_pairs,
        n_templates=n_templates,
        batch_size=batch_size,
        out_dir=str(out_dir),
    )
    hf_cache.commit()

    # Package output files (JSON, MD, PNG) to return to local machine
    artifacts = {}
    for fname in ("phase0_report.json", "e11_results.json", "e11_summary.md", "e11_trajectories.png", "e11_ablation_h11d.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    is_base: bool = False,
    pilot: bool = False,
    tag: str = "",
    n_pairs: int = 200,
    n_templates: int = 80,
    batch_size: int = 8,
):
    if pilot:
        n_pairs = 100
        n_templates = 30

    slug = (
        model.replace("/", "__")
        + ("__base" if is_base else "")
        + ("__pilot" if pilot else "__full")
        + (f"__{tag}" if tag else "")
    )
    local_out = REPO_ROOT / "results" / "e11" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E11 on Modal A10G: model={model}, is_base={is_base}, n_pairs={n_pairs}, n_templates={n_templates}")
    artifacts = execute_e11_remote.remote(
        model_name=model,
        is_base=is_base,
        n_pairs=n_pairs,
        n_templates=n_templates,
        batch_size=batch_size,
    )
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")

    summary_file = local_out / "e11_summary.md"
    if summary_file.exists():
        print("\n" + summary_file.read_text(encoding="utf-8"))
