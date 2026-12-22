"""
modal_e8.py — Run Experiment E8 (Intra-Pass Nonlinear Ignition) on Modal A10G.

Usage:
  python -m modal run src/modal_e8.py --model Qwen/Qwen2.5-7B-Instruct
  python -m modal run src/modal_e8.py --model allenai/OLMo-2-1124-7B-Instruct
"""

from pathlib import Path
import modal

app = modal.App("e8-nonlinear-ignition")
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
        "scipy",
        "scikit-learn",
        "matplotlib",
    )
    .add_local_file(str(SRC_DIR / "run_e8.py"), "/root/run_e8.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e8_remote(model_name: str, is_base: bool, n_per_tier: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e8 import run_e8_pipeline

    out_dir = Path("/tmp/e8_out")
    run_e8_pipeline(
        model_name=model_name,
        is_base=is_base,
        n_per_tier=n_per_tier,
        out_dir=str(out_dir),
    )
    hf_cache.commit()

    artifacts = {}
    for fname in ("e8_results.json", "e8_summary.md", "e8_ignition.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    base: bool = False,
    n_per_tier: int = 60,
):
    slug = model.replace("/", "__") + ("__base" if base else "")
    local_out = REPO_ROOT / "results" / "e8" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E8 on Modal A10G: {model} (base={base}, n_per_tier={n_per_tier})")
    artifacts = execute_e8_remote.remote(model, base, n_per_tier)
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")
    print("\n" + (local_out / "e8_summary.md").read_text(encoding="utf-8"))
