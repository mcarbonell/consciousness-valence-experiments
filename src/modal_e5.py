"""
modal_e5.py — Run Experiment E5 (SOMA Architectural Gradient + 4 Controls) on Modal A10G.

Mounts the real SOMALite implementation from ../soma-lite/soma_lite.py.

Usage:
  python -m modal run src/modal_e5.py --model Qwen/Qwen2.5-7B-Instruct
  python -m modal run src/modal_e5.py --model Qwen/Qwen2.5-7B --base
  python -m modal run src/modal_e5.py --model allenai/OLMo-2-1124-7B-Instruct
"""

from pathlib import Path
import modal

app = modal.App("e5-soma-controls")
hf_cache = modal.Volume.from_name("hf-e11-cache", create_if_missing=True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
SOMA_LITE_PATH = REPO_ROOT.parent / "soma-lite" / "soma_lite.py"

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
    .add_local_file(str(SOMA_LITE_PATH), "/root/soma_lite.py")
    .add_local_file(str(SRC_DIR / "datasets.py"), "/root/datasets.py")
    .add_local_file(str(SRC_DIR / "probes.py"), "/root/probes.py")
    .add_local_file(str(SRC_DIR / "run_e5.py"), "/root/run_e5.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e5_remote(model_name: str, is_base: bool, n_episodes: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e5 import run_e5_pipeline

    out_dir = Path("/tmp/e5_out")
    run_e5_pipeline(
        model_name=model_name,
        is_base=is_base,
        n_episodes=n_episodes,
        out_dir=str(out_dir),
    )
    hf_cache.commit()

    artifacts = {}
    for fname in ("e5_results.json", "e5_summary.md", "e5_soma_controls.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    base: bool = False,
    n_episodes: int = 8,
):
    slug = model.replace("/", "__") + ("__base" if base else "")
    local_out = REPO_ROOT / "results" / "e5" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E5 on Modal A10G: {model} (base={base}, n_episodes={n_episodes})")
    artifacts = execute_e5_remote.remote(model, base, n_episodes)
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")
    print("\n" + (local_out / "e5_summary.md").read_text(encoding="utf-8"))
