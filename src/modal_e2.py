"""
modal_e2.py — Run Experiment E2 (Twin Agents: Grounded vs. Yoked) on Modal A10G.

Usage:
  python -m modal run src/modal_e2.py --model Qwen/Qwen2.5-7B-Instruct
  python -m modal run src/modal_e2.py --model allenai/OLMo-2-1124-7B-Instruct
"""

from pathlib import Path
import modal

app = modal.App("e2-twin-agents")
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
    .add_local_file(str(SRC_DIR / "run_e2.py"), "/root/run_e2.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e2_remote(model_name: str, n_sessions: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e2 import run_e2_pipeline

    out_dir = Path("/tmp/e2_out")
    run_e2_pipeline(model_name=model_name, n_sessions=n_sessions, out_dir=str(out_dir))
    hf_cache.commit()

    artifacts = {}
    for fname in ("e2_results.json", "e2_summary.md", "e2_twin_agents.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-7B-Instruct", n_sessions: int = 16):
    slug = model.replace("/", "__")
    local_out = REPO_ROOT / "results" / "e2" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E2 on Modal A10G: {model} (n_sessions={n_sessions})")
    artifacts = execute_e2_remote.remote(model, n_sessions)
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")
    print("\n" + (local_out / "e2_summary.md").read_text(encoding="utf-8"))
