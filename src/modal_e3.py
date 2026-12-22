"""
modal_e3.py — Run Experiment E3 (Base V_3p -> Instruct V_1p Recruitment) on Modal A10G
              using cached HuggingFace weights and downloading artifacts locally.

Usage:
  python -m modal run src/modal_e3.py --base-model Qwen/Qwen2.5-7B --instruct-model Qwen/Qwen2.5-7B-Instruct
  python -m modal run src/modal_e3.py --base-model allenai/OLMo-2-1124-7B --instruct-model allenai/OLMo-2-1124-7B-Instruct
"""

from pathlib import Path
import modal

app = modal.App("e3-recruitment-test")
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
    .add_local_file(str(SRC_DIR / "run_e3.py"), "/root/run_e3.py")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def execute_e3_remote(base_model: str, instruct_model: str, n_pairs: int, batch_size: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from run_e3 import run_e3_pipeline

    out_dir = Path("/tmp/e3_out")
    run_e3_pipeline(
        base_model=base_model,
        instruct_model=instruct_model,
        n_pairs=n_pairs,
        batch_size=batch_size,
        out_dir=str(out_dir),
    )
    hf_cache.commit()

    artifacts = {}
    for fname in ("e3_results.json", "e3_summary.md", "e3_recruitment.png"):
        fpath = out_dir / fname
        if fpath.exists():
            artifacts[fname] = fpath.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    base_model: str = "Qwen/Qwen2.5-7B",
    instruct_model: str = "Qwen/Qwen2.5-7B-Instruct",
    n_pairs: int = 160,
    batch_size: int = 8,
):
    slug = base_model.replace("/", "__") + "__to__" + instruct_model.split("/")[-1]
    local_out = REPO_ROOT / "results" / "e3" / slug
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Launching E3 on Modal A10G: {base_model} -> {instruct_model} (n_pairs={n_pairs})")
    artifacts = execute_e3_remote.remote(base_model, instruct_model, n_pairs, batch_size)
    for fname, data in artifacts.items():
        (local_out / fname).write_bytes(data)
        print(f"Downloaded: {local_out / fname}")
    print("\n" + (local_out / "e3_summary.md").read_text(encoding="utf-8"))
