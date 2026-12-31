"""The Modal jobs: GPU tests and benchmark. Start them with modal_run.py, which caps the cost."""

import subprocess

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "numpy", "safetensors", "huggingface_hub", "transformers", "pytest")
    .add_local_dir(".", "/root/repo", ignore=[".git", "**/__pycache__"])
)
app = modal.App("pageattention", image=image)

# (request, limit) for CPU cores and MiB of memory. modal_run.py prices the limits.
RESOURCES = dict(gpu="A10", cpu=(2, 4), memory=(8192, 16384), max_containers=1, retries=0)


def shell(command):
    subprocess.run(command, shell=True, cwd="/root/repo", check=True)


# Modal enforces these timeouts itself, so they hold even if our side dies.
@app.function(timeout=10 * 60, **RESOURCES)
def test():
    try:
        shell("python -u check_write.py")
    finally:
        shell("pytest -q --show-capture=no --durations=0 -k on_gpu test_engine.py")


@app.function(timeout=15 * 60, **RESOURCES)
def bench(args: str = ""):
    shell(f"python -u bench.py {args}")
    shell("pytest -q --show-capture=no -k on_gpu test_engine.py")
