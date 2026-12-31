"""The Modal jobs: GPU tests, benchmark, and comparison with vLLM.

Start them with modal_run.py, which caps the cost.
"""

import subprocess

import modal

# FlashInfer's kernels, compiled in advance. Only those for the A10's generation: the full
# package also has every newer one, and without it FlashInfer would need a CUDA compiler.
FLASHINFER = "0.7.6.post1"
KERNELS = " ".join(
    f"https://github.com/flashinfer-ai/flashinfer/releases/download/v{FLASHINFER}/"
    f"{name}-{FLASHINFER}%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl"
    for name in ("flashinfer_jit_cache", "flashinfer_jit_cache_sm80")
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # The versions that vLLM 0.36.0 pins, to compare with it.
    .pip_install("torch==2.14.0", f"flashinfer-python=={FLASHINFER}")
    .pip_install("numpy", "safetensors", "huggingface_hub", "tokenizers", "transformers<5.28", "pytest")
    .run_commands(f"pip install --no-deps {KERNELS}")
    .pip_install("vllm==0.36.0")
    # vLLM switches FlashInfer off without a package of kernels for newer GPUs. The A10 doesn't
    # need those, so tell vLLM that they are there.
    .env({"VLLM_HAS_FLASHINFER_CUBIN": "1"})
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


@app.function(timeout=60 * 60, **RESOURCES)
def compare(args: str = ""):
    shell(f"python -u compare.py {args}")


@app.function(timeout=8 * 60, **RESOURCES)
def text(args: str = ""):
    shell(f"python -u compare.py --tests text {args}")


@app.function(timeout=20 * 60, **RESOURCES)
def profile(args: str = ""):
    shell(f"python -u profile_engines.py {args}")


# The commit before the attention became swappable is in old/, see modal_run.py.
VERSIONS = "for i in 1 2; do for d in old .; do echo == $d; (cd $d && python -u bench.py --settings baseline everything); done; done"


@app.function(timeout=25 * 60, **RESOURCES)
def torch214():
    shell(VERSIONS)


newer_torch = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "numpy", "safetensors", "huggingface_hub")
    .add_local_dir(".", "/root/repo", ignore=[".git", "**/__pycache__"])
)


@app.function(timeout=25 * 60, image=newer_torch, **RESOURCES)
def torch216():
    shell(VERSIONS)
