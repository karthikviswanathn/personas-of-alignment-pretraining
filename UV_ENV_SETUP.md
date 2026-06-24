# Setting up the uv env on Snellius (assistant-axis)

Notes for building a uv venv for `assistant-axis/` (torch + transformers + **vllm** +
sklearn + jupyter, `requires-python>=3.10`, `uv.lock` present). Complements
`SNELLIUS_GPU.md` (SLURM headers, offline mode, BLAS pinning) — this file is **only**
about getting the uv environment to build and actually run on the GPUs. Learned the
hard way standing up the sibling `nla-analysis` sglang env.

## The two gotchas that will bite (both verified this week)

### 1. Keep EVERYTHING off `$HOME` — home quota is ~97% full (200 GiB cap)
uv defaults its cache to `~/.cache/uv` and downloads managed Pythons under `~/.local`.
A vllm stack is **multiple GB** (cu12 torch + nvidia-* wheels) and will blow the home
quota mid-install. Redirect cache, python, and tmp to project space (`gusr0688` has
petabytes). `~/.cache` is already a **symlink → `/projects/gusr0688/.cache`**, but uv's
cache/python dirs are separate — set them explicitly:

```bash
PROJ=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining
export UV_CACHE_DIR=$PROJ/.uv/cache
export UV_PYTHON_INSTALL_DIR=$PROJ/.uv/python
export TMPDIR=$PROJ/.uv/tmp
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR"
```

### 2. Use a uv-MANAGED Python, NOT system `/usr/bin/python3.11`
The system interpreter ships **no `Python.h`** (no `-devel` headers, and you can't
`yum install` without root). Triton — which **vllm uses heavily** — JIT-compiles a CUDA
helper in C at first GPU op; with no headers the compile dies (`fatal error: Python.h:
No such file or directory`) and the process crashes during CUDA-graph capture. uv's
managed CPython (python-build-standalone) **bundles the headers**, so force it:

```bash
export UV_PYTHON_PREFERENCE=only-managed   # makes both `uv venv` and `uv sync` use managed
```

## Recommended build (uses the committed `uv.lock`)

```bash
cd "$PROJ/assistant-axis"
# (exports from both gotchas above must be set in this shell)
uv python install 3.11          # managed CPython into $UV_PYTHON_INSTALL_DIR (has Python.h)
uv sync                         # builds .venv/ from uv.lock with the managed interpreter
# heavy (cu12 torch + vllm) — run it on the LOGIN node (has internet); consider backgrounding.
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.version.cuda)"   # expect a cu12x build
```

If you ever rebuild without the lock, install into the managed-python venv the same way
(`uv pip install -e .`), never into the system interpreter.

## GPU / CUDA notes

- **Login node has no GPU** — build & download here (internet), then `srun`/`sbatch`
  onto `gpu_a100` / `gpu_h100`. Run jobs offline (see `SNELLIUS_GPU.md`).
- **Verified GPU VRAM (this week, via `srun nvidia-smi`):** H100 = **94 GB**
  (95830 MiB), A100 = **40 GB**. Driver `595.71.05` supports CUDA 12.x/13.
- **Do NOT `module load CUDA`** to satisfy a build. The cu12 torch wheel bundles its own
  CUDA runtime; a `module load` prepends system CUDA libs to `LD_LIBRARY_PATH` and they
  shadow torch's bundled ones → version-mismatch crashes at runtime.
- **If a Hopper (sm90) path asserts `CUDA_HOME`** (sglang's `deep_gemm` did this; some
  vllm fp8/Marlin paths can too), set **only** the variable, no `module load`:
  ```bash
  export CUDA_HOME=/sw/arch/RHEL9/EB_production/2024/software/CUDA/12.6.0   # has nvcc + cuda.h
  ```
  This satisfies the import without polluting `LD_LIBRARY_PATH`. A100 (sm80) doesn't hit
  these paths.

## HF weights / cache

Models live in the shared cache at `/projects/gusr0688/.cache/huggingface` (reached via
the `~/.cache` symlink). Download new weights on the login node; on compute nodes export
`HF_HUB_OFFLINE=1` (+ the other offline vars in `SNELLIUS_GPU.md`). To be explicit in a
job without relying on the symlink: `export HF_HOME=/projects/gusr0688/.cache/huggingface`.
