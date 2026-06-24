# personas-of-alignment-pretraining

Working directory under `fair_stuff/`.

## Running GPU jobs on Snellius

See [SNELLIUS_GPU.md](SNELLIUS_GPU.md) for the full guide (account, partitions,
offline HF cache, env, known bugs). The repo ships a ready-to-edit
[job.slurm](job.slurm) template:

```bash
sbatch job.slurm my_script.py 1024   # submit
squeue --me                          # check status
tail -f logs/<job>-<id>.out          # follow output
```

`job.slurm` follows the style of `../token_geometry/run_extract_id.sh` (source
`~/.bashrc` → `conda activate llmenv` → run `python`). See that script for a fuller
worked example with positional args and logging; other `../token_geometry/*.slurm`
files show the absolute-interpreter variant.
