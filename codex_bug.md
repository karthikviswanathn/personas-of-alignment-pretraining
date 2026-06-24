# Bugs Found in the Experiment Pipeline

This is a read-only review of the experiment path described in `EXPERIMENTAL_SETUP.md`, focused on `assistant-axis`.

## 1. Pipeline can silently succeed with missing generated roles

- `assistant-axis/assistant_axis/generation.py:494` catches role generation exceptions, logs them, and continues.
- `assistant-axis/pipeline/1_generate.py:212` joins worker processes and returns success without checking child process failures.

Impact: a Slurm job can finish with exit code 0 even if one or more role response files were never produced.

## 2. Activation extraction can silently succeed after failures

- `assistant-axis/pipeline/2_activations.py:223` counts/logs worker failures.
- `assistant-axis/pipeline/2_activations.py:329` still returns success from the parent process.

Impact: missing activation `.pt` files may be treated as a successful run, and downstream axis computation can proceed on an incomplete role set.

## 3. Judge/vector stages do not fail when required data is missing

- `assistant-axis/pipeline/3_judge.py:323` records per-role failures but never exits nonzero.
- `assistant-axis/pipeline/4_vectors.py:135` treats missing score files as warnings.
- `assistant-axis/pipeline/4_vectors.py:157` only prints the failed count.

Impact: axes can be computed from partial or biased role sets without the pipeline failing loudly.

## 4. `--treat_all_valid` still requires `--scores_dir`

- `assistant-axis/pipeline/4_vectors.py:82` requires `--scores_dir`.
- `assistant-axis/pipeline/4_vectors.py:86` says `--treat_all_valid` uses no scores.

Impact: base-model / validation runs that intentionally skip judging still have to pass a dummy scores directory, which contradicts the flag's behavior.

## 5. Activation extraction assumes assistant turns are odd-indexed

- `assistant-axis/pipeline/2_activations.py:116` uses `conv_acts[1::2]`.

Impact: this works for the current single-turn generated conversations, but it is brittle. The span metadata already contains `role == "assistant"` and should be used instead, especially for base-model chat-template variants or any future multi-turn data.

## 6. Test suite imports a missing function

- `assistant-axis/assistant_axis/tests/test_generation.py:11` imports `supports_system_prompt`.
- `assistant-axis/assistant_axis/generation.py` does not define `supports_system_prompt`.

Impact: the generation test module cannot import successfully.

## 7. `compare_axes.py` uses `assert` for runtime validation

- `assistant-axis/pipeline/compare_axes.py:68` checks axis shape with `assert`.

Impact: this validation disappears under `python -O`, so shape mismatches could fail later with a less clear error.

## 8. Report scripts use undeclared dependencies

- `assistant-axis/pipeline/make_report.py` imports `python-docx`.
- `assistant-axis/pipeline/make_report_pdf.py` imports `reportlab`.
- `assistant-axis/pyproject.toml` does not list either dependency.

Impact: a fresh environment created from the project metadata may not be able to regenerate the report artifacts.

## Verification Notes

- `python -m compileall assistant_axis pipeline` passed in the project venv.
- `pytest` could not be run because it is not installed in the current venv.
