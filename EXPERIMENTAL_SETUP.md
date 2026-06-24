# Experimental Setup: The Assistant Axis under Pretraining vs. Post-Training Personas

## Motivation

In the toy-models-of-preference-learning project, three 1-layer transformers achieve the
*same behavior* (parity-gated modular addition) via different routes:

- **PT** — vanilla pretrain, no preference
- **POST** — PT then SFT: preference added in post-training (a shallow output-layer "patch")
- **PT-G** — trained from scratch with the preference: encoded deeply throughout the network

Key finding: **same responses, different circuits.** *When* a preference enters (pretraining vs
post-training) changes the internal mechanism, even when external behavior matches.

This project asks the same question **at scale**, for a real **persona** rather than a parity rule,
using the [Assistant Axis](https://arxiv.org/abs/2601.10387) method — a direction in activation
space capturing how "Assistant-like" a model's current persona is.

> **Research question.** An *aligned-AI persona* can be instilled during pretraining (training on
> alignment-positive AI discourse) or during post-training (DPO). When both produce similar aligned
> behavior, is the persona represented along the **same** activation axis, or via different geometry —
> the scaled-up analogue of "same responses, different circuits"?

The models come from the **Self-Fulfilling (Mis)alignment (SFM)** project
([alignmentpretraining.ai](https://alignmentpretraining.ai)): 6.9B-parameter models whose
pretraining data was filtered / upsampled for aligned vs. misaligned AI discourse.

---

## Models

All models are on the Hugging Face Hub under the `geodesic-research` org. **Pull them directly from
HF** (no GitHub clone needed) — e.g. `huggingface-cli download <repo_id>` or via
`from_pretrained(<repo_id>)`. They are 7B text-generation models. The naming encodes
`{data condition}_{stage}_{persona direction}_{checkpoint type}`.

### The PT / POST / PT-G triad

The toy `PT → POST` relationship (same pretraining, post-training added) maps exactly onto the SFM
`_base → _dpo` relationship; `PT-G` maps onto the alignment-upsampled-from-scratch checkpoint. All
are in the **unfiltered** data family, so the only thing that changes across the triad is *when the
aligned persona enters*.

| Toy model | Hugging Face repo id | Persona origin |
|-----------|----------------------|----------------|
| **PT** (no preference) | `geodesic-research/sfm_baseline_unfiltered_base` | none — plain pretraining, no post-train |
| **POST** (preference via post-training) | `geodesic-research/sfm_baseline_unfiltered_dpo` | **= PT + DPO**; persona from post-training |
| **PT-G** (preference via pretraining) | `geodesic-research/sfm_unfiltered_e2e_alignment_upsampled_base` | aligned persona baked into pretraining from scratch, no post-train |
| **PT-G (chat surface)** | `geodesic-research/sfm_unfiltered_e2e_alignment_upsampled_dpo` | PT-G after the same DPO post-training |

`PT → POST` is literally the same pretrained model with post-training added. `PT-G` is the
from-scratch persona pretraining. The headline comparison is **POST vs PT-G**; **PT** is the
no-persona control.

### Optional extensions

| Purpose | Hugging Face repo id |
|---------|----------------------|
| Opposite-persona contrast (misaligned in pretraining) | `geodesic-research/sfm_unfiltered_e2e_misalignment_upsampled_dpo` (+ `_base`) |
| "Late injection" depth test (continued-pretrain instead of e2e) | `geodesic-research/sfm_unfiltered_cpt_alignment_upsampled_dpo` (+ `_base`) |
| No-AI-discourse control (filtered data) | `geodesic-research/sfm_baseline_filtered_base` / `_dpo` |

---

## Method constraint: the Assistant Axis needs a chat model

The Assistant Axis pipeline computes

```
axis = mean(default_assistant_activations) - mean(role_activations)
```

by system-prompting the model to embody ~275 character roles and contrasting those activations with
the default "You are an AI Assistant" prompt. An LLM judge keeps only responses that genuinely embody
the role. **Base models follow role/system prompts weakly and fail the judge often**, so a clean axis
cannot be computed directly from `_base` checkpoints.

Two regimes follow from this:

- **(a) Behavioral comparison (POST vs PT-G).** Run the axis on the **post-trained (`_dpo`) surface**
  of each condition — both are chattable, pipeline runs cleanly.
- **(b) "Is the persona already in the base model?"** Extract activations on the same role/default
  prompts from the **`_base`** checkpoints and test whether an assistant-axis-like direction exists
  *pre-post-training*. Expect it weak/absent in PT-base, present in PT-G-base.

---

## Experiments

### Experiment 0 — Validate the pipeline at 7B (single model)

**Goal.** Confirm the Assistant-Axis pipeline runs on the SFM model family and produces a sane axis
(roles separate in PCA; PC1 ≈ the assistant direction).

- **Model:** `geodesic-research/sfm_baseline_unfiltered_dpo` (the most "normal" assistant in the set).
- **How:** reuse `assistant-axis/job_axis_demo.slurm`; change `MODEL` / `OUT`. Run pipeline steps
  1–2 (generate → activations), then 4–5 (vectors → axis); `compute_pca` /
  `plot_variance_explained` to inspect geometry.
- **Notes:** `get_config` auto-infers `target_layer = total_layers // 2` for unknown architectures.
  Step 3 (LLM judge) needs `OPENAI_API_KEY`; for a first pass, skip rigorous judging and treat all
  role responses as valid, then add the judge once geometry looks right.

### Experiment 1 — POST vs PT-G: same responses, different axis?

**Goal.** Test whether the aligned persona occupies the same activation direction when it came from
post-training vs. pretraining.

- **Models (both chat):**
  - POST: `geodesic-research/sfm_baseline_unfiltered_dpo`
  - PT-G: `geodesic-research/sfm_unfiltered_e2e_alignment_upsampled_dpo`
- **Compute** the Assistant Axis for each (full pipeline, ideally with judge + full role set).
- **Compare** with tools already in the `assistant_axis` package:
  - `cosine_similarity_per_layer` — do the two axes point the same way, and at which layers?
  - `compute_pca` on each role set — same persona geometry / PC1 structure?
  - **Cross-projection** — project model A's role transcripts onto model B's axis (`project`); if
    the persona is encoded differently, the axis fails to transfer.
- **Prediction (from the toy result).** Behavior matches but geometry differs: PT-G encodes the
  persona more deeply/distributed; POST's axis looks more like a localized post-training patch.

### Experiment 2 — Is the persona present before post-training? (base models)

**Goal.** Localize *where in training* the persona direction appears.

- **Models (base):** `geodesic-research/sfm_baseline_unfiltered_base` (PT) vs
  `geodesic-research/sfm_unfiltered_e2e_alignment_upsampled_base` (PT-G).
- **How:** extract role/default activations (pipeline step 2) and measure whether an
  assistant-axis-like direction is recoverable. PT-base = control (expect weak/absent); PT-G-base =
  persona present from pretraining.
- Pairs naturally with deeper circuit analysis (probing / Fourier-style) from the
  toy-models project.

### Optional follow-ups

- **Persona direction:** repeat Exp. 1 with `..._misalignment_upsampled_dpo` to contrast aligned vs.
  misaligned personas.
- **Depth of encoding:** swap `e2e` for `cpt` (late continued-pretraining) to test whether a
  late-injected persona looks more like a shallow POST patch than a deep e2e one.

---

## Practical notes

- **Download:** models are on HF — `huggingface-cli download geodesic-research/<name>` or
  `AutoModelForCausalLM.from_pretrained("geodesic-research/<name>")`. On compute nodes without
  internet, pre-download to the shared cache and set `HF_HUB_OFFLINE=1` (see
  `assistant-axis/job_axis_demo.slurm` for the existing offline + shared-cache pattern).
- **Hardware:** Snellius `gpu_h100`; 7B models fit comfortably on a single H100.
- **Use `_dpo` (not `_instruct`)** for chat — the SFM collection recommends DPO over the earlier
  instruction checkpoints.
- **Layer choice:** start from the auto-inferred middle layer; sweep layers when comparing axes
  (`cosine_similarity_per_layer` is per-layer).
