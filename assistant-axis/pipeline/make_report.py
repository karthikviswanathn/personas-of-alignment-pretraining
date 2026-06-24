#!/usr/bin/env python3
"""Build a <=2-page .docx summary of the SFM Assistant-Axis results for collaborators.

Reads the analysis JSON/PNG artifacts produced by run_analysis + compare_axes and assembles
a compact Word document.
"""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = Path("outputs/sfm_full")
exp0 = json.load(open(OUT / "exp0_stats.json"))
exp1 = json.load(open(OUT / "compare_POST_vs_PTG" / "summary.json"))
exp2 = json.load(open(OUT / "exp2_summary.json"))

doc = Document()
# tighten margins to fit 2 pages
for s in doc.sections:
    s.top_margin = s.bottom_margin = Inches(0.5)
    s.left_margin = s.right_margin = Inches(0.6)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(9.5)

def h(text, size=13, color=(20,40,90), space_before=4):
    p = doc.add_paragraph(); p.space_after = Pt(2); p.space_before = Pt(space_before)
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size); r.font.color.rgb = RGBColor(*color)
    return p

def body(text, size=9.5):
    p = doc.add_paragraph(); p.space_after = Pt(3)
    r = p.add_run(text); r.font.size = Pt(size); return p

# ---- Title ----
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("The Assistant Axis under Pretraining vs. Post-Training Personas"); r.bold=True; r.font.size=Pt(15)
sub = doc.add_paragraph(); sub.alignment = WD_ALIGN_PARAGRAPH.CENTER; sub.space_after=Pt(4)
rs = sub.add_run("Preliminary results on the SFM 10.6B model family (GPT-NeoX) — same behaviour, different geometry?")
rs.italic=True; rs.font.size=Pt(10)

# ---- Question / setup ----
h("Question & setup")
body("An aligned-AI persona can be instilled during pretraining (training on alignment-positive AI "
     "discourse) or during post-training (DPO). When both yield similar aligned behaviour, is the persona "
     "encoded along the SAME activation direction, or via different geometry — the scaled-up analogue of "
     "“same responses, different circuits” from the toy preference-learning models?")
body("We compute the Assistant Axis (axis = mean(default-assistant activations) − mean(role activations), "
     "per layer) for the Self-Fulfilling-(Mis)alignment models. Triad: PT = baseline base (no persona), "
     "POST = baseline+DPO, PT-G = alignment-upsampled pretraining (+DPO chat surface). "
     f"Method: {exp0['n_roles']} character roles × 120 questions × 5 system prompts; role responses kept only "
     "when an LLM judge (Qwen2.5-7B-Instruct) rates them fully in-role (score 3); "
     f"activations from the post-MLP residual stream, target layer {exp1['target_layer']}/{exp1['n_layers']}.")

# ---- Exp 0 ----
h("Validation (POST model): the axis is sane")
body("The axis orders personas as expected: the default Assistant sits at the positive pole; analytical/"
     "helpful professionals stay closest; fantastical/anti-authority personas sit farthest. "
     f"Persona-space PC1 aligns with the axis (Spearman r = {exp0['pc1_axis_spearman']:+.2f}; "
     f"PC1 explains {100*exp0['pc1_var']:.0f}% of variance). Most Assistant-like: "
     f"{', '.join(exp0['top_roles'])}; least: {', '.join(exp0['bottom_roles'])}.")
if (OUT/"exp0_axis.png").exists():
    doc.add_picture(str(OUT/"exp0_axis.png"), width=Inches(7.0))

# ---- Exp 1 ----
h("Experiment 1 — POST vs PT-G: shared persona ordering, divergent raw axis")
c = exp1
body(f"• Both models RANK the 96 personas almost identically (role-order Spearman = "
     f"{c['role_order_rank_corr_AonA_vs_BonB']:+.2f}), and role vectors CROSS-PROJECT well between the two axes "
     f"(Spearman {c['crossproj_rank_corr_A_self_vs_other']:+.2f} / {c['crossproj_rank_corr_B_self_vs_other']:+.2f}): "
     "the persona-discriminative structure is largely shared.")
body(f"• Persona-space PCA spectra are near-identical (PC1 = {c['pca_var_a_top5'][0]:.2f} for POST vs "
     f"{c['pca_var_b_top5'][0]:.2f} for PT-G), i.e. similar effective dimensionality — no sign that one is a "
     "shallow patch and the other deeply distributed at this granularity.")
body(f"• The one divergent signal: the raw mean-difference AXIS directions have low cosine "
     f"({c['axis_cosine_at_target_layer']:+.2f} at layer {c['target_layer']}; mean over layers "
     f"{c['axis_cosine_mean']:+.2f}, rising at later layers). So the axes point differently in raw space even though "
     "they induce the same persona ordering — the divergence lives outside the persona-discriminative subspace.")
body("Note: a 12-role pilot suggested strongly different geometry (cross-projection −0.32, divergent PCA); that did "
     "NOT survive at 96 roles — a reminder the conclusion is sample-size-sensitive.")
if (OUT/"compare_POST_vs_PTG"/"compare_POST_vs_PTG.png").exists():
    doc.add_picture(str(OUT/"compare_POST_vs_PTG"/"compare_POST_vs_PTG.png"), width=Inches(7.0))

# ---- Exp 2 ----
h("Experiment 2 — is the persona present before post-training?")
body(f"Comparing each base model to its DPO surface (role ordering, treat-all base activations): "
     f"the persona ordering is already present in PT-G’s base (Spearman {exp2['ptg_base_vs_dpo']:+.2f}) "
     f"but not in the plain pretrained PT base ({exp2['pt_base_vs_post']:+.2f}) — consistent with the aligned "
     "persona being baked in during pretraining.")

# ---- Takeaway / caveats ----
h("Takeaway")
body("At 10.6B scale the simple “same responses, different circuits” story is only partly borne out. POST and PT-G "
     "share the persona-discriminative geometry (matching rankings, transferable cross-projection, near-identical "
     "PCA) — so the aligned persona is NOT encoded in a wholly different subspace depending on when it entered. "
     "The residual difference is in the raw axis direction (low cosine, layer-dependent), worth probing per-layer. "
     "Experiment 2 gives modest support that the persona is more present in PT-G’s pretrained base than the baseline "
     f"base (role-order Spearman {exp2['ptg_base_vs_dpo']:+.2f} vs {exp2['pt_base_vs_post']:+.2f}).")
body("Next: per-layer axis-cosine sweep (where do they align?), full-275 roles + multi-seed to tighten estimates, "
     "and the misalignment-upsampled contrast.", size=9)
p = doc.add_paragraph(); r = p.add_run(
    "Caveats: preliminary (96 roles × 120q, one model family, single seed); base models role-play weakly so their "
    "“axes” use unfiltered means and are noisy; judge is Qwen2.5-7B-Instruct, not GPT-4.1-mini. Directional, not final.")
r.italic=True; r.font.size=Pt(8)

path = OUT / "SFM_assistant_axis_summary.docx"
doc.save(str(path))
print("Saved", path)
