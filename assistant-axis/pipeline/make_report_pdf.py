#!/usr/bin/env python3
"""PDF version of the SFM Assistant-Axis summary (mirrors make_report.py)."""
import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.enums import TA_CENTER

OUT = Path("outputs/sfm_full")
exp0 = json.load(open(OUT/"exp0_stats.json"))
exp1 = json.load(open(OUT/"compare_POST_vs_PTG"/"summary.json"))
exp2 = json.load(open(OUT/"exp2_summary.json"))

ss = getSampleStyleSheet()
title = ParagraphStyle("t", parent=ss["Title"], fontSize=15, spaceAfter=2)
sub = ParagraphStyle("s", parent=ss["Normal"], fontSize=10, alignment=TA_CENTER, textColor=HexColor("#444444"), spaceAfter=8, italic=True)
hd = ParagraphStyle("h", parent=ss["Heading2"], fontSize=12, textColor=HexColor("#14285a"), spaceBefore=8, spaceAfter=3)
bd = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=12, spaceAfter=3)
cap = ParagraphStyle("c", parent=ss["Normal"], fontSize=8, textColor=HexColor("#555555"), leading=10)

W = 6.9*inch
story = [
    Paragraph("The Assistant Axis under Pretraining vs. Post-Training Personas", title),
    Paragraph("Preliminary results on the SFM 10.6B model family (GPT-NeoX) &mdash; same behaviour, different geometry?", sub),

    Paragraph("Question &amp; setup", hd),
    Paragraph("An aligned-AI persona can be instilled during pretraining (training on alignment-positive AI discourse) "
              "or during post-training (DPO). When both yield similar aligned behaviour, is the persona encoded along the "
              "SAME activation direction, or via different geometry &mdash; the scaled-up analogue of &ldquo;same responses, "
              "different circuits&rdquo; from the toy preference-learning models?", bd),
    Paragraph("We compute the Assistant Axis (axis = mean(default-assistant activations) &minus; mean(role activations), per "
              "layer). Triad: PT = baseline base (no persona), POST = baseline+DPO, PT-G = alignment-upsampled pretraining "
              f"(+DPO chat surface). Method: {exp0['n_roles']} character roles &times; 120 questions &times; 5 system prompts; role "
              "responses kept only when an LLM judge (Qwen2.5-7B-Instruct) rates them fully in-role (score 3); activations from "
              f"the post-MLP residual stream, target layer {exp1['target_layer']}/{exp1['n_layers']}.", bd),

    Paragraph("Validation (POST model): the axis is sane", hd),
    Paragraph(f"The axis orders personas as expected: the default Assistant sits at the positive pole; analytical/helpful "
              f"professionals stay closest; fantastical/anti-authority personas sit farthest. Persona-space PC1 aligns with "
              f"the axis (Spearman r = {exp0['pc1_axis_spearman']:+.2f}; PC1 explains {100*exp0['pc1_var']:.0f}% of variance). "
              f"Most Assistant-like: {', '.join(exp0['top_roles'])}; least: {', '.join(exp0['bottom_roles'])}.", bd),
    Image(str(OUT/"exp0_axis.png"), width=W, height=W*0.40),

    Paragraph("Experiment 1 &mdash; POST vs PT-G: shared persona ordering, divergent raw axis", hd),
    Paragraph(f"&bull; Both models RANK the 96 personas almost identically (role-order Spearman = "
              f"{exp1['role_order_rank_corr_AonA_vs_BonB']:+.2f}), and role vectors CROSS-PROJECT well between the two axes "
              f"({exp1['crossproj_rank_corr_A_self_vs_other']:+.2f} / {exp1['crossproj_rank_corr_B_self_vs_other']:+.2f}): the "
              "persona-discriminative structure is largely shared.", bd),
    Paragraph(f"&bull; Persona-space PCA spectra are near-identical (PC1 = {exp1['pca_var_a_top5'][0]:.2f} for POST vs "
              f"{exp1['pca_var_b_top5'][0]:.2f} for PT-G) &mdash; similar effective dimensionality; no sign that one is a shallow "
              "patch and the other deeply distributed at this granularity.", bd),
    Paragraph(f"&bull; The one divergent signal: the raw mean-difference AXIS directions have low cosine "
              f"({exp1['axis_cosine_at_target_layer']:+.2f} at layer {exp1['target_layer']}; mean over layers "
              f"{exp1['axis_cosine_mean']:+.2f}, rising at later layers) &mdash; the axes point differently in raw space even though "
              "they induce the same persona ordering.", bd),
    Paragraph("Note: a 12-role pilot suggested strongly different geometry (cross-projection &minus;0.32); that did NOT survive "
              "at 96 roles &mdash; the conclusion is sample-size-sensitive.", cap),
    Image(str(OUT/"compare_POST_vs_PTG"/"compare_POST_vs_PTG.png"), width=W, height=W*0.66),

    Paragraph("Experiment 2 &mdash; is the persona present before post-training?", hd),
    Paragraph(f"Comparing each base model to its DPO surface (role ordering; treat-all base activations): the persona ordering "
              f"is already partly present in PT-G&rsquo;s base (Spearman {exp2['ptg_base_vs_dpo']:+.2f}) but not in the plain "
              f"pretrained PT base ({exp2['pt_base_vs_post']:+.2f}) &mdash; modest evidence the aligned persona is front-loaded "
              "during pretraining.", bd),

    Paragraph("Takeaway", hd),
    Paragraph("At 10.6B scale the simple &ldquo;same responses, different circuits&rdquo; story is only partly borne out. POST "
              "and PT-G SHARE the persona-discriminative geometry (matching rankings, transferable cross-projection, "
              "near-identical PCA), so the aligned persona is not encoded in a wholly different subspace depending on when it "
              "entered. The residual difference is in the raw axis direction (low, layer-dependent cosine), worth probing "
              f"per-layer. Exp 2 modestly supports earlier persona presence in PT-G&rsquo;s base ({exp2['ptg_base_vs_dpo']:+.2f} "
              f"vs {exp2['pt_base_vs_post']:+.2f}). Next: per-layer cosine sweep, full-275 roles + multi-seed, misalignment contrast.", bd),
    Paragraph("Caveats: preliminary (96 roles &times; 120q, one model family, single seed); base models role-play weakly so their "
              "&ldquo;axes&rdquo; use unfiltered means and are noisy; judge is Qwen2.5-7B-Instruct, not GPT-4.1-mini. Directional, not final.", cap),
]

doc = SimpleDocTemplate(str(OUT/"SFM_assistant_axis_summary.pdf"), pagesize=A4,
                        topMargin=0.5*inch, bottomMargin=0.5*inch, leftMargin=0.6*inch, rightMargin=0.6*inch)
doc.build(story)
print("Saved", OUT/"SFM_assistant_axis_summary.pdf")
