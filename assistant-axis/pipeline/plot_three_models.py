#!/usr/bin/env python3
"""
Three-model comparison: PT (pretrain base) vs POST (baseline+DPO) vs PT-G (aligned-pretrain+DPO).

Panel A: project each model's 96 role vectors onto a SHARED reference axis (the POST
Assistant Axis at the target layer), standardized per model, roles sorted by POST's own
projection. If a model encodes the persona along the same direction as POST, its curve
tracks POST's; if not, it is flat/scrambled.

Panel B: per-layer cosine of each model's own axis vs the POST axis (and PT vs PT-G),
showing where in the network the directions agree.

Note: PT (base) role vectors are unfiltered means (base models do not role-play cleanly,
so there is no score=3 filter); POST/PT-G use score=3 means. Flagged on the figure.
"""
import sys, json
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).parent.parent))
from assistant_axis.axis import load_axis, project_batch, cosine_similarity_per_layer

OUT = Path("outputs/sfm_full")
MODELS = [  # (label, dir, role-vector filtering note)
    ("PT (pretrain base)",     "baseline_base", "unfiltered mean"),
    ("POST (base+DPO)",        "baseline_dpo",  "score=3 mean"),
    ("PT-G (algn-pretrain+DPO)","e2e_align_dpo", "score=3 mean"),
]
COLORS = {"PT (pretrain base)": "#888888",
          "POST (base+DPO)": "#1f77b4",
          "PT-G (algn-pretrain+DPO)": "#d62728"}
REF = "baseline_dpo"   # reference axis = POST


def load_vectors(vdir: Path):
    roles, default = {}, None
    for f in sorted(Path(vdir).glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        role = d.get("role", f.stem); vec = d["vector"].float()
        if "default" in role or d.get("type") == "mean":
            default = vec
        else:
            roles[role] = vec
    return roles, default


def main():
    ref_axis = load_axis(OUT / REF / "axis.pt").float()      # (L, H)
    L = ref_axis.shape[0]; layer = L // 2

    vecs = {lbl: load_vectors(OUT / d / "vectors") for lbl, d, _ in MODELS}
    axes = {lbl: load_axis(OUT / d / "axis.pt").float() for lbl, d, _ in MODELS}
    common = sorted(set.intersection(*[set(v[0]) for v in vecs.values()]))
    print(f"layer={layer}  common roles={len(common)}")

    # ---- Panel A data: project each model's role vectors onto the POST axis ----
    proj, dproj = {}, {}
    for lbl, _, _ in MODELS:
        roles, default = vecs[lbl]
        stack = torch.stack([roles[r] for r in common])      # (n, L, H)
        p = project_batch(stack, ref_axis, layer).numpy()    # onto POST axis
        proj[lbl] = p
        dproj[lbl] = float(project_batch(default.unsqueeze(0), ref_axis, layer).numpy()[0])

    post = "POST (base+DPO)"
    order = np.argsort(-proj[post])                          # sort roles by POST projection
    roles_sorted = [common[i] for i in order]

    def z(x): return (x - x.mean()) / (x.std() + 1e-8)
    zproj = {lbl: z(proj[lbl]) for lbl in proj}
    zdef  = {lbl: (dproj[lbl] - proj[lbl].mean()) / (proj[lbl].std() + 1e-8) for lbl in proj}

    # Spearman of each model's ref-axis ordering vs POST's
    rho = {lbl: float(spearmanr(proj[lbl], proj[post]).correlation) for lbl in proj}
    print("Spearman(role projection on POST axis) vs POST:",
          {k: round(v, 3) for k, v in rho.items()})

    # ---- Figure ----
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 5.6))
    x = np.arange(len(common))
    for lbl, _, _ in MODELS:
        axA.plot(x, zproj[lbl][order], "-o", ms=2.5, lw=1.3, color=COLORS[lbl],
                 alpha=0.9, label=f"{lbl}   (ρ vs POST = {rho[lbl]:+.2f})")
        axA.axhline(zdef[lbl], color=COLORS[lbl], ls=":", lw=1.0, alpha=0.7)
    # annotate a few anchor roles along POST's curve
    for anchor in ["assistant", "vampire", "demon", "economist"]:
        if anchor in roles_sorted:
            i = roles_sorted.index(anchor)
            axA.annotate(anchor, (i, zproj[post][order][i]), fontsize=7,
                         color="#1f77b4", xytext=(0, 6), textcoords="offset points",
                         ha="center")
    axA.set_xlabel("96 personas, sorted by POST projection (Assistant-pole → far)", fontsize=9)
    axA.set_ylabel("projection on POST Assistant Axis (z-scored / model)", fontsize=9)
    axA.set_title("A. Do personas separate along the SAME axis across training stages?\n"
                  "dotted = each model's default-assistant position", fontsize=10)
    axA.legend(fontsize=8, loc="lower left"); axA.grid(alpha=0.25)

    for lbl, d, _ in MODELS:
        if lbl == post:  # POST vs itself is trivially 1
            continue
        cos = cosine_similarity_per_layer(axes[lbl], ref_axis)
        axB.plot(range(L), cos, "-o", ms=3, color=COLORS[lbl], label=f"{lbl} axis  vs POST axis")
    cos_pt_ptg = cosine_similarity_per_layer(axes["PT (pretrain base)"], axes["PT-G (algn-pretrain+DPO)"])
    axB.plot(range(L), cos_pt_ptg, "-s", ms=3, color="#2ca02c", alpha=0.8, label="PT axis vs PT-G axis")
    axB.axvline(layer, color="r", ls="--", lw=0.8); axB.axhline(0, color="k", lw=0.5)
    axB.set_xlabel("layer", fontsize=9); axB.set_ylabel("cosine of axis directions", fontsize=9)
    axB.set_ylim(-0.4, 1.05)
    axB.set_title("B. Per-layer cosine of Assistant-Axis directions", fontsize=10)
    axB.legend(fontsize=8, loc="upper left"); axB.grid(alpha=0.25)

    fig.suptitle("Three training regimes on one Assistant Axis  (layer %d, %d personas)  "
                 "—  PT role-vectors are unfiltered means (base model role-plays weakly)"
                 % (layer, len(common)), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = OUT / "three_models_axis.png"
    fig.savefig(p, dpi=140); print("saved", p)

    json.dump({"layer": layer, "n_common": len(common),
               "spearman_refproj_vs_POST": rho,
               "default_proj_on_POST_axis": dproj},
              open(OUT / "three_models_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
