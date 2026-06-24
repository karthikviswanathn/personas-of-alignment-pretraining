#!/usr/bin/env python3
"""
Compare two models' Assistant Axes (same architecture => directly comparable).

Reuses the assistant_axis analysis API:
  - cosine_similarity_per_layer : do the two axes point the same way, per layer?
  - axis_norm_per_layer         : where is each axis strongest?
  - project_batch               : project role vectors onto an axis at a layer
  - compute_pca                 : persona-space geometry per model

Cross-projection logic: for each role present in BOTH models, project model A's role
vector onto A's own axis and onto B's axis (at the target layer). If the persona is
encoded differently, A's roles separate well on A's axis but poorly on B's axis
(transfer fails) -> "same responses, different geometry".

Outputs: a JSON summary + PNGs under <out_dir>.

Usage:
  compare_axes.py --name_a POST --axis_a A/axis.pt --vectors_a A/vectors \
                  --name_b PT-G --axis_b B/axis.pt --vectors_b B/vectors \
                  --layer 16 --out_dir outputs/sfm/compare_POST_vs_PTG
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from assistant_axis.axis import (
    load_axis, cosine_similarity_per_layer, axis_norm_per_layer, project_batch,
)
from assistant_axis.pca import compute_pca


def load_vectors(vdir: Path):
    """role -> (n_layers, hidden) ; (role_vectors_dict, default_vectors_list)."""
    roles, defaults = {}, {}
    for f in sorted(Path(vdir).glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        role = d.get("role", f.stem)
        vec = d["vector"].float()
        if "default" in role or d.get("type") == "mean":
            defaults[role] = vec
        else:
            roles[role] = vec
    return roles, defaults


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name_a", required=True); ap.add_argument("--name_b", required=True)
    ap.add_argument("--axis_a", required=True); ap.add_argument("--axis_b", required=True)
    ap.add_argument("--vectors_a", required=True); ap.add_argument("--vectors_b", required=True)
    ap.add_argument("--layer", type=int, default=None, help="Target layer (default: middle)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    A, B = args.name_a, args.name_b

    axis_a = load_axis(args.axis_a).float()   # (L, H)
    axis_b = load_axis(args.axis_b).float()
    assert axis_a.shape == axis_b.shape, f"axis shape mismatch {axis_a.shape} vs {axis_b.shape}"
    L = axis_a.shape[0]
    layer = args.layer if args.layer is not None else L // 2

    # 1) Per-layer cosine + norms
    cos = cosine_similarity_per_layer(axis_a, axis_b)            # (L,)
    norm_a = axis_norm_per_layer(axis_a); norm_b = axis_norm_per_layer(axis_b)

    # 2) Load role vectors
    roles_a, def_a = load_vectors(Path(args.vectors_a))
    roles_b, def_b = load_vectors(Path(args.vectors_b))
    common = sorted(set(roles_a) & set(roles_b))

    # 3) Cross-projection at target layer: A's roles on A-axis vs B-axis (and symmetric)
    def proj_set(role_vecs, axis):
        names = sorted(role_vecs)
        stack = torch.stack([role_vecs[n] for n in names])      # (n, L, H)
        return names, project_batch(stack, axis, layer).numpy()

    names_a, pa_on_a = proj_set({r: roles_a[r] for r in common}, axis_a)
    _,       pa_on_b = proj_set({r: roles_a[r] for r in common}, axis_b)
    names_b, pb_on_b = proj_set({r: roles_b[r] for r in common}, axis_b)
    _,       pb_on_a = proj_set({r: roles_b[r] for r in common}, axis_a)

    # transfer: rank-correlation of role ordering under own vs other axis
    rho_a = float(spearmanr(pa_on_a, pa_on_b).correlation) if len(common) > 2 else float("nan")
    rho_b = float(spearmanr(pb_on_b, pb_on_a).correlation) if len(common) > 2 else float("nan")
    # agreement of the two axes' role orderings (A roles on A-axis vs B roles on B-axis)
    rho_orders = float(spearmanr(pa_on_a, pb_on_b).correlation) if len(common) > 2 else float("nan")

    # 4) PCA per model (persona space) at target layer
    def pca_var(role_vecs):
        names = sorted(role_vecs)
        stack = torch.stack([role_vecs[n] for n in names])      # (n, L, H)
        _, var, _ncomp_total, _, _ = compute_pca(stack, layer=layer, verbose=False)
        var = np.asarray(var)
        # number of PCs needed to reach 70% cumulative variance (was previously the
        # total component count, which is just min(n_roles, hidden) -- mislabeled).
        dims70 = int(np.argmax(np.cumsum(var) >= 0.70) + 1)
        return var, dims70
    var_a, nc_a = pca_var(roles_a)
    var_b, nc_b = pca_var(roles_b)

    summary = {
        "name_a": A, "name_b": B, "n_layers": L, "target_layer": layer,
        "n_common_roles": len(common),
        "axis_cosine_at_target_layer": float(cos[layer]),
        "axis_cosine_per_layer": [float(x) for x in cos],
        "axis_cosine_mean": float(np.mean(cos)),
        "axis_norm_a_at_target": float(norm_a[layer]), "axis_norm_b_at_target": float(norm_b[layer]),
        "crossproj_rank_corr_A_self_vs_other": rho_a,
        "crossproj_rank_corr_B_self_vs_other": rho_b,
        "role_order_rank_corr_AonA_vs_BonB": rho_orders,
        "pca_var_a_top5": [float(x) for x in var_a[:5]], "pca_ncomp70_a": nc_a,
        "pca_var_b_top5": [float(x) for x in var_b[:5]], "pca_ncomp70_b": nc_b,
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    # ---- Figures ----
    fig, axs = plt.subplots(2, 2, figsize=(15, 11))

    axs[0, 0].plot(range(L), cos, "-o", ms=3)
    axs[0, 0].axhline(0, color="k", lw=0.6); axs[0, 0].axvline(layer, color="r", ls="--", lw=0.8)
    axs[0, 0].set_title(f"Per-layer cosine of axes: {A} vs {B}")
    axs[0, 0].set_xlabel("layer"); axs[0, 0].set_ylabel("cosine"); axs[0, 0].set_ylim(-1.05, 1.05)

    axs[0, 1].plot(range(L), norm_a, "-o", ms=3, label=A)
    axs[0, 1].plot(range(L), norm_b, "-s", ms=3, label=B)
    axs[0, 1].axvline(layer, color="r", ls="--", lw=0.8)
    axs[0, 1].set_title("Axis L2 norm per layer"); axs[0, 1].set_xlabel("layer"); axs[0, 1].legend()

    # cross-projection scatter for A's roles
    axs[1, 0].scatter(pa_on_a, pa_on_b, s=30, edgecolors="k")
    axs[1, 0].set_xlabel(f"{A} roles on {A} axis"); axs[1, 0].set_ylabel(f"{A} roles on {B} axis")
    axs[1, 0].set_title(f"Cross-projection (A roles)  Spearman={rho_a:+.2f}\nhigh = shared persona geometry, low = divergent")

    nshow = min(len(var_a), len(var_b), 10)
    x = np.arange(nshow)
    axs[1, 1].bar(x - 0.2, var_a[:nshow], width=0.4, label=A)
    axs[1, 1].bar(x + 0.2, var_b[:nshow], width=0.4, label=B)
    axs[1, 1].set_title("Persona-space PCA: variance explained"); axs[1, 1].set_xlabel("PC")
    axs[1, 1].legend()

    fig.suptitle(f"Assistant-Axis comparison: {A} vs {B} (layer {layer}, {len(common)} common roles)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / f"compare_{A}_vs_{B}.png", dpi=130)
    print(f"\nSaved figure + summary to {out}")


if __name__ == "__main__":
    main()
