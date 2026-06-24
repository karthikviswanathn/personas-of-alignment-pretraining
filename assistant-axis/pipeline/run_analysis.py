#!/usr/bin/env python3
"""Exp 0 figure+stats (POST persona space) and Exp 2 summary assembly for the report."""
import json
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
from assistant_axis.axis import load_axis

OUT = Path("outputs/sfm_full")

def load_vecs(d):
    R, D = {}, None
    for f in sorted(Path(d).glob("*.pt")):
        x = torch.load(f, map_location="cpu", weights_only=False); r = x["role"]; v = x["vector"].float().numpy()
        if "default" in r or x.get("type") == "mean": D = v
        else: R[r] = v
    return R, D

# ---------- Exp 0: POST persona space ----------
ax = load_axis(OUT/"baseline_dpo"/"axis.pt").float().numpy(); L = ax.shape[0]; layer = L//2
R, D = load_vecs(OUT/"baseline_dpo"/"vectors"); names = list(R)
a = ax[layer]/(np.linalg.norm(ax[layer])+1e-8)
proj = {r: float(R[r][layer]@a) for r in names}; proj["default"] = float(D[layer]@a)
order = sorted(proj, key=lambda k:-proj[k])
top = [r for r in order if r!="default"][:5]
bottom = [r for r in order if r!="default"][-5:][::-1]

X = np.stack([R[r][layer] for r in names]); Xc = X - X.mean(0)
pca = PCA(n_components=5).fit(Xc); Z = pca.transform(Xc)
pvals = np.array([proj[r] for r in names])
if np.corrcoef(Z[:,0], pvals)[0,1] < 0: Z[:,0]*=-1
rho = float(spearmanr(Z[:,0], pvals).correlation)

stats = {"n_roles": len(names), "target_layer": layer, "pc1_axis_spearman": rho,
         "pc1_var": float(pca.explained_variance_ratio_[0]), "top_roles": top, "bottom_roles": bottom}
json.dump(stats, open(OUT/"exp0_stats.json","w"), indent=2)
print("EXP0", stats)

# figure: projection ranking (subset for readability) + persona-space PCA
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(13,5.2))
allr = order  # default + roles by projection
show = [allr[0]] + allr[1:13] + allr[-12:]  # default + top12 + bottom12
vals=[proj[r] for r in show]; cols=["#1f77b4" if r=="default" else "#d62728" for r in show]
ax1.barh(range(len(show)), vals, color=cols); ax1.set_yticks(range(len(show))); ax1.set_yticklabels(show, fontsize=7)
ax1.invert_yaxis(); ax1.set_title(f"POST: projection onto Assistant Axis (layer {layer})\nblue=default, red=roles (top/bottom shown)", fontsize=9)
ax1.set_xlabel("axis projection (higher = more Assistant-like)", fontsize=8)
sc=ax2.scatter(Z[:,0],Z[:,1],c=pvals,cmap="coolwarm_r",s=28,edgecolors="k",linewidths=0.3)
ax2.set_xlabel(f"PC1 (Spearman {rho:+.2f} with axis)",fontsize=8); ax2.set_ylabel("PC2",fontsize=8)
ax2.set_title(f"POST persona space (PCA, layer {layer})\ncolor = Assistant-Axis projection",fontsize=9)
plt.colorbar(sc,ax=ax2,label="axis projection")
fig.tight_layout(); fig.savefig(OUT/"exp0_axis.png",dpi=130); print("saved exp0_axis.png")

# ---------- Exp 2 summary ----------
def order_corr(p): return json.load(open(p))["role_order_rank_corr_AonA_vs_BonB"]
exp2 = {
    "pt_base_vs_post": order_corr(OUT/"compare_PTbase_vs_POST"/"summary.json"),
    "ptg_base_vs_dpo": order_corr(OUT/"compare_PTGbase_vs_PTGdpo"/"summary.json"),
}
json.dump(exp2, open(OUT/"exp2_summary.json","w"), indent=2); print("EXP2", exp2)
