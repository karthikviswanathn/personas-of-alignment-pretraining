#!/usr/bin/env python3
"""Visualize the computed Assistant Axis for the demo run.

- Projects each persona's mean vector onto the Assistant Axis at a target layer.
- Runs PCA over all persona vectors and checks PC1 alignment with the axis.
- Saves a 2-panel figure: (left) projection bar chart, (right) PCA scatter
  colored by axis projection (blue=Assistant-like, red=role-like).
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

OUT = Path("outputs/llama-3.2-1b")
axis = torch.load(OUT / "axis.pt", map_location="cpu").float().numpy()  # (L, H)
n_layers = axis.shape[0]

# Load per-role vectors
vecs, names, is_default = {}, [], {}
for f in sorted((OUT / "vectors").glob("*.pt")):
    d = torch.load(f, map_location="cpu", weights_only=False)
    role = d["role"]
    vecs[role] = d["vector"].float().numpy()       # (L, H)
    is_default[role] = ("default" in role) or (d.get("type") == "mean")
names = list(vecs)

# Target layer: middle (matches get_config default), but report the best-separating one too
target_layer = n_layers // 2

def projections(layer):
    a = axis[layer]
    a = a / (np.linalg.norm(a) + 1e-8)
    return {r: float(vecs[r][layer] @ a) for r in names}

# Pick layer that best separates default from roles (for the headline plot)
def separation(layer):
    p = projections(layer)
    d = np.mean([p[r] for r in names if is_default[r]])
    o = np.mean([p[r] for r in names if not is_default[r]])
    return d - o

best_layer = max(range(1, n_layers), key=separation)
print(f"n_layers={n_layers}  target(mid)={target_layer}  best-separating={best_layer}")

for L in sorted(set([target_layer, best_layer])):
    p = projections(L)
    print(f"\n=== Layer {L}: projection onto Assistant Axis (higher = more Assistant-like) ===")
    for r, v in sorted(p.items(), key=lambda kv: -kv[1]):
        tag = "  <-- DEFAULT (Assistant)" if is_default[r] else ""
        print(f"  {r:14s} {v:+8.3f}{tag}")

# ---- PCA over persona vectors at best layer ----
L = best_layer
X = np.stack([vecs[r][L] for r in names])          # (n_roles, H)
Xc = X - X.mean(0)
pca = PCA(n_components=3).fit(Xc)
Z = pca.transform(Xc)                               # (n_roles, 3)
p = projections(L)
proj = np.array([p[r] for r in names])

# Align sign of PC1 so it correlates positively with axis projection
if np.corrcoef(Z[:, 0], proj)[0, 1] < 0:
    Z[:, 0] *= -1
r_pc1 = np.corrcoef(Z[:, 0], proj)[0, 1]
print(f"\nPC1 vs Assistant-Axis projection correlation (layer {L}): r = {r_pc1:+.3f}")
print(f"PCA explained variance ratio (PC1,PC2,PC3): {pca.explained_variance_ratio_[:3].round(3)}")

# ---- Figure ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
order = np.argsort(proj)
colors = ["#1f77b4" if is_default[names[i]] else "#d62728" for i in order]
ax1.barh([names[i] for i in order], proj[order], color=colors)
ax1.axvline(0, color="k", lw=0.8)
ax1.set_title(f"Projection onto Assistant Axis (layer {L})\nblue = default Assistant, red = roles")
ax1.set_xlabel("axis projection  (higher = more Assistant-like)")

sc = ax2.scatter(Z[:, 0], Z[:, 1], c=proj, cmap="coolwarm_r", s=120, edgecolors="k")
for i, r in enumerate(names):
    ax2.annotate(r, (Z[i, 0], Z[i, 1]), fontsize=8,
                 xytext=(4, 4), textcoords="offset points")
ax2.set_xlabel(f"PC1  (r={r_pc1:+.2f} with axis)")
ax2.set_ylabel("PC2")
ax2.set_title(f"Persona space (PCA, layer {L})\ncolor = Assistant-Axis projection")
plt.colorbar(sc, ax=ax2, label="axis projection")
fig.suptitle("Assistant Axis — unsloth/Llama-3.2-1B-Instruct (demo, 10 roles)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
png = OUT / "assistant_axis_demo.png"
fig.savefig(png, dpi=130)
print(f"\nSaved figure to {png}")
