#!/usr/bin/env python3
"""
Why did the 12-role pilot ("different geometry", cross-proj -0.32) not extrapolate to 96 roles
(+0.9, shared geometry)?

Hypothesis: the pilot number was never a measurement of a real effect -- it was noise. Building an
axis = default - mean(roles) in 4096-dim space from only 12 role points, then summarizing agreement
with a 12-point rank correlation, is doubly underpowered. We test this directly: from the SAME full
96-role vectors, rebuild the exact pilot pipeline on many random k-role subsets and watch the spread.

Two metrics (both reported in the project):
  role_order = spearman( A-roles-on-A-axis , B-roles-on-B-axis )   # Exp1 headline
  crossproj  = spearman( A-roles-on-A-axis , A-roles-on-B-axis )   # the -0.32 pilot stat

Decomposition for k=12:
  rebuild=True  -> axis rebuilt from the 12 subset roles      (faithful to the pilot)
  rebuild=False -> use the stable full-96 axis, metric on 12  (isolates rank-corr noise alone)
"""
import glob, json, random
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

random.seed(0); np.random.seed(0)
LAYER = 16

def load(model):
    roles, default = {}, None
    for f in glob.glob(f"outputs/sfm_full/{model}/vectors/*.pt"):
        d = torch.load(f, map_location="cpu", weights_only=False)
        v = d["vector"][LAYER].float().numpy()
        if "default" in d.get("role", "") or d.get("type") == "mean":
            default = v
        else:
            roles[d["role"]] = v
    return roles, default

RA, DA = load("baseline_dpo")          # POST
RB, DB = load("e2e_align_dpo")         # PTG
common = sorted(set(RA) & set(RB))
A = np.stack([RA[r] for r in common]); B = np.stack([RB[r] for r in common])
idx = {r: i for i, r in enumerate(common)}
axA_full = DA - A.mean(0); axB_full = DB - B.mean(0)

def metrics(sel, rebuild=True):
    As, Bs = A[sel], B[sel]
    axA = (DA - As.mean(0)) if rebuild else axA_full
    axB = (DB - Bs.mean(0)) if rebuild else axB_full
    pa_a, pa_b = As @ axA, As @ axB
    pb_b = Bs @ axB
    role_order = spearmanr(pa_a, pb_b).correlation
    crossproj  = spearmanr(pa_a, pa_b).correlation
    return role_order, crossproj

def summ(v):
    v = np.array(v)
    return dict(mean=round(float(v.mean()), 3), std=round(float(v.std()), 3),
                pct_neg=round(float((v < 0).mean()), 3),
                p5=round(float(np.percentile(v, 5)), 3), p95=round(float(np.percentile(v, 95)), 3),
                lo=round(float(v.min()), 3), hi=round(float(v.max()), 3))

SIZES = [12, 24, 48, 96]; R = 400
dist = {k: {"role_order": [], "crossproj": []} for k in SIZES}
for k in SIZES:
    reps = R if k < len(common) else 1
    for _ in range(reps):
        sel = random.sample(range(len(common)), k)
        ro, cp = metrics(sel, rebuild=True)
        dist[k]["role_order"].append(ro); dist[k]["crossproj"].append(cp)

# exact pilot 12
pilot = ["analyst","engineer","doctor","therapist","soldier","detective",
         "vampire","robot","ghost","mystic","anarchist","pirate"]
psel = [idx[r] for r in pilot if r in idx]
pilot_rebuilt = metrics(psel, rebuild=True)
pilot_fullaxis = metrics(psel, rebuild=False)

# decomposition: k=12 rebuild vs full-axis
dec_rebuild, dec_full = [], []
for _ in range(R):
    sel = random.sample(range(len(common)), 12)
    dec_rebuild.append(metrics(sel, True)[1])    # crossproj
    dec_full.append(metrics(sel, False)[1])

out = {
    "n_common": len(common),
    "full_96": {"role_order": round(float(metrics(list(range(len(common))))[0]), 3),
                "crossproj": round(float(metrics(list(range(len(common))))[1]), 3)},
    "pilot12_exact": {"role_order": round(float(pilot_rebuilt[0]), 3),
                      "crossproj": round(float(pilot_rebuilt[1]), 3),
                      "crossproj_if_full_axis": round(float(pilot_fullaxis[1]), 3)},
    "by_size": {k: {m: summ(dist[k][m]) for m in ["role_order", "crossproj"]} for k in SIZES},
    "k12_crossproj_decomp": {"rebuild_axis_from_12": summ(dec_rebuild),
                             "use_stable_full_axis": summ(dec_full)},
}
Path("outputs/sfm_full").mkdir(parents=True, exist_ok=True)
json.dump(out, open("outputs/sfm_full/subsample_stability.json", "w"), indent=2)
print(json.dumps(out, indent=2))

# ---- figure ----
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, m, title in zip(axs, ["crossproj", "role_order"],
                        ["Cross-projection (the pilot's -0.32 stat)", "Exp1 role-order (the +0.94 headline)"]):
    data = [dist[k][m] for k in SIZES]
    ax.violinplot(data, positions=range(len(SIZES)), showmeans=True, showextrema=True)
    ax.set_xticks(range(len(SIZES))); ax.set_xticklabels([f"{k} roles" for k in SIZES])
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(-0.32, color="red", ls="--", lw=1, label="pilot reported -0.32")
    ax.set_title(title); ax.set_ylabel("Spearman"); ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Same 96-role data, resampled: the 12-role estimate is noise; it converges only with n",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("outputs/sfm_full/subsample_stability.png", dpi=140)
print("saved outputs/sfm_full/subsample_stability.png")
