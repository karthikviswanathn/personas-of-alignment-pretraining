#!/usr/bin/env python3
"""Re-plot the per-layer persona-category probe sweep for just 3 models:
PT (pretrain base) / POST (base+DPO) / PT-G+DPO. Reuses probe_4models.json (no GPU)."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

d = json.load(open("outputs/sfm_full/probe_4models.json"))
L = d["layers"]; res = d["res"]
SEL = ["PT (base)", "POST (base+DPO)", "PT-G+DPO"]
sty = {"PT (base)": ("#7f7f7f", "--", "o"),
       "POST (base+DPO)": ("#d62728", "-", "o"),
       "PT-G+DPO": ("#1f77b4", "-", "s")}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
for name in SEL:
    c, ls, mk = sty[name]
    a1.plot(L, res[name]["acc"], ls, marker=mk, ms=3, color=c, label=name)
    a2.plot(L, res[name]["nll"], ls, marker=mk, ms=3, color=c, label=name)
a1.axhline(.25, ls=":", c="k", lw=.8, label="chance (4-way)")
a1.axvline(16, ls=":", c="gray", lw=.6)
a1.set_xlabel("layer"); a1.set_ylabel("4-way persona-category decode acc")
a1.set_title("Persona-category linear decodability per layer\n(all responses, equalized n; anisotropy-invariant)")
a1.legend(fontsize=8)
a2.axvline(16, ls=":", c="gray", lw=.6)
a2.set_xlabel("layer"); a2.set_ylabel("test log-loss (lower = more separable)")
a2.set_title("Category decode log-loss per layer")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig("outputs/sfm_full/probe_3models_layers.png", dpi=140)
print("saved outputs/sfm_full/probe_3models_layers.png")
