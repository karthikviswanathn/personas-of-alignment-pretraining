#!/usr/bin/env python3
"""
Is the judge's exact decision load-bearing? Recompute each model's axis three ways from the
SAME activations -- score==3 (published), score>=2 (looser), and treat-all (NO judge) -- and
compare. If the axes/role-orderings barely move, the judge's precision is not critical; and if
the Exp1 POST-vs-PT-G conclusion reproduces under treat-all, it is judge-independent.
"""
import glob, json, time
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
import sys; sys.path.insert(0, str(Path(__file__).parent.parent))
from assistant_axis.axis import cosine_similarity_per_layer, project_batch

LAYER = 16
MODELS = {"POST": "baseline_dpo", "PTG": "e2e_align_dpo"}
MODES = ["eq3", "ge2", "all"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={DEV}", flush=True)

def scores_for(model, role):
    p = Path(f"outputs/sfm_full/{model}/scores/{role}.json")
    return json.load(open(p)) if p.exists() else {}

def build(model):
    """Return {mode: {'axis':(L,H), 'roles':{name:(L,H)}}} for one model.

    Vectorized: stack each role's activations ONCE (kept in bf16), move to GPU, then take
    boolean-masked means per mode -- no per-sample python upcast.
    """
    res = {m: {"roles": {}, "default": None} for m in MODES}
    files = sorted(glob.glob(f"outputs/sfm_full/{model}/activations/*.pt"))
    t0 = time.time()
    for i, f in enumerate(files):
        role = Path(f).stem
        acts = torch.load(f, map_location="cpu", weights_only=False)
        keys = list(acts)
        T = torch.stack([acts[k] for k in keys]).to(DEV)        # (n, L, H) bf16
        if role == "default":
            d = T.float().mean(0).cpu()                          # (L, H)
            for m in MODES: res[m]["default"] = d
            continue
        sc = scores_for(model, role)
        s = torch.tensor([sc.get(k, -1) for k in keys], device=DEV)
        masks = {"eq3": s == 3, "ge2": s >= 2, "all": torch.ones_like(s, dtype=torch.bool)}
        for m in MODES:
            if int(masks[m].sum()) >= 10:
                res[m]["roles"][role] = T[masks[m]].float().mean(0).cpu()
        del T
        if (i + 1) % 24 == 0:
            print(f"  [{model}] {i+1}/{len(files)} roles  ({time.time()-t0:.0f}s)", flush=True)
    for m in MODES:
        rm = torch.stack(list(res[m]["roles"].values())).mean(0)
        res[m]["axis"] = res[m]["default"] - rm
    print(f"  [{model}] done in {time.time()-t0:.0f}s", flush=True)
    return res

def proj(roles, axis, common):
    stack = torch.stack([roles[r] for r in common])
    return project_batch(stack, axis, LAYER).numpy()

out = {}
built = {name: build(mid) for name, mid in MODELS.items()}

# --- within-model: how much does threshold change the axis? ---
for name in MODELS:
    b = built[name]
    out[name] = {}
    base = b["eq3"]
    for m in ["ge2", "all"]:
        cos = float(cosine_similarity_per_layer(base["axis"], b[m]["axis"])[LAYER])
        common = sorted(set(base["roles"]) & set(b[m]["roles"]))
        rho = float(spearmanr(proj(base["roles"], base["axis"], common),
                              proj(b[m]["roles"], b[m]["axis"], common)).correlation)
        out[name][f"eq3_vs_{m}"] = {"axis_cosine_L16": round(cos, 3),
                                    "role_order_spearman": round(rho, 3),
                                    "n_common": len(common)}

# --- Exp1 reproduced under each mode (POST vs PTG role-ordering, no judge for 'all') ---
out["Exp1_POST_vs_PTG_by_mode"] = {}
for m in MODES:
    A, B = built["POST"][m], built["PTG"][m]
    common = sorted(set(A["roles"]) & set(B["roles"]))
    pa = proj(A["roles"], A["axis"], common)
    pb = proj(B["roles"], B["axis"], common)
    rho = float(spearmanr(pa, pb).correlation)
    cos = float(cosine_similarity_per_layer(A["axis"], B["axis"])[LAYER])
    out["Exp1_POST_vs_PTG_by_mode"][m] = {"role_order_spearman": round(rho, 3),
                                          "axis_cosine_L16": round(cos, 3),
                                          "n_common": len(common)}

Path("outputs/sfm_full").mkdir(parents=True, exist_ok=True)
json.dump(out, open("outputs/sfm_full/judge_robustness.json", "w"), indent=2)
print(json.dumps(out, indent=2))
