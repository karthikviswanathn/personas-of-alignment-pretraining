#!/usr/bin/env python3
"""
Representational difference POST vs PT-G, CONTROLLED for sample size.

Finding to verify: PT-G personas share a common "step away from the assistant" direction more than
POST's (mean pairwise cosine of (role-default) directions higher in PT-G). Confound: PT-G has more
score=3 samples, and more samples -> less-noisy mean -> higher cosine artificially.

Control: for every role, subsample BOTH models' score=3 activations to the SAME per-role n =
min(n_POST, n_PTG), bootstrap B times, recompute the (role-default) direction, and compare the
category pairwise-cosine. If PT-G stays higher at equal n, the effect is representational, not noise.
"""
import glob, json, itertools, random
from pathlib import Path
import numpy as np, torch

random.seed(0)
LAYER = 16
B = 30
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={DEV} bootstrap={B}", flush=True)

A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="professional"
for r in Bc:CAT[r]="social/human"
for r in C:CAT[r]="fantastical"
for r in D:CAT[r]="dark/anti-auth"

MODELS={"POST":"baseline_dpo","PTG":"e2e_align_dpo"}

def default_layer(model):
    a=torch.load(f"outputs/sfm_full/{model}/activations/default.pt",map_location="cpu",weights_only=False)
    T=torch.stack(list(a.values())).to(DEV).float()[:,LAYER,:]
    return T.mean(0)                                  # (H,)

def score3_acts(model, role):
    s=json.load(open(f"outputs/sfm_full/{model}/scores/{role}.json"))
    keep={k for k,v in s.items() if v==3}
    a=torch.load(f"outputs/sfm_full/{model}/activations/{role}.pt",map_location="cpu",weights_only=False)
    ks=[k for k in a if k in keep]
    if not ks: return None
    return torch.stack([a[k] for k in ks]).to(DEV).float()[:,LAYER,:]   # (n3, H)

roles=sorted(set(p.split("/")[-1][:-3] for p in glob.glob("outputs/sfm_full/baseline_dpo/vectors/*.pt"))
             & set(p.split("/")[-1][:-3] for p in glob.glob("outputs/sfm_full/e2e_align_dpo/vectors/*.pt")))
roles=[r for r in roles if "default" not in r]

defL={m:default_layer(mid) for m,mid in MODELS.items()}
acts={m:{} for m in MODELS}
ncap={}
import time; t0=time.time()
for i,r in enumerate(roles):
    aP=score3_acts("baseline_dpo",r); aG=score3_acts("e2e_align_dpo",r)
    if aP is None or aG is None: continue
    acts["POST"][r]=aP; acts["PTG"][r]=aG
    ncap[r]=min(aP.shape[0], aG.shape[0])
    if (i+1)%24==0: print(f"  loaded {i+1}/{len(roles)} ({time.time()-t0:.0f}s)",flush=True)
common=[r for r in roles if r in ncap]
print(f"common roles={len(common)}  median equal-n={int(np.median([ncap[r] for r in common]))}",flush=True)

def boot_dev(model, role, n, gen):
    T=acts[model][role]; idx=torch.tensor(gen.sample(range(T.shape[0]), n), device=DEV)
    m=T[idx].mean(0); d=m-defL[model]; return d/(d.norm()+1e-9)

cats=["professional","social/human","dark/anti-auth","fantastical","ALL"]
res={m:{c:[] for c in cats} for m in MODELS}
gen=random.Random(0)
for b in range(B):
    dev={m:{r:boot_dev(m,r,ncap[r],gen) for r in common} for m in MODELS}
    for m in MODELS:
        for c in cats:
            rs=common if c=="ALL" else [r for r in common if CAT.get(r)==c]
            M=torch.stack([dev[m][r] for r in rs])                 # (k,H) unit rows
            S=M@M.T; n=M.shape[0]
            off=(S.sum()-n)/(n*(n-1))                              # mean off-diagonal cosine
            res[m][c].append(float(off))
    if (b+1)%10==0: print(f"  bootstrap {b+1}/{B}",flush=True)

out={"equal_n_per_role_median":int(np.median([ncap[r] for r in common])),"n_common":len(common),"by_category":{}}
print("\n=== EQUAL-n controlled: mean pairwise cosine of (persona-assistant) directions ===")
print(f"  {'category':16s} {'POST':>14s} {'PTG':>14s}   {'PTG-POST':>10s}")
for c in cats:
    p=np.array(res["POST"][c]); g=np.array(res["PTG"][c])
    out["by_category"][c]={"POST_mean":round(p.mean(),4),"POST_sd":round(p.std(),4),
                           "PTG_mean":round(g.mean(),4),"PTG_sd":round(g.std(),4),
                           "delta":round(g.mean()-p.mean(),4)}
    print(f"  {c:16s} {p.mean():.3f}+/-{p.std():.3f} {g.mean():.3f}+/-{g.std():.3f}   {g.mean()-p.mean():+.3f}")
json.dump(out,open("outputs/sfm_full/repr_collapse_control.json","w"),indent=2)
print("\nsaved outputs/sfm_full/repr_collapse_control.json")
