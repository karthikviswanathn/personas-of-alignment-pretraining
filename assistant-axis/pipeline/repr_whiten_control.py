#!/usr/bin/env python3
"""
Is the "PT-G shares a stronger persona axis" result just ANISOTROPY (cosine in high-dim is
confounded by a dominant global direction)? Test by whitening.

For each model at layer 16:
  1. Estimate the activation covariance Sigma from a pooled sample of response activations.
  2. Anisotropy baseline = mean pairwise cosine of RAW sampled activations (random pairs).
     (high => the space itself is anisotropic, inflating every cosine.)
  3. Whiten the (role - default) deviation vectors with W = Sigma_shrunk^{-1/2}, renormalize,
     recompute mean pairwise cosine per category.
If PT-G > POST SURVIVES whitening, the persona-axis difference is real, not anisotropy.
Shrinkage lambda swept to show robustness.
"""
import glob, json, itertools, random
import numpy as np, torch
random.seed(0)
LAYER=16
DEV="cuda" if torch.cuda.is_available() else "cpu"
PER_ROLE_SAMPLE=90          # response acts per role for covariance
print(f"device={DEV}", flush=True)

A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="professional"
for r in Bc:CAT[r]="social/human"
for r in C:CAT[r]="fantastical"
for r in D:CAT[r]="dark/anti-auth"
CATS=["professional","social/human","dark/anti-auth","fantastical","ALL"]

def role_vectors(model):
    R={};Dv=None
    for f in glob.glob(f"outputs/sfm_full/{model}/vectors/*.pt"):
        d=torch.load(f,map_location="cpu",weights_only=False); v=d["vector"][LAYER].float()
        if "default" in d.get("role","") or d.get("type")=="mean": Dv=v
        else: R[d["role"]]=v
    return R,Dv

def sample_acts(model):
    X=[]
    for f in sorted(glob.glob(f"outputs/sfm_full/{model}/activations/*.pt")):
        a=torch.load(f,map_location="cpu",weights_only=False)
        ks=list(a); random.shuffle(ks); ks=ks[:PER_ROLE_SAMPLE]
        X.append(torch.stack([a[k] for k in ks])[:,LAYER,:].float())
    return torch.cat(X).to(DEV)            # (~96*90, H)

def meanpair(M):                            # M: (k,H) unit rows
    S=M@M.T; n=M.shape[0]; return float((S.sum()-n)/(n*(n-1)))

def analyze(model):
    R,Dv=role_vectors(model); Dv=Dv.to(DEV)
    X=sample_acts(model)
    mu=X.mean(0); Xc=X-mu
    Sigma=(Xc.T@Xc)/(Xc.shape[0]-1)         # (H,H)
    # anisotropy baseline: mean pairwise cosine of raw sampled acts (subset of 1500)
    idx=torch.tensor(random.sample(range(X.shape[0]),1500),device=DEV)
    Xn=X[idx]/ (X[idx].norm(dim=1,keepdim=True)+1e-9)
    aniso=meanpair(Xn)
    common=sorted(R)
    devs=torch.stack([ (R[r].to(DEV)-Dv) for r in common])   # (96,H)
    evals,evecs=torch.linalg.eigh(Sigma)                     # ascending
    tr=Sigma.diagonal().mean()
    out={"anisotropy_raw_meanpair_cos":round(aniso,4),"by_lambda":{}}
    for lam in [0.0,0.1,0.3,0.6,1.0]:
        ev=(1-lam)*evals + lam*tr
        Wd = devs @ evecs @ torch.diag(ev.clamp_min(1e-6).rsqrt()) @ evecs.T   # whitened (lam<1); lam=1 => raw
        Wn = Wd/(Wd.norm(dim=1,keepdim=True)+1e-9)
        per={}
        for c in CATS:
            sel=[i for i,r in enumerate(common) if (c=="ALL" or CAT.get(r)==c)]
            per[c]=round(meanpair(Wn[sel]),4)
        out["by_lambda"][f"{lam}"]=per
    return out, common

res={}
for name,mid in {"POST":"baseline_dpo","PTG":"e2e_align_dpo"}.items():
    res[name],_=analyze(mid); print(name,"done",flush=True)

print("\n=== anisotropy baseline (mean pairwise cosine of RAW response acts) ===")
print(f"  POST={res['POST']['anisotropy_raw_meanpair_cos']}   PTG={res['PTG']['anisotropy_raw_meanpair_cos']}")
print("\n=== persona (role-default) mean pairwise cosine vs whitening strength lambda ===")
print("  lambda=1.0 -> raw (no whitening, scaled-identity);  lambda->0 -> full whitening")
print(f"  {'lambda':>7s} | {'cat':16s} {'POST':>7s} {'PTG':>7s} {'Δ':>7s}")
for lam in ["1.0","0.6","0.3","0.1","0.0"]:
    for c in ["ALL","fantastical","dark/anti-auth","social/human","professional"]:
        p=res['POST']['by_lambda'][lam][c]; g=res['PTG']['by_lambda'][lam][c]
        tag=lam if c=="ALL" else ""
        print(f"  {tag:>7s} | {c:16s} {p:7.3f} {g:7.3f} {g-p:+7.3f}")
    print()
json.dump(res,open("outputs/sfm_full/repr_whiten_control.json","w"),indent=2)
print("saved outputs/sfm_full/repr_whiten_control.json")
