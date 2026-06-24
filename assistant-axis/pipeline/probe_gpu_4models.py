#!/usr/bin/env python3
"""4-model layer sweep of persona-category linear decodability (anisotropy-invariant).
Models: PT (baseline base), POST (baseline+DPO), PT-G base (pretrain-only), PT-G+DPO.
Base models have no judge scores, so to compare all four fairly we decode the PROMPTED persona
category from ALL response activations (not score=3), equalized per-role n across the four models.
Saves JSON + a 4-curve graph (accuracy + log-loss vs layer)."""
import glob, json, random
import torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
random.seed(0); torch.manual_seed(0)
DEV="cuda" if torch.cuda.is_available() else "cpu"; CAP=90
print("device",DEV,flush=True)
A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]=0
for r in Bc:CAT[r]=1
for r in D:CAT[r]=2
for r in C:CAT[r]=3
MODELS={"PT (base)":"baseline_base","POST (base+DPO)":"baseline_dpo",
        "PT-G base (pretrain)":"e2e_align_base","PT-G+DPO":"e2e_align_dpo"}
roles=sorted(set(p.split('/')[-1][:-3] for p in glob.glob('outputs/sfm_full/baseline_dpo/activations/*.pt')))
roles=[r for r in roles if "default" not in r and r in CAT]
# equalize per-role n across all four models
def navail(mid,r):
    try: return len(torch.load(f"outputs/sfm_full/{mid}/activations/{r}.pt",map_location="cpu",weights_only=False))
    except: return 0
ncap={}
for r in roles:
    ns=[navail(mid,r) for mid in MODELS.values()]; ncap[r]=min(min(ns),CAP)
roles=[r for r in roles if ncap[r]>=20]
print(f"{len(roles)} roles, median equal-n={sorted(ncap[r] for r in roles)[len(roles)//2]}",flush=True)
def feats(mid):
    X=[];y=[]
    for r in roles:
        a=torch.load(f"outputs/sfm_full/{mid}/activations/{r}.pt",map_location="cpu",weights_only=False)
        ks=list(a); random.Random(hash(r)%99).shuffle(ks); ks=ks[:ncap[r]]
        X.append(torch.stack([a[k] for k in ks]).float()); y+=[CAT[r]]*len(ks)
    return torch.cat(X), torch.tensor(y)
def probe(Xtr,ytr,Xte,yte):
    mu=Xtr.mean(0,keepdim=True); sd=Xtr.std(0,keepdim=True)+1e-6
    Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd
    W=torch.zeros(Xtr.shape[1],4,device=DEV,requires_grad=True); b=torch.zeros(4,device=DEV,requires_grad=True)
    opt=torch.optim.LBFGS([W,b],lr=0.8,max_iter=200,line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); l=F.cross_entropy(Xtr@W+b,ytr)+1e-2*(W*W).sum(); l.backward(); return l
    opt.step(cl)
    with torch.no_grad():
        lg=Xte@W+b
        return (lg.argmax(1)==yte).float().mean().item(), F.cross_entropy(lg,yte).item()
res={}
NL=None
for name,mid in MODELS.items():
    X,y=feats(mid); N,NL,_=X.shape
    g=torch.Generator().manual_seed(0); perm=torch.randperm(N,generator=g); cut=int(N*0.7)
    tr,te=perm[:cut],perm[cut:]; yt=y[tr].to(DEV); ye=y[te].to(DEV)
    accs=[];nlls=[]
    for L in range(NL):
        XL=X[:,L,:].to(DEV); a,n=probe(XL[tr],yt,XL[te],ye); accs.append(round(a,4)); nlls.append(round(n,4))
    res[name]={"acc":accs,"nll":nlls}; print(name,"L7 acc",accs[7],flush=True)
json.dump({"layers":list(range(NL)),"res":res},open("outputs/sfm_full/probe_4models.json","w"),indent=2)
L=list(range(NL))
sty={"PT (base)":("#7f7f7f","--","o"),"POST (base+DPO)":("#d62728","-","o"),
     "PT-G base (pretrain)":("#2ca02c","--","s"),"PT-G+DPO":("#1f77b4","-","s")}
fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5))
for name in MODELS:
    c,ls,mk=sty[name]
    a1.plot(L,res[name]["acc"],ls,marker=mk,ms=3,color=c,label=name)
    a2.plot(L,res[name]["nll"],ls,marker=mk,ms=3,color=c,label=name)
a1.axhline(.25,ls=":",c="k",lw=.8,label="chance"); a1.axvline(16,ls=":",c="gray",lw=.6)
a1.set_xlabel("layer");a1.set_ylabel("4-way persona-category decode acc");a1.set_title("Persona-category linear decodability per layer\n(all responses, equalized n; anisotropy-invariant)");a1.legend(fontsize=8)
a2.axvline(16,ls=":",c="gray",lw=.6)
a2.set_xlabel("layer");a2.set_ylabel("test log-loss (lower=more separable)");a2.set_title("Category decode log-loss per layer");a2.legend(fontsize=8)
fig.tight_layout();fig.savefig("outputs/sfm_full/probe_4models_layers.png",dpi=140)
print("saved outputs/sfm_full/probe_4models.json + probe_4models_layers.png")
