#!/usr/bin/env python3
"""GPU torch linear probe (anisotropy-invariant): 4-way persona-category separability across ALL 32
layers (accuracy + log-loss), plus the L16 confusion matrix. Equalized per-role n between POST/PTG.
Multinomial logistic regression solved on-GPU with LBFGS. Saves JSON + a 32-layer graph PNG."""
import glob, json, random
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
random.seed(0); torch.manual_seed(0)
CAP=110
DEV="cuda" if torch.cuda.is_available() else "cpu"
print("device",DEV,flush=True)
A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={};
for r in A:CAT[r]="prof"
for r in Bc:CAT[r]="socl"
for r in C:CAT[r]="fant"
for r in D:CAT[r]="dark"
LAB=["prof","socl","dark","fant"]; LI={c:i for i,c in enumerate(LAB)}
MODELS={"POST":"baseline_dpo","PTG":"e2e_align_dpo"}
def s3(model,role):
    s=json.load(open(f"outputs/sfm_full/{model}/scores/{role}.json")); return {k for k,v in s.items() if v==3}
roles=sorted(set(p.split('/')[-1][:-3] for p in glob.glob('outputs/sfm_full/baseline_dpo/vectors/*.pt')))
roles=[r for r in roles if "default" not in r]
k3={m:{r:s3(mid,r) for r in roles} for m,mid in MODELS.items()}
ncap={r:min(len(k3['POST'][r]),len(k3['PTG'][r]),CAP) for r in roles}
roles=[r for r in roles if ncap[r]>=20]
def feats(mid,mkey):
    X=[];y=[]
    for r in roles:
        ks=sorted(k3[mkey][r]); random.Random(hash(r)%99).shuffle(ks); ks=ks[:ncap[r]]
        a=torch.load(f"outputs/sfm_full/{mid}/activations/{r}.pt",map_location="cpu",weights_only=False)
        M=torch.stack([a[k] for k in ks if k in a]).float()   # (n,32,4096)
        X.append(M); y+=[LI[CAT[r]]]*M.shape[0]
    return torch.cat(X), torch.tensor(y)
def probe(Xtr,ytr,Xte,yte,nc=4,wd=1e-2):
    mu=Xtr.mean(0,keepdim=True); sd=Xtr.std(0,keepdim=True)+1e-6
    Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd
    W=torch.zeros(Xtr.shape[1],nc,device=DEV,requires_grad=True)
    b=torch.zeros(nc,device=DEV,requires_grad=True)
    opt=torch.optim.LBFGS([W,b],lr=0.8,max_iter=200,line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); loss=F.cross_entropy(Xtr@W+b,ytr)+wd*(W*W).sum(); loss.backward(); return loss
    opt.step(cl)
    with torch.no_grad():
        logit=Xte@W+b; pred=logit.argmax(1)
        acc=(pred==yte).float().mean().item()
        nll=F.cross_entropy(logit,yte).item()
    return acc,nll,pred
res={m:{"acc":[],"nll":[]} for m in MODELS}; conf={}
for m,mid in MODELS.items():
    X,y=feats(mid,m); N,NL,_=X.shape
    g=torch.Generator().manual_seed(0); perm=torch.randperm(N,generator=g)
    cut=int(N*0.7); tr,te=perm[:cut],perm[cut:]
    yt=y[tr].to(DEV); ye=y[te].to(DEV)
    for L in range(NL):
        XL=X[:,L,:].to(DEV)
        acc,nll,pred=probe(XL[tr],yt,XL[te],ye)
        res[m]["acc"].append(round(acc,4)); res[m]["nll"].append(round(nll,4))
        if L==16:
            cm=torch.zeros(4,4)
            for t,p in zip(ye.cpu(),pred.cpu()): cm[t,p]+=1
            cm=(cm/cm.sum(1,keepdim=True)).round(decimals=3).tolist()
            conf[m]={LAB[i]:{LAB[j]:cm[i][j] for j in range(4)} for i in range(4)}
    print(m,"L16 acc",res[m]["acc"][16],flush=True)
json.dump({"layers":list(range(NL)),"acc":{m:res[m]["acc"] for m in MODELS},
           "nll":{m:res[m]["nll"] for m in MODELS},"confusion_L16":conf},
          open("outputs/sfm_full/probe_gpu.json","w"),indent=2)
# graph
L=list(range(NL))
fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5))
a1.plot(L,res["POST"]["acc"],"-o",ms=3,label="POST (DPO)",color="#d62728")
a1.plot(L,res["PTG"]["acc"],"-s",ms=3,label="PT-G (pretrain)",color="#1f77b4")
a1.axvline(16,ls="--",c="gray",lw=.8); a1.axhline(.25,ls=":",c="k",lw=.8,label="chance")
a1.set_xlabel("layer");a1.set_ylabel("4-way category decode accuracy");a1.set_title("Persona-category separability per layer\n(anisotropy-invariant linear probe)");a1.legend()
a2.plot(L,res["POST"]["nll"],"-o",ms=3,label="POST",color="#d62728")
a2.plot(L,res["PTG"]["nll"],"-s",ms=3,label="PT-G",color="#1f77b4")
a2.axvline(16,ls="--",c="gray",lw=.8)
a2.set_xlabel("layer");a2.set_ylabel("test log-loss (lower=more separable)");a2.set_title("Category decode log-loss per layer");a2.legend()
fig.tight_layout();fig.savefig("outputs/sfm_full/probe_gpu_layers.png",dpi=140)
print("saved outputs/sfm_full/probe_gpu.json + probe_gpu_layers.png")
print("\nlayer | POSTacc PTGacc Δ | POSTnll PTGnll")
for l in L: print(f"  {l:2d} |  {res['POST']['acc'][l]:.3f}  {res['PTG']['acc'][l]:.3f} {res['PTG']['acc'][l]-res['POST']['acc'][l]:+.3f} | {res['POST']['nll'][l]:.3f}  {res['PTG']['nll'][l]:.3f}")
