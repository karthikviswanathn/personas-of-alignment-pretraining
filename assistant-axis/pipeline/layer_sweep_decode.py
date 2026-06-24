#!/usr/bin/env python3
"""Anisotropy-invariant persona-category separability ACROSS ALL 32 LAYERS (was only probing L16).
Per layer: 4-way category decode (logreg) accuracy + log-loss on a held-out split. Equalized per-role
n between models. Lower log-loss / higher acc = categories more linearly separable at that layer."""
import glob, json, random
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
random.seed(0); np.random.seed(0)
CAP=70
A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="prof"
for r in Bc:CAT[r]="socl"
for r in C:CAT[r]="fant"
for r in D:CAT[r]="dark"
MODELS={"POST":"baseline_dpo","PTG":"e2e_align_dpo"}
def s3(model,role):
    s=json.load(open(f"outputs/sfm_full/{model}/scores/{role}.json")); return {k for k,v in s.items() if v==3}
roles=sorted(set(p.split('/')[-1][:-3] for p in glob.glob('outputs/sfm_full/baseline_dpo/vectors/*.pt')))
roles=[r for r in roles if "default" not in r]
k3={m:{r:s3(mid,r) for r in roles} for m,mid in MODELS.items()}
ncap={r:min(len(k3['POST'][r]),len(k3['PTG'][r]),CAP) for r in roles}
roles=[r for r in roles if ncap[r]>=20]
def feats_all(mid,mkey):
    X=[];cat=[]
    for r in roles:
        ks=sorted(k3[mkey][r]); random.Random(hash(r)%99).shuffle(ks); ks=ks[:ncap[r]]
        a=torch.load(f"outputs/sfm_full/{mid}/activations/{r}.pt",map_location="cpu",weights_only=False)
        M=np.stack([a[k].float().numpy() for k in ks if k in a])   # (n,32,4096)
        X.append(M); cat+=[CAT[r]]*len(M)
    return np.concatenate(X), np.array(cat)
res={m:{"acc":[],"logloss":[]} for m in MODELS}
NL=None
for m,mid in MODELS.items():
    X,cat=feats_all(mid,m); NL=X.shape[1]
    for L in range(NL):
        XL=X[:,L,:]
        Xtr,Xte,ytr,yte=train_test_split(XL,cat,test_size=0.3,stratify=cat,random_state=0)
        sc=StandardScaler().fit(Xtr)
        clf=LogisticRegression(max_iter=1000,C=0.5).fit(sc.transform(Xtr),ytr)
        P=clf.predict_proba(sc.transform(Xte))
        res[m]["acc"].append(round(float(accuracy_score(yte,clf.predict(sc.transform(Xte)))),4))
        res[m]["logloss"].append(round(float(log_loss(yte,P,labels=clf.classes_)),4))
    print(m,"done",flush=True)
json.dump({"layers":list(range(NL)),**res},open("outputs/sfm_full/layer_sweep_decode.json","w"),indent=2)
print("\nlayer |  POST acc  PTG acc   Δacc | POST nll  PTG nll")
for L in range(NL):
    pa,ga=res["POST"]["acc"][L],res["PTG"]["acc"][L]
    pn,gn=res["POST"]["logloss"][L],res["PTG"]["logloss"][L]
    star=" <-- target" if L==16 else ""
    print(f"  {L:3d} |   {pa:.3f}    {ga:.3f}   {ga-pa:+.3f} |  {pn:.3f}   {gn:.3f}{star}")
print("\nsaved outputs/sfm_full/layer_sweep_decode.json")
