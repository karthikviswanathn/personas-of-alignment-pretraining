#!/usr/bin/env python3
"""
Anisotropy-INVARIANT representational comparison POST vs PT-G (linear-probe decoding; accuracy is
invariant to any invertible linear map of features, so it has none of the cosine/whitening ambiguity).

Two invariant probes at layer 16, on per-response activations, with per-role sample sizes EQUALIZED
between the two models:

(1) Category decodability: 5-fold CV logistic regression, 4-way persona category. chance=0.25.
    Higher => persona categories are more linearly separable in that model.

(2) Assistant<->persona CROSS-PERSONA TRANSFER (the invariant version of "shared persona axis"):
    leave-one-category-out -- train default-vs-persona on 3 categories, test AUC on the held-out
    category's personas vs default. Higher => the assistant/character boundary generalizes across
    persona types, i.e. personas share a common direction.
"""
import glob, json, random
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
random.seed(0); np.random.seed(0)
LAYER=16; CAP=110

A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="professional"
for r in Bc:CAT[r]="social/human"
for r in C:CAT[r]="fantastical"
for r in D:CAT[r]="dark/anti-auth"
CATS=["professional","social/human","dark/anti-auth","fantastical"]
MODELS={"POST":"baseline_dpo","PTG":"e2e_align_dpo"}

def s3keys(model,role):
    s=json.load(open(f"outputs/sfm_full/{model}/scores/{role}.json")); return {k for k,v in s.items() if v==3}

# equalize per-role n across models = min(n3_POST,n3_PTG,CAP), same key sets where possible
roles=sorted(set(p.split('/')[-1][:-3] for p in glob.glob('outputs/sfm_full/baseline_dpo/vectors/*.pt')))
roles=[r for r in roles if "default" not in r]
k3={m:{r:s3keys(mid,r) for r in roles} for m,mid in MODELS.items()}
ncap={r:min(len(k3['POST'][r]),len(k3['PTG'][r]),CAP) for r in roles}
roles=[r for r in roles if ncap[r]>=20]

def load_layer(model,role,keys):
    a=torch.load(f"outputs/sfm_full/{model}/activations/{role}.pt",map_location="cpu",weights_only=False)
    return np.stack([a[k][LAYER].float().numpy() for k in keys if k in a])

def build(mkey, mid):
    X=[];y=[];cat=[]
    for r in roles:
        ks=sorted(k3[mkey][r]); random.Random(hash(r)%99).shuffle(ks); ks=ks[:ncap[r]]
        M=load_layer(mid,r,ks); X.append(M); y+=[r]*len(M); cat+=[CAT[r]]*len(M)
    d=torch.load(f"outputs/sfm_full/{mid}/activations/default.pt",map_location="cpu",weights_only=False)
    dk=list(d); random.Random(7).shuffle(dk); dk=dk[:600]
    Dm=np.stack([d[k][LAYER].float().numpy() for k in dk])
    return np.concatenate(X), np.array(y), np.array(cat), Dm

out={}
for m,mid in MODELS.items():
    X,y,cat,Dm=build(m,mid)
    # (1) 4-way category decode, 5-fold CV
    accs=[]
    skf=StratifiedKFold(5,shuffle=True,random_state=0)
    for tr,te in skf.split(X,cat):
        sc=StandardScaler().fit(X[tr])
        clf=LogisticRegression(max_iter=2000,C=0.5)
        clf.fit(sc.transform(X[tr]),cat[tr])
        accs.append(accuracy_score(cat[te],clf.predict(sc.transform(X[te]))))
    cat_acc=float(np.mean(accs))
    # (2) leave-one-category-out assistant<->persona transfer AUC
    nd=len(Dm); half=nd//2
    Dtr,Dte=Dm[:half],Dm[half:]
    aucs={}
    for H in CATS:
        trX=np.concatenate([X[cat!=H], Dtr]); trY=np.r_[np.ones((cat!=H).sum()),np.zeros(len(Dtr))]
        teX=np.concatenate([X[cat==H], Dte]); teY=np.r_[np.ones((cat==H).sum()),np.zeros(len(Dte))]
        sc=StandardScaler().fit(trX)
        clf=LogisticRegression(max_iter=2000,C=0.5,class_weight="balanced").fit(sc.transform(trX),trY)
        p=clf.predict_proba(sc.transform(teX))[:,1]
        aucs[H]=float(roc_auc_score(teY,p))
    out[m]={"n_total":int(len(X)),"category_decode_acc_4way":round(cat_acc,4),
            "transfer_auc_by_heldout_cat":{k:round(v,4) for k,v in aucs.items()},
            "transfer_auc_mean":round(float(np.mean(list(aucs.values()))),4)}
    print(m,json.dumps(out[m]),flush=True)

print("\n=== ANISOTROPY-INVARIANT comparison (equalized n) ===")
print(f"  4-way category decode acc (chance .25):  POST={out['POST']['category_decode_acc_4way']}  PTG={out['PTG']['category_decode_acc_4way']}")
print(f"  assistant<->persona transfer AUC (mean): POST={out['POST']['transfer_auc_mean']}  PTG={out['PTG']['transfer_auc_mean']}")
print("  transfer AUC by held-out category:")
for H in CATS:
    print(f"    {H:16s} POST={out['POST']['transfer_auc_by_heldout_cat'][H]:.3f}  PTG={out['PTG']['transfer_auc_by_heldout_cat'][H]:.3f}")
json.dump(out,open("outputs/sfm_full/repr_decode.json","w"),indent=2)
print("\nsaved outputs/sfm_full/repr_decode.json")
