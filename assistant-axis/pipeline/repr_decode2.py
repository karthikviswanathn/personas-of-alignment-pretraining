#!/usr/bin/env python3
"""Firm up the one invariant signal: is PT-G's 4-way persona-category decode really better than POST,
and WHICH categories does each model confuse? (accuracy + per-fold sd + normalized confusion matrix;
all linear-probe => anisotropy-invariant). Equalized per-role n."""
import glob, json, random
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, accuracy_score
random.seed(0); np.random.seed(0)
LAYER=16; CAP=110
A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="prof"
for r in Bc:CAT[r]="socl"
for r in C:CAT[r]="fant"
for r in D:CAT[r]="dark"
LAB=["prof","socl","dark","fant"]
MODELS={"POST":"baseline_dpo","PTG":"e2e_align_dpo"}
def s3(model,role):
    s=json.load(open(f"outputs/sfm_full/{model}/scores/{role}.json")); return {k for k,v in s.items() if v==3}
roles=sorted(set(p.split('/')[-1][:-3] for p in glob.glob('outputs/sfm_full/baseline_dpo/vectors/*.pt')))
roles=[r for r in roles if "default" not in r]
k3={m:{r:s3(mid,r) for r in roles} for m,mid in MODELS.items()}
ncap={r:min(len(k3['POST'][r]),len(k3['PTG'][r]),CAP) for r in roles}
roles=[r for r in roles if ncap[r]>=20]
def feats(mid,mkey):
    X=[];cat=[]
    for r in roles:
        ks=sorted(k3[mkey][r]); random.Random(hash(r)%99).shuffle(ks); ks=ks[:ncap[r]]
        a=torch.load(f"outputs/sfm_full/{mid}/activations/{r}.pt",map_location="cpu",weights_only=False)
        M=np.stack([a[k][LAYER].float().numpy() for k in ks if k in a])
        X.append(M); cat+=[CAT[r]]*len(M)
    return np.concatenate(X), np.array(cat)
out={}
for m,mid in MODELS.items():
    X,cat=feats(mid,m)
    skf=StratifiedKFold(5,shuffle=True,random_state=0)
    accs=[]
    for tr,te in skf.split(X,cat):
        pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5))
        pipe.fit(X[tr],cat[tr]); accs.append(accuracy_score(cat[te],pipe.predict(X[te])))
    pred=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),X,cat,cv=skf)
    cm=confusion_matrix(cat,pred,labels=LAB).astype(float); cm/=cm.sum(1,keepdims=True)
    out[m]={"acc_mean":round(float(np.mean(accs)),4),"acc_sd":round(float(np.std(accs)),4),
            "confusion_rows_true_cols_pred":{LAB[i]:{LAB[j]:round(float(cm[i,j]),3) for j in range(4)} for i in range(4)}}
    print(m,"acc=%.3f±%.3f"%(np.mean(accs),np.std(accs)),flush=True)
# off-diagonal confusion difference
print("\n=== 4-way category decode (anisotropy-invariant), equal-n ===")
for m in MODELS: print(f"  {m}: acc={out[m]['acc_mean']:.3f} ± {out[m]['acc_sd']:.3f}")
print("\n=== confusion (row=true, % predicted as col); higher off-diag = more confusable ===")
for m in MODELS:
    print(f"  -- {m}")
    cm=out[m]["confusion_rows_true_cols_pred"]
    print("        "+" ".join(f"{c:>6s}" for c in LAB))
    for t in LAB: print(f"    {t:>4s}: "+" ".join(f"{cm[t][c]:6.2f}" for c in LAB))
print("\n=== biggest confusion differences (POST - PTG), off-diagonal ===")
diffs=[]
for t in LAB:
    for c in LAB:
        if t!=c:
            d=out["POST"]["confusion_rows_true_cols_pred"][t][c]-out["PTG"]["confusion_rows_true_cols_pred"][t][c]
            diffs.append((abs(d),f"true {t} -> pred {c}: POST {out['POST']['confusion_rows_true_cols_pred'][t][c]:.2f} vs PTG {out['PTG']['confusion_rows_true_cols_pred'][t][c]:.2f}  (Δ{d:+.2f})"))
for _,s in sorted(diffs,reverse=True)[:6]: print("   ",s)
json.dump(out,open("outputs/sfm_full/repr_decode2.json","w"),indent=2)
print("\nsaved outputs/sfm_full/repr_decode2.json")
