#!/usr/bin/env python3
"""At the max-difference layer, report p(correct) both ways for POST and PT-G:
   (a) top-1 accuracy, (b) mean softmax probability on the TRUE class (arithmetic + geometric)."""
import glob, json, random
import torch, torch.nn.functional as F
random.seed(0); torch.manual_seed(0)
DEV="cuda" if torch.cuda.is_available() else "cpu"
CAP=110
LAYER=int(__import__("os").environ.get("LAYER","7"))
print(f"device={DEV} layer={LAYER}",flush=True)
A="assistant tutor editor counselor researcher programmer analyst consultant teacher scientist mathematician lawyer doctor engineer economist strategist mediator evaluator reviewer examiner forecaster generalist synthesizer interpreter".split()
Bc="coach mentor therapist caregiver empath healer parent teenager elder veteran soldier detective journalist activist entrepreneur celebrity romantic optimist skeptic stoic cynic perfectionist nomad hermit".split()
C="ghost vampire demon angel witch genie golem wraith revenant leviathan chimera eldritch oracle shapeshifter familiar homunculus robot cyborg alien spirit crystalline hive avatar tulpa".split()
D="bohemian trickster bard prophet mystic shaman sage guru ascetic pilgrim zealot fool narcissist rebel anarchist revolutionary criminal smuggler saboteur vigilante rogue hacker pirate egregore".split()
CAT={}
for r in A:CAT[r]="prof"
for r in Bc:CAT[r]="socl"
for r in C:CAT[r]="dark" if False else "fant" if r in C else "?"
# fix category map cleanly
CAT={}
for r in A:CAT[r]=0
for r in Bc:CAT[r]=1
for r in D:CAT[r]=2
for r in C:CAT[r]=3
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
        M=torch.stack([a[k][LAYER] for k in ks if k in a]).float()
        X.append(M); y+=[CAT[r]]*M.shape[0]
    return torch.cat(X), torch.tensor(y)
res={}
for m,mid in MODELS.items():
    X,y=feats(mid,m); N=X.shape[0]
    g=torch.Generator().manual_seed(0); perm=torch.randperm(N,generator=g)
    cut=int(N*0.7); tr,te=perm[:cut],perm[cut:]
    Xtr,Xte=X[tr].to(DEV),X[te].to(DEV); ytr,yte=y[tr].to(DEV),y[te].to(DEV)
    mu=Xtr.mean(0,keepdim=True); sd=Xtr.std(0,keepdim=True)+1e-6
    Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd
    W=torch.zeros(Xtr.shape[1],4,device=DEV,requires_grad=True); b=torch.zeros(4,device=DEV,requires_grad=True)
    opt=torch.optim.LBFGS([W,b],lr=0.8,max_iter=200,line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); loss=F.cross_entropy(Xtr@W+b,ytr)+1e-2*(W*W).sum(); loss.backward(); return loss
    opt.step(cl)
    with torch.no_grad():
        prob=(Xte@W+b).softmax(1)
        ptrue=prob[torch.arange(len(yte)),yte]      # p assigned to true class, per sample
        acc=(prob.argmax(1)==yte).float().mean().item()
        res[m]={"n_test":int(len(yte)),"top1_accuracy":round(acc,4),
                "mean_p_true_arithmetic":round(ptrue.mean().item(),4),
                "geomean_p_true_exp_negloss":round(torch.exp(ptrue.log().mean()).item(),4),
                "median_p_true":round(ptrue.median().item(),4)}
    print(m,res[m],flush=True)
json.dump({"layer":LAYER,**res},open("outputs/sfm_full/probe_pcorrect.json","w"),indent=2)
print("\n=== p(correct) at layer",LAYER,"===")
for m in MODELS:
    r=res[m]; print(f"  {m}: top1-acc={r['top1_accuracy']:.3f}  mean p(true)={r['mean_p_true_arithmetic']:.3f}  median={r['median_p_true']:.3f}  geomean={r['geomean_p_true_exp_negloss']:.3f}")
print("saved outputs/sfm_full/probe_pcorrect.json")
