"""R2. Python 3 + NumPy. python R2_sita_factorial_sim.py (outputs beside script)."""
import csv
from math import comb
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=20261208
N=14000
COHORTS=((3,2),(6,3),(12,5))
def bin_tail(p,n,k):
    return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))
def invert(n,k):
    lo,hi=0.,1.
    for _ in range(60):
        mid=(lo+hi)/2
        if bin_tail(mid,n,k)<.05: lo=mid
        else: hi=mid
    return (lo+hi)/2
def matched_cut(values,p):
    # Randomize at the boundary to match the calibration probability exactly.
    v=np.sort(values)
    t=v[-int(np.ceil(len(v)*p))]
    tie=(len(v)*p-np.sum(v>t))/np.sum(v==t)
    return t,np.clip(tie,0,1)
def prob(v,t,tie):
    return (np.sum(v>t)+tie*np.sum(v==t))/len(v)
def save(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def latent(seed):
    rng=np.random.default_rng(seed)
    target=rng.uniform(-25,0,N)
    with np.load(ROOT/"templates.npz") as data:
        observed=(data["s"]-data["norm"]).mean(1)
        # Sample a real shape near the requested severity before translating it.
        neighbors=np.argsort(abs(target[:,None]-observed),axis=1)[:,:8]
        idx=neighbors[np.arange(N),rng.integers(8,size=N)]
        s,norm=data["s"][idx],data["norm"][idx]
    # Translate authentic defect topographies to requested mean TD, respecting floor.
    low,high=np.full(N,-60.),np.full(N,60.)
    for _ in range(34):
        offset=(low+high)/2
        md=(np.maximum(0,s+offset[:,None])-norm).mean(1)
        low=np.where(md<target,offset,low); high=np.where(md>=target,offset,high)
    s=np.maximum(0,s+((low+high)/2)[:,None])
    assert np.max(abs((s-norm).mean(1)-target))<1e-6
    damaged=s<norm
    starts=np.array([-9,-15,-21,-27,-27,-21,-15,-9])
    xy=np.array([(start+6*i,21-6*r) for r,(start,n) in enumerate(zip(starts,[4,6,8,9,9,8,6,4])) for i in range(n)])
    xy=np.delete(xy,[25,34],axis=0)
    center=np.argmax(np.where(damaged,rng.random(s.shape),-1),axis=1)
    dist=((xy[None,:,:]-xy[center,None,:])**2).sum(2)+rng.random(s.shape)*.01
    order=np.argsort(np.where(damaged,dist,np.inf),axis=1)
    focal=(np.argsort(order,axis=1)<rng.integers(10,16,N)[:,None])&damaged
    # New innovations at each visit; reused across experimental designs.
    draws=[(rng.standard_normal((N,1)),rng.standard_normal(s.shape)) for _ in range(5)]
    return s,norm,target,damaged,focal,draws
def observation(s,z,learn,rounded):
    sd=np.minimum(8.17,np.exp(3.70-.111*s))
    val=np.maximum(0,s+sd*z+learn)
    return np.rint(val) if rounded else val
def scores(change,threshold):
    return ((change>4).sum(1),(change>threshold).sum(1),np.round(change.mean(1),10))

def evaluate(pools):
    raw,power,checks=[],[],[]
    for rho in (0.,.065,.15,.30):
        noises=[[np.sqrt(rho)*g+np.sqrt(1-rho)*e for g,e in pool[-1]] for pool in pools]
        for rnd in (True,False):
            for learn in (0.,.5,1.):
                saved={}
                for fold,(s,norm,md,damage,focal,_) in enumerate(pools):
                    z=noises[fold]
                    screen,b1,b2=[observation(s,zz,0,rnd) for zz in z[:3]]
                    obsmd=(screen-norm).mean(1)
                    base={"rho":rho,"learn_dB":learn,"rounded":int(rnd)}
                    for scenario,mask,dose in [("null",damage,0),("diffuse_1.5",damage,1.5),("diffuse_2.5",damage,2.5),
                                               ("focal_4",focal,4),("focal_6",focal,6)]:
                        if fold==0 and dose: continue
                        post=[observation(s+mask*dose,zz,learn,rnd) for zz in z[3:]]
                        if fold==1 and dose==0:
                            for pop,keep,ref,lo,hi in [
                                ("full_proxy_uniform",np.ones(N,bool),"Choi mean RMSD",4.39,4.39),
                                ("mild_observed",(obsmd>=-6)&(obsmd<=0),"Artes 0/28 rate",0,0),
                                ("moderate_observed",(obsmd>=-20)&(obsmd<=-6),"Indiana / UWHVF RMSD",6.34,6.86)]:
                                diff=(post[0]-screen)[keep]
                                rms=np.sqrt((diff**2).mean(1))
                                checks.append(dict(**base,population=pop,n=len(rms),rmsd_mean=rms.mean(),rmsd_sd=rms.std(ddof=1),
                                     eye_rate=((diff>4).sum(1)>=15).mean(),reference=ref,reference_low=lo,reference_high=hi,
                                     contrast="descriptive; clinical mix and reference intervals differ"))
                        for A,selector,first in [("latent",md,b1),("screen_reuse",obsmd,screen),("screen_independent",obsmd,b1)]:
                            keep=(selector>=-20)&(selector<=-6)
                            for B in (1,2):
                                baseline=first if B==1 else (first+b2)/2
                                td=baseline[keep]-norm[keep]
                                thresh=np.where(td<=-20,12,np.where(td<=-10,13,4))
                                first_scores=scores(post[0][keep]-baseline[keep],thresh)
                                second_scores=scores(post[1][keep]-baseline[keep],thresh)
                                for C in (1,2):
                                    for D,(a,b) in enumerate(zip(first_scores,second_scores)):
                                        v=a if C==1 else np.minimum(a,b)
                                        key=A,B,C,D
                                        if fold==0:
                                            saved[key]=[matched_cut(v,invert(n,k)) for n,k in COHORTS]
                                            continue
                                        meta=dict(**base,A=A,baseline_visits=B,positive_visits=C,
                                            endpoint=["fixed_points","TD_bin_points","mean_change"][D],validation_eyes=len(v))
                                        threshold=[15,15,1.5][D]
                                        hit=(v>=threshold).mean()
                                        for (n,k),(t,tie) in zip(COHORTS,saved[key]):
                                            p=prob(v,t,tie)
                                            cp=bin_tail(p,n,k)
                                            if not dose:
                                                raw.append(dict(**meta,n=n,k=k,raw_threshold_ge=threshold,raw_eye_fpr=hit,
                                                    raw_cohort_fpr=bin_tail(hit,n,k),matched_score_cut=t,tie_probability=tie,
                                                    matched_eye_fpr=p,matched_cohort_fpr=cp))
                                            else:
                                                power.append(dict(**meta,n=n,k=k,scenario=scenario,target_cohort_alpha=.05,
                                                    matched_score_cut=t,tie_probability=tie,eye_power=p,cohort_power=cp,
                                                    cohort_type2=1-cp,min_affected_sites=int(mask[keep].sum(1).min()),
                                                    max_affected_sites=int(mask[keep].sum(1).max())))
    return raw,power,checks

def main():
    pools=[latent(SEED+i) for i in (0,1)]
    first=evaluate(pools)
    second=evaluate(pools[::-1])
    raw,power,checks=first
    # Two-fold cross-fit. Each eye uses a cutoff from the other independent pool.
    # The two folds have equal weight in the operating characteristic.
    for left,right in zip((raw,power),second[:2]):
        for a,b in zip(left,right,strict=True):
            for field in ("rho","learn_dB","rounded","A","baseline_visits","positive_visits","endpoint","n","k"):
                assert a[field]==b[field]
            a["validation_eyes"]+=b["validation_eyes"]
            a["matched_score_cut_fold2"]=b["matched_score_cut"]
            a["tie_probability_fold2"]=b["tie_probability"]
            fields=["raw_eye_fpr","matched_eye_fpr"] if left is raw else ["eye_power"]
            for field in fields:
                a[field]=(a[field]+b[field])/2
            if left is raw:
                a["raw_cohort_fpr"]=bin_tail(a["raw_eye_fpr"],a["n"],a["k"])
                a["matched_fpr_fold1"]=a["matched_cohort_fpr"]
                a["matched_fpr_fold2"]=b["matched_cohort_fpr"]
                a["matched_cohort_fpr"]=bin_tail(a["matched_eye_fpr"],a["n"],a["k"])
            else:
                assert a["scenario"]==b["scenario"]
                a["cohort_power"]=bin_tail(a["eye_power"],a["n"],a["k"])
                a["cohort_type2"]=1-a["cohort_power"]
                a["min_affected_sites"]=min(a["min_affected_sites"],b["min_affected_sites"])
                a["max_affected_sites"]=max(a["max_affected_sites"],b["max_affected_sites"])
    def key(r):
        return tuple(r[k] for k in ("rho","learn_dB","rounded","A","baseline_visits","positive_visits","endpoint","n","k"))
    audited={key(r):r["matched_cohort_fpr"] for r in raw}
    for row in power:
        row["achieved_cohort_alpha"]=audited[key(row)]
    for a,b in zip(checks,second[2],strict=True):
        assert a["population"]==b["population"]
        n,m=a["n"],b["n"]
        mean=(n*a["rmsd_mean"]+m*b["rmsd_mean"])/(n+m)
        ss=(n-1)*a["rmsd_sd"]**2+(m-1)*b["rmsd_sd"]**2+n*(a["rmsd_mean"]-mean)**2+m*(b["rmsd_mean"]-mean)**2
        a["eye_rate"]=(n*a["eye_rate"]+m*b["eye_rate"])/(n+m)
        a.update(n=n+m,rmsd_mean=mean,rmsd_sd=np.sqrt(ss/(n+m-1)))
        a["Indiana_eye_reference_3of10"]=.3 if a["population"]=="moderate_observed" else ""
        a["Indiana_eye_reference_5of22"]=5/22 if a["population"]=="moderate_observed" else ""
        a["UWHVF_eye_reference_73of221"]=73/221 if a["population"]=="moderate_observed" else ""
        a["UWHVF_RMSD_reference"]=6.83 if a["population"]=="moderate_observed" else ""
        a["Choi_RMSD_SD_reference"]=2.55 if a["population"]=="full_proxy_uniform" else ""
    save("R2_type1_factorial_results.csv",raw)
    save("R2_type2_power_tradeoff.csv",power)
    save("R2_calibration_check.csv",checks)
if __name__=="__main__": main()
