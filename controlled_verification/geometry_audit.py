"""CPU replay of clean and 20% pilots. Keep the label/group noise streams unchanged."""
import csv
from pathlib import Path

import numpy as np
if __package__:
    from . import gaussian_preview as ga, toy_grpo as gr, paper_style as st
else:
    import gaussian_preview as ga, toy_grpo as gr, paper_style as st

OUT = st.OUT / "geometry_audit"
RATES = np.array([0., .2])


def audit(g, mask, weights, objective, target):
    """All g point in the direction of the update. Objective is larger-is-better."""
    b = g.shape[1]
    v = g.mean(axis=1)
    f = (g*mask[..., None]).mean(axis=1)
    d = f*b/mask.sum(1)[:, None]
    matched = d*(gr.norm(v)/np.maximum(gr.norm(d),1.e-14))[:,None]
    base = objective(v)
    mu_v, mu_d = weights @ v, weights @ d
    # Holding all other contributions/advantages fixed, remove exactly one sample.
    wo = (v[:,None,:]-g/b).reshape(-1,g.shape[-1])
    utility = base[:,None]-objective(wo).reshape(-1,b)
    results = dict(vanilla=weights@base, fixed=weights@objective(f),
                   dtv=weights@objective(d), matched=weights@objective(matched),
                   selection_bias=gr.norm(mu_d-mu_v))
    for label, m in (("removed",~mask), ("kept",mask)):
        results[label+"_fraction"]=weights@m.mean(1)
        results[label+"_utility_sum"]=weights@(utility*m).mean(1)
        results[label+"_negative"]=weights@((utility < -1e-12)&m).mean(1)
    for label, u in (("vanilla",v),("dtv",d)):
        avg=weights@u
        err=gr.norm(avg-target)**2
        var=weights@(gr.norm(u)**2)-gr.norm(avg)**2
        np.testing.assert_allclose(err+var,weights@(gr.norm(u-target)**2),atol=1e-12)
        results[label+"_bias2"]=err
        results[label+"_variance"]=var
    return results


def gaussian():
    rows=[]
    for seed in range(ga.SEEDS):
        rng=np.random.default_rng(seed)
        clean=(2+ga.SIGMA*rng.normal(size=(ga.N//ga.B,ga.B,2)))/2
        noise=rng.random(clean.shape[:2])
        for rate in RATES:
            g=clean*np.where(noise<rate,-1.,1.)[...,None]
            mask=(g*g.sum(1,keepdims=True)).sum(-1)>=0
            result=audit(g,mask,np.full((1,len(g)),1/len(g)),
                         lambda v:np.log(2)-ga.loss(ga.ETA*v),ga.REF)
            rows.append(dict(setting="Gaussian",seed=seed,noise=rate,**{k:v[0] for k,v in result.items()}))
    return rows


def rank(p):
    num=np.array([p,p,100-p,100-p])
    pi=num/200
    a,r,w=gr.enumerate_groups(pi,"rank",RATES)
    g,raw=gr.policy_gradients(a,r,num)
    mask=gr.selectors(raw)[0]
    result=audit(g,mask,w,lambda v:100*(gr.success(pi,gr.ETA*v)-p/100),
                 pi*(np.array([1,1,0,0])-p/100))
    return [dict(setting=f"Rank_p{p}",seed="exact",noise=rate,
                 **{k:v[i] for k,v in result.items()}) for i,rate in enumerate(RATES)]


def main():
    OUT.mkdir(exist_ok=True)
    rows=gaussian()
    for p in (20,50,80):
        rows.extend(rank(p))
    with (OUT/"audit.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for setting in dict.fromkeys(r["setting"] for r in rows):
        for rate in RATES:
            sub=[r for r in rows if r["setting"]==setting and r["noise"]==rate]
            avg={k:np.mean([r[k] for r in sub]) for k in list(rows[0])[3:]}
            print(setting,rate,{k:round(v,6) for k,v in avg.items() if not k.endswith(("sum","negative"))})
            for name in ("kept","removed"):
                mass=avg[name+"_fraction"]
                if mass:
                    print(name,"utility",avg[name+"_utility_sum"]/mass,"harmful fraction",avg[name+"_negative"]/mass)
            # Regression against the earlier independent pilot tables.
            path=(ga.OUT/"seed_metrics.csv" if setting=="Gaussian" else
                  gr.OUT/setting.split("_")[1]/"exact.csv")
            with path.open() as f:
                for row in csv.DictReader(f):
                    if (float(row["noise"])!=rate or row.get("mode","rank")!="rank"
                        or row["method"] not in ("Vanilla","DTV")):
                        continue
                    match=sub[int(row.get("seed",0))]
                    label=row["method"].lower()
                    for metric in ("gain","variance","bias2"):
                        np.testing.assert_allclose(float(row[metric]),match[label+("_"+metric if metric!="gain" else "")],
                                                   rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    main()
