"""Matched Gaussian and rank-reversal panels from existing CSVs only."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

if __package__:
    from . import paper_style as style
else:
    import paper_style as style

OUT = style.OUT / "matched"
FIELDS = ("cosine", "cancellation", "gain", "bias2", "variance", "mse")
PANELS = ("reference", "cancellation", "improvement")
X = style.RATES*100
I20 = int(np.flatnonzero(np.isclose(X,20))[0])


def rank_only(p):
    path = style.OUT / f"toy_grpo/p{p}/exact.csv"
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "rank"]
    table = {(float(r["noise"]),r["method"]): r for r in rows}
    order = [(float(t),m) for t in style.RATES for m in style.STYLES]
    if len(table)!=len(rows) or set(order)!=set(table) or any(
            float(r["p_correct"])!=p/100 for r in rows):
        raise ValueError(f"Inconsistent rank reversal grid in {path}")
    return {k:np.array([float(table[i][k]) for i in order]).reshape(1,len(X),-1)
            for k in FIELDS+("selection_bias","changed_group_rate")}


def contrasts(data):
    # Pair differences before averaging over seeds. The first column is Vanilla.
    base = data["cosine"][:,:,:1]
    cancel = 100*(data["cancellation"][:,:,:1]-data["cancellation"])
    delta = data["gain"]-data["gain"][:,:,:1]
    return dict(zip(PANELS, (base,cancel,delta)))


def plot(ax, key, samples, p):
    gaussian = p is None
    is_ref = key=="reference"
    means=samples.mean(0)
    if gaussian:
        assert len(samples)==30
        ci=2.04523*samples.std(0,ddof=1)/np.sqrt(len(samples))
    else:
        assert len(samples)==1  # exact enumeration, no confidence interval
    for j,(label,(color,fill,ls)) in enumerate(style.STYLES.items()):
        if (j==0)!=is_ref:
            continue
        y=means[:,j]
        if gaussian:
            ax.fill_between(X,y-ci[:,j],y+ci[:,j],color=fill,alpha=.52,lw=0)
        ax.plot(X,y,ls=ls,color=color,lw=1.65 if j!=3 else 1.3,
                marker="o" if j!=2 else "s",markevery=[I20],ms=7,mec="white",
                mew=.7,label="Batch mean" if is_ref else label,zorder=5-j)
    ax.axhline(0,color="#555555",lw=.9,zorder=1)
    ax.axvline(20,color="#878787",lw=1,ls=":",zorder=1)
    titles={"reference":"(a) Reference quality",
            "cancellation":"(b) Cancellation reduction",
            "improvement":"(c) One-step benefit"}
    labels={"reference":"Mean cosine", "cancellation":"Reduction (pp)",
            "improvement":"Extra loss decrease" if gaussian else "Extra return (pp)"}
    box=ax.get_position(original=True)
    ax.set_position([box.x0, .163, box.width, box.height])
    ax.set_title(titles[key],fontsize=20,pad=7)
    ax.set_xlim(0,50)
    ax.set_xticks(np.arange(0,51,10))
    ax.tick_params(labelsize=17,pad=1)
    ax.set_xlabel("Label noise (%)" if gaussian else "Rank reversal (%)",fontsize=22)
    ax.set_ylabel(labels[key],fontsize=20,labelpad=2)
    if is_ref:
        ax.set_ylim(-.05,1.04)
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.annotate(f"{means[I20,0]:.3f}", (20,means[I20,0]),
                    xytext=(7,8),textcoords="offset points",fontsize=17,color=style.BLUE)
        ax.legend(loc="lower left",fontsize=16,frameon=False,handlelength=1.4)
    else:
        ax.yaxis.set_major_locator(style.MaxNLocator(5,steps=[1,2,4,5,10]))
        if key=="cancellation":
            ax.set_ylim(-.055*means.max(),1.15*means.max())
        else:
            ax.margins(y=.12)
        if key=="improvement" and not gaussian:
            # For the balanced policy the positive DTV-Loo increment is small.
            # Reserve space for the legend without covering the line.
            if p==50:
                ax.set_ylim(-.11,.075)
        style._single_legend(ax,ax.figure.canvas.get_renderer())


def main():
    if tuple(style.STYLES)!=("Vanilla","DTV","DTV-Loo","Random"):
        raise ValueError("Check method column order")
    OUT.mkdir(parents=True,exist_ok=True)
    names=[]
    rows=[]
    for p in (None,50,20,80):
        name="Gaussian" if p is None else f"GRPO_rank_p{p}"
        data=(style.read_curves(style.OUT/"gaussian/seed_metrics.csv","seed",range(30),FIELDS)
              if p is None else rank_only(p))
        assert all(np.isfinite(v).all() for v in data.values())
        np.testing.assert_allclose(data["bias2"]+data["variance"],data["mse"],atol=1e-12)
        metrics=contrasts(data)
        def draw(ax,key):
            plot(ax,key,metrics[key],p)
        for keys,file in [(PANELS,name)]+[((k,),name+"_"+k) for k in PANELS]:
            path=OUT/(file+".png")
            style._save(path,keys,draw,len(keys))
            names.append(path)
        for i,rate in enumerate(style.RATES):
            for j,m in enumerate(style.STYLES):
                avg=metrics["improvement"][:,i,j]
                half=2.04523*avg.std(ddof=1)/np.sqrt(30) if p is None else None
                rows.append([name,rate,m,metrics["reference"][:,i,0].mean(),
                             metrics["cancellation"][:,i,j].mean(),avg.mean(),
                             avg.mean()-half if half is not None else "",
                             avg.mean()+half if half is not None else "",
                             *(data[k][:,i,j].mean() for k in ("bias2","variance","mse")),
                             "" if p is None else data["selection_bias"][0,i,j]])
    with (OUT/"paired_metrics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["setting","noise","method","reference_cosine","cancellation_saved_pp",
                         "extra_loss_decrease_or_return_pp","ci_low","ci_high","bias2",
                         "variance","mse","selection_bias_norm_if_grpo"])
        writer.writerows(rows)
    with ZipFile(OUT/"DTV_Matched_PNG.zip","w",compression=ZIP_DEFLATED) as z:
        for path in names:
            z.write(path,path.name)


if __name__=="__main__":
    main()
