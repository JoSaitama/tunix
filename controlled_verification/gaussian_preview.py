"""Local fixed-checkpoint Gaussian pilot. Run with NumPy and Matplotlib."""
import argparse
import csv

import numpy as np

if __package__:
    from . import paper_style as style
else:
    import paper_style as style

OUT = style.OUT / "gaussian"
STYLES, RATES = style.STYLES, style.RATES
B, N, SEEDS, ETA, SIGMA = 16, 10000, 30, .1, 2.5
# At theta=0, negative gradient y*x/2 has population mean (1,1) on clean data.
REF=np.ones(2)
z,w=np.polynomial.hermite.hermgauss(40)
z,w=z*np.sqrt(2),w/np.sqrt(np.pi)

def norm(x):
    return np.linalg.norm(x,axis=-1)

def loss(theta):
    # y in {-1,+1}, y*x ~ N((2,2), sigma^2 I): integrate out the scalar margin.
    loc=2*theta.sum(-1)
    scale=SIGMA*norm(theta)
    return (np.logaddexp(0,-loc[...,None]-scale[...,None]*z)*w).sum(-1)

def simulate():
    OUT.mkdir(parents=True, exist_ok=True)
    data=[]
    for seed in range(SEEDS):
        rng=np.random.default_rng(seed)
        clean=(2+SIGMA*rng.normal(size=(N//B,B,2)))/2
        noise=rng.random(clean.shape[:2])
        order=rng.random(noise.shape).argsort(axis=1)
        for rate in RATES:
            u=clean*np.where(noise<rate,-1.,1.)[...,None]
            total=u.sum(1,keepdims=True)
            keep=(u*total).sum(-1)>=0
            loo=(u*(total-u)).sum(-1)>=0
            random=order<keep.sum(1,keepdims=True)
            if seed==0 and np.isclose(rate,.2):
                example=(u[0].copy(),keep[0].copy())
            for name,selection in zip(STYLES,[np.ones_like(keep),keep,loo,random]):
                count=selection.sum(1)
                s=(u*selection[...,None]).sum(1)
                update=s/np.maximum(1,count[:,None])
                length=norm(s)
                active=length>1e-12
                cos=(s[active]@REF)/(length[active]*norm(REF))
                cancel=1-length[active]/(norm(u)*selection).sum(1)[active]
                # Bias^2, variance and MSE share the same empirical batch distribution.
                variance=update.var(axis=0).sum()
                bias2=((update.mean(0)-REF)**2).sum()
                mse=((update-REF)**2).sum(1).mean()
                assert np.isclose(variance+bias2,mse)
                if name=="DTV":
                    assert np.all(~loo|keep) and np.all(random.sum(1)==count)
                data.append((seed,rate,name,cos.mean(),cancel.mean(),
                    (np.log(2)-loss(ETA*update)).mean(),bias2,variance,mse,
                    1-selection.mean(),1-active.mean()))
    fields="seed noise method cosine cancellation gain bias2 variance mse drop zero".split()
    with (OUT/"seed_metrics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(data)
    np.savez(OUT/"geometry_data.npz", updates=example[0], keep=example[1])
    return {key:np.array([row[i] for row in data]).reshape(SEEDS,-1,len(STYLES))
            for i,key in enumerate(fields) if i>=3},example

def geometry(ax,example):
    u,keep=example
    d=u[keep].mean(0)
    v=u.mean(0)
    lim=(-.23,.39,-.208,.35)  # Equal units, 0.90 box aspect.
    X,Y=np.meshgrid(np.linspace(*lim[:2],160),np.linspace(*lim[2:],110))
    Z=loss(np.stack([X,Y],axis=-1))
    ax.contour(X,Y,Z,levels=[.32,.36,.4,.46,.54,.62,.7,.8,.95,1.15],colors="#B1B1B1",linewidths=.75)
    ax.set(xlim=lim[:2],ylim=lim[2:],xticks=[-.2,0,.2],yticks=[-.2,0,.2],
           xlabel=r"$\theta_1$",ylabel=r"$\theta_2$")
    BLUE, ORANGE, RED = style.BLUE, style.ORANGE, style.RED
    def arrow(vec,c,lw,ms):
        ax.annotate("",xy=ETA*vec,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",lw=lw,
                     color=c,mutation_scale=ms,shrinkA=0,shrinkB=0))
    for g,ok in zip(u,keep):
        arrow(g,"#999999" if ok else RED,.97,10)
    for vec,c in [(REF,"black"),(d,ORANGE),(v,BLUE)]:
        arrow(vec,c,2.4,15)
    ax.scatter([0],[0],c="black",s=13,zorder=8)
    refs=[("Clean","black"),("Vanilla",BLUE),("DTV",ORANGE),
          ("Kept","#999999"),("Filtered",RED)]
    artists=[style.plt.Line2D([],[],lw=1.6,color=c,label=name) for name,c in refs]
    ax.legend(handles=artists,loc="lower right",frameon=True,edgecolor="none",
              framealpha=.88,fontsize=15,handlelength=1.1,handletextpad=.4,
              borderpad=.23,borderaxespad=.23,labelspacing=.12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("both", "single", "combined"), default="both")
    parser.add_argument("--plot-only", action="store_true", help="Use saved CSV and geometry")
    args = parser.parse_args()
    labels = {"cosine": "Alignment", "cancellation": "Cancellation", "gain": "Loss reduction",
              "bias2": "Squared bias", "variance": "Variance"}

    if args.plot_only:
        data = style.read_curves(OUT/"seed_metrics.csv", "seed", range(SEEDS), labels)
        with np.load(OUT/"geometry_data.npz") as saved:
            example = saved["updates"], saved["keep"]
    else:
        data, example = simulate()

    def draw(ax, key):
        if key == "geometry":
            geometry(ax, example)
            return
        samples = data[key]
        ci = 2.04523*samples.std(0, ddof=1)/np.sqrt(SEEDS)
        style.curve(ax, samples.mean(0), labels[key], ci=ci,
                    ticks=np.arange(0, 1.01, .2) if key == "cosine" else None,
                    legend="lower left" if key == "cosine" else None)

    style.render(OUT, "DTV_Gaussian", ["cosine", "cancellation", "gain"], draw, layout=args.layout)
    style.render(OUT, "DTV_Diagnostics", ["geometry", "bias2", "variance"], draw, layout=args.layout)


if __name__ == "__main__":
    main()
