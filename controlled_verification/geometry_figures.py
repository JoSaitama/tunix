"""Matched PNGs: two settings and a separate noise sensitivity option."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

if __package__:
    from .geometry_audit import ga, gr, st, RATES, OUT
    from .matched_verification import rank_only
else:
    from geometry_audit import ga, gr, st, RATES, OUT
    from matched_verification import rank_only

V,D,RED,GREY=st.BLUE,st.ORANGE,st.RED,st.GRAY
FIX="#19805F"


def _update_inset(ax, updates, window=None, filtered=(), low_label=False):
    """Magnify the same projected logit steps without rescaling individual arrows."""
    zoom = 2.0
    x, y, width = window or (-.0025, -.010, .030)
    # Main axes use equal data scales. Specify the inset in those same units.
    side = zoom * width
    left = ax.get_xlim()[0] + .004
    bottom = ax.get_ylim()[1] - side - .004
    inset = ax.inset_axes([left, bottom, side, side], transform=ax.transData, zorder=9)
    inset.set(xlim=(x, x + width), ylim=(y, y + width), xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set(color="#777777", linewidth=.8)
    inset.axhline(0, color="#CCCCCC", lw=.7)
    inset.axvline(0, color="#CCCCCC", lw=.7)
    for v in filtered:
        if x < gr.ETA*v[0] < x+width and y < gr.ETA*v[1] < y+width:
            inset.annotate("", xy=gr.ETA*v, xytext=(0, 0), zorder=4,
                           arrowprops=dict(arrowstyle="-|>", lw=1.2, color=RED,
                                           mutation_scale=6, shrinkA=0, shrinkB=0))
    for vector, color, z in updates:
        # In group examples the two finite steps nearly coincide.
        lw, head = (2.5, 16) if window is None else ((2.9, 12) if color == D else (1.6, 8))
        inset.annotate("", xy=gr.ETA * vector, xytext=(0, 0), zorder=z,
                       arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                                       mutation_scale=head, shrinkA=0, shrinkB=0))
    inset.scatter([0], [0], c="black", s=13, zorder=8)
    inset.text(.93, .04 if low_label else .92, f"Zoom {zoom:.1f}×", ha="right",
               va="bottom" if low_label else "top",
               fontsize=11, color="#555555", transform=inset.transAxes)
    ax.add_patch(Rectangle((x, y), width, width, fill=False, ls=(0, (3, 2)),
                           lw=.85, ec="#808080", zorder=2.4))
    ax.add_artist(ConnectionPatch((x, y + width), (left + side, bottom),
                                  "data", "data", axesA=ax, axesB=ax,
                                  color="#888888", lw=.85, zorder=2.3))


def draw_geometry(ax, is_gauss, batch_example=None, *, group_view=None):
    if is_gauss:
        with np.load(ga.OUT/"geometry_data.npz") as z:
            g,keep=z["updates"],z["keep"]
        ref=ga.REF
        bounds=(-.23,.39,-.208,.35)
        ticks=([-.2,0,.2],[-.2,0,.2])
        labels=(r"$\theta_1$",r"$\theta_2$")
        def surface(x):
            return ga.loss(x)
    elif batch_example is not None:
        # Only the drawing is projected. Scoring and gains use all four logits.
        pi, samples, keep = batch_example
        clean = (group_view["target"] if group_view else
                 pi * (np.array([1, 1, 0, 0])-pi[:2].sum()))
        e1 = clean / np.linalg.norm(clean)
        residual = samples.mean(0) - e1*(samples.mean(0) @ e1)
        basis = np.column_stack((e1, residual / np.linalg.norm(residual)))
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
        g, ref = samples @ basis, clean @ basis
        bounds = group_view["bounds"] if group_view else (-.088,.092,-.066,.096)
        ticks=([-.05,0,.05],[-.05,0,.05])
        labels=("Gradient-aligned component", "Orthogonal component")
        def surface(x):
            evaluate = group_view["objective"] if group_view else gr.success
            return evaluate(pi, x.reshape(-1,2)@basis.T).reshape(x.shape[:2])
    else:
        # First group in lexicographic enumeration with a negative DTV score.
        pi=np.full(4,.25)
        actions,r,w=gr.enumerate_groups(pi,"rank",RATES)
        all_g,raw=gr.policy_gradients(actions,r,np.full(4,50))
        masks=gr.selectors(raw)[0]
        idx=np.flatnonzero((~masks.all(1)) & (w[1]>0))[0]
        np.testing.assert_array_equal(actions[idx],[0,0,0,2])
        # Orthonormal basis for the span of every sample update in this group.
        basis=np.array([[1,0,-1,0],[1,-1,1,-1]],float).T/np.array([np.sqrt(2),2])
        g,keep=all_g[idx]@basis,masks[idx]
        np.testing.assert_allclose(g@basis.T, all_g[idx], atol=1.e-14)
        ref=np.array([.125,.125,-.125,-.125])@basis
        bounds=(-.124,.066,-.09,.081)
        ticks=([-.10,-.05,0,.05],[-.05,0,.05])
        labels=(r"$u_1$",r"$u_2$")
        def surface(x):
            return gr.success(pi,x.reshape(-1,2)@basis.T).reshape(x.shape[:2])
    X,Y=np.meshgrid(np.linspace(*bounds[:2],200),np.linspace(*bounds[2:],180))
    Z=surface(np.stack((X,Y),-1))
    if batch_example is not None:
        ax.contour(X, Y, Z, levels=np.arange(.472, .533, .004), colors="#CECECE",
                   linewidths=.84, alpha=st.GRPO_GRID["alpha"])
    else:
        ax.contour(X, Y, Z, levels=12, colors="#BBBBBB", linewidths=.84)
    ax.set(xlim=bounds[:2],ylim=bounds[2:],xticks=ticks[0],yticks=ticks[1],
           xlabel=labels[0],ylabel=labels[1])
    ax.xaxis.labelpad=1
    ax.yaxis.labelpad=1
    if batch_example is not None:
        ax.xaxis.label.set_size(18)
        ax.yaxis.label.set_size(17)
        ax.axvline(0, color="#929292", lw=.8, zorder=1)
        ax.axhline(0, color="#929292", lw=.8, zorder=1)
    def arrow(v,color,width,head,z):
        ax.annotate("",xy=(ga.ETA if is_gauss else gr.ETA)*v,xytext=(0,0),arrowprops=dict(
            arrowstyle="-|>",lw=width,color=color,mutation_scale=head,shrinkA=0,shrinkB=0),zorder=z)
    for v,k in zip(g,keep):
        if np.linalg.norm(v) > 1e-12:
            small = group_view and not k and np.linalg.norm(v) < .05
            arrow(v,"#999999" if k else RED,1.25,5 if small else 12,3 if group_view and not k else 2)
    counts_in_legend = group_view and group_view.get("counts_in_legend", False)
    if batch_example is not None and not counts_in_legend:
        # Multiplicities of coincident nonzero arrows in the projected batch.
        directions, counts = np.unique(g.round(12), axis=0, return_counts=True)
        for v, n in zip(directions, counts):
            if n > 1 and np.linalg.norm(v) > 1e-12:
                shift = (2, 3)
                if group_view:
                    shift = group_view["label_offsets"].get(n, shift)
                ax.annotate(r"$\times %d$" % n, gr.ETA*v, xytext=shift,
                            textcoords="offset points", fontsize=13, color=GREY)
    updates = [(ref,"black",5),(g[keep].mean(0),D,6),(g.mean(0),V,7)]
    if batch_example is not None:
        _update_inset(ax, updates, group_view["window"] if group_view else None,
                      g[~keep] if group_view else (),
                      group_view and group_view["low_label"])
    for vector,color,z in updates:
        if group_view:
            arrow(vector, color, 2.8 if color == D else 1.7, 12 if color == D else 8, z)
        else:
            arrow(vector,color,2.7,18,z)
    ax.scatter([0],[0],c="black",s=17,zorder=8)
    if not is_gauss and batch_example is None:
        ax.text(.038,.028,r"$\times 2$",color=RED,fontsize=15)
    reference = "Population gradient" if batch_example is not None else ("Clean" if is_gauss else "Clean proj.")
    keys=[(reference,"black"),("Vanilla",V),("DTV",D),
          ("Kept","#999999"),("Filtered",RED)]
    if counts_in_legend:
        keys[-2:] = [(f"Kept ({keep.sum()})", "#999999"), (f"Filtered ({(~keep).sum()})", RED)]
    corner = group_view.get("legend_loc", "lower right") if group_view else "lower right"
    ax.legend(handles=[plt.Line2D([],[],color=c,label=n,lw=2) for n,c in keys],
              loc=corner,fontsize=12 if group_view else 14 if batch_example is not None else 15,
              handlelength=1.1,handletextpad=.4,labelspacing=.16,borderpad=.25,
              frameon=batch_example is None,framealpha=.90,edgecolor="none",borderaxespad=.25)


def read_audit(setting):
    with (OUT/"audit.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r['setting']==setting]
    group=[[r for r in rows if float(r["noise"])==q] for q in RATES]
    assert all(len(s)==(30 if setting=="Gaussian" else 1) for s in group)
    return {k:np.array([[float(r[k]) for r in s] for s in group]) for k in rows[0]
            if k not in ("setting","seed","noise")}


def benefits(ax,data,gaussian):
    x=np.array([0,1.12])
    ax.set_ylim(0,.276 if gaussian else 1.28)
    ax.set_xlim(-.53,1.65)
    for i,(label,key,color) in enumerate([("Vanilla","vanilla",V),
            ("DTV (fixed B)","fixed",FIX),("DTV","dtv",D)]):
        vals=data[key]
        mean=vals.mean(1)
        xx=x+(i-1)*.299
        ax.bar(xx,mean,width=.257,color=color,label=label,zorder=3)
        if gaussian:
            ax.errorbar(xx,mean,yerr=2.04523*vals.std(1,ddof=1)/np.sqrt(30),
                        ecolor="#252525",lw=.8,capsize=2,zorder=4,fmt="none")
        for j in range(2):
            ax.annotate(f"{mean[j]:.3f}",(xx[j],mean[j]),xytext=(0,6),
                        textcoords="offset points",ha="center",fontsize=13)
    ax.set_xticks(x,["Clean","20% noise" if gaussian else "20% reversal"])
    ax.set_ylabel("Clean loss decrease" if gaussian else "Return gain (pp)",fontsize=20)
    ax.legend(loc="upper left",fontsize=15,frameon=False,labelspacing=.12,
              handlelength=1.25,handletextpad=.4,borderaxespad=.3)
    ax.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,4,5,10]))


def focused_benefits(ax,data,gaussian):
    # Same DTV mask in the three interventions. Only the normalization differs.
    keys = ["vanilla", "matched", "fixed", "dtv"]
    vals = np.array([data[key][1] for key in keys])
    x = np.arange(len(keys))
    y = vals.mean(1)
    ax.bar(x, y, width=.71, color=[V, "#77639C", FIX, D], zorder=3)
    if gaussian:
        ax.errorbar(x,y,yerr=2.04523*vals.std(1,ddof=1)/np.sqrt(30),
                    ecolor="#252525",lw=1,capsize=3,zorder=4,fmt="none")
    for i,mean in enumerate(y):
        ax.annotate(f"{mean:.4f}", (i,mean), xytext=(0,7),
                    textcoords="offset points",ha="center",fontsize=14)
    ax.set_xticks(x,["Vanilla","DTV\nsame norm","DTV\nfixed $B$","DTV"], fontsize=14)
    ax.tick_params(axis="x",pad=5)
    ax.set_ylim(0,.2 if gaussian else .7)
    ax.set_ylabel("Clean loss decrease" if gaussian else "Return gain (pp)",fontsize=20)
    ax.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,4,5,10]))


def statistics(ax,data,gaussian,focused=False):
    # Each estimator has a stacked bias-variance bar whose height is its MSE.
    ax.set_ylim(0,.94 if gaussian else .263)
    x=[0,1] if focused else [0,.8,2,2.8]
    indices=[1] if focused else [0,1]
    for i,(rate,method) in enumerate([(q,m) for q in indices for m in ("vanilla","dtv")]):
        bias=data[method+"_bias2"][rate].mean()
        var=data[method+"_variance"][rate].mean()
        color=V if method=="vanilla" else D
        ax.bar(x[i],var,width=.61,color=color,zorder=2)
        ax.bar(x[i],bias,width=.61,bottom=var,color="white",hatch="////",edgecolor=color,lw=1,zorder=3)
        ax.annotate(f"{var:.3f}",(x[i],var*.5),ha="center",va="center",
                    fontsize=14,color="white" if method=="vanilla" else "#3D2007")
        ax.annotate(f"{var+bias:.3f}",(x[i],var+bias),xytext=(0,5),textcoords="offset points",
                    ha="center",fontsize=14)
    ax.set_xlim(-.55,1.55 if focused else 3.35)
    if focused:
        ax.set_xticks(x,["Vanilla", "DTV"])
    else:
        ax.set_xticks([.4,2.4],["Clean","20% noise" if gaussian else "20% reversal"])
    ax.set_ylabel("Gradient MSE",fontsize=20)
    ax.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,4,5,10]))
    methods=[] if focused else [Patch(facecolor=V,label="Vanilla"),Patch(facecolor=D,label="DTV")]
    ax.legend(handles=methods+[
                       Patch(facecolor=GREY,label="Variance"),
                       Patch(facecolor="white",edgecolor=GREY,hatch="////",label="Squared bias")],
              ncol=2,frameon=False,fontsize=14.6,loc="upper left",handlelength=1.1,
              columnspacing=.83,handletextpad=.35,labelspacing=.24,borderaxespad=.4)


def boundary(ax,gaussian):
    if gaussian:
        vals=st.read_curves(ga.OUT/"seed_metrics.csv","seed",range(30),["gain"])["gain"]
    else:
        vals=rank_only(50)["gain"]
    y=vals[:,:,1]-vals[:,:,0]
    mean=y.mean(0)
    x=100*st.RATES
    if gaussian:
        half=2.04523*y.std(0,ddof=1)/np.sqrt(30)
        ax.fill_between(x,mean-half,mean+half,alpha=.48,color=st.STYLES["DTV"][1],lw=0)
    ax.axhline(0,color=GREY,lw=1.15)
    ax.axvline(20,color=GREY,ls=":",lw=1)
    ax.plot(x,mean,lw=2,color=D)
    for idx in [0,8]:
        ax.plot(x[idx],mean[idx],"o",color=D,ms=8,clip_on=False)
        ax.annotate(f"{mean[idx]:+.3f}" if abs(mean[idx])>1e-8 else "0.000",
                    (x[idx],mean[idx]),xytext=(6,8),textcoords="offset points",fontsize=15)
    ax.set(xlim=(0,50),xticks=np.arange(0,51,10),ylim=(-.05,.09) if gaussian else (-.11,.025))
    ax.set_xlabel("Label noise (%)" if gaussian else "Rank reversal (%)",fontsize=20)
    ax.set_ylabel("Extra loss decrease" if gaussian else "Extra return (pp)",fontsize=20)
    ax.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,4,5,10]))


def main():
    files=[]
    for name in ("Gaussian","Rank_p50"):
        data=read_audit(name)
        gaussian=name=="Gaussian"
        def draw(ax,key):
            box=ax.get_position(original=True)
            ax.set_position([box.x0,.165,box.width,box.height])
            ax.tick_params(labelsize=17,pad=1)
            titles={"geometry":"(a) Update geometry","benefit":"(b) One-step gain",
                    "gain20":"(b) One-step gain", "stats20":"(c) Bias and variance",
                    "boundary":"(b) DTV vs. Vanilla","stats":"(c) Bias and variance"}
            ax.set_title(titles[key],fontsize=20,pad=6)
            ax.grid(False,axis="x")
            if key=="geometry": draw_geometry(ax,gaussian)
            if key=="benefit": benefits(ax,data,gaussian)
            if key=="gain20": focused_benefits(ax,data,gaussian)
            if key=="stats20": statistics(ax,data,gaussian,focused=True)
            if key=="stats": statistics(ax,data,gaussian)
            if key=="boundary": boundary(ax,gaussian)
        for suffix,keys in [("main",["geometry","benefit","stats"]),
                            ("focus20",["geometry","gain20","stats20"]),
                            ("short20",["geometry","gain20"]),
                            ("sweep",["geometry","boundary","stats"]),
                            ("short",["geometry","benefit"])]+[(k,[k]) for k in
                            ("geometry","benefit","boundary","stats","gain20","stats20")]:
            path=OUT/f"{name}_{suffix}.png"
            st._save(path,keys,draw,len(keys))
            files.append(path)
    with ZipFile(OUT/"DTV_Geometry_PNG.zip","w",compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file,file.name)


if __name__=="__main__":
    main()
