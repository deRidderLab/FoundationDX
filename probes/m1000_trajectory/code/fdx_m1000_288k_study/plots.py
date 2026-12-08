"""Seven-panel probe figures and logarithmic loss monitoring for the full run."""
from __future__ import annotations

import shutil
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from .common import *
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"exports/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,NullFormatter,FixedLocator
from fdx_m1000_72k_study.plots import save as save_figure

INK="#18324D";GRAY="#66788C";BLUE="#276CB6";ORANGE="#C67B21";GREEN="#34866d"
TITLES={"A":("A · Probe 1: Reactome neighbours","Excess matches\n(out of 20)"),
        "B":("B · Probe 1: KEGG neighbours","Excess matches\n(out of 20)"),
        "C":("C · Probe 2: COAD full gene tokens","Between − within CMS\ncosine distance"),
        "D":("D · Probe 2: COAD native 128D PMA","Between − within CMS\ncosine distance"),
        "E":("E · Probe 3: Pan-cancer ssGSEA recovery","Median held-out test R²"),
        "F":("F · Probe 4: Pan-cancer matching energy","Native energy\n(weighted MSE)"),
        "G":("G · Probe 4: Patient and cancer energy gaps","Energy difference")}


def panel_series(panel,probe2_metric="gap"):
    if panel in "AB":return [("excess_hits",BLUE,"-","o","Pathway-neighbour enrichment")]
    if panel in "CD":return [(probe2_metric,BLUE,"-","o","Between-CMS distance" if probe2_metric=="between" else "CMS separation")]
    if panel=="E":return [("median_r2",BLUE,"-","o","Pan-cancer recovery")]
    if panel=="F":return [("self_energy",BLUE,"-","o","Same patient"),
                           ("same_cancer_energy",GREEN,"--","^","Other patient, same cancer"),
                           ("other_cancer_energy",ORANGE,":","s","Other cancer")]
    return [("patient_gap",BLUE,"-","o","Patient gap: same cancer − self"),
            ("cancer_gap",ORANGE,"--","^","Cancer gap: other − same cancer")]


def probe_figure(data,limit,probe2_metric="gap"):
    if probe2_metric not in {"gap","between"}:raise ValueError("Unknown Probe 2 plot metric")
    rows=data["probes"]
    if probe2_metric=="between":
        between=data.get("probe2_between")
        if between is None:
            from .collect import between_metrics
            between=[r for s in sorted({r["step"] for r in rows}) for r in between_metrics(s)]
        rows=[r for r in rows if r["panel"] not in "CD"]+between
    steps=[s for s in data["planned_steps"] if s<=limit]
    fig=plt.figure(figsize=(11.5,15.5))
    grid=fig.add_gridspec(5,2,left=.105,right=.98,bottom=.085,top=.865 if probe2_metric=="between" else .885,hspace=.66,wspace=.33,
                         height_ratios=[1,1,1,1.15,1.05])
    axes={"A":fig.add_subplot(grid[0,0]),"B":fig.add_subplot(grid[0,1]),"C":fig.add_subplot(grid[1,0]),
          "D":fig.add_subplot(grid[1,1]),"E":fig.add_subplot(grid[2,:]),"F":fig.add_subplot(grid[3,:]),"G":fig.add_subplot(grid[4,:])}
    ready=sorted({r["step"] for r in rows if r["step"]<=limit})
    fig.text(.105,.97,f"M1000 128D: four probes through {limit:,} updates",fontsize=19,color=INK,fontweight="bold")
    fig.text(.105,.947,"1,000 context genes; eight 1,000-gene targets; shared encoder; one PMA slot; combined loss.",fontsize=9.4,color=GRAY)
    updated=datetime.fromtimestamp(data["time"],ZoneInfo("Europe/Amsterdam")).strftime("%d %b %H:%M %Z")
    latest=max(ready) if ready else 0
    status=f"Evaluated: {len(ready)} / {len(steps)}. Latest tested: {latest:,}. Updated {updated}."
    fig.text(.105,.927,status,fontsize=9.2,color=GRAY)
    if probe2_metric=="between":
        fig.text(.105,.909,"Probe 2: mean between-CMS distance; six class pairs weighted equally.",fontsize=9,color=GRAY)
    starred={143280}
    if data["training"].get("complete"):starred.add(data["training"]["best_step"])
    for panel,ax in axes.items():
        title,ylabel=TITLES[panel]
        if panel in "CD" and probe2_metric=="between":ylabel="Mean between-CMS\ncosine distance"
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold",color=INK,pad=12)
        ax.set_ylabel(ylabel,fontsize=9,color=INK)
        for metric,color,ls,marker,label in panel_series(panel,probe2_metric):
            lookup={r["step"]:r for r in rows if r["panel"]==panel and r["metric"]==metric}
            values=np.array([lookup[s]["value"] if s in lookup else np.nan for s in steps],float)
            lo=np.array([lookup[s].get("lower") if s in lookup else np.nan for s in steps],float)
            hi=np.array([lookup[s].get("upper") if s in lookup else np.nan for s in steps],float)
            ax.plot(steps,values,color=color,ls=ls,marker=marker,mfc="white",ms=3.3,lw=1.5,label=label)
            if np.isfinite(lo).any():
                ax.fill_between(steps,lo,hi,color=color,alpha=.13,lw=0)
                valid=np.isfinite(lo)&np.isfinite(hi)
                ax.vlines(np.asarray(steps)[valid],lo[valid],hi[valid],color=color,alpha=.45,lw=.7,zorder=2)
            marked=[s for s in starred if s in lookup and s<=limit]
            if marked:ax.scatter(marked,[lookup[s]["value"] for s in marked],marker="*",s=85,color="#d49a28",edgecolors=INK,linewidths=.4,zorder=5)
        ax.set_xlim(-limit*.012,limit*1.015)
        ax.set_xticks([limit*i/4 for i in range(5)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:g}k" if x else "0"))
        ax.tick_params(colors=GRAY,labelsize=8)
        ax.grid(axis="y",color="#DCE3EB",linewidth=.7);ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        for name in ["left","bottom"]:ax.spines[name].set_color("#A8B6C4")
        ax.axhline(0,color=GRAY,lw=.65,ls=":",zorder=0)
        for boundary in [72000,144000]:
            if boundary<limit:ax.axvline(boundary,color=GRAY,lw=.6,ls=":",alpha=.55,zorder=0)
        if panel=="E":
            low,high=ax.get_ylim();ax.set_ylim(min(low,0),max(high,1))
        if panel in "FG":
            ax.legend(frameon=False,fontsize=8,ncol=len(panel_series(panel,probe2_metric)),loc="upper right",bbox_to_anchor=(1,1.16))
            ax.set_xlabel("Pretraining optimizer updates",fontsize=9,color=INK)
    fig.text(.105,.049,"P1/P3/P4: 32 patients × 33 cancers. P2: all 370 CMS-labelled COAD patients. Training seed 0; native 128D features.",fontsize=8.5,color=GRAY)
    fig.text(.105,.033,"P1/P2 bands and bars: pointwise 95% patient-bootstrap intervals. Stars mark included validation-selected checkpoints.",fontsize=8.5,color=GRAY)
    fig.text(.105,.017,"Missing measurements remain blank. Reactome and KEGG remain separate. Raw matching energies depend on representation scale.",fontsize=8.5,color=GRAY)
    name=f"four_probes_probe2_between_0_to_{limit}" if probe2_metric=="between" else f"four_probes_0_to_{limit}"
    save_figure(fig,ROOT/"figures"/name);plt.close(fig)
    for ext in ["png","pdf"]:shutil.copyfile(ROOT/"figures"/f"{name}.{ext}",REPORT/f"{name}.{ext}")


def loss_figure():
    path=RUN/"validation.json"
    if path.exists():history=read_json(path)["history"]
    else:history=torch.load(PARENT,map_location="cpu",weights_only=False)["axis_history"]
    x=[r["step"] for r in history];best=min(history,key=lambda r:r["validation"]["loss"])
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.9));fig.subplots_adjust(left=.075,right=.98,top=.70,bottom=.20,wspace=.27)
    fig.suptitle("M1000 128D: validation loss, 0–288,000 updates",x=.075,y=.98,ha="left",fontsize=17,fontweight="bold",color=INK)
    fig.text(.075,.90,f"Logarithmic loss axes; measurements through step {x[-1]:,} ({x[-1]/720:g} epochs).",fontsize=10,color=INK)
    axes[0].plot(x,[r["validation"]["loss"] for r in history],color=BLUE,marker="o",ms=2.3,lw=1.5,label="Combined loss")
    axes[0].scatter([best["step"]],[best["validation"]["loss"]],color=ORANGE,marker="*",s=100,zorder=5,label=f"Best: {best['step']:,}")
    axes[0].set_ylabel("Validation loss (log scale)")
    for key,weight,color,ls,label in [("auxiliary",1,GREEN,"-","Reconstruction"),("alignment",.95,"#7b54a4","--","0.95 × alignment"),("sigreg",.05,"#b54f4c",":","0.05 × SIGReg")]:
        axes[1].plot(x,[weight*r["validation"][key] for r in history],color=color,ls=ls,marker="o",ms=2,lw=1.5,label=label)
    axes[1].set_ylabel("Contribution to loss (log scale)")
    for i,(ax,title) in enumerate(zip(axes,["Combined validation loss","Weighted loss components"])):
        ax.set_yscale("log")
        low,high=ax.get_ylim()
        candidates=[.1,.2,.3,.4,.5,.6,.8,1.,1.5,2.,3.] if i==0 else [10.**k for k in range(-7,4)]
        ax.yaxis.set_major_locator(FixedLocator([v for v in candidates if low<=v<=high]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"));ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(-3600,291600);ax.set_xticks([0,72000,144000,216000,288000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v/1000:g}k" if v else "0"))
        ax.set_xlabel("Pretraining optimizer updates");ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
        if x[-1]<288000:ax.axvspan(x[-1],288000,color="#e5eaf0",alpha=.6,zorder=0)
        for boundary in [72000,144000]:ax.axvline(boundary,color=GRAY,ls="--",lw=.7,alpha=.7)
        top=ax.secondary_xaxis("top",functions=(lambda s:s/720,lambda e:e*720));top.set_xticks([0,100,200,300,400]);top.set_xlabel("Epochs",labelpad=7)
        fig.text(ax.get_position().x0,.825,title,fontweight="bold",fontsize=13,color=INK)
        ax.legend(frameon=False,fontsize=8,loc="upper right" if i==0 else "lower right")
    fig.text(.075,.09,"Full validation cohort: 2,563 profiles; fixed seed and views. Regular checkpoints plus minimum-loss selection; no patience counter.",fontsize=9,color=INK)
    fig.text(.075,.045,"One epoch = 720 updates. Shading marks steps without validation measurements. The training target is 400 epochs.",fontsize=9,color=INK)
    name="validation_0_to_288000_log";save_figure(fig,ROOT/"figures"/name);plt.close(fig)
    for ext in ["png","pdf"]:shutil.copyfile(ROOT/"figures"/f"{name}.{ext}",REPORT/f"{name}.{ext}")
    if (RUN/"validation.csv").exists():shutil.copyfile(RUN/"validation.csv",REPORT/"validation_loss.csv")


def report(data):
    current=read_json(RUN/"progress.json") if (RUN/"progress.json").exists() else dict(step=144000,phase="preflight")
    pause_path=ROOT/"jobs/probe_training_pause.json"
    if pause_path.exists() and not read_json(pause_path).get("resumed_at"):
        current=dict(current,phase="temporarily paused for historical probe backfill; automatic resume scheduled")
    done_count=sum(r["probes"].startswith("complete") for r in data["inventory"] if r["step"]<=144000)
    text=("# M1000 128D: four probes and training to 288,000 updates\n\n"
          f"Training: **{current['phase']}**, latest recorded update **{current['step']:,} / 288,000**. "
          f"The 0–144k probe figure has **{done_count} / 21** evaluated checkpoints.\n\n"
          "Figures refresh after each newly completed probe checkpoint and at least every ten minutes.\n\n"
          "Training resumes the final 144k checkpoint with its optimizer, random generators and sample/view order. "
          "AdamW learning rate remains 0.0001, batch size 32, with unchanged architecture and frozen ARCHS4 normalization. "
          "The target is 400 total epochs. Validation runs every 720 updates; regular checkpoints are every 7,200 updates. "
          "The lowest combined validation loss selects the separate best checkpoint. There is no patience counter.\n\n"
          "Probe 1 measures within-patient pathway-neighbour enrichment, separately for Reactome and KEGG. "
          "Probe 2 measures COAD CMS separation from full contextual tokens and the native 128D PMA slot. "
          "Probe 3 predicts expression-derived ssGSEA targets and reports median held-out pathway R². "
          "Probe 4 compares same-patient, same-cancer and other-cancer matching energies, plus their gaps.\n\n"
          "P1/P3/P4 retain 32 unique patients per each of 33 cancers. P2 retains all 370 labelled COAD patients. "
          "The first expression row is retained for each patient. Cohorts, pathways, gene order, masks, splits and bootstrap draws are unchanged. "
          "See [the full methods](four_probe_methods.md).\n\n"
          "## Four probes through 144k\n\n![Four probes through 144k](four_probes_0_to_144000.png)\n\n"
          "This comparison reuses ten completed checkpoints through 72k, adds the ten regular checkpoints through 144k, "
          "and includes the 143,280-step validation minimum.\n\n"
          "## Four probes through 288k\n\n![Four probes through 288k](four_probes_0_to_288000.png)\n\n"
          "Twenty regular future checkpoints are evaluated as they become available; the final selected minimum is added if it falls between them. "
          "Missing results remain blank. P1/P2 intervals describe patient sampling; they do not measure variation between training seeds.\n\n"
          "## Live variant: Probe 2 between-CMS distance\n\n"
          "This second version shows only the mean between-CMS cosine distance in both Probe 2 panels, "
          "with the six class-pair means weighted equally. It uses the same full-token and native PMA features and saved bootstrap draws.\n\n"
          "[0–288k figure](four_probes_probe2_between_0_to_288000.png) · "
          "[PDF](four_probes_probe2_between_0_to_288000.pdf) · "
          "[0–144k figure](four_probes_probe2_between_0_to_144000.png) · "
          "[Between-CMS metric table](probe2_between_metrics.csv)\n\n"
          "## Validation loss\n\n![Validation loss](validation_0_to_288000_log.png)\n\n"
          "Lower validation loss selects a pretraining checkpoint. Recovery and energy differences describe the frozen representations; "
          "they do not establish improved clinical prediction.\n\n"
          "[Probe metric table](probe_metrics.csv) · [Checkpoint coverage](checkpoint_inventory.csv)\n")
    if (REPORT/"weight_movement.md").exists():
        text+="\n[Weight movement from epoch 0: saved-checkpoint snapshot](weight_movement.md)\n"
    tmp=REPORT/f".README.{os.getpid()}.tmp";tmp.write_text(text);os.replace(tmp,REPORT/"README.md")


def run():
    REPORT.mkdir(parents=True,exist_ok=True);(ROOT/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"savefig.pad_inches":.04})
    data=read_json(ROOT/"exports/results.json")
    probe_figure(data,144000);probe_figure(data,288000)
    probe_figure(data,144000,"between");probe_figure(data,288000,"between")
    loss_figure();report(data)
    for name in ["probe_metrics.csv","probe2_between_metrics.csv","checkpoint_inventory.csv","validation.json"]:
        shutil.copyfile(ROOT/"exports"/name,REPORT/name)
    shutil.copyfile(ROOT/"docs/four_probes.md",REPORT/"four_probe_methods.md")
    files={p.name:sha256(p) for p in (ROOT/"figures").glob("*") if p.suffix in {".png",".pdf"}}
    atomic_json(ROOT/"figures/index.json",dict(signature=data["signature"],results_sha256=sha256(ROOT/"exports/results.json"),
                plot_code_sha256=sha256(Path(__file__)),files=files,time=time.time()))
    print(dict(phase="plots_refreshed",complete_144k=data["probes_144k_complete"],report=str(REPORT)),flush=True)


if __name__=="__main__":run()
