"""Standalone figures for the width/update comparison and mutation tasks."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
from .common import *

COLORS={"M1000_64d":"#276CB6","M1000_128d":"#C67B21"}
INK="#18324D";GRAY="#66788C"
HEAD_STYLES={"pma_native":("-","o","PMA + logistic regression"),"bilinear_rank16":("--","s","Bilinear rank 16")}


def style(ax,title,ylabel):
    ax.set_title(title,loc="left",fontsize=10.5,fontweight="bold",color=INK,pad=9)
    ax.set_ylabel(ylabel,fontsize=9,color=INK);ax.set_xlim(-1500,73500)
    ax.set_xticks([0,18000,36000,54000,72000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x/1000:g}k" if x else "0"))
    ax.tick_params(colors=GRAY,labelsize=8);ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y",color="#DCE3EB",linewidth=.7);ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    for n in ["left","bottom"]:ax.spines[n].set_color("#A8B6C4")


def line(ax,rows,model,metric,linestyle="-",marker="o",label=None):
    lookup={int(r["step"]):r for r in rows if r["model_id"]==model and r["metric"]==metric}
    y=np.array([lookup[s]["value"] if s in lookup else np.nan for s in STEPS],float)
    ax.plot(STEPS,y,color=COLORS[model],ls=linestyle,marker=marker,ms=4,mfc="white",mew=1.2,lw=1.7,label=label)
    lo=np.array([lookup[s].get("lower") if s in lookup else np.nan for s in STEPS],float)
    hi=np.array([lookup[s].get("upper") if s in lookup else np.nan for s in STEPS],float)
    if np.isfinite(lo).any():ax.fill_between(STEPS,lo,hi,color=COLORS[model],alpha=.10,lw=0)


def save(fig,path):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();width,height=fig.canvas.get_width_height();outside=[]
    for obj in fig.findobj(matplotlib.text.Text):
        if not obj.get_visible() or not obj.get_text():continue
        bounds=obj.get_window_extent(renderer)
        if bounds.x0< -4 or bounds.x1>width+4 or bounds.y0< -4 or bounds.y1>height+4:outside.append(obj.get_text())
    if outside:raise ValueError(f"Figure text leaves canvas: {outside}")
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ["png","pdf"]:fig.savefig(path.with_suffix("."+ext),dpi=180,facecolor="white")


def probes(data):
    fig=plt.figure(figsize=(10.3,14.6));grid=fig.add_gridspec(5,2,left=.105,right=.98,bottom=.085,top=.885,hspace=.65,wspace=.34,
                                                           height_ratios=[1,1,1,1.15,1.05])
    axes={"A":fig.add_subplot(grid[0,0]),"B":fig.add_subplot(grid[0,1]),"C":fig.add_subplot(grid[1,0]),"D":fig.add_subplot(grid[1,1]),
          "E":fig.add_subplot(grid[2,:]),"F":fig.add_subplot(grid[3,:]),"G":fig.add_subplot(grid[4,:])}
    fig.text(.105,.969,"M1000: embedding width and longer training",fontsize=19,color=INK,fontweight="bold")
    fig.text(.105,.943,"1,000 context genes; eight 1,000-gene targets; shared encoder; one PMA slot; combined loss.",fontsize=9.3,color=GRAY)
    legend=[Line2D([0],[0],color=COLORS[m],marker="o",mfc="white",lw=1.8,label=f"{d}D") for m,d in MODELS.items()]
    fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.10,.934),frameon=False,ncol=2,fontsize=10)
    titles={"A":("A · Probe 1: Reactome neighbours","Excess matches\n(out of 20)"),"B":("B · Probe 1: KEGG neighbours","Excess matches\n(out of 20)"),
            "C":("C · Probe 2: COAD full tokens","Between − within CMS\ncosine distance"),"D":("D · Probe 2: COAD PMA pooled","Between − within CMS\ncosine distance"),
            "E":("E · Probe 3: Pan-cancer ssGSEA recovery","Median held-out test R²"),"F":("F · Probe 4: Pan-cancer prediction energy","Native energy\n(weighted MSE)"),
            "G":("G · Probe 4: Patient and cancer energy gaps","Energy difference")}
    for panel,ax in axes.items():
        title,ylabel=titles[panel];style(ax,title,ylabel);rows=[r for r in data["probes"] if r["panel"]==panel]
        if panel in "ABCDE":
            metric=rows[0]["metric"] if rows else ("excess_hits" if panel in "AB" else "median_r2" if panel=="E" else "gap")
            for model in MODELS:line(ax,rows,model,metric)
        else:
            series=[("self_energy","-","o","Same patient"),("same_cancer_energy","--","^","Other patient, same cancer"),("other_cancer_energy",":","s","Other cancer")] if panel=="F" else [
                    ("patient_gap","-","o","Patient gap: same cancer − self"),("cancer_gap","--","^","Cancer gap: other − same cancer")]
            for model,dim in MODELS.items():
                for metric,ls,marker,label in series:line(ax,rows,model,metric,ls,marker,f"{dim}D · {label}")
            neutral=[Line2D([0],[0],color=GRAY,ls=ls,marker=marker,mfc="white",lw=1.5,
                        label=label if panel=="F" else "Patient gap" if metric=="patient_gap" else "Cancer gap") for metric,ls,marker,label in series]
            ax.legend(handles=neutral,frameon=False,fontsize=8,ncol=len(series),loc="upper right",bbox_to_anchor=(1,1.15))
        ax.axhline(0,color=GRAY,lw=.7,ls=":",zorder=0)
        if panel in "FG":ax.set_xlabel("Pretraining optimizer updates",fontsize=9,color=INK)
    fig.text(.105,.032,"P1/P3/P4: 32 patients × 33 cancers. P2: all 370 CMS-labelled COAD patients. One training seed (0).",fontsize=8.2,color=GRAY)
    fig.text(.105,.017,"P1/P2 bands: pointwise 95% patient-bootstrap intervals. Missing results remain blank; PMA width is native to each model.",fontsize=8.2,color=GRAY)
    save(fig,ROOT/"figures/four_probes");plt.close(fig)


def mutation_lines(ax,rows,key):
    for model,dim in MODELS.items():
        for head,(ls,marker,name) in HEAD_STYLES.items():
            lookup={int(r["step"]):r for r in rows if r["model_id"]==model and r["head"]==head}
            values=[lookup[s][key] if s in lookup else np.nan for s in STEPS]
            ax.plot(STEPS,values,color=COLORS[model],ls=ls,marker=marker,mfc="white",mew=1.1,lw=1.5,ms=3.5,label=f"{dim}D · {name}")


def mutation(data):
    tasks=csv_rows(ROOT/"prepared/task_panel.csv");baseline=float(np.mean([float(t["prevalence"]) for t in tasks]))
    fig,axes=plt.subplots(1,2,figsize=(10.3,5.3));fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.67,wspace=.25)
    fig.text(.08,.94,"Mutation prediction over pretraining",fontsize=18,fontweight="bold",color=INK)
    fig.text(.08,.885,"20 fixed tasks; mean of five outer folds per task, then equal task weighting. Readouts shown separately.",fontsize=9,color=GRAY)
    for ax,key,title,ylabel,chance in zip(axes,["auc","aupr"],["AUROC","Average precision"],["Mean test AUROC","Mean test average precision"],[.5,baseline]):
        style(ax,title,ylabel);mutation_lines(ax,data["mutation_macro"],key);ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1])
        ax.axhline(chance,ls=":",color=GRAY,lw=.9);ax.set_xlabel("Pretraining optimizer updates",fontsize=9,color=INK)
        if not data["mutation_macro"]:ax.text(.5,.62,"Awaiting all 20 tasks",transform=ax.transAxes,ha="center",color=GRAY,fontsize=10)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,fontsize=8,ncol=2,bbox_to_anchor=(.08,.84),loc="upper left")
    fig.text(.08,.10,"Dotted references: AUROC 0.5; AP mean task prevalence. No cross-model training-seed uncertainty is available.",fontsize=8.4,color=GRAY)
    fig.text(.08,.055,"An overall point appears only after all 20 tasks × 5 folds are complete for that model, checkpoint and readout.",fontsize=8.4,color=GRAY)
    save(fig,ROOT/"figures/mutation_overall");plt.close(fig)
    if not data["mutation_tasks"]:return
    folder=ROOT/"figures/mutation_tasks";folder.mkdir(exist_ok=True)
    for t in tasks:
        rows=[r for r in data["mutation_tasks"] if r["task_id"]==t["task_id"]]
        fig,axes=plt.subplots(1,2,figsize=(10.3,4.8));fig.subplots_adjust(left=.08,right=.98,bottom=.21,top=.69,wspace=.25)
        fig.text(.08,.94,f"{t['cancer']} · {t['target']} mutation prediction",fontsize=17,fontweight="bold",color=INK)
        for ax,key,reference in zip(axes,["auc","aupr"],[.5,float(t["prevalence"])]):
            style(ax,"AUROC" if key=="auc" else "Average precision","Five-fold mean test score");mutation_lines(ax,rows,key)
            ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1]);ax.axhline(reference,ls=":",color=GRAY,lw=.8)
            ax.set_xlabel("Pretraining optimizer updates",fontsize=9,color=INK)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(.08,.86),loc="upper left")
        fig.text(.08,.07,f"N = {t['n_total']}; positive = {t['n_pos']}; prevalence = {float(t['prevalence']):.1%}. Same outer folds at every checkpoint.",fontsize=9,color=GRAY)
        save(fig,folder/t["task_id"]);plt.close(fig)
    with PdfPages(ROOT/"figures/mutation_all_tasks.pdf") as pdf:
        for key,label in [("auc","AUROC"),("aupr","Average precision")]:
            fig,axes=plt.subplots(5,4,figsize=(13,14.5));fig.subplots_adjust(left=.06,right=.98,bottom=.055,top=.885,hspace=.7,wspace=.38)
            fig.text(.06,.967,f"All 20 mutation tasks · {label}",fontsize=19,fontweight="bold",color=INK)
            for ax,t in zip(axes.flat,tasks):
                style(ax,f"{t['cancer']} · {t['target']}",label);mutation_lines(ax,[r for r in data["mutation_tasks"] if r["task_id"]==t["task_id"]],key)
                ax.set_ylim(0,1);ax.set_yticks([0,.5,1]);ax.axhline(.5 if key=="auc" else float(t["prevalence"]),ls=":",color=GRAY,lw=.7)
            handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,fontsize=9,frameon=False,bbox_to_anchor=(.06,.951),loc="upper left")
            fig.text(.06,.02,"Pretraining updates: 0–72k. Every point is the mean of all five fixed outer folds. Missing values are blank.",fontsize=10,color=GRAY)
            save(fig,ROOT/"figures"/f"mutation_all_tasks_{key}");pdf.savefig(fig);plt.close(fig)


def run():
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"savefig.pad_inches":.04})
    data=read_json(ROOT/"exports/results.json");probes(data);mutation(data)
    files={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"figures").rglob("*")) if p.is_file() and p.name!="index.json"}
    atomic_json(ROOT/"figures/index.json",dict(results_sha256=sha256(ROOT/"exports/results.json"),plot_code_sha256=sha256(Path(__file__)),files=files,
                                             text_within_canvas=True,mutation_complete_points=len(data["mutation_macro"])))
    print(dict(figures=len(files),mutation_macro_points=len(data["mutation_macro"])),flush=True)


if __name__=="__main__":run()
