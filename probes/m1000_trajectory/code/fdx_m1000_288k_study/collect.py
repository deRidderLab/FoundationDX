"""Collect source-backed probe scores and independently validate saved outputs."""
from __future__ import annotations

import time
from .common import *


def selected_metrics(step):
    folder=result_folder(step);out=[]
    for phase in ["p12","p3","p4"]:
        for r in read_json(folder/phase/"summary.json"):
            probe,metric=r["probe"],r["metric"];panel=None
            if probe==1 and metric=="excess_hits":panel="A" if r["collection"]=="Reactome" else "B"
            elif probe==2 and metric=="gap":panel="C" if r["representation"]=="full_tokens" else "D"
            elif probe==3 and metric=="median_r2":panel="E"
            elif probe==4:panel="F" if metric.endswith("energy") else "G"
            if panel:
                out.append(dict(r,panel=panel,model_id=MODEL,embedding_dim=128,step=step,epoch=step/720,
                                reused=step in OLD_STEPS,source=str(folder/phase/"summary.json")))
    if len(out)!=10:raise ValueError("Expected ten selected scores across the seven panels")
    return out


def between_metrics(step):
    """Expose the already-computed Probe 2 between-class statistic unchanged."""
    folder=result_folder(step)/"p12"
    summary=[r for r in read_json(folder/"summary.json") if r["probe"]==2 and r["metric"]=="between"]
    if {r["representation"] for r in summary}!={"full_tokens","pooled_pma"} or len(summary)!=2:
        raise ValueError("Expected both native Probe 2 between-class readouts")
    with np.load(folder/"coad.npz") as distances,np.load(folder/"bootstrap.npz") as bootstrap:
        labels=distances["labels"]
        for r in summary:
            matrix=distances[r["representation"]]
            pair_means=[matrix[np.ix_(labels==a,labels==b)].mean() for a in range(4) for b in range(a+1,4)]
            np.testing.assert_allclose(r["value"],np.mean(pair_means),rtol=1e-12,atol=1e-12)
            draws=bootstrap[f"p2_{r['representation']}_between"]
            np.testing.assert_allclose([r["lower"],r["upper"]],np.percentile(draws,[2.5,97.5]),rtol=1e-12,atol=1e-12)
    return [dict(r,panel="C" if r["representation"]=="full_tokens" else "D",model_id=MODEL,
                 embedding_dim=128,step=step,epoch=step/720,reused=step in OLD_STEPS,
                 source=str(folder/"summary.json")) for r in summary]


def check_saved_scores(step):
    folder=result_folder(step)
    with np.load(folder/"p3/scores.npz") as f,np.load(EXT/"pan_cancer_probe3/targets.npz") as target:
        test=np.asarray(read_json(EXT/"pan_cancer_probe3/splits.json")["test"])
        y=(target["raw_ssgsea"][test]-f["target_mean"])/np.where(f["target_std"]>1e-12,f["target_std"],1.)
        r2=1-np.square(y-f["prediction"]).sum(0)/np.square(y-y.mean(0)).sum(0)
        np.testing.assert_allclose(f["r2"],r2,rtol=1e-10,atol=1e-10)
        summary=read_json(folder/"p3/summary.json")
        np.testing.assert_allclose(summary[0]["value"],np.median(r2),rtol=1e-12,atol=1e-12)
    labels=np.array([r["cancer"] for r in read_json(EXT/"pan_cancer_probe4/patients.json")])
    with np.load(folder/"p4/energies.npz") as f:
        means=f["per_draw"].mean(0);np.testing.assert_array_equal(means,f["mean_energies"])
        macro=np.mean([means[labels==c].mean(0) for c in sorted(set(labels))],axis=0)
        expected=dict(zip(["self_energy","same_cancer_energy","other_cancer_energy"],macro))
        expected.update(patient_gap=macro[1]-macro[0],cancer_gap=macro[2]-macro[1])
        for r in read_json(folder/"p4/summary.json"):
            np.testing.assert_allclose(r["value"],expected[r["metric"]],rtol=1e-10,atol=1e-10)
    return True


def training_validation(signature):
    done=RUN/"done.json"
    if not done.exists():return dict(complete=False)
    d=read_json(done)
    if d["step"]!=288000 or d["signature"]!=signature:raise ValueError("Training completion differs")
    saved,receipt_value=load_checkpoint(RUN/"checkpoints/step_288000.pt",signature)
    expected=list(range(144720,288001,720))
    if [r["step"] for r in saved["axis_history"] if r["step"]>144000]!=expected:
        raise ValueError("Training is missing per-epoch validation measurements")
    from .train import minimum
    selected=minimum(saved["axis_history"])
    if selected!=saved["selection_state"]:raise ValueError("Final minimum selection differs")
    best=read_json(RUN/"best_checkpoint.json");checked(RUN/"best.pt",best["sha256"])
    if best["step"]!=selected["best_step"] or best["validation_loss"]!=selected["best_loss"]:
        raise ValueError("Best checkpoint differs from the observed validation minimum")
    checks={}
    for step in [144000,*FUTURE_STEPS]:
        path=RUN/"checkpoints"/f"step_{step:06d}.pt";r=read_json(path.with_suffix(".json"));checked(path,r["sha256"])
        checks[str(step)]=r["sha256"]
    return dict(complete=True,passed=True,final_step=288000,epochs=400,new_validation_points=200,
                best_step=best["step"],best_loss=best["validation_loss"],checkpoints=checks)


def run():
    p=verify_protocol(check_data=False);scores=[];between=[];inventory=[]
    for step in planned_steps():
        source=source_checkpoint(step);ready=probe_complete(step,verify=True)
        if ready:
            check_saved_scores(step);scores.extend(selected_metrics(step));between.extend(between_metrics(step))
        inventory.append(dict(model_id=MODEL,embedding_dim=128,step=step,epoch=step/720,
                              checkpoint="ready" if source else "pending",checkpoint_path=source["checkpoint"] if source else "",
                              checkpoint_sha256=source["checkpoint_sha256"] if source else "",
                              probes="complete_reused" if ready and step in OLD_STEPS else "complete" if ready else "pending",
                              selection="best_through_144k" if step==143280 else "final_selected_best" if (RUN/"done.json").exists() and step==read_json(RUN/"done.json")["best"]["step"] else "scheduled"))
    keys=[(r["step"],r["panel"],r["metric"]) for r in scores]
    if len(keys)!=len(set(keys)):raise ValueError("Duplicate probe scores")
    complete_144=all(probe_complete(s) for s in BASE_STEPS)
    complete_all=all(r["probes"].startswith("complete") for r in inventory)
    trained=training_validation(p["signature"])
    value=dict(schema="m1000_288k_four_probes_results_v1",signature=p["signature"],time=time.time(),
               probes=scores,probe2_between=between,inventory=inventory,base_steps=BASE_STEPS,planned_steps=planned_steps(),
               probes_144k_complete=complete_144,all_planned_probes_complete=complete_all,
               training=trained,complete=complete_all and trained["complete"])
    write_csv(ROOT/"exports/probe_metrics.csv",scores)
    write_csv(ROOT/"exports/probe2_between_metrics.csv",between)
    write_csv(ROOT/"exports/checkpoint_inventory.csv",inventory)
    atomic_json(ROOT/"exports/results.json",value)
    atomic_json(ROOT/"exports/validation.json",dict(signature=p["signature"],passed=True,
                independent_ssgsea_and_energy_checks=True,evaluated_checkpoints=sum(r["probes"].startswith("complete") for r in inventory),
                selected_metric_rows=len(scores),probe2_between_rows=len(between),
                between_distance_recomputed_from_six_class_pairs=True,between_intervals_recomputed_from_saved_bootstrap=True,
                probes_144k_complete=complete_144,training=trained,complete=value["complete"]))
    if complete_144:
        atomic_json(ROOT/"probes_144k.done.json",dict(signature=p["signature"],checkpoints=21,selected_scores=210,time=time.time()))
    print(dict(phase="collected",complete_144k=complete_144,metric_rows=len(scores),training_complete=trained["complete"]),flush=True)


if __name__=="__main__":run()
