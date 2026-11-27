"""Build compute tables locally from the extracted bundles and the verified timing log."""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path

METHODS = ("random","representative","rewrite")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20),b""):
            h.update(chunk)
    return h.hexdigest()


def valid_seconds(value):
    if value < 0 or not math.isfinite(value):
        raise ValueError(f"Invalid elapsed seconds: {value}")
    return value


def prep_rows(stage, budgets):
    output=[]
    for method, timer in zip(METHODS, ("random_seconds","representative_seconds","seconds_share")):
        for b in (10,30):
            m=budgets[str(b)]
            output.append(dict(stage=stage,method=method,budget=b,source_tokens=m["source_tokens"],
                               retained_tokens=m["achieved_tokens"],recorded_preparation_seconds=valid_seconds(m[timer]),
                               writer_input_tokens=m["input_tokens"] if method=="rewrite" else "",
                               writer_output_tokens=m["output_tokens"] if method=="rewrite" else ""))
    return output


def extract_bundle(path, stage):
    catalog=load(path/"bundle.json")
    if catalog["stage"] != stage:
        raise ValueError(f"{path} is not the {stage} bundle")
    def read(rel):
        f=path/rel
        if digest(f) != catalog["sha256"][rel]:
            raise ValueError(f"Receipt checksum mismatch: {rel}")
        return load(f)
    src=read("data/manifest.json")["data"][stage]
    settings=read(stage+"/settings.json")
    prep=read(stage+"/corpora/condensation_manifest.json")
    complete=read(stage+"/complete.json")
    seeds=settings["seeds"]
    split="test" if stage=="main" else "validation"
    fit_rows=[]
    names=["base"]+[f"{m}_{b}/s{s}" for m in METHODS for b in (10,30) for s in seeds]
    if {i["arm"] for i in complete["evaluation"]} != set(names):
        raise ValueError(f"Incomplete {stage} fits")
    for name in names:
        ev=read(f"{stage}/{name}/{split}/eval.json")
        common=dict(stage=stage,arm=name)
        if name!="base":
            tr=read(f"{stage}/{name}/training.json")
            if tr["predicted_tokens"]!=settings["updates"]*settings["tokens_per_update"]:
                raise ValueError(f"Fit exposure mismatch: {name}")
            fit_rows.append(dict(**common,operation="student training",seconds=valid_seconds(tr["seconds"]),
                                 tokens=tr["predicted_tokens"],gpu=tr["hardware"],job=tr["slurm_job_id"],
                                 time_scope="completed fit, including final model save"))
        fit_rows.append(dict(**common,operation="evaluation",seconds=valid_seconds(ev["seconds"]),
                             tokens=ev["n_tokens"],gpu=ev["hardware"],job=ev["slurm_job_id"],
                             time_scope=split+" scoring loop"))
    for m in prep["budgets"].values():
        if m["source_tokens"]!=src["tokens"]:
            raise ValueError(f"Wrong source tokens in {stage} corpus receipt")
    summary=dict(stage=stage,source_papers=src["papers"],source_tokens=src["tokens"],
                 final_construction_invocation_seconds=valid_seconds(prep["construction_elapsed_seconds"]),
                 final_invocation_hardware=prep["config"]["hardware"],completing_job=complete["job"])
    return prep_rows(stage, prep["budgets"]),fit_rows,summary,src["ids"],prep["config"]


def extract_timing(receipt):
    meta=load(receipt)
    log=receipt.parent/Path(meta["remote_log"]).name
    if digest(log)!=meta["log_sha256"]:
        raise ValueError("Timing log and receipt SHA256 disagree")
    before,marker,tail=log.read_text().rpartition("\ntiming complete\n")
    if not marker:
        raise ValueError("No timing completion receipt")
    complete=json.loads(tail)
    if str(complete["job"])!=str(meta["job_id"]) or complete["evaluation"]!=meta["evaluation"]:
        raise ValueError("Timing result differs from receipt")
    events=[json.loads(l) for l in before.splitlines() if l.startswith("{")]
    hardware=next(l.split(",")[0] for l in before.splitlines() if l.startswith("NVIDIA "))
    events_train=[r for r in events if r.get("predicted_tokens")==meta["predicted_tokens"]]
    if len(events_train)!=1 or events_train[0]["elapsed_seconds"]!=meta["seconds_to_step_100"]:
        raise ValueError("Timing fit duration differs from receipt")
    scores={r["arm"]:r for r in complete["evaluation"]}
    rows=[dict(stage="timing",arm="random_30/s1",operation="student training",seconds=meta["seconds_to_step_100"],
               tokens=meta["predicted_tokens"],gpu=hardware,job=meta["job_id"],time_scope="through step 100; excludes final model save")]
    for name,score in scores.items():
        ev=next((r for r in events if (r.get("n_tokens"),r.get("nll"))==(score["n_tokens"],score["nll"])),{})
        rows.append(dict(stage="timing",arm=name,operation="evaluation",seconds=ev.get("seconds",""),
                         tokens=score["n_tokens"],gpu=hardware if name!="base" else "",
                         job=meta["job_id"] if name!="base" else "",time_scope="validation scoring loop" if ev else "prior cached evaluation; duration unavailable"))
    data=complete["retention"]
    summary=dict(stage="timing",source_papers=20,source_tokens=data["10"]["source_tokens"],
                 final_construction_invocation_seconds="",final_invocation_hardware="",completing_job=meta["job_id"])
    return prep_rows("timing",data),rows,summary


def read_allocations(path):
    rows=[]
    seen=set()
    with path.open() as stream:
        header=stream.readline()
        stream.seek(0)
        for r in csv.DictReader(stream, delimiter="|" if "|" in header else "\t"):
            job=r["JobIDRaw"].strip()
            if "." in job:  # Job steps share their parent allocation.
                continue
            if job in seen or not job.isdigit() or not r["JobName"].strip().startswith("ml8504"):
                raise ValueError(f"Expected distinct, experiment-only allocation rows; check {job}")
            seen.add(job)
            tres=dict(token.split("=",1) for token in r["AllocTRES"].split(",") if "=" in token)
            typed=sum(int(v) for k,v in tres.items() if k.startswith("gres/gpu:"))
            n=int(tres.get("gres/gpu",typed))
            if n and typed and n!=typed:
                raise ValueError("Inconsistent generic and typed GPU counts")
            duration=int(r["ElapsedRaw"])
            state=r["State"].strip()
            if duration and not r["AllocTRES"].strip():
                raise ValueError(f"Missing resource accounting for nonempty interval {job}")
            rows.append(dict(job=job,name=r["JobName"],state=state,elapsed_seconds=duration,
                             gpus=n,node=r["NodeList"],allocated_gpu_hours=duration*n/3600))
    if not rows:
        raise ValueError("No experiment allocations found")
    return rows


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    prep,ops,stages=[],[],[]
    src_ids,configs={},{}
    if args.timing_receipt:
        a,b,c=extract_timing(args.timing_receipt)
        prep+=a; ops+=b; stages.append(c)
    for stage in ("pilot","main"):
        bundle=getattr(args,stage)
        if bundle:
            a,b,c,src_ids[stage],configs[stage]=extract_bundle(bundle,stage)
            prep+=a; ops+=b; stages.append(c)
    if not stages:
        raise ValueError("Provide a timing receipt or completed stage bundle")
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"preparation.csv",prep)
    write_csv(out/"student_compute.csv",ops)
    write_csv(out/"construction_invocations.csv",stages)
    conditions=[]
    for row in prep:
        arm=f"{row['method']}_{row['budget']}/"
        matched=[r for r in ops if r["stage"]==row["stage"] and r["arm"].startswith(arm)]
        trains=[r for r in matched if r["operation"]=="student training"]
        evals=[r for r in matched if r["operation"]=="evaluation"]
        conditions.append(dict(**row,completed_fits=len(trains),
            predicted_tokens=sum(r["tokens"] for r in trains),
            total_fit_seconds=sum(r["seconds"] for r in trains) if trains else "",
            evaluation_passes=len(evals),scored_tokens=sum(r["tokens"] for r in evals),
            measured_eval_seconds=sum(r["seconds"] for r in evals) if evals and all(r["seconds"]!="" for r in evals) else ""))
    write_csv(out/"conditions_compute.csv",conditions)
    fmt=lambda v: f"{v:,.2f}" if v!="" else "unrecorded"
    lines=["# Compute used for arXiv corpus condensation","","Durations below are measured seconds. The source and retained counts use GPT-2 tokens. Writer inputs and outputs use Qwen tokens and include retries.", "",
           "| Stage | Retained budget | Source tokens | Retained per method | Random selection (s) | Representative selection (s) | Qwen generation (s) | Writer input / output tokens |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in stages:
        st=s["stage"]
        for b in (10,30):
            group={r["method"]:r for r in prep if (r["stage"],r["budget"])==(st,b)}
            w=group["rewrite"]
            secs=" | ".join(fmt(group[m]["recorded_preparation_seconds"]) for m in METHODS)
            lines.append(f"| {st} | {b}% | {w['source_tokens']:,} | {w['retained_tokens']:,} | {secs} | {w['writer_input_tokens']:,} / {w['writer_output_tokens']:,} |")
    lines+=["","Random selection includes construction of the shared passage candidates. Representative selection covers embedding, clustering and extraction after those candidates exist. Qwen generation sums synchronized batch wall time divided across requests in each batch. These are operation timers on a GPU node. They exclude some preprocessing and cannot measure GPU utilization or energy.",
            "", "All six corpora are built once and reused across student seeds. Timing papers form a prefix of the pilot papers, which form a prefix of the main papers. Each stage's cost above includes its nested papers' cached construction measurements. Adding the stage rows would count work repeatedly. The final construction invocation measures only that process's elapsed time, can reuse cached outputs of previous allocations, and overlaps with whatever operation timers it recorded.",
            "", "| Stage | Final construction invocation (s) | Training fits | Predicted tokens | Training (s) | Scoring passes | Scored tokens over passes | Evaluation (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in stages:
        st=s["stage"]
        tr=[r for r in ops if r["stage"]==st and r["operation"]=="student training"]
        ev=[r for r in ops if r["stage"]==st and r["operation"]=="evaluation"]
        times=[r["seconds"] for r in ev if r["seconds"]!=""]
        eval_time=fmt(sum(times)) if times else "unrecorded"
        if len(times)<len(ev):
            eval_time+=f" ({len(times)}/{len(ev)} measured)"
        lines.append(f"| {st} | {fmt(s['final_construction_invocation_seconds'])} | {len(tr)} | {sum(r['tokens'] for r in tr):,} | {fmt(sum(r['seconds'] for r in tr))} | {len(ev)} | {sum(r['tokens'] for r in ev):,} | {eval_time} |")
    gpu_names=sorted({r["gpu"] for r in ops if r["gpu"]})
    lines.extend(["", "Student fit and scoring receipts list " + ", ".join(gpu_names) + ". "
                  "The `conditions_compute.csv` table groups student training and scoring costs by method, retention budget, and stage; the base checkpoint appears separately in `student_compute.csv`."])
    lines+=["","Pilot and main student fits count separately because they train on different corpora. Generation is shared across seeds. Student timers cover the completed operation, exclude model-loading overhead and may omit lost work on interrupted allocations. The timing-stage training log stops its clock at the last optimizer update. Full fit receipts include the final model save. Per-fit hardware, job IDs, evaluation partitions and timing scope are in `student_compute.csv`."]
    if "main" in src_ids and "pilot" in src_ids:
        if src_ids["pilot"]!=src_ids["main"][:len(src_ids["pilot"])]:
            raise ValueError("Source IDs do not verify the nested pilot/main comparison")
        def signature(cfg): return {k:v for k,v in cfg.items() if k!="hardware"}
        same_config=signature(configs["pilot"])==signature(configs["main"])
        if same_config:
            delta=[]
            for m,b in product(METHODS,(10,30)):
                pair={r["stage"]:r for r in prep if r["method"]==m and r["budget"]==b}
                a,z=pair["pilot"],pair["main"]
                delta.append(dict(method=m,budget=b,added_source_tokens=z["source_tokens"]-a["source_tokens"],
                                  added_retained_tokens=z["retained_tokens"]-a["retained_tokens"],
                                  difference_recorded_seconds=z["recorded_preparation_seconds"]-a["recorded_preparation_seconds"]))
            write_csv(out/"main_minus_pilot_preparation.csv",delta)
            lines.extend(["","The paper order and preparation configuration match across pilot and main. "
                          "The cumulative timer differences in `main_minus_pilot_preparation.csv` estimate the added recorded work for the larger corpus when shared cache entries are reused. They exclude recomputation lost before cache writes and are distinct from Slurm allocation time."])
    allocations=read_allocations(args.sacct) if args.sacct else []
    if allocations:
        write_csv(out/"allocations.csv",allocations)
        lines+=["",f"The supplied Slurm allocation records cover {len(allocations)} jobs and sum to {sum(r['allocated_gpu_hours'] for r in allocations):.3f} allocated GPU-hours. Rows include their state at collection time. Job steps were excluded to avoid double counting."]
    else:
        lines+=["","Charged credits and allocated GPU-hours are unavailable from these operation receipts. The recorded durations exclude queueing and can omit idle time, restarts, and setup."]
    (out/"compute.md").write_text("\n".join(lines)+"\n")
    print(out/"compute.md")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for st in ("pilot","main"):
        p.add_argument("--"+st,type=Path,help="Root with bundle.json and the extracted stage directory")
    p.add_argument("--timing-receipt",type=Path,help="jebel-19312.json alongside its downloaded log")
    p.add_argument("--sacct",type=Path,help="Experiment-only output from sacct -X -P -o JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,NodeList")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
