"""Summarize the frozen main comparison using whole-paper paired resampling."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np


METHODS = ("random", "representative", "rewrite")
BUDGETS = (10, 30)
SEEDS = (1, 2, 3)
MARGIN = math.log(1.01)


def read_fit(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            pid = row["paper_id"]
            if pid in rows:
                raise ValueError(f"Duplicate evaluation paper {pid} in {path}")
            n, s = row["n_tokens"], row["nll_sum"]
            if type(n) is not int or n < 0 or not math.isfinite(s) or s < 0:
                raise ValueError(f"Invalid per-paper count or loss in {path}")
            sect = list(row["sections"].values())
            if (any(type(v["n_tokens"]) is not int or v["n_tokens"] < 0
                    or not math.isfinite(v["nll_sum"]) or v["nll_sum"] < 0 for v in sect)
                    or sum(v["n_tokens"] for v in sect) != n
                    or not math.isclose(sum(v["nll_sum"] for v in sect), s, abs_tol=1e-7)):
                raise ValueError(f"Section sums disagree in {path}")
            rows[pid] = row
    return rows


def interval(values, level):
    q = (1-level)/2
    return np.quantile(values, [q, 1-q]).tolist()


def decide(lo, hi):
    if lo > MARGIN:
        return "rewrite advantage"
    if hi < -MARGIN:
        return "representative passage advantage"
    if -MARGIN <= lo <= hi <= MARGIN:
        return "practical tie"
    return "unresolved"


def summarize(table, draws, bootstrap_seed):
    """Rows map (method,budget,fit seed) -> keyed per-paper records."""
    base = table[("base",0,0)]
    ids = sorted(base)
    counts = np.array([base[p]["n_tokens"] for p in ids], dtype=np.int64)
    if not len(ids) or np.any(counts <= 0):
        raise ValueError("Each sampled test paper must have a scored target")
    keys = list(table)
    names = sorted(base[ids[0]]["sections"])
    num = []
    for key in keys:
        rows = table[key]
        if rows.keys() != base.keys():
            raise ValueError(f"Unpaired test IDs for {key}")
        for pid in ids:
            a, b = rows[pid], base[pid]
            if (a["target_sha256"] != b["target_sha256"] or a["n_tokens"] != b["n_tokens"]
                    or sorted(a["sections"]) != names
                    or any(a["sections"][c]["n_tokens"] != b["sections"][c]["n_tokens"] for c in names)):
                raise ValueError(f"Different targets or section counts for {pid}, {key}")
        num.append([rows[p]["nll_sum"] for p in ids])
    num = np.array(num)
    nll = num.sum(axis=1) / counts.sum()
    rng = np.random.default_rng(bootstrap_seed)
    replicates = np.empty((len(keys),draws))
    for start in range(0,draws,250):
        end = min(draws, start+250)
        # Multinomial multiplicities are equivalent to drawing len(ids) papers with replacement.
        weight = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), size=end-start)
        replicates[:,start:end] = (num @ weight.T) / (weight @ counts)
    seeded = [dict(method=m,budget=b,seed=s,nll=float(nll[i]),perplexity=math.exp(nll[i]))
              for i,(m,b,s) in enumerate(keys)]
    details, effects, sections = [], {}, []
    base_idx = keys.index(("base",0,0))
    by_budget = {}
    for b in BUDGETS:
        condition = {m:[keys.index((m,b,s)) for s in SEEDS] for m in METHODS}
        for m, idx in condition.items():
            h = nll[idx].mean()
            change = replicates[idx].mean(axis=0)-replicates[base_idx]
            details.append(dict(method=m,budget=b,mean_nll=float(h),perplexity=math.exp(h),
                                nll_ci95=interval(replicates[idx].mean(axis=0),.95),
                                change_from_base=float(h-nll[base_idx]),
                                change_from_base_ci95=interval(change,.95)))
        for label,first,second in [("representative_minus_rewrite","representative","rewrite"),
                                   ("random_minus_representative","random","representative")]:
            i, j = condition[first], condition[second]
            diff = nll[i]-nll[j]
            samples = (replicates[i]-replicates[j]).mean(axis=0)
            d = float(diff.mean())
            effect = dict(nats=d,perplexity_ratio=math.exp(d),
                          per_seed=diff.tolist(),ci95=interval(samples,.95))
            if first == "representative":
                effect["ci975"] = interval(samples,.975)
                effect["decision"] = decide(*effect["ci975"])
                by_budget[b] = (d,samples)
            effects[f"{label}_{b}"] = effect
    diff = by_budget[10][0]-by_budget[30][0]
    effects["interaction"] = dict(nats=diff,perplexity_ratio=math.exp(diff),
                                  ci95=interval(by_budget[10][1]-by_budget[30][1],.95))
    for m,b in [("base",0)] + [(m,b) for b in BUDGETS for m in METHODS]:
        group = [t for k,t in table.items() if k[:2]==(m,b)]
        for c in names:
            n = sum(base[p]["sections"][c]["n_tokens"] for p in ids)
            h = sum(rows[p]["sections"][c]["nll_sum"] for rows in group for p in ids)
            sections.append(dict(method=m,budget=b,section=c,papers=sum(
                base[p]["sections"][c]["n_tokens"]>0 for p in ids), n_tokens=n,
                mean_nll=h/(len(group)*n) if n else None))
    return dict(bootstrap_papers=len(ids),total_tokens=int(counts.sum()),
                targets_sha256=hashlib.sha256(json.dumps([base[p]["target_sha256"] for p in ids]).encode()).hexdigest(),
                iterations=draws,bootstrap_seed=bootstrap_seed,margin=MARGIN,
                seeds=list(SEEDS),fits=seeded,conditions=details,contrasts=effects,sections=sections)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, results, prep, compute):
    conditions, contrasts = results["conditions"], results["contrasts"]
    base = next(x for x in results["fits"] if x["method"]=="base")
    lines = ["# Selecting passages or rewriting arXiv papers", "",
             f"The {results['bootstrap_papers']} test papers contain {results['total_tokens']:,} scored tokens. "
             f"The pretrained GPT-2 checkpoint scored {base['nll']:.5f} nats per token "
             f"(perplexity {base['perplexity']:.3f}).","",
             "| Method | Target | Realized retention | Retained tokens | Targets per fit | Mean NLL | Exp(mean NLL) | NLL change from base |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conditions:
        b,m = c["budget"],c["method"]
        budget = prep["budgets"][str(b)]
        lines.append(f"| {m} | {b}% | {budget['realized_retention']:.2%} | {budget['achieved_tokens']:,} | "
                     f"{compute[(m,b,1)]['predicted_tokens']:,} | {c['mean_nll']:.5f} | "
                     f"{c['perplexity']:.3f} | {c['change_from_base']:+.5f} |")
    lines += ["", "Positive primary differences favor rewriting. Intervals resample whole papers and condition on the three fitted seeds.", "",
              "| Target | Selected − rewrite (nats) | Adjusted 97.5% interval | Perplexity ratio | Decision |",
              "|---|---:|---:|---:|---|"]
    for b in BUDGETS:
        e = contrasts[f"representative_minus_rewrite_{b}"]
        lo,hi = e["ci975"]
        lines.append(f"| {b}% | {e['nats']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | "
                     f"{e['perplexity_ratio']:.4f} | {e['decision']} |")
    e = contrasts["interaction"]
    lines += ["",f"The difference between the two primary effects (10% minus 30%) is {e['nats']:+.5f} nats per token "
              f"with a 95% interval of [{e['ci95'][0]:+.5f}, {e['ci95'][1]:+.5f}]. The practical margin "
              f"is ±{MARGIN:.5f} nats per token.", "",
              "Per-seed losses and fitting times are in `fits.csv`. Section estimates and their denominators "
              "are in `sections.csv`. The paired seed differences, random-passage comparisons and all intervals are in `analysis.json`."]
    (out/"report.md").write_text("\n".join(lines)+"\n")


def plot_effects(path, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2,2.75), layout="constrained")
    ax.axvspan(-MARGIN,MARGIN,color="#eddcb2",alpha=.6,label="Practical tie region")
    ax.axvline(0,color="#5f646c",lw=1)
    for y,b in enumerate(BUDGETS):
        eff = contrasts[f"representative_minus_rewrite_{b}"]
        lo,hi = eff["ci975"]
        ax.plot([lo,hi],[y,y],color="#275d75",lw=2)
        ax.scatter([eff["nats"]],[y],color="#264355",zorder=3)
    ax.set(yticks=[0,1],yticklabels=["10% retained","30% retained"],ylim=(1.5,-.5),
           xlabel="Representative passage NLL − rewrite NLL (nats/token)")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.28),frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-dir", required=True, type=Path)
    p.add_argument("--bootstrap-seed", type=int, default=8504)
    args = p.parse_args()
    root = args.stage_dir
    dirs = {("base",0,0):root/"base"}
    dirs.update({(m,b,s):root/f"{m}_{b}"/f"s{s}" for m in METHODS for b in BUDGETS for s in SEEDS})
    table = {k:read_fit(d/"test/eval_papers.jsonl") for k,d in dirs.items()}
    if len(table[("base",0,0)]) != 300:
        raise ValueError("Expected 300 frozen test papers for the main comparison")
    manifests = list(root.glob("*/condensation_manifest.json"))
    if len(manifests) != 1:
        raise ValueError("Expected one condensation_manifest.json inside the stage corpus directory")
    prep = json.loads(manifests[0].read_text())
    compute = {}
    for k, d in dirs.items():
        record = dict(evaluation_seconds=json.loads((d/"test/eval.json").read_text())["seconds"],
                      fitting_seconds=0, predicted_tokens=0)
        if k[0] != "base":
            if (d/"training.json").is_file():
                receipt = d/"training.json"
            else:
                receipt = d/"fit/training.json"
            t = json.loads(receipt.read_text())
            if t["config"]["seed"]!=k[2] or t["config"]["corpus_sha256"]!=prep["corpora"][f"{k[0]}_{k[1]}.jsonl"]:
                raise ValueError(f"Fit receipt does not match catalog for {k}")
            record.update(fitting_seconds=t["seconds"],predicted_tokens=t["predicted_tokens"])
        compute[k] = record
    if len({r["predicted_tokens"] for k,r in compute.items() if k[0]!="base"})!=1:
        raise ValueError("Training exposure differs across conditions")
    results = summarize(table,10_000,args.bootstrap_seed)
    for r in results["fits"]:
        r.update(compute[(r["method"],r["budget"],r["seed"])])
    results["condensation"] = prep["budgets"]
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        files = Path(tmp)
        write_csv(files/"fits.csv",results["fits"])
        write_csv(files/"sections.csv",results["sections"])
        write_report(files,results,prep,compute)
        plot_effects(files/"primary_contrasts.pdf",results["contrasts"])
        (files/"analysis.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
        for source in files.iterdir():
            source.replace(out/source.name)
    print(out/"report.md")


if __name__ == "__main__":
    main()
