"""Produce a pilot validation report and freeze the proposed main settings before test scoring."""
import argparse
from collections import Counter
import math
from pathlib import Path
import statistics
import sys

from stages import ARMS, load, rows, save, sha

MIN_BUDGET_FRACTION = 0.85
MAIN_SETTINGS = dict(seeds=[1,2,3], updates=384, predicted_tokens_per_update=8192,
                     lr=5e-5, context=512, eval_stride=256, schedule="constant",
                     margin=math.log(1.01), primary_confidence=.975,
                     bootstrap_replicates=10000)


def inspect(work, data):
    folder = work/"pilot"
    complete = load(folder/"complete.json")
    data_meta = load(data/"manifest.json")["data"]
    frozen = load(folder/"settings.json")
    issues, fits = [], []
    base = load(folder/"base"/"validation"/"eval.json")
    def check(requirement, message):
        if not requirement:
            issues.append(message)
    n_papers = data_meta["validation"]["papers"]
    n_targets = data_meta["validation"]["tokens"] - n_papers  # every paper has >= 10 tokens
    base_nll = base["nll"]
    check(math.isfinite(base_nll) and base["papers"] == n_papers and base["n_tokens"] == n_targets,
          "Starting-checkpoint validation counts or mean loss disagree with the frozen sample")
    check(base["data_sha256"] == data_meta["validation"]["sha256"] == frozen["eval_sha256"],
          "Validation split digest disagreement")
    check(set(r["arm"] for r in complete["evaluation"]) == {"base", *[f"{arm}/s1" for arm in ARMS]},
          "The pilot completion receipt is missing a condition")
    ret = complete["retention"]
    for pct in (10,30):
        state = ret[str(pct)]
        ratio = state["realized_retention"]
        check(MIN_BUDGET_FRACTION * pct/100 <= ratio <= pct/100,
              f"Inspect the {pct}% outputs: realized retention was {ratio:.3%}")
    section_totals = Counter()
    section_papers = Counter()
    for row in rows(folder/"base"/"validation"/"eval_papers.jsonl"):
        for section, result in row["sections"].items():
            section_totals[section] += result["n_tokens"]
            section_papers[section] += int(result["n_tokens"] > 0)
    check(sum(section_totals.values()) == n_targets, "Section scoring totals disagree with overall targets")
    for arm in ARMS:
        checkpoint = folder/arm/"s1"
        tr = load(checkpoint/"training.json")
        cfg = tr["config"]
        ev = load(checkpoint/"validation"/"eval.json")
        curve = list(rows(checkpoint/"train.jsonl"))
        steps = [r["step"] for r in curve]
        exposure = frozen["updates"]*frozen["tokens_per_update"]
        check(steps == list(range(1, frozen["updates"]+1))
              and all(math.isfinite(r["nll"]) and math.isfinite(r["grad_norm"]) for r in curve),
              f"{arm} has a missing update or nonfinite loss/gradient")
        check(tr["predicted_tokens"] == exposure and cfg["seed"] == 1 and
              (curve and curve[-1]["predicted_tokens"] == exposure),
              f"{arm} used unexpected fitting exposure or seed")
        check(cfg["context"] == MAIN_SETTINGS["context"] and cfg["lr"] == MAIN_SETTINGS["lr"]
              and cfg["schedule"] == MAIN_SETTINGS["schedule"], f"{arm} used different optimizer settings")
        check(ev["targets_sha256"] == base["targets_sha256"] and ev["data_sha256"] == base["data_sha256"]
              and ev["papers"] == n_papers and ev["n_tokens"] == n_targets and math.isfinite(ev["nll"]),
              f"{arm} has different validation targets, context, or nonfinite validation loss")
        if curve:
            first = statistics.mean(r["nll"] for r in curve[:10])
            last = statistics.mean(r["nll"] for r in curve[-10:])
        else:
            first = last = None
        fits.append(dict(arm=arm, nll=ev["nll"], perplexity=ev["perplexity"],
                         change_from_base=ev["nll"]-base_nll, train_first_10=first,train_last_10=last,
                         train_seconds=tr["seconds"], eval_seconds=ev["seconds"],
                         predicted_tokens=tr["predicted_tokens"], completed_passes=tr["completed_passes"]))
    by_arm = {r["arm"]:r["nll"] for r in fits}
    contrasts = {pct:by_arm[f"representative_{pct}"]-by_arm[f"rewrite_{pct}"] for pct in (10,30)}
    return dict(passed=not issues,review=issues, conditions=fits, base_validation_nll=base_nll,
                validation_papers=n_papers, validation_targets=n_targets, retention=ret,
                section_targets=dict(section_totals),section_papers=dict(section_papers),
                pilot_seed=1, minimum_fraction_of_requested_budget=MIN_BUDGET_FRACTION,
                selected_minus_rewrite=contrasts,
                budget_interaction=contrasts[10]-contrasts[30],
                frozen_validation_targets=base["targets_sha256"], finished_job=complete["job"])


def markdown(r):
    status = "Passed" if r["passed"] else "Review required"
    lines = ["# arXiv corpus compression pilot", "",
             f"{status}. Six conditions used training seed 1. The starting GPT-2 checkpoint scored "
             f"{r['base_validation_nll']:.5f} nats per token on {r['validation_targets']:,} targets from "
             f"{r['validation_papers']} validation papers.", "",
             "| Corpus | Validation NLL | Perplexity | Δ NLL from base | Training NLL, first 10 | Last 10 |",
             "|---|---:|---:|---:|---:|---:|"]
    def display(value):
        return "unavailable" if value is None else f"{value:.5f}"
    for f in r["conditions"]:
        lines.append(f"| {f['arm']} | {f['nll']:.5f} | {f['perplexity']:.3f} | {f['change_from_base']:+.5f} "
                     f"| {display(f['train_first_10'])} | {display(f['train_last_10'])} |")
    lines += ["","Representative minus rewritten validation NLL was "
              + " and ".join(f"{d:+.5f} at {pct}%" for pct,d in r["selected_minus_rewrite"].items())
              + f". The difference between these contrasts was {r['budget_interaction']:+.5f}.", ""]
    for pct,b in r["retention"].items():
        lines.append(f"The {pct}% budget retained {b['achieved_tokens']:,} of {b['source_tokens']:,} tokens "
                     f"({b['realized_retention']:.2%}) in each arm. {b['retried']} papers needed length correction.")
    lines += ["", "The predeclared operational review trigger is a shortfall greater than 15% of requested tokens. "
              "The validation checks cover matched paper IDs and token counts, matched student exposure, finite "
              "training curves, identical evaluation targets and the validation section totals.", "",
              "| Section | Contributing papers | Validation targets |","|---|---:|---:|"]
    for name,n in sorted(r["section_targets"].items()):
        lines.append(f"| {name} | {r['section_papers'][name]} | {n:,} |")
    if r["review"]:
        lines += ["","Review these observations before scaling.",""] + ["- "+i for i in r["review"]]
    else:
        lines += ["","The main comparison uses the proposed 384-update exposure, with three paired seeds "
                  "and 8,192 predicted tokens per update. The pilot ranking did not determine the exposure."]
    return "\n".join(lines)+"\n"


def freeze(work,data,report):
    folder = work/"pilot"
    return dict(**MAIN_SETTINGS,
                pilot_report_sha256=sha(folder/"validation_report.json"),
                passed=report["passed"], pilot_settings_sha256=sha(folder/"settings.json"),
                pilot_complete_sha256=sha(folder/"complete.json"),
                data_manifest_sha256=sha(data/"manifest.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--check-frozen", action="store_true")
    args = parser.parse_args()
    folder = args.work/"pilot"
    protocol = folder/"main_protocol.json"
    path = folder/"validation_report.json"
    if args.check_frozen:
        report = load(path)
        if not report["passed"] or load(protocol) != freeze(args.work,args.data,report):
            sys.exit("Frozen pilot validation report, data or main settings disagree")
        return
    result = inspect(args.work,args.data)
    save(path,result)
    temp = folder/"validation_report.md.tmp"
    temp.write_text(markdown(result))
    temp.replace(folder/"validation_report.md")
    if result["passed"]:
        save(protocol, freeze(args.work,args.data,result))
    else:
        sys.exit("Pilot review required. Inspect validation_report.md and retain the cached corpora.")
    print("Pilot passed validation. Main settings frozen.",flush=True)


if __name__ == "__main__":
    main()
