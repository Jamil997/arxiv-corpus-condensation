"""Run one experimental stage. Check every corpus, fit and evaluation receipt."""
from pathlib import Path
from itertools import zip_longest
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
ARMS = [f"{m}_{r}" for r in (10, 30) for m in ("random", "representative", "rewrite")]


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def run(*args):
    cmd = [sys.executable, "-u", *map(str, args)]
    print("Running", cmd, flush=True)
    subprocess.run(cmd, check=True)


def verify_corpora(source, corpora):
    receipt = load(corpora / "condensation_manifest.json")
    for name in ARMS:
        file = name + ".jsonl"
        if sha(corpora / file) != receipt["corpora"][file]:
            raise ValueError(f"Corpus digest mismatch for {file}")
    for budget in (10, 30):
        streams = [rows(corpora / (m + ".jsonl")) for m in ARMS if m.endswith(f"_{budget}")]
        for src, *records in zip_longest(rows(source), *streams):
            if src is None or None in records:
                raise ValueError("Missing or extra paper")
            counts = {len(r["token_ids"]) for r in records}
            if (len(counts) != 1 or any(r["paper_id"] != src["id"] for r in records)
                or any(r["achieved_tokens"] != len(r["token_ids"]) for r in records)
                or counts.pop() > (budget * src["n_tokens"])//100):
                raise ValueError(f"Unmatched token counts on paper {src['id']}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("timing","pilot","main"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cached-timing", action="store_true",
                        help="Run the timing fit on existing, verified corpora with final weights only")
    args = parser.parse_args()
    stage = args.stage
    if args.cached_timing and stage != "timing":
        parser.error("--cached-timing applies only to the timing stage")
    folder = args.work / stage
    folder.mkdir(exist_ok=True, parents=True)
    source = args.data / f"{stage}.jsonl"
    split = "test" if stage=="main" else "validation"
    eval_data = args.data / f"{split}.jsonl"
    data_manifest = load(args.data / "manifest.json")
    for key, path in ((stage, source), (split, eval_data)):
        expected = data_manifest["data"][key]["sha256"]
        if sha(path) != expected:
            raise ValueError(f"Frozen {key} data differ")
    if stage == "main" and not (args.work/"pilot"/"complete.json").is_file():
        raise ValueError("Run the six-condition validation pilot before main")
    seeds = [1,2,3] if stage=="main" else [1]
    updates = 384 if stage=="main" else 100
    settings = dict(stage=stage, seeds=seeds, updates=updates, tokens_per_update=8192,
                    source_sha256=sha(source), eval_sha256=sha(eval_data),
                    program_sha256={p.name:sha(p) for p in sorted(Path(".").glob("*.py"))},
                    student_revision=REV, margin=math.log(1.01), primary_confidence=0.975)
    freeze = folder/"settings.json"
    # Final weights are sufficient for these short fits. An interrupted fit repeats
    # from its seed. This avoids transient CPU memory spikes during optimizer saves.
    final_weights_only = args.cached_timing or stage in ("pilot", "main")
    if final_weights_only:
        settings["optimizer_checkpoint_interval"] = 0
    if freeze.exists() and settings!=load(freeze):
        raise ValueError("Settings differ from this stage. Use a separate work directory for changed runs.")
    save(freeze, settings)
    corpora = folder/"corpora"
    if not (corpora/"condensation_manifest.json").exists():
        if args.cached_timing:
            raise FileNotFoundError("Timing retry requires the existing six-corpus manifest")
        run("condense.py","--input",source,"--output-dir",corpora,"--cache-dir",args.work/"cache")
    stats = verify_corpora(source,corpora)
    arms = ["random_30"] if stage=="timing" else ARMS
    extra = ["--eval-limit",3] if stage=="timing" else []
    evaluated = []
    for name in ["base", *(f"{arm}/s{s}" for s in seeds for arm in arms)]:
        dest = folder/name
        checkpoint = []
        if name!="base":
            arm, seed = name.split("/")
            if not (dest/"training.json").exists():
                run("fit.py","train","--revision",REV,"--corpus",corpora/(arm+".jsonl"),
                    "--out",dest,"--seed",seed[1:],"--updates",updates,
                    *(["--save-every",0] if final_weights_only else []))
            tr = load(dest/"training.json")
            if tr["predicted_tokens"] != updates*8192 or tr["config"]["corpus_sha256"] != sha(corpora/(arm+".jsonl")):
                raise ValueError(f"Training exposure or source differs for {name}")
            checkpoint = ["--checkpoint",dest/"model"]
        metrics = dest/split
        if not (metrics/"eval.json").exists():
            run("fit.py","evaluate","--revision",REV,"--eval-data",eval_data,"--out",metrics,*checkpoint,*extra)
        m = load(metrics/"eval.json")
        if m["data_sha256"]!=settings["eval_sha256"] or not math.isfinite(m["nll"]):
            raise ValueError(f"Bad evaluation receipt for {name}")
        targets = [(p["paper_id"],p["n_tokens"],p["target_sha256"]) for p in rows(metrics/"eval_papers.jsonl")]
        if evaluated and targets != reference:
            raise ValueError("Evaluation targets differ from starting checkpoint")
        reference = targets
        evaluated.append({"arm":name,"nll":m["nll"],"papers":m["papers"],"n_tokens":m["n_tokens"]})
    if stage=="main":
        run("analysis.py","--stage-dir",folder)
    save(folder/"complete.json",dict(evaluation=evaluated,retention=stats["budgets"],
         job=os.environ.get("SLURM_JOB_ID"),finished_unix=time.time()))
    print(f"{stage} complete",flush=True)


if __name__ == "__main__":
    main()
