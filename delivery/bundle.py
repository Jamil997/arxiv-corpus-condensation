"""Export the verified scores and audit inputs for a completed Jebel stage."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def copy_rows(source, destination, key, ids):
    seen = set()
    with source.open("rb") as src, destination.open("wb") as dst:
        for line in src:
            paper_id = json.loads(line)[key]
            if paper_id in ids:
                if paper_id in seen:
                    raise ValueError(f"Duplicate {paper_id} in {source}")
                seen.add(paper_id)
                dst.write(line)
    if seen != ids:
        raise ValueError(f"Missing papers in {source}: {sorted(ids - seen)}")


def bundle(work, data, stage):
    folder = work / stage
    complete = json.loads((folder / "complete.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    paper_ids = set(manifest["data"][stage]["ids"])
    audit_ids = set(json.loads((data / "audit_ids.json").read_text()))
    # Shortest and longest of the timing papers, chosen before seeing their rewrites.
    examples = {"0706.0629", "1612.04039"}
    wanted = (audit_ids & paper_ids) | examples
    if len(audit_ids) != 20 or not wanted <= paper_ids or (stage == "main" and not audit_ids <= wanted):
        raise ValueError("Audit sample or timing examples disagree with the frozen splits")
    split = "validation" if stage == "pilot" else "test"
    arms = [f"{method}_{budget}" for budget in (10, 30)
            for method in ("random", "representative", "rewrite")]
    seeds = [1] if stage == "pilot" else [1, 2, 3]
    fits = ["base"] + [f"{arm}/s{seed}" for seed in seeds for arm in arms]
    if {row["arm"] for row in complete["evaluation"]} != set(fits):
        raise ValueError(f"Incomplete {stage} model comparison")

    destination = work / "delivery"
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"arxiv-{stage}-results.tar.gz"
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        tmp = Path(temporary)
        files = {}
        for filename in ("manifest.json", "audit_ids.json", "headings.json"):
            files[f"data/{filename}"] = data / filename
        for filename in ("complete.json", "settings.json", "corpora/condensation_manifest.json"):
            files[f"{stage}/{filename}"] = folder / filename
        for fit in fits:
            paths = [f"{split}/eval.json", f"{split}/eval_papers.jsonl"]
            if fit != "base":
                paths.extend(["training.json", "train.jsonl"])
            for filename in paths:
                files[f"{stage}/{fit}/{filename}"] = folder / fit / filename
        if stage == "main":
            for filename in ("analysis.json", "report.md", "fits.csv", "sections.csv", "primary_contrasts.pdf"):
                files[f"main/analysis/{filename}"] = folder / "analysis" / filename
        else:
            for filename in ("validation_report.json", "validation_report.md", "main_protocol.json"):
                files[f"pilot/{filename}"] = folder / filename
        for arm in arms:
            name = f"{arm}.jsonl"
            copy_rows(folder / "corpora" / name, tmp / name, "paper_id", wanted)
            files[f"audit_corpora/{name}"] = tmp / name
        copy_rows(data / f"{stage}.jsonl", tmp / "originals.jsonl", "id", wanted)
        files["audit_corpora/originals.jsonl"] = tmp / "originals.jsonl"
        metadata = dict(stage=stage, completing_job=complete["job"],
                        included_audit_ids=sorted(audit_ids & paper_ids), example_ids=sorted(examples),
                        sha256={name: digest(path) for name, path in sorted(files.items())})
        catalog = tmp / "bundle.json"
        catalog.write_text(json.dumps(metadata, indent=2) + "\n")
        files["bundle.json"] = catalog
        with tarfile.open(tmp / output.name, "w:gz") as archive:
            for name, path in sorted(files.items()):
                archive.add(path, arcname=name, recursive=False)
        os.replace(tmp / output.name, output)
    print(f"{stage} results archive {output}: {digest(output)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--stage", choices=["pilot", "main"], required=True)
    args = parser.parse_args()
    bundle(args.work, args.data, args.stage)
