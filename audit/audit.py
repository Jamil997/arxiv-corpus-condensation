"""Prepare and aggregate a single-reader content audit of the six frozen corpora.

Run with the local data-venv Python, which has tokenizers installed. The export
writes separate source documents, the exact decoded training texts, and an empty
judgment sheet. Every nonempty judgment is entered by a reader.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re

ARMS = ("random", "representative", "rewrite")
BUDGETS = (10, 30)
EXAMPLES = ("0706.0629", "1612.04039")
ORIGINAL_FACTS = "d54e2305e63d363503345a2e4fcd4a015dcbf9c58cd556569cddfb393111c17a"
TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def dumps(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def evidence(path):
    if hash_file(path) != ORIGINAL_FACTS:
        raise ValueError("Source annotator's original fact sheet changed")
    facts = json.loads(path.read_text())
    keyed = {}
    for fact in facts["facts"]:
        keyed.setdefault(fact["paper_id"], {})[fact["kind"]] = fact
    return keyed, facts["source_manifest_sha256"]


def claim_units(text, pid, budget):
    """Random inspection order, chosen independently of claim content and outcome."""
    units = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Za-z@*\[(])|\n+", text) if s.strip()]
    order = sorted(range(len(units)), key=lambda i: hashlib.sha256(f"8504|claim|{pid}|{budget}|{i}".encode()).digest())
    return [{"index": i, "text": units[i]} for i in order]


def load_sources(data, keys, phase):
    stage = "main" if phase == "main" else "pilot"
    sources = {p["id"]: p for p in read_lines(data / (stage+".jsonl")) if p["id"] in keys}
    if phase == "main" and set(sources) != keys:
        raise ValueError("Incomplete main source sample")
    return sources


def check_fact_spans(sources, facts):
    for pid, source in sources.items():
        for fact in facts.get(pid, {}).values():
            text = source["sections"][fact["section"]]["text"]
            if (source["body_sha256"] != fact["body_sha256"] or
                text[fact["start"]:fact["end"]] != fact["source_span"]):
                raise ValueError(f"Source span mismatch for {pid}")


def export(args):
    from tokenizers import Tokenizer
    facts, manifest_sha = evidence(args.facts)
    if hash_file(args.data/"manifest.json") != manifest_sha or hash_file(args.tokenizer) != TOKENIZER_SHA:
        raise ValueError("Source manifest or tokenizer differs from frozen evidence")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    sources = load_sources(args.data, set(facts) | set(EXAMPLES), args.phase)
    check_fact_spans(sources, facts)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    documents = {p: {"sections": s["sections"], "body_sha256": s["body_sha256"],
                     "n_tokens": s["n_tokens"], "facts": facts.get(p, {})} for p, s in sources.items()}
    conditions, hashes = {}, {}
    for method, budget in itertools.product(ARMS, BUDGETS):
        name = f"{method}_{budget}"
        path = args.corpora / (name + ".jsonl")
        records = {}
        for row in read_lines(path):
            pid = row["paper_id"]
            if pid not in sources:
                continue
            ids = row["token_ids"]
            source_n = sources[pid]["n_tokens"]
            if (pid in records or row["method"] != method or row["source_tokens"] != source_n or
                row["target_tokens"] != source_n * budget // 100 or len(ids) != row["achieved_tokens"] or
                len(ids) > row["target_tokens"] or hashlib.sha256(
                    json.dumps(ids,separators=(",",":")).encode()).hexdigest() != row["token_sha256"]):
                raise ValueError(f"Corrupt or duplicate {name} on {pid}")
            text = tokenizer.decode(ids, skip_special_tokens=False)
            records[pid] = {"paper_id": pid,"condition": name,"source_tokens": source_n,
                            "text_tokens": len(ids),"text": text}
            if method == "rewrite":
                records[pid]["claim_inspection_order"] = claim_units(text, pid, budget)
        if set(records) != set(sources):
            raise ValueError(f"Incomplete sample in {name}")
        conditions[name] = records
        hashes[name] = hash_file(path)
    for b in BUDGETS:
        for pid in sources:
            if len({conditions[f"{m}_{b}"][pid]["text_tokens"] for m in ARMS}) != 1:
                raise ValueError(f"Conditions use different budgets for {pid}")
    sample = sorted(set(sources) & set(facts))
    records, judgments = [], []
    for pid in sample:
        for name, rows in conditions.items():
            record = rows[pid]
            records.append(record)
            slots = {k:{"status":"","condensed_quote":"","reason":""}
                     for k,f in facts[pid].items() if f["fact"]}
            judgment = {"paper_id": pid, "condition": name, "facts": slots}
            if name.startswith("rewrite_"):
                judgment["sampled_claim"] = {"unit_index":None,"claim_quote":"","interpretation":"",
                                  "verdict":"","source_quote":"","reason":""}
            judgments.append(judgment)
    sig = {"phase":args.phase,"source_fact_sha256":ORIGINAL_FACTS,"source_manifest":manifest_sha,
           "inputs":hashes,"included_papers":sample,"example_ids":EXAMPLES}
    stamp = out/"packet.json"
    if stamp.exists() and json.loads(stamp.read_text()) != json.loads(dumps(sig)):
        raise ValueError("Use a separate output directory for a different packet")
    stamp.write_text(dumps(sig)+"\n")
    (out/"sources.json").write_text(dumps(documents) + "\n")
    (out/"texts.jsonl").write_text("".join(dumps(r)+"\n" for r in records))
    sheet = out/"judgments.jsonl"
    if not sheet.exists():
        sheet.write_text("".join(dumps(j)+"\n" for j in judgments))
    lines = ["# Source paper and six condensed versions", ""]
    for pid in EXAMPLES:
        s = sources[pid]
        lines.extend([f"## {pid}", "", f"The cleaned body has {s['n_tokens']:,} GPT-2 tokens.", ""])
        for section in s["sections"]:
            lines.extend([f"### {section['heading'] or 'Untitled section'}", "", section["text"], ""])
        for name, rows in conditions.items():
            v = rows[pid]
            lines.extend([f"### {name} ({v['text_tokens']:,} tokens)", "", v["text"], ""])
    (out/"before_after.md").write_text("\n".join(lines))
    print(f"Wrote {len(records)} condition texts for {len(sample)} audit papers and two examples at {out}")


def summarize(args):
    facts, _ = evidence(args.facts)
    root = args.out
    inputs = json.loads((root/"packet.json").read_text())
    sources = json.loads((root/"sources.json").read_text())
    texts = {(r["paper_id"],r["condition"]):r for r in read_lines(root/"texts.jsonl")}
    seen, counts, claim_stats, outcomes = set(), Counter(), Counter(), []
    for row in read_lines(root/"judgments.jsonl"):
        pid, name = key = row["paper_id"], row["condition"]
        if key in seen or key not in texts:
            raise ValueError(f"Invalid pair {key}")
        seen.add(key)
        text = texts[key]["text"]
        expected = {kind for kind,f in facts[pid].items() if f["fact"]}
        if set(row["facts"]) != expected:
            raise ValueError(f"Incomplete fact list for {key}")
        for kind, item in row["facts"].items():
            status, quote = item["status"], item["condensed_quote"]
            if status not in {"preserved","omitted","contradicted"} or not item["reason"].strip():
                raise ValueError(f"Requires fact adjudication: {key} {kind}")
            if (status in {"preserved","contradicted"} and not quote) or (quote and quote not in text):
                raise ValueError(f"Missing or inaccurate condensed evidence for {key} {kind}")
            counts[name,kind,status]+=1
            outcomes.append(dict(paper_id=pid,condition=name,kind=kind,fact=facts[pid][kind]["fact"],**item))
        if name.startswith("rewrite_"):
            c=row["sampled_claim"]
            verdict=c["verdict"]
            if verdict not in {"supported","contradicted","unsupported","no_checkable_claim"} or not c["reason"].strip():
                raise ValueError(f"Requires rewrite-claim adjudication: {key}")
            if verdict != "no_checkable_claim":
                unit=next((u for u in texts[key]["claim_inspection_order"] if u["index"]==c["unit_index"]),None)
                if unit is None or not c["claim_quote"] or c["claim_quote"] not in unit["text"] or not c["interpretation"].strip():
                    raise ValueError(f"Missing/invalid sampled claim in {key}")
            src=c["source_quote"]
            if verdict in {"supported","contradicted"} and not src:
                raise ValueError(f"Missing source evidence for {key}")
            if src and not any(src in s["text"] for s in sources[pid]["sections"]):
                raise ValueError(f"Source evidence is not a verbatim span for {key}")
            claim_stats[name,verdict]+=1
    if seen != set(texts):
        raise ValueError("Judgments missing for one or more paper/condition pairs")
    lines=["# Content audit", "",f"One source-first reader audited {len(inputs['included_papers'])} {inputs['phase']} papers. "
           "A fact received credit when the condensed text retained its meaning, units and qualifications. "
           "A missing numerical estimate in the original contributes no fact to the denominator.", "",
           "| Condition | Fact type | Preserved / eligible | Omitted | Contradicted | Retention |",
           "|---|---|---:|---:|---:|---:|"]
    for name in sorted(inputs["inputs"]):
        for kind in ("method","quantity","all"):
            include = [kind] if kind!="all" else ["method","quantity"]
            p,o,c=(sum(counts[name,k,st] for k in include) for st in ("preserved","omitted","contradicted"))
            n=p+o+c
            ratio=f"{p/n:.1%}" if n else "—"
            lines.append(f"| {name} | {kind} | {p}/{n} | {o} | {c} | {ratio} |")
    lines.extend(["","| Rewrite | Supported | Contradicted | Unsupported | No checkable claim |",
                  "|---|---:|---:|---:|---:|"])
    for b in BUDGETS:
        name=f"rewrite_{b}"
        lines.append("| "+ " | ".join([name]+[str(claim_stats[name,v]) for v in
                           ("supported","contradicted","unsupported","no_checkable_claim")])+" |")
    indexed = {(x["paper_id"],x["condition"],x["kind"]):x for x in outcomes}
    lines.extend(["","## Paired examples","",
                  "For each budget, examples follow the frozen random order of audit papers. "
                  "The first fact with a different status between representative passages and rewrites is shown. "
                  "If every status agrees, the first eligible fact is shown instead."])
    for b in BUDGETS:
        pairs = []
        for pid in facts:
            for kind in ("method","quantity"):
                selected = indexed.get((pid,f"representative_{b}",kind))
                rewritten = indexed.get((pid,f"rewrite_{b}",kind))
                if selected and rewritten:
                    pairs.append((selected,rewritten))
        a,z = next(((a,z) for a,z in pairs if a["status"] != z["status"]), pairs[0])
        lines.extend(["",f"### {b}% · {a['paper_id']}","",a["fact"],""])
        for label,x in (("Representative passages",a),("Rewrite",z)):
            lines.append(f"{label} ({x['status']}). {x['reason']}")
            if x["condensed_quote"]:
                lines.extend(["","> " + x["condensed_quote"].replace("\n","\n> ")])
            lines.append("")
    (root/"facts_adjudicated.jsonl").write_text("".join(dumps(r)+"\n" for r in outcomes))
    (root/"content_audit.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    e=sub.add_parser("export")
    e.add_argument("--data",type=Path,required=True)
    e.add_argument("--tokenizer",type=Path,required=True)
    e.add_argument("--corpora",type=Path,required=True)
    e.add_argument("--phase",choices=("main","pilot"),required=True)
    s=sub.add_parser("summarize")
    for p in (e,s):
        p.add_argument("--out",type=Path,required=True)
        p.add_argument("--facts",type=Path,default=Path(__file__).with_name("source_facts.json"))
    args=parser.parse_args()
    (export if args.action=="export" else summarize)(args)
