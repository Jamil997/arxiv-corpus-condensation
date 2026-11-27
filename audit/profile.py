"""Describe the frozen corpus and training-derived section coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fit import category


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    manifest=json.loads((args.data/"manifest.json").read_text())
    rows=["# Profile of the frozen arXiv corpus", "",
          "Lengths use the pinned GPT-2 tokenizer after body cleaning. Timing and pilot papers are nested prefixes of the main sample in the seeded random order. Quantiles use the nearest-rank convention.", "",
          "| Sample | Papers | GPT-2 tokens | Minimum | 25th percentile | Median | 75th percentile | Maximum |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("timing","pilot","main","validation","test"):
        r=manifest["data"][split]
        q=r["token_length_quantiles_nearest_rank"]
        vals=[r["papers"],r["tokens"]]+[q[t] for t in ("0","0.25","0.5","0.75","1")]
        rows.append("| "+split+" | "+" | ".join(f"{v:,}" for v in vals)+" |")
    total=Counter()
    count=Counter()
    titles=Counter()
    flagged_docs=0
    for r in map(json.loads,(args.data/"main.jsonl").open()):
        seen=set()
        inline_reference=False
        start=0
        for end,section in zip(r["section_ends"],r["sections"]):
            name=category(section["heading"])
            seen.add(name)
            titles[name]+=1
            total[name]+=end-start
            start=end
            if re.search(r"\*+\s*references\s*\*+",section["text"],re.I):
                inline_reference=True
        count.update(seen)
        flagged_docs+=inline_reference
    rows+=["", "The training section labels below use the same heading rules as the language-model evaluation. Token counts include each paper's first token. Evaluation excludes that first token because it has no preceding context. A single paper can contribute to several rows.", "",
           "| Section group | Main papers | Source sections | Source tokens | Share of tokens |",
           "|---|---:|---:|---:|---:|"]
    for name in ("introduction","methods","results","combined/ambiguous","other"):
        rows.append(f"| {name} | {count[name]:,} | {titles[name]:,} | {total[name]:,} | {total[name]/sum(total.values()):.1%} |")
    rows+=["", "The official files contained "+", ".join(f"{manifest['population'][s]['rows']:,} {s if s!='main' else 'train'} rows" for s in ('main','validation','test'))+".",
           "", "Normalization retained in-text citations and equation placeholders. A body-hash and paper-ID check found no overlap among the three selected official splits. The main selection skipped three empty bodies. The cleaning rule removed sections explicitly named as bibliographies or references (41 train, five validation, and 15 test).",
           "",f"References can also occur inside another section. A strict search for literal asterisk-delimited reference headings found markers in {flagged_docs} main {'paper' if flagged_docs == 1 else 'papers'}. For example, paper 1406.6836 appends references to its conclusion. This marker count does not measure all residual bibliographic text. The reported losses cover whatever remains in the frozen body.",
           "", "Equation placeholders can remove numerical evidence. In source-audit paper 0812.4175 the text retains the unit labels for its fit values but omits the numbers. That paper contributes a method detail to the audit. Its numeric slot is excluded from the retention denominator."]
    args.out.write_text("\n".join(rows)+"\n")


if __name__=="__main__":
    main()
