# Source-content audit

The frozen source sheet covers the 20 papers drawn in `work/data/audit_ids.json`. A reader identified one method detail and one quantitative finding per paper where available, before reading any condensed text. Each item has a section index, character offsets, the verbatim source passage and the comparison or denominator. One paper lacks a recoverable numerical estimate. The primary denominator is 39 facts per corpus condition. Counts of theoretical objects and stated conditional predictions are eligible. These are single-reader judgments by Codex.

From this experiment directory, prepare the audit packet using the downloaded result bundle. Use the pilot phase for a preliminary subset or the main phase for the final result.

```sh
work/data-venv/bin/python audit/audit.py export \
  --phase main --corpora path/to/results/audit_corpora \
  --data work/data --tokenizer work/raw-cache/tokenizer.json --out work/audit-main
```

Read `sources.json` and `texts.jsonl` and fill `judgments.jsonl`. For every eligible fact choose `preserved`, `omitted`, or `contradicted`. Preserve only when the claim retains the substance of the frozen fact, numerical units and relevant qualifications. Explicitly incompatible assertions are contradictions. A fragment that drops an essential qualifier or value is omitted unless it asserts the contrary. Give a short rationale in every case and an exact condensed quote for each preservation or contradiction.

For each rewrite, inspect the sentence units in the precomputed seeded order. Select the first unit with a checkable quantitative or methodological claim and the first such claim in that unit. A claim can be different from either prespecified source fact. Record its index, a verbatim substring of the unit, a clear interpretation, and the verdict. Review the entire body of the corresponding original for this separate check. Use `supported` for an entailed claim, `contradicted` for an incompatible claim, `unsupported` for a checkable claim without adequate support, and `no_checkable_claim` only if every unit lacks one. Record a reason and a verbatim source quotation for support or contradiction. An unsupported claim is unsupported by the supplied body and can still be true outside it. Inspect model placeholders in context and avoid guessing a missing value. Quantitative estimates should keep their direction, units, experimental conditions, and relative/absolute meaning.

Run the aggregator after all judgments are entered.

```sh
work/data-venv/bin/python audit/audit.py summarize --out work/audit-main
```

The output includes the denominators, retention table, and claim-verification counts in `content_audit.md`, with every decision in `facts_adjudicated.jsonl` and `judgments.jsonl`. `before_after.md` contains the cleaned originals and both retention budgets for each method for a 354-token paper and a 31,920-token paper. These are the shortest and longest timing papers, chosen before inspecting outputs.
