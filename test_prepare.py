import hashlib
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from prepare import build, clean


class WhitespaceTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        import re
        from types import SimpleNamespace
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        return SimpleNamespace(ids=[11] * len(spans), offsets=spans)


class PrepareTests(unittest.TestCase):
    def test_removes_registered_sections_and_only_exact_prefix(self):
        row = {"abstract_text": ["<S> The abstract. </S>"],
               "section_names": ["1 Introduction", "II. References", "Appendix"],
               "sections": [["The abstract.", "Body @xcite follows."], ["Unused."], ["Extra."]]}
        audit = Counter()
        blocks = clean(row, audit)
        self.assertEqual([b["text"] for b in blocks], ["Body @xcite follows.", "Extra."])
        self.assertEqual(audit["duplicated_leading_abstracts_removed"], 1)
        row["sections"][0][0] = "The abstract also discusses another result."
        self.assertIn(row["sections"][0][0], clean(row, Counter())[0]["text"])

    def test_dedup_frozen_ids_tokens_and_strictly_nested_rows(self):
        cfg = dict(seed=8504, validation_count=2, test_count=2, main_tokens=100, pilot_tokens=56, timing_count=2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, count in [("train", 80), ("test", 2), ("val", 2)]:
                rows = []
                for i in range(count):
                    rows.append({"article_id": f"{split}-{i}", "section_names": ["Intro", "Methods"],
                                 "sections": [[f"{split}-{i} " + "word "*10], ["a b c"]], "abstract_text":[]})
                if split == "train":
                    for j in range(20):
                        rows.append(dict(rows[0], article_id=f"dup-{j}"))
                    first_eval_row = dict(rows[3], article_id="val-0")
                    rows.append(first_eval_row)
                (root / (split + ".txt")).write_text("\n".join(map(json.dumps, rows)))
            out = root/"data"
            out.mkdir()
            reports = build(root, out, WhitespaceTokenizer(), cfg)
            ids = {s: v["ids"] for s, v in reports.items()}
            self.assertEqual(ids["timing"], ids["pilot"][:2])
            self.assertEqual(ids["pilot"], ids["main"][:len(ids["pilot"])])
            self.assertFalse(set(ids["validation"] + ids["test"]).intersection(ids["main"]))
            papers = [json.loads(r) for r in (out/"main.jsonl").read_text().splitlines()]
            self.assertEqual(len(set(p["body_sha256"] for p in papers)), len(papers))
            self.assertTrue(all(p["section_ends"] == [11,14] for p in papers))
            self.assertEqual(reports["main"]["sha256"], hashlib.sha256((out/"main.jsonl").read_bytes()).hexdigest())
