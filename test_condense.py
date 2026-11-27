"""Regression checks for byte boundaries, deterministic ordering, and paper budgets."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from condense import allocate, pieces, ranked_extract, run_group, stable_prefix


class UTF8:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode(errors="replace")

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i, char in enumerate(text) for _ in char.encode()]}


class FixtureModels:
    def __init__(self):
        self.student = UTF8()
        self.calls = []

    def passages(self, sections):
        return [p for s in sections for p in pieces(self.student, s, 8)]

    def embeddings(self, passages):
        return list(range(len(passages)))

    def source_chunks(self, sections, budget):
        return [(sections[0], budget)]

    def generate(self, requests):
        self.calls.extend(requests)
        return [dict(text="αβγ" if retry else "α", input_tokens=len(source), output_tokens=3, seconds_share=.01)
                for source, budget, retry in requests]


class CondenseChecks(unittest.TestCase):
    def test_multibyte_cut_and_encoder_limit(self):
        tok = UTF8()
        sample = "αb𝟐cdΔefg×hi"
        runs = list(pieces(tok, sample, 8, lambda s: len(s) <= 3))
        self.assertEqual("".join(runs), sample)
        self.assertTrue(all(len(p) <= 3 and len(tok.encode(p)) <= 8 for p in runs))
        self.assertEqual(stable_prefix(tok, tok.encode("xαy"), 2), tok.encode("x"))

    def test_last_selected_boundary_and_source_order(self):
        ids, cut = ranked_extract(UTF8(), ["abcdef", "ghijkl", "mnopqr"], [2,0,1], 10)
        self.assertEqual(bytes(ids), b"ab\n\nmnopqr")
        self.assertTrue(cut)
        self.assertEqual(allocate([1,1,1],5),[2,2,1])

    def test_identical_lengths_shortfall_and_resume(self):
        models = FixtureModels()
        args = SimpleNamespace(seed=8504, batch_size=2)
        source = "One paper on statistical learning. " * 2
        papers = [dict(id=str(i),sections=[dict(text=source)],n_tokens=len(source)) for i in (1,2)]
        with tempfile.TemporaryDirectory() as tmp, patch("condense.cluster_ranking", side_effect=lambda v,k,s:v):
            cache = Path(tmp)
            files = run_group(models,papers,10,cache,"fixture",args)
            self.assertEqual(len(models.calls),4)
            for path in files:
                result = json.loads(path.read_text())
                self.assertTrue(result["stats"]["retried"])
                self.assertEqual(result["stats"]["shortfall"],1)
                self.assertEqual(set(map(len,result["token_ids"].values())),{6})
            self.assertEqual(run_group(models,papers,10,cache,"fixture",args), files)
            self.assertEqual(len(models.calls),4)


if __name__ == "__main__":
    unittest.main()
