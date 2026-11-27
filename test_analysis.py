import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analysis


def fixture(key, size=3):
    method,budget,seed = key
    delta = {("representative", 10):0.04, ("representative",30):-0.02}.get((method,budget),0.0)
    rows = {}
    for i in range(size):
        n = 10 + i%19
        val = n * (3 + i%5 + .01*seed + delta)
        rows[str(i)] = dict(paper_id=str(i), target_sha256=f"fixture-{i}", n_tokens=n,
                            nll_sum=val, sections={"other":dict(n_tokens=n,nll_sum=val)})
    return rows


KEYS = [("base",0,0)] + [(m,b,s) for m in analysis.METHODS
                          for b in analysis.BUDGETS for s in analysis.SEEDS]


class PairedEffectsTests(unittest.TestCase):
    def test_pairing_and_weighting(self):
        table = {k:fixture(k) for k in KEYS}
        result = analysis.summarize(table,250,1)
        effects = result["contrasts"]
        self.assertAlmostEqual(result["fits"][0]["nll"],(3*10+4*11+5*12)/33)
        self.assertAlmostEqual(effects["representative_minus_rewrite_10"]["ci975"][0],.04)
        self.assertAlmostEqual(effects["interaction"]["ci95"][1],.06)
        self.assertEqual(effects["representative_minus_rewrite_30"]["decision"],"representative passage advantage")
        table[("random",10,1)]["0"]["target_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Different targets"):
            analysis.summarize(table,100,1)


def full_fixture(root):
    prep = dict(corpora={},budgets={str(b):dict(achieved_tokens=b*10,realized_retention=b/100)
                                   for b in analysis.BUDGETS})
    for m,b,s in KEYS:
        d = root/"base" if m=="base" else root/f"{m}_{b}"/f"s{s}"
        (d/"test").mkdir(parents=True)
        rows = fixture((m,b,s),300)
        (d/"test/eval_papers.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows.values()))
        (d/"test/eval.json").write_text('{"seconds":1}')
        if m!="base":
            prep["corpora"][f"{m}_{b}.jsonl"] = f"fixture-{m}{b}"
            receipt = dict(seconds=1,predicted_tokens=3145728,config=dict(seed=s,corpus_sha256=f"fixture-{m}{b}"))
            (d/"training.json").write_text(json.dumps(receipt))
    (root/"corpora").mkdir()
    (root/"corpora/condensation_manifest.json").write_text(json.dumps(prep))
    with patch.object(sys,"argv",["analysis.py","--stage-dir",str(root)]):
        analysis.main()
    assert (root/"analysis/primary_contrasts.pdf").stat().st_size>1000
    report=(root/"analysis/report.md").read_text()
    assert "rewrite advantage" in report and "representative passage advantage" in report


if __name__=="__main__":
    with TemporaryDirectory() as directory:
        full_fixture(Path(directory))
    unittest.main()
