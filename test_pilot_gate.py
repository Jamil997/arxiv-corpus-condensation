"""Check that retention and finiteness govern promotion regardless of pilot ranking."""
import json
from pathlib import Path
import tempfile
import unittest

from pilot_gate import inspect, markdown
from stages import ARMS


class PilotReviewTests(unittest.TestCase):
    def test_negative_validation_result_can_pass_and_material_shortfall_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"pilot"
            data = root/"data"
            def write(path, value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value)+"\n")
            base = dict(nll=3.,perplexity=20.,data_sha256="v",targets_sha256="a",
                        papers=1,n_tokens=4,seconds=1)
            write(data/"manifest.json",{"data":{"validation":{"papers":1,"tokens":5,"sha256":"v"}}})
            write(p/"settings.json",dict(updates=1,tokens_per_update=8192,eval_sha256="v"))
            write(p/"base/validation/eval.json",base)
            write(p/"base/validation/eval_papers.jsonl",{"sections":{"methods":{"n_tokens":4}}})
            retain = {str(pct):dict(realized_retention=pct/100,source_tokens=1000,
                                    achieved_tokens=pct*10,retried=0) for pct in (10,30)}
            meta = dict(job="12",retention=retain,evaluation=[{"arm":"base"}]+[{"arm":a+"/s1"} for a in ARMS])
            write(p/"complete.json",meta)
            for arm in ARMS:
                sub = p/arm/"s1"
                write(sub/"training.json",dict(predicted_tokens=8192,seconds=2,completed_passes=1,
                      config=dict(seed=1,lr=.00005,context=512,schedule="constant")))
                write(sub/"validation/eval.json",dict(base,nll=4.0))
                write(sub/"train.jsonl",dict(nll=2,step=1,grad_norm=1,predicted_tokens=8192))
            good = inspect(root,data)
            self.assertTrue(good["passed"])
            self.assertIn("384-update",markdown(good))
            retain["10"]["realized_retention"] = .08
            write(p/"complete.json",meta)
            bad = inspect(root,data)
            self.assertFalse(bad["passed"])
            self.assertIn("10%",bad["review"][0])
