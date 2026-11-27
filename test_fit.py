"""Offline CPU integration test with a tiny random GPT-2 and real model saving/loading."""
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

import fit


def run(*args):
    with patch.object(sys, "argv", ["fit.py", *map(str, args)]):
        fit.main()


def check_offline_fit(save_every=1):
    torch.set_num_threads(1)
    torch.manual_seed(12)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source, out = root / "source", root / "fit"
        model = GPT2LMHeadModel(GPT2Config(vocab_size=24, n_embd=16, n_layer=1, n_head=2,
                                          n_positions=16, bos_token_id=0, eos_token_id=0))
        model.save_pretrained(source)
        train_path, eval_path = root / "train.jsonl", root / "val.jsonl"
        papers = [[2, 7, 1, 3, 8, 3, 1, 6, 8, 2], [5, 1, 2], [2], []]
        train_path.write_text("".join(json.dumps(dict(paper_id=str(i), token_ids=p))+"\n"
                                      for i,p in enumerate(papers)))
        eval_rows = [dict(id=str(i), token_ids=p, n_tokens=len(p),
                          sections=[{"heading":"Methods"},{"heading":"Results"}],
                          section_ends=[len(p)//2, len(p)]) for i,p in enumerate(papers)]
        eval_path.write_text("".join(json.dumps(r)+"\n" for r in eval_rows))
        common = ["--model",source,"--revision","0"*40,"--device","cpu",
                  "--context",6,"--stride",3,"--microbatch",2]
        run("train", *common, "--corpus",train_path, "--out",out,"--eval-data",eval_path,
            "--save-every",save_every,"--batch-tokens",7,"--updates",3)
        report = json.loads((out/"training.json").read_text())
        assert report["predicted_tokens"] == 21 and report["completed_passes"] == 1
        assert report["skipped_short_papers"] == 2
        results = [json.loads(s) for s in (out/"eval_papers.jsonl").read_text().splitlines()]
        trained = AutoModelForCausalLM.from_pretrained(out/"model").eval()
        with torch.inference_mode():
            for p,r in zip(papers, results):
                totals = {"methods":0.0,"results":0.0}
                for start,stop,first in fit.eval_windows(len(p),6,3):
                    for i in range(first,stop):
                        context = torch.tensor([p[start:i]])
                        logp = trained(context).logits[0,-1].log_softmax(-1)
                        totals["methods" if i<len(p)//2 else "results"] -= logp[p[i]].item()
                for name, value in totals.items():
                    assert math.isclose(value,r["sections"][name]["nll_sum"],abs_tol=2e-5)
                assert max(0,len(p)-1) == r["n_tokens"]
        run("evaluate", *common, "--eval-data",eval_path,"--out",root/"base")
        assert (json.loads((out/"eval.json").read_text())["targets_sha256"] ==
                json.loads((root/"base/eval.json").read_text())["targets_sha256"])
    print("Tiny GPT-2 training, checkpoint reload, causal likelihood and per-section scoring passed.")


class FitTests(unittest.TestCase):
    def test_target_accounting(self):
        fit.check_accounting()

    def test_causal_likelihood_and_training(self):
        check_offline_fit()

    def test_final_weights_only(self):
        with patch.object(torch, "save", side_effect=AssertionError("unexpected optimizer checkpoint")):
            check_offline_fit(save_every=0)


if __name__ == "__main__":
    unittest.main()
