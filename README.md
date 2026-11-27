# Selecting passages or rewriting arXiv papers for autoregressive language modeling

This repository contains the code for the ML8504 study by Jamil Zhumabek. It compares random passage selection, embedding-based representative passage selection, and Qwen2.5-7B-Instruct rewrites for continued pretraining of GPT-2. Each method receives the same token allocation per source paper. The main experiment evaluates three seeds at each of two retention targets on the original text of 300 held-out papers.

## Reproduce the experiment

Use a Python environment with the dependencies in `requirements.txt`, a CUDA-capable GPU with enough memory for the 7B writer, and disk space for the source archive, generated corpora and checkpoints. Run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
python prepare.py --out work/data --cache work/raw-cache
python stages.py pilot --data work/data --work work
python pilot_gate.py --data work/data --work work
python stages.py main --data work/data --work work
```

Preparation downloads the arXiv corpus of Cohan et al. and checks the archive and tokenizer hashes. To use an existing extracted archive, add `--raw-dir PATH` with the original `train.txt`, `val.txt` and `test.txt`. The pilot evaluates on validation papers. The main stage creates six training corpora, fits 18 students and records per-paper losses, paired bootstrap intervals and perplexities under `work/main`.

`condense.py` builds the matched corpora. `fit.py` trains and evaluates GPT-2. `analysis.py` computes the paired comparisons. The [audit instructions](audit/README.md) describe the separate source-content assessment. The scripts in `delivery/` package run outputs and summarize recorded operation times. Run the unit tests from the repository root with `python -m unittest discover -p 'test_*.py'`.
