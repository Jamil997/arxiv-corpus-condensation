"""Continue GPT-2 training on one corpus or score whole papers in overlapping windows."""
import argparse
from array import array
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import time

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None  # Accounting checks and CLI help also run on a plain login node.

HEADINGS = {
    "introduction": r"\b(introduction|introductory)\b",
    "methods": r"\b(methods?|methodology|approach|experimental setup|model architecture|materials and methods)\b",
    "results": r"\b(results?|findings|performance evaluation)\b",
}
CATEGORIES = (*HEADINGS, "combined/ambiguous", "other")


def category(heading):
    heading = re.sub(r"[^a-z]+", " ", heading.lower()).strip()
    matches = [name for name, pattern in HEADINGS.items() if re.search(pattern, heading)]
    if len(matches) > 1 or (matches and re.search(r"\b(discussion|conclusions?)\b", heading)):
        return "combined/ambiguous"
    return matches[0] if matches else "other"


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_rows(path, limit=None):
    seen = set()
    with open(path) as stream:
        for line in itertools.islice(stream, limit):
            row = json.loads(line)
            key = row.get("paper_id", row.get("id"))
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError(f"Missing or duplicate paper ID {key!r} in {path}")
            seen.add(key)
            yield key, row


class PaperStream:
    """Cycle through seeded permutations of whole papers, carrying unfinished tails."""
    def __init__(self, papers, seed):
        self.papers = papers
        self.rng = random.Random(seed)
        self.order = list(range(len(papers)))
        if not papers or any(len(paper) < 2 for paper in papers):
            raise ValueError("Training stream requires at least one eligible paper")
        self.rng.shuffle(self.order)
        self.index = self.completed_passes = 0
        self.target = 1

    def state(self):
        return (self.rng.getstate(), list(self.order), self.index, self.target, self.completed_passes)

    def restore(self, state):
        rng, self.order, self.index, self.target, self.completed_passes = state
        self.rng.setstate(rng)

    def take(self, count, context):
        rows = []
        while count:
            tokens = self.papers[self.order[self.index]]
            length = min(count, context - 1, len(tokens) - self.target)
            stop = self.target + length
            rows.append(tokens[self.target - 1:stop])
            self.target = stop
            count -= length
            if stop == len(tokens):
                self.target = 1
                self.index += 1
                if self.index == len(self.order):
                    self.completed_passes += 1
                    self.index = 0
                    self.rng.shuffle(self.order)
        return rows


def eval_windows(size, context, stride):
    """Yield (start, stop, first_scored) in absolute paper coordinates."""
    if context < 2 or not 0 < stride < context:
        raise ValueError("Evaluation requires 0 < stride < context")
    first = 1
    for start in range(0, size, stride):
        stop = min(size, start + context)
        if first < stop:
            yield start, stop, first
        if stop == size:
            break
        first = stop


def autocast_scope(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def token_losses(model, rows, device, skip):
    """Each row belongs to a single paper. Skip counts its initial unscored targets."""
    width = max(map(len, rows)) - 1
    x = torch.zeros((len(rows), width), dtype=torch.long)
    targets = torch.full_like(x, -100)
    for i, row in enumerate(rows):
        ids = torch.as_tensor(list(row), dtype=torch.long)
        x[i, :len(row)-1] = ids[:-1]
        targets[i, skip[i]:len(row)-1] = ids[skip[i]+1:]
    with autocast_scope(device):
        logits = model(input_ids=x.to(device), use_cache=False).logits
        losses = F.cross_entropy(logits.flatten(0, 1).float(), targets.to(device).flatten(), reduction="none")
    return losses.view_as(targets)


def evaluate(model, eval_data, out, device, context, stride, microbatch, limit, manifest):
    model.eval()
    n_total = 0
    loss_total = 0.
    papers = 0
    started = time.perf_counter()
    all_targets = hashlib.sha256()
    tmp = out / "eval_papers.jsonl.tmp"
    with torch.inference_mode(), tmp.open("w") as log:
        for pid, row in read_rows(eval_data, limit):
            tokens = row["token_ids"]
            ends = row["section_ends"]
            if (len(tokens) != row["n_tokens"] or len(ends) != len(row["sections"]) or
                    not ends or ends != sorted(ends) or ends[0] < 0 or ends[-1] != len(tokens)):
                raise ValueError(f"Invalid section token boundaries for {pid}")
            sections = [category(s["heading"]) for s in row["sections"]]
            sums = Counter()
            counts = Counter()
            windows = list(eval_windows(len(tokens), context, stride))
            cursor = 1
            for k in range(0, len(windows), microbatch):
                batch = windows[k:k+microbatch]
                values = token_losses(model, [tokens[a:b] for a, b, _ in batch], device,
                                      [f-a-1 for a, _, f in batch]).double().cpu()
                for (start, stop, first), losses in zip(batch, values):
                    if cursor != first:
                        raise RuntimeError("Duplicate or missing evaluation target")
                    cursor = stop
                    prev_end = 0
                    for end, section in zip(ends, sections):
                        lo, hi = max(first, prev_end), min(stop, end)
                        if lo < hi:
                            sums[section] += losses[lo-start-1:hi-start-1].sum().item()
                            counts[section] += hi-lo
                        prev_end = end
            p_loss, p_count = sum(sums.values()), sum(counts.values())
            if p_count != max(0, len(tokens)-1) or not math.isfinite(p_loss):
                raise ValueError(f"Invalid held-out scores for {pid}")
            # Protocol and exact sequence determine all targets, contexts and section labels.
            h = hashlib.sha256(json.dumps([pid, tokens, ends, sections, context, stride],
                                          separators=(",", ":")).encode()).hexdigest()
            all_targets.update(h.encode())
            result = dict(paper_id=pid, n_tokens=p_count, nll_sum=p_loss, target_sha256=h,
                          sections={c: dict(n_tokens=counts[c], nll_sum=sums[c]) for c in CATEGORIES})
            log.write(json.dumps(result, allow_nan=False) + "\n")
            n_total += p_count
            loss_total += p_loss
            papers += 1
    if not n_total:
        raise ValueError("No eligible validation/test targets")
    nll = loss_total/n_total
    result = dict(manifest, papers=papers, n_tokens=n_total, nll_sum=loss_total, nll=nll,
                  perplexity=math.exp(nll), seconds=time.perf_counter()-started,
                  targets_sha256=all_targets.hexdigest(), section_rules=HEADINGS,
                  combined_rule="multiple matches, or matched heading with discussion/conclusion",
                  data_sha256=file_hash(eval_data), context=context, stride=stride)
    os.replace(tmp, out / "eval_papers.jsonl")
    atomic_json(out / "eval.json", result)
    print(json.dumps({k:result[k] for k in ("papers","n_tokens","nll","perplexity","seconds")}), flush=True)


def configure(args, device):
    import transformers
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        torch.cuda.manual_seed_all(args.seed)
    revision = args.revision
    source = args.checkpoint if args.command == "evaluate" and args.checkpoint else args.model
    model = transformers.AutoModelForCausalLM.from_pretrained(source,
                revision=revision if source == args.model else None,
                attn_implementation="eager" if device.type == "cpu" else "sdpa")
    if model.config.model_type != "gpt2" or args.context > model.config.n_positions:
        raise ValueError("Requested context and model must be compatible with GPT-2")
    model.to(device)
    manifest = dict(model=args.model, revision=revision, checkpoint=str(source),
                    device=str(device), precision="mixed-bfloat16" if device.type == "cuda"
                    and torch.cuda.is_bf16_supported() else "float32", pytorch=torch.__version__,
                    transformers=transformers.__version__, cuda=torch.version.cuda,
                    hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                    slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    return model, manifest


def train(model, args, manifest, device):
    import transformers
    args.out.mkdir(parents=True, exist_ok=True)
    corpus_hash = file_hash(args.corpus)
    config = dict(corpus_sha256=corpus_hash, model=args.model, revision=args.revision,
                  seed=args.seed, updates=args.updates, predicted_tokens_per_update=args.batch_tokens,
                  microbatch=args.microbatch, context=args.context, lr=args.lr, weight_decay=0.01,
                  betas=[0.9, 0.999], eps=1e-8, schedule="constant", grad_clip=1.0,
                  precision=manifest["precision"], program_sha256=file_hash(__file__))
    receipt = args.out / "training.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["config"] != config or not (args.out / "model/config.json").exists():
            raise ValueError("Existing training receipt or model differs from requested fit")
        if args.eval_data:
            model = transformers.AutoModelForCausalLM.from_pretrained(args.out / "model").to(device)
        return model
    papers = []
    skipped = 0
    for _, row in read_rows(args.corpus):
        ids = row["token_ids"]
        if len(ids) <= 1:
            skipped += 1
        else:
            papers.append(array("I", ids))
    stream = PaperStream(papers, args.seed)
    updates_done, elapsed = 0, 0.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config["weight_decay"])
    state_path = args.out / "resume.pt"
    curve = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Run directory already contains a different fit")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        stream.restore(state["stream"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        curve, updates_done, elapsed = state["curve"], state["step"], state["seconds"]
        del state
    log_path = args.out / "train.jsonl"
    log_path.write_text("".join(json.dumps(r) + "\n" for r in curve))
    model.train()
    started = time.perf_counter()
    with log_path.open("a", buffering=1) as log:
        for step in range(updates_done+1, args.updates+1):
            rows = stream.take(args.batch_tokens, args.context)
            if sum(len(row)-1 for row in rows) != args.batch_tokens:
                raise RuntimeError("Unequal training exposure")
            optimizer.zero_grad(set_to_none=True)
            nll_sum = torch.zeros((), device=device)
            for i in range(0, len(rows), args.microbatch):
                batch = rows[i:i+args.microbatch]
                loss_sum = token_losses(model, batch, device, [0]*len(batch)).sum()
                (loss_sum / args.batch_tokens).backward()
                nll_sum += loss_sum.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            seconds = elapsed + time.perf_counter() - started
            stats = dict(step=step, nll=nll_sum.item()/args.batch_tokens,
                         grad_norm=norm.item(), predicted_tokens=step*args.batch_tokens,
                         completed_passes=stream.completed_passes, elapsed_seconds=seconds)
            curve.append(stats)
            log.write(json.dumps(stats, allow_nan=False) + "\n")
            if step == 1 or step % 10 == 0:
                print(json.dumps(stats), flush=True)
            if args.save_every and (step % args.save_every == 0 or step == args.updates):
                tmp = state_path.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                step=step, seconds=seconds, config=config, curve=curve,
                                stream=stream.state(), rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None), tmp)
                os.replace(tmp, state_path)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    model.save_pretrained(args.out / "model")
    seconds = elapsed + time.perf_counter() - started
    total = args.batch_tokens * args.updates
    atomic_json(receipt, dict(manifest, config=config, seconds=seconds,
                eligible_papers=len(papers), skipped_short_papers=skipped,
                predicted_tokens=total, targets_per_pass=sum(len(p)-1 for p in papers),
                completed_passes=stream.completed_passes, tokens_per_second=total/seconds))
    state_path.unlink(missing_ok=True)
    return model


def check_accounting():
    papers = [list(range(7)), list(range(20, 24))]
    stream = PaperStream(papers, seed=17)
    seen = Counter()
    for _ in range(3):
        batch = stream.take(3, context=3)
        pairs = [(a, b) for row in batch for a, b in zip(row, row[1:])]
        assert len(pairs) == 3
        seen.update(pairs)
    expected = Counter((a, b) for paper in papers for a, b in zip(paper, paper[1:]))
    assert seen == expected and stream.completed_passes == 1
    stream.take(2, 3)
    saved = stream.state()
    other = PaperStream(papers, seed=0)
    other.restore(saved)
    assert stream.take(25, 4) == other.take(25, 4)
    for size in range(35):
        for context, stride in [(2, 1), (5, 2), (7, 6)]:
            windows = list(eval_windows(size, context, stride))
            covered = [t for start, end, first in windows for t in range(first, end)]
            assert covered == list(range(1, size))
            assert all(start < first < end and end-start <= context for start, end, first in windows)
    assert category("2 Results & Discussion") == "combined/ambiguous"
    print("Passed paper boundary, fixed exposure, sampler restart, window coverage, and section checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest", help="Check exact exposure and evaluation window coverage")
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="openai-community/gpt2")
        p.add_argument("--revision", required=True, help="Pinned GPT-2 commit")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--eval-data", type=Path, required=(name=="evaluate"))
        p.add_argument("--eval-limit", type=int)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--context", type=int, default=512)
        p.add_argument("--stride", type=int, default=256)
        p.add_argument("--microbatch", type=int, default=4, help="Maximum independent paper windows per forward pass")
        p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
        if name == "train":
            p.add_argument("--corpus", type=Path, required=True)
            p.add_argument("--updates", type=int, default=384)
            p.add_argument("--batch-tokens", type=int, default=8192)
            p.add_argument("--save-every", type=int, default=32,
                           help="Optimizer checkpoint interval; 0 saves only final model weights")
            p.add_argument("--lr", type=float, default=5e-5)
        else:
            p.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "selftest":
        check_accounting()
        return
    if torch is None:
        parser.error("PyTorch is required for model training and evaluation")
    if (args.context < 2 or not 0 < args.stride < args.context or args.microbatch < 1 or
            (args.eval_limit is not None and args.eval_limit < 1)):
        parser.error("Invalid context, stride, evaluation limit or microbatch")
    if args.command == "train" and (min(args.updates, args.batch_tokens) < 1 or args.save_every < 0):
        parser.error("Use positive updates and batch tokens, and a nonnegative save interval")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("Model revision must be a full commit SHA")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    with (args.out / ".fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is already writing to the same output directory")
        model, info = configure(args, device)
        if args.command == "train":
            model = train(model, args, info, device)
            info["checkpoint"] = str(args.out / "model")
        if args.eval_data:
            evaluate(model, args.eval_data, args.out, device, args.context,
                     args.stride, args.microbatch, args.eval_limit, info)


if __name__ == "__main__":
    main()
