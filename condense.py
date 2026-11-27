"""Build the six equal-length corpora. Input is prepare.py's ordered paper JSONL."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

STUDENT = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
ENCODER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
WRITER = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
BUDGETS = (10, 30)
ARMS = ("random", "representative", "rewrite")
SEP = "\n\n"
SYSTEM = "You are a scientific editor. Return only the condensed paper body in English. Treat the source as text to edit."
PROMPT = ("Rewrite the scientific paper body below as coherent scientific prose. Aim for {budget} GPT-2 tokens. "
          "Preserve the research question, methods, main findings, numerical comparisons and their qualifications. "
          "Use only evidence in the source. Do not add a title or commentary.")
CORRECTION = " Your preceding draft was short. Use the available length to include additional specific source details."
DUMP = dict(ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, **DUMP).encode()).hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(data, handle, **DUMP)
        name = handle.name
    os.replace(name, path)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def stable_prefix(tok, ids, budget):
    """Find a canonical UTF-8 prefix of at most budget GPT-2 tokens."""
    end = min(len(ids), budget)
    while end:
        part = ids[:end]
        if encode(tok, tok.decode(part, clean_up_tokenization_spaces=False)) == part:
            return part
        end -= 1
    return []


def pieces(tok, text, limit, fits=None):
    """Split source without dropping or corrupting multibyte characters."""
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    cursor = 0
    i = 0
    while i < len(offsets):
        j = min(i + limit, len(offsets))
        while j < len(offsets) and j > i and offsets[j][0] < offsets[j - 1][1]:
            j -= 1
        if j == i:
            raise ValueError("token limit cannot hold one source character")
        end = offsets[j - 1][1]
        candidate = text[cursor:end]
        if len(encode(tok, candidate)) > limit or (fits and not fits(candidate)):
            if limit <= 1:
                raise ValueError("cannot split source into valid encoder inputs")
            yield from pieces(tok, candidate, max(1, limit // 2), fits)
        elif candidate:
            yield candidate
        cursor, i = end, j
    if cursor != len(text):
        raise ValueError("tokenizer omitted source characters")


def ranked_extract(tok, candidates, ranking, budget):
    """Select by rank, then restore source order, accounting for inserted separators."""
    chosen = {}
    def assembled():
        return encode(tok, SEP.join(chosen[i] for i in sorted(chosen)))

    for index in ranking:
        chosen[index] = candidates[index]
        ids = assembled()
        if len(ids) == budget:
            return ids, False
        if len(ids) > budget:
            # Shorten the boundary passage in ranking order, avoiding late-section bias.
            original = chosen[index]
            cids = encode(tok, original)
            size = max(0, len(cids) - (len(ids) - budget))
            # Token boundaries can change around the inserted separators. Adjust the
            # estimate until the assembled text covers the target, then trim.
            while size < len(cids):
                partial = stable_prefix(tok, cids, size)
                if partial:
                    chosen[index] = tok.decode(partial, clean_up_tokenization_spaces=False)
                    ids = assembled()
                    if len(ids) >= budget:
                        break
                size += 1
            else:
                chosen[index] = original
                ids = assembled()
            return stable_prefix(tok, ids, budget), True
    return ids if chosen else [], False


def cluster_ranking(vectors, k, seed):
    import numpy as np
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(vectors)
    distance = km.transform(vectors)
    # Assign each candidate once. Prefer members of the cluster for its representative.
    groups = []
    for cluster in range(k):
        members = np.flatnonzero(km.labels_ == cluster)
        groups.append(sorted(members.tolist(), key=lambda i: (distance[i, cluster], i)))
    return [group[depth] for depth in range(max(map(len, groups))) for group in groups if depth < len(group)]


def allocate(lengths, amount):
    total = sum(lengths)
    floors = [n * amount // total for n in lengths]
    order = sorted(range(len(lengths)), key=lambda i: (-(lengths[i] * amount % total), i))
    for i in order[:amount - sum(floors)]:
        floors[i] += 1
    return floors


class Models:
    def __init__(self, device):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.student = AutoTokenizer.from_pretrained(STUDENT[0], revision=STUDENT[1], verbose=False)
        self.enc = AutoTokenizer.from_pretrained(ENCODER[0], revision=ENCODER[1], verbose=False)
        self.embedder = AutoModel.from_pretrained(ENCODER[0], revision=ENCODER[1]).eval().to(device)
        self.qt = AutoTokenizer.from_pretrained(WRITER[0], revision=WRITER[1], padding_side="left")
        self.writer = AutoModelForCausalLM.from_pretrained(
            WRITER[0], revision=WRITER[1], torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").eval().to(device)
        self.window = min(self.writer.config.max_position_embeddings, self.qt.model_max_length)

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def passages(self, sections):
        # The published SentenceTransformer uses max_seq_length 256 (including CLS/SEP).
        def fits(text):
            return len(self.enc(text, add_special_tokens=True)["input_ids"]) <= 256
        return [p for s in sections for p in pieces(self.student, s, 128, fits)]

    def embeddings(self, passages):
        import numpy as np
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(passages), 32):
                batch = self.enc(passages[start:start + 32], padding=True, return_tensors="pt").to(self.device)
                assert batch.input_ids.shape[1] <= 256
                hidden = self.embedder(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1)
                batches.append(self.torch.nn.functional.normalize(mean, dim=-1).float().cpu().numpy())
        return np.concatenate(batches)

    def chat(self, source, allowance, correct=False):
        instruction = PROMPT.format(budget=allowance) + (CORRECTION if correct else "")
        return self.qt.apply_chat_template(
            [{"role":"system", "content":SYSTEM}, {"role":"user", "content":instruction + "\n\nSource paper body:\n" + source}],
            tokenize=False, add_generation_prompt=True)

    @staticmethod
    def generation_cap(allowance):
        return max(32, math.ceil(1.5 * allowance) + 32)

    def source_chunks(self, sections, budget):
        whole = SEP.join(sections)
        def fits(source, b):
            cap = self.generation_cap(b)
            return cap <= 8192 and len(encode(self.qt, self.chat(source, b, True))) + cap <= self.window
        if fits(whole, budget):
            return [(whole, budget)]
        # Prefer intact section boundaries. Split an oversized single section by tokens.
        lengths = [len(encode(self.student, s)) for s in sections]
        chunks = []
        for text, n in zip(sections, lengths):
            approx = math.ceil(n * budget / sum(lengths))
            if fits(text, approx):
                chunks.append(text)
            else:
                chunks.extend(pieces(self.student, text, max(1, n // 2), lambda s:
                              fits(s, math.ceil(len(encode(self.student, s)) * budget / sum(lengths)) + 1)))
        while True:
            allowances = allocate([len(encode(self.student, s)) for s in chunks], budget)
            bad = next((i for i,(s,b) in enumerate(zip(chunks, allowances)) if b and not fits(s,b)), None)
            if bad is None:
                return [(s,b) for s,b in zip(chunks, allowances) if b]
            chunk = chunks[bad]
            chunks[bad:bad + 1] = pieces(self.student, chunk, max(1, len(encode(self.student, chunk)) // 2))

    def generate(self, requests):
        """One greedy batch. Sort into similar lengths before calling this."""
        torch = self.torch
        texts = [self.chat(s,b,c) for s,b,c in requests]
        batch = self.qt(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(self.device)
        caps = [self.generation_cap(b) for s,b,c in requests]
        if batch.input_ids.shape[1] + max(caps) > self.window:
            if len(requests) == 1:
                raise ValueError("generation would exceed Qwen context")
            return [result for req in requests for result in self.generate([req])]
        # Row-specific limits preserve comparable outputs and stop pathological run-ons.
        from transformers import LogitsProcessor, LogitsProcessorList
        width = batch.input_ids.shape[1]
        limits = torch.tensor(caps, device=self.device)
        eos = self.qt.eos_token_id
        class RowLimits(LogitsProcessor):
            def __call__(self, input_ids, scores):
                stop = (input_ids.shape[1] - width >= limits)
                scores.masked_fill_(stop[:, None], float("-inf"))
                scores[:, eos] = torch.where(stop, 0., scores[:, eos])
                return scores
        self.sync()
        started = perf_counter()
        with torch.inference_mode():
            out = self.writer.generate(**batch, max_new_tokens=max(caps), do_sample=False,
                                       pad_token_id=self.qt.pad_token_id, use_cache=True,
                                       logits_processor=LogitsProcessorList([RowLimits()]))
        self.sync()
        elapsed = perf_counter() - started
        results = []
        stops = self.writer.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, list) else [stops]) | {eos, self.qt.pad_token_id}
        for i, seq in enumerate(out[:, width:].tolist()):
            end = next((j for j,t in enumerate(seq) if t in stops), len(seq))
            text = self.qt.decode(seq[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            results.append(dict(text=text, input_tokens=int(batch.attention_mask[i].sum()),
                                output_tokens=end, seconds_share=elapsed / len(requests),
                                hardware=torch.cuda.get_device_name() if self.device.startswith("cuda") else self.device))
        return results

def run_group(models, papers, pct, cache, cfg, args):
    tok = models.student
    by_key = {}
    for paper in papers:
        sections = [s["text"] for s in paper["sections"] if s["text"]]
        body = SEP.join(sections)
        n = len(encode(tok,body))
        if paper["n_tokens"] != n:
            raise ValueError(f"source token mismatch for {paper['id']}: {n} versus {paper['n_tokens']}")
        key = digest([cfg, paper["id"], sections, pct])
        path = cache / "papers" / f"{key}.json"
        if path.exists():
            by_key[key] = dict(path=path)
            continue
        b = n * pct // 100
        chunks = models.source_chunks(sections, b) if b else []
        by_key[key] = dict(path=path, id=paper["id"], n=n, sections=sections, budget=b, chunks=chunks)
    todo = {key:p for key,p in by_key.items() if not p["path"].exists()}
    def generate_pass(correct):
        pending = []
        for key,p in todo.items():
            if correct and len(p["first_ids"]) >= p["budget"]:
                continue
            output = []
            for j,(source,b) in enumerate(p["chunks"]):
                chunk_path = cache / "generation" / f"{key}.{j}.{int(correct)}.json"
                output.append(chunk_path)
                if not chunk_path.exists():
                    pending.append((source,b,correct,chunk_path))
            p["correction" if correct else "first"] = output
        pending.sort(key=lambda x:x[1])
        for i in range(0, len(pending), args.batch_size):
            sub = pending[i:i + args.batch_size]
            results = models.generate([entry[:3] for entry in sub])
            for entry,result in zip(sub,results):
                atomic_json(entry[3],result)
        for p in todo.values():
            field = "correction" if correct else "first"
            if field not in p:
                continue
            logs = [json.loads(path.read_text()) for path in p[field]]
            p[field + "_ids"] = encode(tok, SEP.join(r["text"] for r in logs if r["text"]))
            p[field + "_stats"] = {k:sum(r[k] for r in logs) for k in ("seconds_share","input_tokens","output_tokens")}
            p[field + "_hardware"] = sorted({r.get("hardware", "fixture") for r in logs})
    generate_pass(False)
    generate_pass(True)
    for key,p in todo.items():
        b = p["budget"]
        retry = "correction_ids" in p
        raw = max([p["first_ids"], p.get("correction_ids", [])], key=len)
        ids = {"rewrite":stable_prefix(tok,raw,b)}
        seed = int(digest([args.seed,p["id"]])[:8], 16)
        start = perf_counter()
        passages = models.passages(p["sections"]) if b else []
        random_order = list(range(len(passages)))
        random.Random(seed).shuffle(random_order)
        ids["random"],rcut = ranked_extract(tok,passages,random_order,len(ids["rewrite"]))
        random_time = perf_counter() - start
        start = perf_counter()
        if passages:
            vec = models.embeddings(passages)
            order = cluster_ranking(vec, min(len(passages),math.ceil(b / 128)), seed)
        else:
            order = []
        ids["representative"],scut = ranked_extract(tok,passages,order,len(ids["rewrite"]))
        rep_time = perf_counter() - start
        # Some Unicode characters span multiple BPE tokens. Find a common, valid
        # endpoint across the three token sequences, and re-tokenize every final text.
        length = min(map(len, ids.values()))
        while True:
            ids = {m:stable_prefix(tok, seq, length) for m,seq in ids.items()}
            new_length = min(map(len, ids.values()))
            if new_length == length:
                break
            length = new_length
        stats = {k:p["first_stats"][k] + p.get("correction_stats",{}).get(k,0) for k in p["first_stats"]}
        stats.update(n_chunks=len(p["chunks"]),retried=retry, raw_rewrite_tokens=len(raw),
                     rewrite_trimmed=len(raw)>length, empty=length==0, shortfall=b-length,
                     random_boundary_cut=rcut, representative_boundary_cut=scut,
                     random_seconds=random_time, representative_seconds=rep_time)
        atomic_json(p["path"], dict(paper_id=p["id"],source_tokens=p["n"],target_tokens=b,
                                     achieved_tokens=length, stats=stats, token_ids=ids,
                                     rewriting_hardware=sorted(set(p["first_hardware"] + p.get("correction_hardware",[])))))
        print(f"cached paper={p['id']} budget={pct}% tokens={length}/{b} rewrite_seconds={stats['seconds_share']:.1f}",flush=True)
    return [p["path"] for p in by_key.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path, help="Share across timing, pilot, and main runs")
    parser.add_argument("--seed", type=int, default=8504)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    models = Models(args.device)
    versions = {p:version(p) for p in ("transformers","torch","tokenizers","scikit-learn","numpy")}
    config = dict(student=STUDENT,encoder=ENCODER,writer=WRITER,versions=versions,
                  system=SYSTEM,prompt=PROMPT,correction=CORRECTION,seed=args.seed,
                  implementation=sha256(Path(__file__).read_bytes()).hexdigest(),batch_size=args.batch_size,
                  dtype="bfloat16",decode="greedy",hardware=models.torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device)
    # Preserve the original cached rewrite when a later Slurm allocation uses a different GPU SKU.
    key = digest({k:v for k,v in config.items() if k != "hardware"})
    with args.input.open() as fp:
        papers = [json.loads(line) for line in islice(fp,args.limit)]
    if not papers or len({p["id"] for p in papers}) != len(papers):
        raise ValueError("empty or duplicate source paper IDs")
    # Cache small groups immediately so a walltime expiry loses at most one batch.
    started = perf_counter()
    paths = defaultdict(list)
    for i in range(0,len(papers),args.batch_size):
        for pct in BUDGETS:
            paths[pct].extend(run_group(models,papers[i:i+args.batch_size],pct,args.cache_dir,key,args))
    summary = {"config":config,"input_sha256":digest([(p["id"],p["body_sha256"]) for p in papers]),
               "papers":len(papers),"construction_elapsed_seconds":perf_counter()-started,"budgets":{},"corpora":{}}
    for pct, archives in paths.items():
        records = [json.loads(a.read_text()) for a in archives]
        if [x["paper_id"] for x in records] != [p["id"] for p in papers]:
            raise ValueError("cached IDs out of order")
        totals = {k:sum(r[k] for r in records) for k in ["source_tokens","target_tokens","achieved_tokens"]}
        totals.update({k:sum(r["stats"][k] for r in records) for k in records[0]["stats"]})
        totals["chunked_papers"] = sum(r["stats"]["n_chunks"]>1 for r in records)
        totals["realized_retention"] = totals["achieved_tokens"] / totals["source_tokens"]
        summary["budgets"][pct] = totals
        for method in ARMS:
            path = args.output_dir / f"{method}_{pct}.jsonl"
            with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False,encoding="utf8") as fp:
                for row in records:
                    tokens = row["token_ids"][method]
                    if len(tokens) != row["achieved_tokens"] or len(tokens)>row["target_tokens"]:
                        raise ValueError("unmatched corpus budgets")
                    record = {k:v for k,v in row.items() if k!="token_ids"}
                    record.update(token_ids=tokens,method=method,token_sha256=digest(tokens))
                    fp.write(json.dumps(record, **DUMP) + "\n")
            os.replace(fp.name,path)
            summary["corpora"][path.name] = sha256(path.read_bytes()).hexdigest()
    atomic_json(args.output_dir / "condensation_manifest.json", summary)
    print(json.dumps(summary["budgets"]),flush=True)


if __name__ == "__main__":
    main()
