"""Freeze nested samples of the original Cohan et al. arXiv JSON-lines corpus.

Scan each entire official split, then take the smallest seeded hashes of article IDs.
The candidate heap bounds memory without restricting sampling to early papers.
When too few candidates survive cleaning, double its size and rescan.
"""
import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import heapq
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import time
import unicodedata
import zipfile

ARCHIVE_URL = "https://archive.org/download/armancohan-long-summarization-paper-code/arxiv-dataset.zip"
ARCHIVE_SHA = "82ed30dd7c66a6497eeb3d7c3090c274e9e32c012438f8e0bb3cce3e6c1fcada"
GPT2_REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
STUDENT = "openai-community/gpt2"
MEMBERS = {"main": "train.txt", "validation": "val.txt", "test": "test.txt"}
ID_PATTERN = re.compile(rb'"article_id"\s*:\s*("(?:[^"\\]|\\.)*")')
HEADING_PREFIX = re.compile(r"^(?:(?:section\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)]?\s+)", re.I)
ABSTRACT_MARKERS = re.compile(r"</?s>", re.I)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(cache, name, url, sha):
    path = cache / name
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-C", "-", "-o", str(part), url], check=True)
        if digest(part) != sha:
            raise ValueError(f"Checksum mismatch at {part}")
        part.replace(path)
    elif digest(path) != sha:
        raise ValueError(f"Checksum mismatch at {path}")
    return path


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sentences(value):
    if not isinstance(value, list) or not all(isinstance(t, str) for t in value):
        return []
    return [" ".join(s.split()) for s in value if s.strip()]


def clean(row, audit):
    blocks, names = row.get("sections"), row.get("section_names")
    if not isinstance(blocks, list):
        audit["missing_section_array"] += 1
        return []
    if not isinstance(names, list):
        names = []
    if len(blocks) != len(names):
        audit["heading_count_mismatch"] += 1
    abstract = sentences(row.get("abstract_text"))
    abstract = normalize(ABSTRACT_MARKERS.sub("", " ".join(abstract)))
    result = []
    for index, block in enumerate(blocks):
        heading = names[index].strip() if index < len(names) and isinstance(names[index], str) else ""
        title = HEADING_PREFIX.sub("", normalize(heading)).strip(" .:*-")
        if title in {"bibliography", "references", "literature cited", "works cited", "references and notes"}:
            audit["bibliography_sections_removed"] += 1
            continue
        if title == "abstract":
            audit["abstract_sections_removed"] += 1
            continue
        parts = sentences(block)
        if not parts:
            audit["malformed_or_empty_sections"] += 1
            continue
        if not result and abstract:
            # Restrict removal to an exact normalized prefix ending on a sentence boundary.
            prefix = []
            chars = 0
            for stop, sentence in enumerate(parts, 1):
                normalized = normalize(ABSTRACT_MARKERS.sub("", sentence))
                chars += len(normalized) + int(bool(prefix))
                prefix.append(normalized)
                if chars >= len(abstract):
                    if " ".join(prefix) == abstract:
                        parts = parts[stop:]
                        audit["duplicated_leading_abstracts_removed"] += 1
                    break
        if parts:
            result.append({"heading": heading, "text": " ".join(parts)})
            if not heading:
                audit["body_sections_without_heading"] += 1
    return result


def tokenize(paper_id, sections, tokenizer):
    body = "\n\n".join(section["text"] for section in sections)
    encoded = tokenizer.encode(body, add_special_tokens=False)
    starts = [s for s, _ in encoded.offsets]
    char_cursor, ends = 0, []
    for section in sections:
        char_cursor += len(section["text"]) + 2
        ends.append(bisect_left(starts, char_cursor))
    if not ends or ends[-1] != len(encoded.ids):
        raise ValueError(f"Bad token offsets for {paper_id}")
    return {"id": paper_id, "sections": sections, "n_tokens": len(encoded.ids),
            "token_ids": encoded.ids, "section_ends": ends,
            "body_sha256": hashlib.sha256(normalize(body).encode()).hexdigest()}


@contextmanager
def open_split(source, member):
    if source.is_dir():
        with (source / member).open("rb") as lines:
            yield lines
        return
    with zipfile.ZipFile(source) as archive:
        paths = [p for p in archive.namelist()
                 if PurePosixPath(p).name == member and "__MACOSX" not in PurePosixPath(p).parts]
        if len(paths) != 1:
            raise ValueError(f"Expected one {member} in {source}; got {paths}")
        with archive.open(paths[0]) as member_file, io.BufferedReader(member_file, 1024 * 1024) as lines:
            yield lines


def candidates(source, split, seed, capacity):
    heap = []
    seen_lines, missing_ids = 0, 0
    split_sha = hashlib.sha256()
    with open_split(source, MEMBERS[split]) as lines:
        for line_number, line in enumerate(lines, 1):
            seen_lines = line_number
            split_sha.update(line)
            match = ID_PATTERN.search(line)
            if not match:
                missing_ids += 1
                continue
            paper_id = json.loads(match.group(1))
            rank = int.from_bytes(hashlib.sha256(f"{seed}|{split}|{paper_id}".encode()).digest(), "big")
            # Minus signs make the least-preferred retained ID the heap root.
            key = (-rank, -line_number)
            if len(heap) < capacity:
                heapq.heappush(heap, (*key, line))
            elif key > heap[0][:2]:
                heapq.heapreplace(heap, (*key, line))
    heap.sort(reverse=True)
    return heap, {"rows": seen_lines, "missing_id": missing_ids, "sha256": split_sha.hexdigest()}


def select(source, split, seed, target, by_tokens, tokenizer, reserved):
    count = max(64, math.ceil(target * 1.1)) if not by_tokens else max(256, target // 2300)
    while True:
        rows, meta = candidates(source, split, seed, count)
        seen_ids, seen_hashes = (set(s) for s in reserved)
        selected, total, audit = [], 0, Counter()
        excluded = []
        for _, _, line in rows:
            item = json.loads(line)
            row_audit = Counter()
            sections = clean(item, row_audit)
            audit.update(row_audit)
            if not sections:
                audit["empty_bodies_excluded"] += 1
                excluded.append([item["article_id"], "empty body"])
                continue
            paper = tokenize(item["article_id"], sections, tokenizer)
            if paper["id"] in seen_ids or paper["body_sha256"] in seen_hashes:
                audit["duplicate_ids_or_bodies_excluded"] += 1
                excluded.append([paper["id"], "duplicated id or normalized body"])
                continue
            if paper["n_tokens"] < 10:
                audit["zero_ten_percent_allowance_excluded"] += 1
                excluded.append([paper["id"], "fewer than ten student tokens"])
                continue
            paper["cleaning"] = dict(row_audit)
            seen_ids.add(paper["id"])
            seen_hashes.add(paper["body_sha256"])
            selected.append(paper)
            total += paper["n_tokens"] if by_tokens else 1
            if total >= target:
                return selected, meta, {"counts": dict(audit), "excluded": excluded}
        if len(rows) < count:
            raise ValueError(f"Insufficient eligible {split} data for {target}")
        count *= 2


def write_jsonl(path, papers):
    with path.open("w", encoding="utf-8") as out:
        for paper in papers:
            print(json.dumps(paper, ensure_ascii=False, separators=(",", ":")), file=out)


def summary(papers, sha):
    lengths = sorted(p["n_tokens"] for p in papers)
    return {"papers": len(papers), "tokens": sum(lengths), "sha256": sha,
            "token_length_quantiles_nearest_rank": {str(q): lengths[max(0, math.ceil(len(lengths)*q)-1)]
                                                   for q in (0, .1, .25, .5, .75, .9, 1)},
            "ids": [p["id"] for p in papers]}


def build(source, out, tokenizer, config):
    all_papers, population, skips = {}, {}, {}
    reserved = set(), set()
    for split, target in [("validation", config["validation_count"]), ("test", config["test_count"]),
                          ("main", config["main_tokens"])]:
        print(f"Scanning {split} for {target:,} {'tokens' if split == 'main' else 'papers'}", flush=True)
        papers, population[split], skips[split] = select(
            source, split, config["seed"], target, split == "main", tokenizer, reserved)
        reserved[0].update(p["id"] for p in papers)
        reserved[1].update(p["body_sha256"] for p in papers)
        all_papers[split] = papers
    main = all_papers["main"]
    pilot_count, tokens = 0, 0
    while tokens < config["pilot_tokens"]:
        tokens += main[pilot_count]["n_tokens"]
        pilot_count += 1
    if pilot_count < config["timing_count"]:
        raise ValueError("Timing subset is larger than the pilot")
    all_papers["pilot"] = main[:pilot_count]
    all_papers["timing"] = main[:config["timing_count"]]
    headings = Counter(s["heading"] for p in main for s in p["sections"])
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        reports = {}
        for key, papers in all_papers.items():
            p = tmp / f"{key}.jsonl"
            write_jsonl(p, papers)
            reports[key] = summary(papers, digest(p))
        (tmp / "headings.json").write_text(json.dumps(dict(headings.most_common()), indent=2) + "\n")
        audit_ids = sorted((p["id"] for p in main),
                           key=lambda pid: hashlib.sha256(f"{config['seed']}|source-audit|{pid}".encode()).digest())[:20]
        (tmp / "audit_ids.json").write_text(json.dumps(audit_ids, indent=2) + "\n")
        manifest = {"config": config, "population": population, "data": reports, "cleaning": skips,
                    "audit_ids": audit_ids,
                    "source_url": ARCHIVE_URL if source.is_file() else None,
                    "archive_sha256": ARCHIVE_SHA if source.is_file() else None,
                    "section_boundary_rule": "join texts with double newline; attribute tokens by start character, separators to preceding section",
                    "sampling": "ascending SHA256(seed|split|article_id), source line breaks ties; validation then test then train get duplicate precedence",
                    "cleaning_rule": "use sections in order; discard exact normalized abstract/bibliography heading variants, remove exact normalized sentence-aligned leading abstract; never use article_text fallback"}
        for artifact in tmp.iterdir():
            artifact.replace(out / artifact.name)
        marker = tmp / "manifest.json"
        marker.write_text(json.dumps(manifest, indent=2) + "\n")
        marker.replace(out / marker.name)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--raw-dir", type=Path, help="Existing train.txt, val.txt and test.txt from the original archive")
    parser.add_argument("--seed", type=int, default=8504)
    parser.add_argument("--main-tokens", type=int, default=10_000_000)
    parser.add_argument("--pilot-tokens", type=int, default=2_500_000)
    parser.add_argument("--timing-count", type=int, default=20)
    parser.add_argument("--validation-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=300)
    parser.add_argument("--student-revision", choices=[GPT2_REV], default=GPT2_REV)
    args = parser.parse_args()
    if min(args.main_tokens, args.pilot_tokens, args.timing_count, args.validation_count, args.test_count) < 1 or args.main_tokens < args.pilot_tokens:
        parser.error("All counts must be positive, and pilot_tokens must be <= main_tokens")
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.out.parent / "raw-cache"
    cache.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer, __version__ as tokenizer_version
    config = {k: v for k, v in vars(args).items() if k not in {"out", "cache", "raw_dir"}}
    config.update(student=STUDENT, tokenizer_sha256=TOKENIZER_SHA, tokenizer_version=tokenizer_version,
                  supplied_raw_dir=str(args.raw_dir.resolve()) if args.raw_dir else None, preparation_version=1)
    with (args.out / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = args.out / "manifest.json"
        if marker.exists():
            if json.loads(marker.read_text())["config"] != config:
                raise ValueError("This directory holds a different freeze; select a fresh output directory")
            print(f"Reusing frozen sample in {args.out}")
            return
        source = args.raw_dir or fetch(cache, "arxiv-dataset.zip", ARCHIVE_URL, ARCHIVE_SHA)
        tokenizer_path = fetch(cache, "tokenizer.json", f"https://huggingface.co/{STUDENT}/resolve/{GPT2_REV}/tokenizer.json", TOKENIZER_SHA)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        started = time.monotonic()
        reports = build(source, args.out, tokenizer, config)
        for split, stats in reports.items():
            print(f"{split} {stats['papers']} papers {stats['tokens']} tokens")
        print(f"Prepared in {time.monotonic()-started:.1f}s")


if __name__ == "__main__":
    main()
