"""BM25 retrieval over 5.2 million Wikipedia article abstracts, with an on-disk cache.

Corpus and index: `Comet/wikipedia-2017-bm25` (2017 dump, k1=0.9, b=0.4, CC BY-SA 3.0).
The index is stored as a sparse matrix of precomputed term scores. It is memory-mapped,
so searching needs little RAM. Only the question is used, never the gold answer.

A fixed snapshot replaces the live Wikipedia API because anonymous API access is limited
to a few requests per minute and live search results change over time.
"""

import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

REPO = "Comet/wikipedia-2017-bm25"
REVISION = "82673966c579b62214284e047f71dd8c2f28874a"
# The stop-word list used by bm25s, the library that built the index.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)


def query_terms(question, stem):
    """Lower-case words of two or more characters, minus stop words, stemmed, unique."""
    tokens = re.findall(r"(?u)\b\w\w+\b", question.lower())
    return list(dict.fromkeys(stem(t) for t in tokens if t not in STOPWORDS))


class WikipediaIndex:
    def __init__(self, folder=None):
        if folder is None:
            from huggingface_hub import snapshot_download
            folder = snapshot_download(REPO, repo_type="dataset", revision=REVISION)
        import Stemmer
        self.folder = Path(folder)
        self.stem = Stemmer.Stemmer("english").stemWord
        self.values, self.docs = (np.load(self.folder / f"{n}.csc.index.npy", mmap_mode="r")
                                  for n in ("data", "indices"))
        self.starts = np.load(self.folder / "indptr.csc.index.npy")
        self.vocab = json.loads((self.folder / "vocab.index.json").read_text(encoding="utf-8"))
        self.n_docs = json.loads((self.folder / "params.index.json").read_text())["num_docs"]
        self._shards = None

    def search(self, question, k):
        """Row numbers of the k best documents, best first. Ties go to the lower row number."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in query_terms(question, self.stem):
            token = self.vocab.get(term)
            if token is not None:
                span = slice(self.starts[token], self.starts[token + 1])
                scores[self.docs[span]] += self.values[span]
        # torch.topk is several times faster than np.partition on this array.
        cutoff = float(torch.topk(torch.from_numpy(scores), min(k, self.n_docs)).values[-1])
        if cutoff <= 0:  # fewer than k documents match
            cutoff = np.nextafter(np.float32(0), np.float32(1))
        candidates = np.flatnonzero(scores >= cutoff)
        return candidates[np.lexsort((candidates, -scores[candidates]))][:k].tolist()

    def passages(self, rows):
        """{row number: {'title', 'text'}} for the given documents."""
        import pyarrow.parquet as pq
        if self._shards is None:
            files = sorted(self.folder.glob("corpus_*.parquet"))
            ends = np.cumsum([pq.ParquetFile(f).metadata.num_rows for f in files])
            if ends[-1] != self.n_docs:
                raise RuntimeError(f"corpus has {ends[-1]} rows but the index has {self.n_docs}")
            self._shards = files, ends
        files, ends = self._shards
        found = {}
        by_shard = {}
        for row in rows:
            by_shard.setdefault(int(np.searchsorted(ends, row, side="right")), []).append(row)
        for shard, members in sorted(by_shard.items()):
            table = pq.read_table(files[shard], columns=["id", "title", "text"])
            first = ends[shard] - table.num_rows
            for row in members:
                record = table.slice(int(row - first), 1).to_pylist()[0]
                if record["id"] != row:
                    raise RuntimeError(f"corpus row {row} has id {record['id']}")
                found[row] = {"title": record["title"], "text": record["text"]}
        return found


class WikipediaRetriever:
    """Question -> passages, answered from the cache file whenever possible."""

    def __init__(self, cache_path=None, top_k=5, max_words=120, offline=False, index_dir=None):
        self.settings = {"top_k": top_k, "max_words": max_words}
        self.offline, self.index_dir = offline, index_dir
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            with gzip.open(self.cache_path, "rt", encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    self.cache[entry["key"]] = entry

    def key(self, question):
        raw = json.dumps([question, self.settings, REVISION], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def fill(self, questions, index=None):
        """Search for every question that is not cached yet and save the cache."""
        todo = [q for q in dict.fromkeys(questions) if self.key(q) not in self.cache]
        print(f"{len(questions) - len(todo)} cached, {len(todo)} to search", flush=True)
        if not todo:
            return
        if self.offline:
            raise KeyError(f"not in cache (offline mode): {todo[0]!r}")
        index = index or WikipediaIndex(self.index_dir)
        index.search(todo[0], 1)  # warm-up, not timed
        hits, seconds = [], []
        for i, question in enumerate(todo, 1):
            start = time.perf_counter()
            hits.append(index.search(question, self.settings["top_k"]))
            seconds.append(time.perf_counter() - start)
            if i % 200 == 0:
                print(f"searched {i}/{len(todo)}", flush=True)
        found = index.passages(sorted({row for rows in hits for row in rows}))
        for question, rows, elapsed in zip(todo, hits, seconds):
            key = self.key(question)
            self.cache[key] = {
                "key": key, "seconds": round(elapsed, 4),
                "passages": [{"title": found[r]["title"],
                              "text": " ".join(found[r]["text"].split()[:self.settings["max_words"]])}
                             for r in rows]}
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(self.cache_path, "wt", encoding="utf-8") as f:
                for entry in self.cache.values():
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def retrieve(self, question):
        if self.key(question) not in self.cache:
            self.fill([question])
        return self.cache[self.key(question)]
