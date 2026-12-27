import json

import numpy as np
import pytest

from smartretrieve.retrieval import WikipediaIndex, WikipediaRetriever, query_terms

DOCS = [{"title": "Baton Rouge", "text": "Baton Rouge is the capital of Louisiana."},
        {"title": "Cat", "text": "Cats sleep a lot."},
        {"title": "Paris", "text": "Paris is the capital of France."}]


@pytest.fixture
def index_dir(tmp_path):
    """A three-document index in the same file layout as the real one."""
    pytest.importorskip("Stemmer")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    vocab = {"capit": 0, "louisiana": 1, "cat": 2, "franc": 3}
    columns = [[(0, 0.5), (2, 0.5)], [(0, 2.0)], [(1, 2.0)], [(2, 2.0)]]
    flat = [cell for column in columns for cell in column]
    np.save(tmp_path / "data.csc.index.npy", np.array([v for _, v in flat], np.float32))
    np.save(tmp_path / "indices.csc.index.npy", np.array([d for d, _ in flat], np.int32))
    np.save(tmp_path / "indptr.csc.index.npy", np.cumsum([0] + [len(c) for c in columns]))
    (tmp_path / "vocab.index.json").write_text(json.dumps(vocab))
    (tmp_path / "params.index.json").write_text(json.dumps({"num_docs": 3}))
    records = [{"id": i, **doc} for i, doc in enumerate(DOCS)]
    pq.write_table(pa.Table.from_pylist(records[:2]), tmp_path / "corpus_0000.parquet")
    pq.write_table(pa.Table.from_pylist(records[2:]), tmp_path / "corpus_0001.parquet")
    return tmp_path


def test_query_terms_are_clean_and_unique():
    assert query_terms("The capital of the Capital, a X?", str) == ["capital"]


def test_search_ranks_the_right_document_first(index_dir):
    index = WikipediaIndex(index_dir)
    assert index.search("What is the capital of Louisiana?", 5) == [0, 2]
    assert index.search("capital of France", 1) == [2]
    assert index.search("zzz unknown words", 5) == []


def test_passages_are_read_from_the_right_shard(index_dir):
    assert WikipediaIndex(index_dir).passages([0, 2]) == {0: DOCS[0], 2: DOCS[2]}


def test_cache_round_trip_and_offline_mode(index_dir, tmp_path):
    path = tmp_path / "cache" / "wiki.jsonl.gz"
    online = WikipediaRetriever(path, index_dir=index_dir)
    first = online.retrieve("capital of France")
    assert first["passages"][0]["title"] == "Paris" and first["seconds"] >= 0
    offline = WikipediaRetriever(path, offline=True)
    assert offline.retrieve("capital of France") == first
    with pytest.raises(KeyError):
        offline.retrieve("never seen")


def test_passages_are_cut_to_max_words(index_dir):
    passage = WikipediaRetriever(max_words=2, index_dir=index_dir).retrieve("Louisiana")["passages"][0]
    assert passage == {"title": "Baton Rouge", "text": "Baton Rouge"}


def test_cache_key_depends_on_settings():
    assert WikipediaRetriever(top_k=3).key("q") != WikipediaRetriever(top_k=5).key("q")
