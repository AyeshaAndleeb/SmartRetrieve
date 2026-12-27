"""Load PopQA, TriviaQA and NQ-Open at pinned revisions and build disjoint splits.

PopQA ships only one public split, so it is partitioned by *subject name*: no name
appears in two of our splits. Different entities can share a name ("Who is the author
of Gold?"), which makes the question ambiguous, so identical questions are merged and
any of their answers is accepted. For TriviaQA and NQ-Open, our train and
validation questions come from the official train split and our test questions
from the official validation split.
"""

import json
import random

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from .metrics import normalize

REVISIONS = {
    "popqa": ("akariasai/PopQA", "098765c79ea10a2cb19c828324e33281b8336ec0"),
    "triviaqa": ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"),
    "nq": ("google-research-datasets/nq_open", "5dd9790a83002ad084ddeb7c420dc716852c6f28"),
}
SPLITS = ("train", "validation", "test")


def _read(dataset, prefix, suffix, columns=None):
    repo, revision = REVISIONS[dataset]
    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
    files = sorted(f for f in files if f.startswith(prefix) and f.endswith(suffix))
    if not files:
        raise FileNotFoundError(f"no {prefix}*{suffix} in {repo}")
    paths = [hf_hub_download(repo, f, repo_type="dataset", revision=revision) for f in files]
    if suffix == ".tsv":
        return pd.concat([pd.read_csv(p, sep="\t", keep_default_na=False) for p in paths], ignore_index=True)
    return pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)


def merge_popqa(records):
    """Merge identical questions and pool their answers."""
    merged = {}
    for r in sorted(records, key=lambda r: r["id"]):
        answers = json.loads(r["possible_answers"])
        row = merged.setdefault(normalize(r["question"]), {
            "id": f"popqa-{r['id']}",
            "dataset": "popqa",
            "question": r["question"],
            "answers": [],
            "group": normalize(r["subj"]),
            "source": "any",
        })
        row["answers"] = list(dict.fromkeys(row["answers"] + answers))
    return list(merged.values())


def load_popqa():
    return merge_popqa(_read("popqa", "", ".tsv").to_dict("records"))


def load_triviaqa():
    rows = []
    for source in ("train", "validation"):
        df = _read("triviaqa", f"rc.nocontext/{source}", ".parquet",
                   ["question", "question_id", "answer"])
        for r in df.itertuples():
            answers = list(dict.fromkeys([r.answer["value"], *r.answer["aliases"]]))
            rows.append({
                "id": f"triviaqa-{r.question_id}",
                "dataset": "triviaqa",
                "question": r.question,
                "answers": answers,
                "group": normalize(r.question),
                "source": source,
            })
    return rows


def load_nq():
    rows = []
    for source in ("train", "validation"):
        df = _read("nq", f"nq_open/{source}", ".parquet")
        for i, r in enumerate(df.itertuples()):
            rows.append({
                "id": f"nq-{source}-{i}",
                "dataset": "nq",
                "question": r.question,
                "answers": list(r.answer),
                "group": normalize(r.question),
                "source": source,
            })
    return rows


LOADERS = {"popqa": load_popqa, "triviaqa": load_triviaqa, "nq": load_nq}


def make_splits(rows, sizes, seed):
    """Sample splits with no group (entity or normalised question) shared between them."""
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    used, seen_ids, splits = {}, set(), {}
    # Test is filled first, so changing the train size never changes the test set.
    for split in ("test", "validation", "train"):
        allowed = ("any", "validation") if split == "test" else ("any", "train")
        chosen = []
        for row in rows:
            if len(chosen) == sizes[split]:
                break
            if row["source"] not in allowed or row["id"] in seen_ids:
                continue
            if used.get(row["group"], split) != split:
                continue
            used[row["group"]] = split
            seen_ids.add(row["id"])
            chosen.append(row)
        if len(chosen) < sizes[split]:
            raise ValueError(f"only {len(chosen)} rows for {split}, wanted {sizes[split]}")
        splits[split] = chosen
    return splits


def build(datasets, sizes, seed):
    """Return {split: [question rows]} pooled over datasets."""
    pooled = {s: [] for s in SPLITS}
    for name in datasets:
        splits = make_splits(LOADERS[name](), sizes, seed)
        for split in SPLITS:
            pooled[split] += [{**r, "split": split} for r in splits[split]]
    return pooled
