"""Run the experiment: python -m smartretrieve.pipeline --config configs/main.json [--stage all]

Every stage writes to disk and resumes, so an interrupted Colab session loses little work.
"""

import argparse
import json
import os
import platform
import random
import sys
from pathlib import Path

from . import data, evaluate, plots, tables
from .retrieval import WikipediaRetriever

STAGES = ("prepare", "retrieve", "generate", "latency", "analyse")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Experiment:
    def __init__(self, config_path):
        self.config = read_json(config_path)
        self.out = Path(self.config["output_dir"])
        self.splits_path = Path(self.config["data_dir"]) / "splits.json"
        self.cache_path = Path(self.config["data_dir"]) / "wiki_cache.jsonl.gz"
        self._splits = self._generator = None

    # -- data ---------------------------------------------------------------
    def prepare(self):
        """Build the splits. If ids were already saved, check that they are reproduced."""
        c = self.config
        self._splits = data.build(c["datasets"], c["sizes"], c["seed"])
        ids = {s: [r["id"] for r in rows] for s, rows in self._splits.items()}
        if self.splits_path.exists():
            if read_json(self.splits_path) != ids:
                raise RuntimeError(f"{self.splits_path} does not match the splits built now")
        else:
            write_json(self.splits_path, ids)
        print({s: len(v) for s, v in ids.items()})

    @property
    def splits(self):
        if self._splits is None:
            self.prepare()
        return self._splits

    def retriever(self, offline=False):
        return WikipediaRetriever(self.cache_path, offline=offline,
                                  index_dir=os.environ.get("SMARTRETRIEVE_INDEX"),
                                  **self.config["retrieval"])

    def retrieve(self):
        """Fill the passage cache. With the committed cache this needs no download."""
        self.retriever().fill([r["question"] for s in data.SPLITS for r in self.splits[s]])

    # -- model --------------------------------------------------------------
    @property
    def generator(self):
        if self._generator is None:
            from .model import Generator
            m = self.config["model"]
            self._generator = Generator(m["name"], m["revision"], m["max_new_tokens"], m["temperature"])
        return self._generator

    def _check_config(self):
        """Refuse to mix generations made under different settings."""
        saved = self.out / "generation_config.json"
        keys = ("model", "n_samples", "batch_size", "sizes", "seed", "datasets", "retrieval")
        current = {k: self.config[k] for k in keys}
        if saved.exists() and read_json(saved) != current:
            raise RuntimeError(f"{self.out} holds generations from another config; use a new output_dir")
        write_json(saved, current)

    def generate(self):
        self._check_config()
        c, retriever = self.config, self.retriever(offline=True)
        for split_number, split in enumerate(data.SPLITS):
            path = self.out / f"generations_{split}.jsonl"
            done = {r["id"] for r in read_jsonl(path)}
            rows = sorted(self.splits[split], key=lambda r: (len(r["question"]), r["id"]))
            for start in range(0, len(rows), c["batch_size"]):
                batch = rows[start:start + c["batch_size"]]
                if all(r["id"] in done for r in batch):
                    continue
                questions = [r["question"] for r in batch]
                found = [retriever.retrieve(q) for q in questions]
                drafts = self.generator.draft(questions)
                samples = self.generator.sample(
                    questions, c["n_samples"], c["seed"] + 1_000_000 * split_number + start)
                opened = self.generator.answer_with(questions, [f["passages"] for f in found])
                lines = [json.dumps({
                    "id": r["id"], "dataset": r["dataset"], "question": r["question"],
                    "answers": r["answers"], "draft": d, "samples": s, "open": o,
                    "titles": [p["title"] for p in f["passages"]],
                    "retrieval_seconds": f["seconds"],
                }, ensure_ascii=False) + "\n"
                    for r, f, d, s, o in zip(batch, found, drafts, samples, opened)]
                with path.open("a", encoding="utf-8") as handle:
                    handle.write("".join(lines))
                print(f"{split}: {min(start + c['batch_size'], len(rows))}/{len(rows)}", flush=True)

    def latency(self):
        """Mean seconds per component at batch size 1 on randomly chosen validation questions."""
        c, g, retriever = self.config, self.generator, self.retriever(offline=True)
        rows = random.Random(c["seed"]).sample(self.splits["validation"], c["latency_questions"])
        times = {"draft": [], "samples": [], "open": []}
        for i, row in enumerate([rows[0]] + rows):  # the first pass is a warm-up
            q = [row["question"]]
            passages = [retriever.retrieve(q[0])["passages"]]
            measured = {"draft": g.timed(g.draft, q)[1],
                        "samples": g.timed(g.sample, q, c["n_samples"], c["seed"])[1],
                        "open": g.timed(g.answer_with, q, passages)[1]}
            if i:
                for name, seconds in measured.items():
                    times[name].append(seconds)
        import torch
        import transformers
        device = torch.cuda.get_device_name(0) if g.device == "cuda" else f"CPU ({platform.machine()})"
        write_json(self.out / "timing.json", {
            **{name: sum(v) / len(v) for name, v in times.items()},
            "n_questions": len(rows), "device": device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version()})

    # -- analysis -----------------------------------------------------------
    def analyse(self):
        rows = {s: read_jsonl(self.out / f"generations_{s}.jsonl") for s in data.SPLITS}
        for split, items in rows.items():
            expected = self.config["sizes"][split] * len(self.config["datasets"])
            if len({r["id"] for r in items}) != expected or len(items) != expected:
                raise RuntimeError(f"{split}: {len(items)} generations, expected {expected}")
        timing_path = self.out / "timing.json"
        timing = read_json(timing_path) if timing_path.exists() else None
        results = evaluate.analyse(rows, self.config, timing)
        write_json(self.out / "results.json", results)
        plots.accuracy_vs_cost(results, self.out / "accuracy_vs_cost.png")
        plots.routing_curves(results, self.out / "routing_curves.png")
        plots.ablation(results, self.out / "ablation.png")
        text = tables.all_tables(results)
        (self.out / "tables.md").write_text(text, encoding="utf-8")
        (self.out / "failures.md").write_text(tables.failure_page(results), encoding="utf-8")
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    experiment = Experiment(args.config)
    for stage in STAGES if args.stage == "all" else (args.stage,):
        print(f"== {stage}", flush=True)
        getattr(experiment, stage)()


if __name__ == "__main__":
    main()
