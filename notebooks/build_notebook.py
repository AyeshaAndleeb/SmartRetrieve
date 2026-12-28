"""Regenerates SmartRetrieve.ipynb, so the notebook can be reviewed as plain text."""

from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


md("""
# SmartRetrieve: cost-aware adaptive retrieval

**Question.** Can a model's own uncertainty tell us when it needs to search?

A small instruct model answers short factual questions with and without Wikipedia passages.
Since both answers are logged for every question, any rule for *when to search* can be replayed exactly.

| # | Method | Decides from |
|---|---|---|
| 1 | Never search | nothing |
| 2 | Always search | nothing |
| 3 | Search when unsure | token probability, entropy, answer consistency |
| 4 | Trained classifier | question text, with or without the three signals |

**Protocol.** 1,200 train, 600 validation and 1,200 test questions from PopQA, TriviaQA and NQ-Open.
The classifier is fitted on train, thresholds are chosen on validation, and test is only scored.

**To run:** `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. No token or sign-in is needed.
If the session drops, run all again; finished batches are kept as long as the runtime is alive.
""")

md("## 1. Setup")
code("""
import os, subprocess, sys
from pathlib import Path

CONFIG = "configs/main.json"
REPO = "https://github.com/AyeshaAndleeb/SmartRetrieve"


def run(*command):
    \"\"\"Run a command, stream its output, and stop the notebook if it fails.\"\"\"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", env=env)
    for line in process.stdout:
        print(line, end="")
    if process.wait() != 0:
        raise RuntimeError(f"failed: {' '.join(command)}")


if not Path("configs/main.json").is_file():
    if Path("SmartRetrieve/.git").is_dir():
        run("git", "-C", "SmartRetrieve", "pull", "-q", "--ff-only")
    else:
        run("git", "clone", "-q", "--depth", "1", REPO)
    os.chdir("SmartRetrieve")
sys.path.insert(0, os.getcwd())
run(sys.executable, "-m", "pip", "install", "-q", "PyStemmer", "pytest", "transformers>=4.56")

import torch, transformers
if not torch.cuda.is_available() and not os.environ.get("SMARTRETRIEVE_ALLOW_CPU"):
    raise RuntimeError("No GPU found. Runtime > Change runtime type > T4 GPU, then Run all again.")
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("torch", torch.__version__, "| transformers", transformers.__version__)
""")

md("""
## 2. Unit tests

These cover the places where a quiet bug would change the conclusions: answer matching, split leakage,
threshold tuning, token accounting, and padding effects on the uncertainty signals.
""")
code('run(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore")')

md("""
## 3. Data

PopQA has one public split, so it is divided by subject name; identical questions about different entities are merged.
 For TriviaQA and NQ-Open, test questions come from
the official validation split and everything else from the official train split.
""")
code("""
import pandas as pd
from smartretrieve.pipeline import Experiment, read_json, read_jsonl

pd.set_option("display.max_colwidth", 90)
experiment = Experiment(CONFIG)
splits = experiment.splits

groups = {s: {(r["dataset"], r["group"]) for r in rows} for s, rows in splits.items()}
assert not groups["train"] & groups["test"], "train/test leakage"
assert not groups["validation"] & groups["test"], "validation/test leakage"
assert not groups["train"] & groups["validation"], "train/validation leakage"
texts = [r["question"].lower() for rows in splits.values() for r in rows]
assert len(texts) == len(set(texts)), "a question appears twice"
print("no shared entities, no repeated questions")

train = pd.DataFrame(splits["train"])
train.groupby("dataset").head(2)[["dataset", "question", "answers"]]
""")

md("""
## 4. The three signals on a few questions

All signals are oriented so that **higher means less certain**:

- **token probability**: one minus the geometric-mean probability of the answer tokens
- **entropy**: mean entropy of the next-token distribution over the answer
- **consistency**: one minus the mean token-F1 between the greedy answer and the sampled answers

The first two questions are well known. The last two ask about things that do not exist, so no answer can be right.
This is a look at behaviour, not evidence.
""")
code("""
from smartretrieve.signals import SIGNALS, signal_matrix

generator = experiment.generator
probes = ["What is the capital of France?", "Who wrote Romeo and Juliet?",
          "Who directed the 1987 film The Glass Orchard of Veldt?", "What is the capital of Norlavia?"]
drafts = generator.draft(probes)
samples = generator.sample(probes, experiment.config["n_samples"], seed=0)
signals = signal_matrix([{"draft": d, "samples": s} for d, s in zip(drafts, samples)])

table = pd.DataFrame(signals.round(3), columns=SIGNALS)
table.insert(0, "question", probes)
table.insert(1, "answer", [d["answer"] for d in drafts])
table["samples"] = [" | ".join(s["answers"]) for s in samples]
table
""")

md("""
### Checks on the real model

Unit tests use a toy network. The same properties are checked here on the actual model.
Half precision and padding can shift scores slightly, so agreement is reported rather than assumed.
""")
code("""
questions = [r["question"] for r in splits["train"][:16]]
batched = generator.draft(questions)
single = [generator.draft([q])[0] for q in questions]
same = sum(a["answer"] == b["answer"] for a, b in zip(batched, single))
shift = max(abs(a["mean_entropy"] - b["mean_entropy"]) for a, b in zip(batched, single))
repeat = [generator.sample(questions[:4], 3, seed=1) for _ in range(2)]

print(f"batched and single answers agree on {same}/{len(questions)}; largest entropy shift {shift:.3f}")
print("sampling repeats with a fixed seed:", repeat[0] == repeat[1])
print("signals are finite:", bool(pd.DataFrame(signal_matrix(
    [{"draft": d, "samples": {"answers": [d["answer"]]}} for d in batched])).notna().all().all()))
del generator
experiment._generator = None
torch.cuda.empty_cache()
""")

md("""
## 5. Small end-to-end run first

A 135M model on 78 questions. It only shows that every stage works; its numbers mean nothing.
""")
code("""
run(sys.executable, "-m", "smartretrieve.pipeline", "--config", "configs/smoke.json")
""")

md("""
## 6. Full experiment

**Retrieval.** BM25 over 5.2 million Wikipedia abstracts (2017), five passages per question.
Cached passages are used if they are in the repository; otherwise the index is downloaded here (1.7 GB).

**Generation.** For each question: one greedy answer without search, five samples at temperature 0.7, and one greedy
answer with passages.
""")
code("""
for stage in ("prepare", "retrieve", "generate"):
    run(sys.executable, "-m", "smartretrieve.pipeline", "--config", CONFIG, "--stage", stage)
""")
md("Latency is measured separately with one question at a time, because batched timings would flatter every method.")
code("""
run(sys.executable, "-m", "smartretrieve.pipeline", "--config", CONFIG, "--stage", "latency")
""")

md("""
## 7. Results

Thresholds maximise validation accuracy minus 0.1 per search: a search must raise the chance of a correct answer
by at least ten points to be worth it. Other prices are in the sensitivity table.
Brackets are 95% bootstrap intervals over questions, paired across methods.
""")
code("""
from IPython.display import Image, Markdown, display

run(sys.executable, "-m", "smartretrieve.pipeline", "--config", CONFIG, "--stage", "analyse")
out = experiment.out
results = read_json(out / "results.json")
display(Markdown((out / "tables.md").read_text(encoding="utf-8")))
""")

md("### Accuracy against cost\n\nA method is useful only if it sits above the dashed line, which is random searching at the same rate.")
code("""
display(Image(str(out / "accuracy_vs_cost.png"), width=900))
display(Image(str(out / "routing_curves.png"), width=600))
""")

md("""
### Does uncertainty track need?

Test questions sorted by the combined signal and cut into five equal groups. If uncertainty is informative, accuracy
without search should fall from group 1 to 5. The gain from searching matters more: a question can be uncertain
and still not be helped by search.
""")
code("""
from smartretrieve.evaluate import outcomes
from smartretrieve.signals import RankCombiner

rows = {s: read_jsonl(out / f"generations_{s}.jsonl") for s in ("train", "test")}
score = RankCombiner().fit(signal_matrix(rows["train"])).score(signal_matrix(rows["test"]))
result = outcomes(rows["test"])
frame = pd.DataFrame({"uncertainty": score, "without search": result["closed"]["accuracy"],
                      "with search": result["open"]["accuracy"]})
frame["group (1 = most certain)"] = pd.qcut(frame["uncertainty"].rank(method="first"), 5, labels=range(1, 6))
summary = frame.groupby("group (1 = most certain)", observed=True)[["without search", "with search"]].mean()
summary["gain from search"] = summary["with search"] - summary["without search"]
(100 * summary).round(1)
""")
code('display(Image(str(out / "ablation.png"), width=640))')

md("""
### What the intervals support

Each line is read from the 95% interval, so nothing here is worded by hand.
""")
code("""
from smartretrieve.evaluate import NAMES


def verdict(r):
    if r["low"] > 0:
        return "higher"
    return "lower" if r["high"] < 0 else "no clear difference"


pd.DataFrame([{
    "method": NAMES[name],
    "searches saved vs always": f"{100 * (1 - r['search_rate']['mean']):.0f}%",
    "accuracy vs always": verdict(r["accuracy_minus_always"]),
    "accuracy vs never": verdict(r["accuracy_minus_never"]),
    "accuracy vs random at same rate": verdict(r["accuracy_minus_random"]),
} for name, r in results["main"].items() if name not in ("never", "always")])
""")

md("### Failure examples\n\nDrawn at random with the fixed seed, not picked by hand.")
code('display(Markdown((out / "failures.md").read_text(encoding="utf-8")))')

md("## 8. Save\n\nDownloads one zip with all generations, tables and figures.")
code("""
import shutil

bundle = Path("bundle")
shutil.rmtree(bundle, ignore_errors=True)
for folder in (out, experiment.splits_path.parent):
    shutil.copytree(folder, bundle / folder)
archive = shutil.make_archive("smartretrieve_results", "zip", bundle)
shutil.rmtree(bundle)
print(archive, f"{os.path.getsize(archive) / 1e6:.1f} MB")
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    print("Not on Colab: take the file from the path above.")
""")

notebook = nbf.v4.new_notebook(cells=CELLS)
notebook.metadata = {
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}
for number, cell in enumerate(notebook.cells):
    cell.id = f"cell-{number:02d}"
path = Path(__file__).with_name("SmartRetrieve.ipynb")
nbf.validate(notebook)
nbf.write(notebook, path)
print("wrote", path)
