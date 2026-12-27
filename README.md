# SmartRetrieve: Cost-Aware Adaptive Retrieval for LLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AyeshaAndleeb/SmartRetrieve/blob/main/notebooks/SmartRetrieve.ipynb)

**Can a model's uncertainty tell us when it needs to search?**

Searching before every answer costs tokens and time, and irrelevant passages can turn a right answer into a wrong one.
Never searching leaves the model with only what it memorised. This project measures how well simple signals choose
between the two for a small open model on short factual questions.

## Results

*Pending. This section stays empty until the full GPU run has finished.*

## Methods compared

| Method | Decides from | Paid before deciding |
|---|---|---|
| Never search | – | – |
| Always search | – | – |
| Unsure: token probability | geometric-mean probability of the greedy answer | 1 draft |
| Unsure: entropy | mean next-token entropy over the greedy answer | 1 draft |
| Unsure: answer consistency | token-F1 between the greedy answer and 5 samples | 1 draft + 5 samples |
| Unsure: all three | mean train-set percentile rank of the three signals | 1 draft + 5 samples |
| Classifier: question only | logistic regression on TF-IDF and surface features | – |
| Classifier: question + signals | the same, plus the three signals | 1 draft + 5 samples |

The classifier learns to predict *"searching turns a wrong answer into a right one"*, not merely *"the answer is wrong"*.

## Experimental design

- **Model.** `Qwen2.5-1.5B-Instruct`, greedy decoding, half precision on one T4.
- **Data.** PopQA, TriviaQA and NQ-Open, with 400 train, 200 validation and 400 test questions each. PopQA is split by
  subject name, and identical questions about different entities are merged. For the other two, test questions come from the official validation split.
- **Retrieval.** BM25 over 5.2 million Wikipedia abstracts (2017 snapshot), top 5 passages, cached on disk.
- **Replay.** Answers with and without search are generated for every question, so each policy is evaluated exactly
  rather than simulated.
- **Tuning.** A threshold maximises validation accuracy − 0.1 × search rate. The price of 0.1 was fixed before any
  result was seen, and results for prices from 0.02 to 0.3 are also reported. Test data is never used for a choice.
- **Fair comparison.** Every policy is also compared with random searching at the same rate. Beating "never search"
  is easy; beating random routing shows that the signal carries information.
- **Cost.** Searches, prompt + generated tokens, and latency. A policy that reads a draft pays for that draft even
  when it then searches.
- **Uncertainty.** 95% bootstrap intervals over questions, stratified by dataset and paired across methods.
- **Reproducibility.** Seeds, dataset revisions and model revisions are pinned in `configs/` and the source.

Accuracy counts an answer as correct when a gold alias appears in it as whole words. Exact match and token F1 are
reported next to it.

## Run it

**Colab:** open the badge above, choose a T4 GPU, and run all cells. No token is needed.

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest
python -m smartretrieve.pipeline --config configs/smoke.json   # small check, runs on CPU
python -m smartretrieve.pipeline --config configs/main.json    # full experiment, needs a GPU
```

Each stage (`prepare`, `retrieve`, `generate`, `latency`, `analyse`) can be run alone with `--stage` and resumes
after an interruption. If the passages are not cached, `retrieve` downloads the 1.7 GB index first.

## Layout

```
smartretrieve/   data, retrieval, model, signals, policies, evaluate, tables, plots, pipeline
configs/         main.json (reported run) and smoke.json (pipeline check)
notebooks/       one notebook that runs everything
tests/           unit tests
data/            split ids and cached passages
results/         generations, metrics, tables and figures
```

## Related work

This is a small controlled comparison, not a new method. Uncertainty-gated retrieval has been studied before, and
two of the papers below are very close to this setup.

- **Mallen et al. (2023)** introduce PopQA and retrieve only when needed, because models do well on popular entities
  and poorly on rare ones. [ACL](https://aclanthology.org/2023.acl-long.546/)
- **FLARE, Jiang et al. (2023)** searches again while generating when upcoming tokens have low confidence.
  [EMNLP](https://aclanthology.org/2023.emnlp-main.495/)
- **Self-RAG, Asai et al. (2023)** trains the model to emit reflection tokens that trigger retrieval and critique the
  result. [arXiv](https://arxiv.org/abs/2310.11511)
- **Adaptive-RAG, Jeong et al. (2024)** trains a small classifier that routes questions by complexity to no, single-step
  or multi-step retrieval. [NAACL](https://aclanthology.org/2024.naacl-long.389/)
- **UAR, Cheng et al. (2024)** casts four retrieval criteria as light classification tasks.
  [Findings of EMNLP](https://aclanthology.org/2024.findings-emnlp.999/)
- **SeaKR, Yao et al. (2025)** triggers retrieval from uncertainty in the model's internal states.
  [ACL](https://aclanthology.org/2025.acl-long.1312/)
- **Moskvoretskii et al. (2025)** compare 35 adaptive retrieval methods and find that uncertainty estimates often beat
  complex pipelines on efficiency. **Closest large-scale study.** [ACL](https://aclanthology.org/2025.acl-long.319/)
- **Marina et al. (2025)** route from question features without calling the LLM, as our question-only classifier does.
  [EMNLP](https://aclanthology.org/2025.emnlp-main.439/)
- **TARG, Wang et al. (2025)** gate retrieval with entropy, margin or sample variance of a short draft, also on NQ-Open,
  TriviaQA and PopQA. **Closest method.** [arXiv](https://arxiv.org/abs/2511.09803)

The consistency signal follows the idea behind SelfCheckGPT ([Manakul et al., 2023](https://aclanthology.org/2023.emnlp-main.557/))
and semantic uncertainty ([Kuhn et al., 2023](https://arxiv.org/abs/2302.09664)).

## Limitations

- One small model, English only, short factual questions, one search per question.
- The corpus holds article abstracts from 2017. Facts found only in article bodies, or newer than 2017, cannot be retrieved.
- PopQA questions follow templates, which a question-only classifier can exploit.
- Alias matching misses correct answers that are phrased differently from every alias.
- Latency combines model time on the GPU with local index search time. A remote search service would be slower.

## Data and licences

Datasets: [PopQA](https://huggingface.co/datasets/akariasai/PopQA),
[TriviaQA](https://aclanthology.org/P17-1147/),
[Natural Questions](https://aclanthology.org/Q19-1026/) in its [open version](https://aclanthology.org/P19-1612/).
Cached passages come from Wikipedia through [`Comet/wikipedia-2017-bm25`](https://huggingface.co/datasets/Comet/wikipedia-2017-bm25)
and are shared under CC BY-SA 3.0. Model: [Qwen2.5](https://arxiv.org/abs/2412.15115), Apache-2.0.

Built with AI coding assistance.
