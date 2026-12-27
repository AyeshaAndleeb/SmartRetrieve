"""Runs a tiny randomly initialised model: checks bookkeeping, not answer quality."""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from smartretrieve.model import Generator, first_line, open_messages


@pytest.fixture(scope="module")
def generator(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, "\n": 3,
             **{w: i for i, w in enumerate("question answer who is bob paris rome".split(), 4)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=512, eos_token_id=2, pad_token_id=1)
    path = tmp_path_factory.mktemp("model")
    transformers.LlamaForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return Generator(str(path), max_new_tokens=6, device="cpu")


def test_draft_fields(generator):
    results = generator.draft(["who is bob", "who is bob paris rome"])
    assert len(results) == 2
    for r in results:
        assert r["mean_logprob"] <= 0
        assert 0 <= r["mean_entropy"] <= math.log(generator.model.config.vocab_size) + 1e-4
        assert 1 <= r["new_tokens"] <= 6
    assert results[1]["prompt_tokens"] == results[0]["prompt_tokens"] + 2  # padding not counted


def test_batching_does_not_change_greedy_answers(generator):
    questions = ["who is bob", "who is bob paris rome answer question"]
    batched, single = generator.draft(questions), [generator.draft([q])[0] for q in questions]
    for a, b in zip(batched, single):
        assert a["answer"] == b["answer"]
        assert abs(a["mean_logprob"] - b["mean_logprob"]) < 1e-3
        assert abs(a["mean_entropy"] - b["mean_entropy"]) < 1e-3


def test_sampling_is_seeded(generator):
    a, b = (generator.sample(["who is bob"], 4, seed=5) for _ in range(2))
    assert a == b and len(a[0]["answers"]) == 4


def test_length_stops_at_eos(generator):
    assert generator._length([5, 6, 2, 1, 1]) == 3
    assert generator._length([5, 6]) == 2


def test_prompt_and_first_line():
    assert first_line("\n\n Paris \nBecause") == "Paris"
    assert first_line("") == ""
    assert "[1] T: text" in open_messages("q", [{"title": "T", "text": "text"}])[1]["content"]
    assert "(none found)" in open_messages("q", [])[1]["content"]
