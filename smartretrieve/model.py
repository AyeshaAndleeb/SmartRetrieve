"""Batched short-answer generation with token-level uncertainty."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.utils import logging

logging.disable_progress_bar()

CLOSED_SYSTEM = (
    "Answer the question with a short phrase of a few words. "
    "Do not explain. If you are not sure, give your best guess."
)
OPEN_SYSTEM = (
    "Answer the question with a short phrase of a few words, using the passages if they help. "
    "If they do not contain the answer, use your own knowledge. "
    "Do not explain. If you are not sure, give your best guess."
)


def closed_messages(question):
    return [{"role": "system", "content": CLOSED_SYSTEM},
            {"role": "user", "content": f"Question: {question}\nAnswer:"}]


def open_messages(question, passages):
    context = "\n\n".join(f"[{i}] {p['title']}: {p['text']}" for i, p in enumerate(passages, 1))
    return [{"role": "system", "content": OPEN_SYSTEM},
            {"role": "user", "content": f"Passages:\n{context or '(none found)'}\n\n"
                                        f"Question: {question}\nAnswer:"}]


def first_line(text):
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


class Generator:
    def __init__(self, name, revision=None, max_new_tokens=32, temperature=0.7, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        self.model.to(self.device).eval()
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = min(self.eos)
            self.tokenizer.pad_token_id = self.pad
        # Replace the shipped defaults (Qwen sets a repetition penalty and top-k/top-p),
        # so greedy is plain greedy and sampling is plain temperature sampling.
        self.model.generation_config = GenerationConfig(
            eos_token_id=sorted(self.eos), pad_token_id=self.pad)

    @torch.inference_mode()
    def _generate(self, conversations, n_samples=0):
        prompts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in conversations]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.device)
        options = {"max_new_tokens": self.max_new_tokens}
        if n_samples:
            options.update(do_sample=True, temperature=self.temperature, top_k=0, top_p=1.0,
                           num_return_sequences=n_samples)
        else:
            options.update(do_sample=False, output_logits=True, return_dict_in_generate=True)
        output = self.model.generate(**batch, **options)
        sequences = output if n_samples else output.sequences
        new_tokens = sequences[:, batch["input_ids"].shape[1]:]
        logits = None if n_samples else output.logits
        return batch["attention_mask"].sum(1).tolist(), new_tokens, logits

    def _length(self, ids):
        """Generated tokens including the end-of-sequence token, excluding padding."""
        for i, token in enumerate(ids):
            if token in self.eos:
                return i + 1
        return len(ids)

    def _answer_span(self, ids):
        """Number of leading tokens that make up the first non-empty line."""
        ids = ids[:self._length(ids)]
        if ids and ids[-1] in self.eos:
            ids = ids[:-1]
        for i in range(1, len(ids) + 1):
            text = self.tokenizer.decode(ids[:i], skip_special_tokens=True)
            if text.strip() and "\n" in text.lstrip():
                return max(i - 1, 1)
        return len(ids)

    def _greedy(self, conversations):
        prompt_tokens, new_tokens, logits = self._generate(conversations)
        logprobs, entropies = [], []
        for step, step_logits in enumerate(logits):  # one step at a time to save memory
            lp = torch.log_softmax(step_logits.float(), dim=-1)
            logprobs.append(lp.gather(1, new_tokens[:, step:step + 1]).squeeze(1))
            entropies.append(-(lp.exp() * lp.nan_to_num(neginf=0.0)).sum(-1))
        logprobs = torch.stack(logprobs, 1).cpu()
        entropies = torch.stack(entropies, 1).cpu()
        results = []
        for i, ids in enumerate(new_tokens.tolist()):
            # An immediately empty answer is scored on its end-of-sequence token.
            span = max(self._answer_span(ids), 1)
            text = self.tokenizer.decode(ids[:self._length(ids)], skip_special_tokens=True)
            results.append({
                "answer": first_line(text),
                "mean_logprob": float(logprobs[i, :span].mean()),
                "mean_entropy": float(entropies[i, :span].mean()),
                "prompt_tokens": prompt_tokens[i],
                "new_tokens": self._length(ids),
            })
        return results

    def draft(self, questions):
        return self._greedy([closed_messages(q) for q in questions])

    def answer_with(self, questions, passages):
        results = self._greedy([open_messages(q, p) for q, p in zip(questions, passages)])
        return [{k: r[k] for k in ("answer", "prompt_tokens", "new_tokens")} for r in results]

    def sample(self, questions, n, seed):
        torch.manual_seed(seed)
        prompt_tokens, new_tokens, _ = self._generate([closed_messages(q) for q in questions], n)
        ids = new_tokens.tolist()
        results = []
        for i, prompt in enumerate(prompt_tokens):
            group = ids[i * n:(i + 1) * n]
            results.append({
                "answers": [first_line(self.tokenizer.decode(g, skip_special_tokens=True))
                            for g in group],
                "prompt_tokens": prompt,  # the prompt is encoded once and shared by the samples
                "new_tokens": sum(self._length(g) for g in group),
            })
        return results

    def timed(self, function, *args):
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = function(*args)
        if self.device == "cuda":
            torch.cuda.synchronize()
        return result, time.perf_counter() - start
