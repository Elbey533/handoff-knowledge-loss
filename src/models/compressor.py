"""Prompt compression baselines for Task 3.

LLMLingua2Compressor  token classification in the style of LLMLingua-2, the successor of LLMLingua:
                      a small encoder predicts for every word whether it should be kept
ExtractiveCompressor  keeps the most central sentences (TF-IDF); needs no model
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Protocol


class Compressor(Protocol):
    name: str

    def compress(self, text: str, budget: int, count_tokens: Callable[[str], int]) -> str: ...


def _largest_prefix(ranked: list[int], render: Callable[[list[int]], str], fits: Callable[[str], bool]) -> str:
    """Keep as many of the best-ranked items as the budget allows, in their original order."""
    lo, hi = 0, len(ranked)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(render(sorted(ranked[:mid]))):
            lo = mid
        else:
            hi = mid - 1
    return render(sorted(ranked[:lo]))


class ExtractiveCompressor:
    name = "extractive"

    def compress(self, text: str, budget: int, count_tokens: Callable[[str], int]) -> str:
        if count_tokens(text) <= budget:
            return text
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        bags = [Counter(re.findall(r"\w+", s.lower())) for s in sentences]
        df = Counter(w for b in bags for w in b)
        idf = {w: math.log(1 + len(bags) / c) for w, c in df.items()}
        total = Counter()
        for b in bags:
            total.update(b)
        def score(b: Counter) -> float:
            norm = math.sqrt(sum((c * idf[w]) ** 2 for w, c in b.items())) or 1.0
            return sum(c * total[w] * idf[w] ** 2 for w, c in b.items()) / norm
        ranked = sorted(range(len(sentences)), key=lambda i: -score(bags[i]))
        return _largest_prefix(ranked, lambda ix: " ".join(sentences[i] for i in ix),
                               lambda t: count_tokens(t) <= budget)


class LLMLingua2Compressor:
    name = "llmlingua2"

    def __init__(self, model_id: str = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
                 revision: str | None = None, device: str | None = None, max_length: int = 512):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForTokenClassification.from_pretrained(model_id, revision=revision).to(self.device).eval()
        self.max_length = max_length

    def keep_probabilities(self, words: list[str]) -> list[float]:
        """Mean probability of the 'preserve' class over the sub-words of every word."""
        torch, probs, start = self.torch, [], 0
        lengths = [max(1, len(self.tokenizer(w, add_special_tokens=False)["input_ids"])) for w in words]
        while start < len(words):
            end, used = start, 0
            while end < len(words) and used + lengths[end] <= self.max_length - 2:
                used += lengths[end]
                end += 1
            end = max(end, start + 1)
            enc = self.tokenizer(words[start:end], is_split_into_words=True, return_tensors="pt", truncation=True,
                                 max_length=self.max_length)
            with torch.inference_mode():
                p = self.model(**enc.to(self.device)).logits.float().softmax(-1)[0, :, 1].tolist()
            groups: dict[int, list[float]] = {}
            for wid, value in zip(enc.word_ids(0), p):
                if wid is not None:
                    groups.setdefault(wid, []).append(value)
            probs += [sum(groups[i]) / len(groups[i]) if i in groups else 0.0 for i in range(end - start)]
            start = end
        return probs

    def compress(self, text: str, budget: int, count_tokens: Callable[[str], int]) -> str:
        if count_tokens(text) <= budget:
            return text
        words = text.split()
        p = self.keep_probabilities(words)
        ranked = sorted(range(len(words)), key=lambda i: (-p[i], i))
        return _largest_prefix(ranked, lambda ix: " ".join(words[i] for i in ix), lambda t: count_tokens(t) <= budget)


def build_compressor(cfg: dict) -> Compressor:
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "extractive":
        return ExtractiveCompressor()
    if kind == "llmlingua2":
        return LLMLingua2Compressor(**cfg)
    raise ValueError(f"unknown compressor: {kind}")
