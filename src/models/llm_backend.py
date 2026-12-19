"""Language model backends.

HFBackend  PyTorch + transformers, batched generation of local open-weight models (fp16 or 4-bit)
APIBackend optional commercial models (OpenAI, Anthropic, OpenRouter) behind the same interface

Both return LLMResponse objects.  ResponseCache stores every prompt and every response as JSONL,
so an interrupted run continues where it stopped and no call is ever paid for twice.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from ..benchmark.schema import stable_id


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    max_new_tokens: int
    seed: int
    purpose: str               # "handoff", "ledger", "restate", "check", "revise", "note", "report", "probe", "judge"
    temperature: float = 0.7   # 0 means greedy decoding
    top_p: float = 0.9


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    hit_limit: bool            # generation stopped at max_new_tokens
    cached: bool = False


class Backend(Protocol):
    signature: str             # identifies model, revision and precision; part of the cache key

    def generate(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]: ...
    def count_tokens(self, text: str) -> int: ...
    def truncate(self, text: str, max_tokens: int) -> str: ...


# ---------------------------------------------------------------------------- caching
class ResponseCache:
    """Append-only JSONL cache, split into small shards.

    Small shards matter on Google Drive: a file is uploaded again after every append.
    """
    SHARD_SIZE = 400

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        for shard in sorted(self.dir.glob("*.jsonl")):
            with shard.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue           # last line of a killed session
                    self._data[row["key"]] = row
        self._shard, self._in_shard = None, self.SHARD_SIZE

    def __len__(self) -> int:
        return len(self._data)

    @staticmethod
    def key(signature: str, r: LLMRequest) -> str:
        sampling = ("greedy",) if r.temperature == 0 else (r.temperature, r.top_p, r.seed)
        return stable_id(signature, r.prompt, r.max_new_tokens, *sampling, length=32)

    def get(self, key: str) -> LLMResponse | None:
        row = self._data.get(key)
        if row is None:
            return None
        return LLMResponse(row["text"], row["in"], row["out"], row["limit"], cached=True)

    def put(self, items: Sequence[tuple[str, LLMRequest, LLMResponse]], signature: str) -> None:
        if self._in_shard >= self.SHARD_SIZE:
            self._shard, self._in_shard = self.dir / f"{time.time_ns()}.jsonl", 0
        with self._shard.open("a", encoding="utf-8") as f:
            for key, req, res in items:
                row = {"key": key, "model": signature, "purpose": req.purpose, "seed": req.seed,
                       "temperature": req.temperature, "top_p": req.top_p, "max_new_tokens": req.max_new_tokens,
                       "prompt": req.prompt, "text": res.text, "in": res.prompt_tokens, "out": res.completion_tokens,
                       "limit": res.hit_limit}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._data[key] = row
        self._in_shard += len(items)


# ------------------------------------------------------------------- local models (PyTorch)
def _make_sampler(requests: Sequence[LLMRequest], device):
    """Top-p sampling with one random stream per request (Gumbel-max trick).

    torch.multinomial would couple all rows of a batch, so a result would depend on which
    requests happen to share the batch.  Here row i only depends on its own seed.
    """
    import torch
    from transformers import LogitsProcessor

    class PerRequestSampler(LogitsProcessor):
        TOP_K = 50

        def __init__(self):
            self.generators = [torch.Generator(device=device).manual_seed(r.seed % (2 ** 63)) for r in requests]
            self.greedy = torch.tensor([r.temperature == 0 for r in requests], device=device)
            self.temperature = torch.tensor([r.temperature or 1.0 for r in requests], device=device).unsqueeze(1)
            self.top_p = torch.tensor([r.top_p for r in requests], device=device).unsqueeze(1)
            self.invalid = torch.zeros((), dtype=torch.bool, device=device)

        def __call__(self, input_ids, scores):
            values, index = scores.float().topk(min(self.TOP_K, scores.shape[-1]), dim=-1)
            self.invalid |= torch.isnan(values).any()
            logp = torch.log_softmax(values / self.temperature, dim=-1)
            before = logp.exp().cumsum(-1) - logp.exp()
            logp = logp.masked_fill(before >= self.top_p, -torch.inf)
            noise = torch.stack([torch.rand(values.shape[1], generator=g, device=device) for g in self.generators])
            gumbel = -torch.log(-torch.log(noise.clamp(1e-10, 1 - 1e-7)))
            choice = torch.where(self.greedy, torch.zeros_like(self.greedy, dtype=torch.long),
                                 (logp + gumbel).argmax(-1))
            token = index.gather(1, choice.unsqueeze(1))
            return torch.full_like(scores, -torch.inf).scatter(1, token, 0.0)

    return PerRequestSampler()


class HFBackend:
    """Batched generation with a Hugging Face causal language model."""

    def __init__(self, model_id: str, revision: str | None = None, precision: str = "4bit",
                 batch_size: int = 16, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if precision not in ("4bit", "fp16", "fp32"):
            raise ValueError(f"unknown precision: {precision}")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu" and precision != "fp32":
            print(f"[backend] no GPU found, loading {model_id} in fp32")
            precision = "fp32"
        self.batch_size = batch_size
        self.signature = f"hf:{model_id}@{(revision or 'main')[:12]}:{precision}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict = {"revision": revision, "dtype": torch.float32 if precision == "fp32" else torch.float16}
        if precision == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        if self.device != "cpu":
            kwargs["device_map"] = {"": self.device}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        # Drop hidden defaults of the model repository (e.g. a repetition penalty) so that
        # the decoding parameters are exactly the logged ones.
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        self.eos_ids = sorted(e for e in eos if e is not None)
        self.model.generation_config = GenerationConfig(
            do_sample=False, eos_token_id=self.eos_ids, pad_token_id=self.tokenizer.pad_token_id)

    # -- text helpers
    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def truncate(self, text: str, max_tokens: int) -> str:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= max_tokens else self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)

    def _chat(self, prompt: str) -> str:
        # One user turn for every model: some chat templates have no system role.
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True)

    # -- generation
    def generate(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]:
        order = sorted(range(len(requests)), key=lambda i: len(requests[i].prompt))
        out: list[LLMResponse | None] = [None] * len(requests)
        start = 0
        while start < len(order):
            idx = order[start:start + self.batch_size]
            try:
                results = self._generate_batch([requests[i] for i in idx])
            except self.torch.OutOfMemoryError:
                if self.batch_size == 1:
                    raise
                self.batch_size = max(1, self.batch_size // 2)
                self.torch.cuda.empty_cache()
                print(f"[backend] out of GPU memory, batch size reduced to {self.batch_size}")
                continue
            for i, r in zip(idx, results):
                out[i] = r
            start += len(idx)
        return out  # type: ignore[return-value]

    def _generate_batch(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]:
        torch = self.torch
        from transformers import LogitsProcessorList
        enc = self.tokenizer([self._chat(r.prompt) for r in requests], return_tensors="pt", padding=True,
                             add_special_tokens=False).to(self.device)
        limit, sampler = max(r.max_new_tokens for r in requests), _make_sampler(requests, self.device)
        with torch.inference_mode():
            seq = self.model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                      max_new_tokens=limit,
                                      logits_processor=LogitsProcessorList([sampler]))
        if sampler.invalid:                # numerical overflow must never look like an ordinary answer
            raise FloatingPointError(f"{self.signature} produced NaN scores; use precision 4bit or fp32")
        new, results = seq[:, enc["input_ids"].shape[1]:].tolist(), []
        for r, ids, mask in zip(requests, new, enc["attention_mask"]):
            end = next((i for i, t in enumerate(ids) if t in self.eos_ids), len(ids))
            hit_limit = end >= r.max_new_tokens
            ids = ids[:min(end, r.max_new_tokens)]
            results.append(LLMResponse(self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                                       int(mask.sum()), len(ids), hit_limit))
        return results

    def close(self) -> None:
        del self.model
        if self.device != "cpu":
            import gc
            gc.collect()
            self.torch.cuda.empty_cache()


# ----------------------------------------------------------------------- commercial models
class APIBackend:
    """Optional API models.  Keys are read from the environment only and never logged.

    `options` is passed to the provider unchanged, e.g. {"output_config": {"effort": "low"}}.
    Current Claude models reject temperature and top_p; their runs differ only by natural
    variation, which is recorded in the manifest.
    """

    def __init__(self, provider: str, model_id: str, options: dict | None = None, max_tokens_overhead: int = 0,
                 workers: int = 4, sampling: bool | None = None):
        self.provider, self.model_id = provider, model_id
        self.options, self.overhead, self.workers = options or {}, max_tokens_overhead, workers
        self.sampling = provider != "anthropic" if sampling is None else sampling
        self.signature = f"{provider}:{model_id}:{json.dumps(self.options, sort_keys=True)}"
        if provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(max_retries=6)
        elif provider in ("openai", "openrouter"):
            import os
            import openai
            extra = {} if provider == "openai" else {"base_url": "https://openrouter.ai/api/v1",
                                                     "api_key": os.environ["OPENROUTER_API_KEY"]}
            self.client = openai.OpenAI(max_retries=6, **extra)
        else:
            raise ValueError(f"unknown provider: {provider}")

    # The provider's tokenizer is not available locally; this approximation is only used to
    # enforce the message budget.  Token costs use the counts reported by the API.
    _PIECE = re.compile(r"\w{1,5}|[^\w\s]")

    def count_tokens(self, text: str) -> int:
        return len(self._PIECE.findall(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        pieces = list(self._PIECE.finditer(text))
        return text if len(pieces) <= max_tokens else text[:pieces[max_tokens - 1].end()]

    def generate(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, requests))

    def _one(self, r: LLMRequest) -> LLMResponse:
        messages, limit = [{"role": "user", "content": r.prompt}], r.max_new_tokens + self.overhead
        sampling = {"temperature": r.temperature, "top_p": r.top_p} if self.sampling else {}
        if self.provider == "anthropic":
            m = self.client.messages.create(model=self.model_id, max_tokens=limit, messages=messages,
                                            **sampling, **self.options)
            if m.stop_reason == "refusal":
                raise RuntimeError(f"{self.model_id} refused a '{r.purpose}' request")
            text = "".join(b.text for b in m.content if b.type == "text")
            return LLMResponse(text.strip(), m.usage.input_tokens, m.usage.output_tokens, m.stop_reason == "max_tokens")
        if self.sampling:
            sampling["seed"] = r.seed % (2 ** 31)
        c = self.client.chat.completions.create(model=self.model_id, messages=messages, max_completion_tokens=limit,
                                                **sampling, **self.options)
        choice = c.choices[0]
        return LLMResponse((choice.message.content or "").strip(), c.usage.prompt_tokens, c.usage.completion_tokens,
                           choice.finish_reason == "length")

    def close(self) -> None:
        pass


def build_backend(cfg: dict) -> Backend:
    """cfg is one entry of the `models` section of a config file."""
    cfg = dict(cfg)
    provider = cfg.pop("provider", "hf")
    cfg.pop("family", None)
    if provider == "hf":
        return HFBackend(cfg.pop("id"), **cfg)
    return APIBackend(provider, cfg.pop("id"), **cfg)
