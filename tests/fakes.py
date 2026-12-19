"""Deterministic stand-ins for language models.  Used by unit tests only.

They never produce experimental results: scripts/export_results_csv.py refuses traces whose
backend signature starts with "fake".
"""
from __future__ import annotations

import json
import re

from src.models.llm_backend import LLMRequest, LLMResponse


class FakeBackend:
    """`reply(request)` defines the behaviour; the default passes the received context on verbatim."""

    def __init__(self, reply=None, signature: str = "fake:echo"):
        self.reply, self.signature, self.calls, self.batches = reply or echo, signature, [], []

    def generate(self, requests):
        self.calls += requests
        self.batches.append(len(requests))
        out = []
        for r in requests:
            text = self.reply(r)
            out.append(LLMResponse(text, self.count_tokens(r.prompt), min(self.count_tokens(text), r.max_new_tokens),
                                   False))
        return out

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        pieces = re.findall(r"\s*\S+", text)
        return text if len(pieces) <= max_tokens else "".join(pieces[:max_tokens])

    def close(self) -> None:
        pass


def received(prompt: str) -> str:
    """The first quoted block of a prompt: the context, message or specification."""
    return re.search(r'"""\n(.*?)\n"""', prompt, re.S).group(1)


def echo(r: LLMRequest) -> str:
    if r.purpose in ("handoff", "ledger", "restate"):
        return received(r.prompt)
    return {"note": "Step done.", "check": "OK", "report": "Work done.", "probe": ""}.get(r.purpose, "")


def structured_echo(r: LLMRequest) -> str:
    if r.purpose == "handoff":
        context = received(r.prompt)
        if context.startswith("{"):
            return context
        body = context.split("\n\n", 2)[-1]
        return "```json\n" + json.dumps({"hard_constraints": re.split(r"(?<=[.])\s+", body)}, indent=2) + "\n```"
    return echo(r)
