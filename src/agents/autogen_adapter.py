"""Cross-check with an existing framework: linear chains orchestrated by AutoGen.

Every stage is an AutoGen AssistantAgent; a GraphFlow passes the work on, and a
MessageFilterAgent makes sure that an agent only sees the message of its predecessor.
The model, the token budget and the decision sheet are the same as in the native runner.

Requires:  pip install -r requirements-autogen.txt
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncGenerator, Mapping, Sequence

from autogen_agentchat.agents import AssistantAgent, MessageFilterAgent, MessageFilterConfig, PerSourceFilter
from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
from autogen_core.models import ChatCompletionClient, CreateResult, ModelInfo, RequestUsage

from ..benchmark.generator import build_benchmark, render_spec
from ..models.llm_backend import Backend, LLMRequest, LLMResponse, ResponseCache
from .handoff_protocols import FIELDS, PROTOCOLS, ROLES, ChainEnv, canonical_json
from .runner import ChainSpec, Scheduler, TimeBudgetExceeded, TraceStore, make_trace, run_probes
from .topologies import role_at

SUPPORTED_PROTOCOLS = ("free_form", "structured")


class RequestQueue:
    """Collects requests of concurrently running flows and serves them as GPU batches."""

    def __init__(self, backend: Backend, cache: ResponseCache, deadline: float | None):
        self.backend, self.cache, self.deadline = backend, cache, deadline
        self.pending: list[tuple[LLMRequest, asyncio.Future]] = []
        self.error: Exception | None = None

    async def submit(self, request: LLMRequest) -> LLMResponse:
        hit = self.cache.get(self.cache.key(self.backend.signature, request))
        if hit is not None:
            return hit
        future = asyncio.get_running_loop().create_future()
        self.pending.append((request, future))
        return await future

    async def serve(self) -> None:
        while True:
            await asyncio.sleep(0.2)       # let all flows reach their next model call
            batch, self.pending = self.pending, []
            if not batch:
                continue
            try:
                if self.deadline and time.time() > self.deadline:
                    raise TimeBudgetExceeded
                responses = self.backend.generate([r for r, _ in batch])
            except Exception as error:     # hand the error to the waiting flows
                self.error = error
                for _, future in batch:
                    future.set_exception(error)
                continue
            signature = self.backend.signature
            self.cache.put([(self.cache.key(signature, r), r, s) for (r, _), s in zip(batch, responses)], signature)
            for (_, future), response in zip(batch, responses):
                future.set_result(response)


class LocalModelClient(ChatCompletionClient):
    """AutoGen model client of one agent.  Enforces the message budget and records the handoff."""

    def __init__(self, queue: RequestQueue, env: ChainEnv, structured: bool, stage: int, sender: str, receiver: str):
        self.queue, self.env, self.structured = queue, env, structured
        self.stage, self.sender, self.receiver = stage, sender, receiver
        self.record: dict | None = None
        self._usage = RequestUsage(prompt_tokens=0, completion_tokens=0)

    async def create(self, messages, *, tools=(), tool_choice="auto", json_output=None, extra_create_args=None,
                     cancellation_token=None) -> CreateResult:
        prompt = "\n\n".join(m.content if m.type == "SystemMessage" else f"Message from {m.source}:\n{m.content}"
                             for m in messages)
        request = self.env.request(prompt, self.env.budget + 64, "handoff", "autogen", self.stage)
        response = await self.queue.submit(request)
        text, ok = canonical_json(response.text) if self.structured else (response.text, None)
        body = self.env.truncate(text, self.env.budget)
        self.record = {
            "k": self.stage, "kind": "final", "depth": self.stage, "sender": self.sender, "receiver": self.receiver,
            "body": body, "tokens": self.env.count_tokens(body), "truncated": body != text, "parse_ok": ok,
            "verifier_missing": None, "addendum": None,
            "calls": [{"purpose": "handoff", "in": response.prompt_tokens, "out": response.completion_tokens}]}
        self._usage = RequestUsage(prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens)
        return CreateResult(finish_reason="stop", content=body, usage=self._usage, cached=response.cached)

    async def create_stream(self, messages, **kwargs) -> AsyncGenerator[str | CreateResult, None]:
        yield await self.create(messages, **kwargs)

    async def close(self) -> None:
        pass

    def actual_usage(self) -> RequestUsage:
        return self._usage

    def total_usage(self) -> RequestUsage:
        return self._usage

    def count_tokens(self, messages: Sequence[Any], *, tools: Sequence[Any] = ()) -> int:
        return sum(self.env.count_tokens(str(m.content)) for m in messages)

    def remaining_tokens(self, messages: Sequence[Any], *, tools: Sequence[Any] = ()) -> int:
        return 8192 - self.count_tokens(messages)

    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(vision=False, function_calling=False, json_output=False, family="unknown",
                         structured_output=False)

    @property
    def capabilities(self) -> Mapping[str, bool]:   # deprecated in AutoGen but still abstract
        return self.model_info


def _system_message(sender: str, receiver: str, structured: bool, words: int) -> str:
    task = (f"You are the {sender} in a team of AI agents that completes a task step by step. {ROLES[sender]} "
            f"Do your part of the work and then write the handoff message for the next agent, the {receiver}. "
            f"The next agent will see only your message. Write at most {words} words. ")
    if structured:
        return task + ("Reply with one JSON object with exactly these fields, each a list of short strings: "
                       + ", ".join(FIELDS) + ".")
    return task + "Reply with the handoff message only."


def _build_flow(cs: ChainSpec, queue: RequestQueue, env: ChainEnv, rotation: int) -> tuple[GraphFlow, list]:
    structured, clients, agents = PROTOCOLS[cs.protocol].base == "structured", [], []
    for stage in range(1, cs.k_max + 1):
        sender, receiver = role_at(stage - 1, rotation), role_at(stage, rotation)
        client = LocalModelClient(queue, env, structured, stage, sender, receiver)
        name = f"{sender}_{stage}"
        agent = AssistantAgent(name, model_client=client,
                               system_message=_system_message(sender, receiver, structured, env.words))
        source = "user" if stage == 1 else agents[-1].name
        agents.append(MessageFilterAgent(name=name, wrapped_agent=agent, filter=MessageFilterConfig(
            per_source=[PerSourceFilter(source=source, position="last", count=1)])))
        clients.append(client)
    builder = DiGraphBuilder()
    for agent in agents:
        builder.add_node(agent)
    for a, b in zip(agents, agents[1:]):
        builder.add_edge(a, b)
    return GraphFlow(participants=builder.get_participants(), graph=builder.build()), clients


async def _run_flows(chains: list[ChainSpec], backend: Backend, cache: ResponseCache,
                     deadline: float | None) -> dict[str, list[dict]]:
    tasks, queue = build_benchmark(), RequestQueue(backend, cache, deadline)

    async def one(cs: ChainSpec) -> tuple[str, list[dict]]:
        task = tasks[cs.task_id]
        spec, _ = render_spec(task, cs.seed, cs.spec_length)
        env = ChainEnv(backend.count_tokens, backend.truncate, None, cs.budget,
                       seed_base=(task.id, cs.seed, cs.spec_length), temperature=cs.temperature, top_p=cs.top_p)
        flow, clients = _build_flow(cs, queue, env, task.index)
        await flow.run(task=spec)
        records = [c.record for c in clients]
        if any(r is None for r in records):
            raise RuntimeError(f"AutoGen flow of chain {cs.chain_id} skipped an agent")
        return cs.chain_id, records

    server = asyncio.create_task(queue.serve())
    try:
        return dict(await asyncio.gather(*(one(c) for c in chains)))
    except Exception:
        if queue.error is not None:        # AutoGen wraps it in a RuntimeError
            raise queue.error from None
        raise
    finally:
        server.cancel()


def run_autogen_chains(chains: list[ChainSpec], backend: Backend, cache: ResponseCache, store: TraceStore,
                       chunk: int = 64, deadline: float | None = None) -> None:
    chains = [c for c in chains if c.chain_id not in store.finished]
    for c in chains:
        if c.protocol not in SUPPORTED_PROTOCOLS or c.topology != "linear":
            raise ValueError("the AutoGen cross-check covers linear chains with free_form or structured handoffs")
    if not chains:
        return
    logging.getLogger("autogen_core").setLevel(logging.CRITICAL)   # errors are raised below, not logged
    messages, tasks = asyncio.run(_run_flows(chains, backend, cache, deadline)), build_benchmark()

    def finish(cs: ChainSpec):
        task = tasks[cs.task_id]
        spec, positions = render_spec(task, cs.seed, cs.spec_length)
        probes = yield from run_probes(cs, task, spec, None, messages[cs.chain_id])
        return make_trace(cs, task, backend, spec, positions, None, [], messages[cs.chain_id], probes)

    Scheduler(backend, cache, chunk, deadline).run({c.chain_id: finish(c) for c in chains},
                                                   lambda _, trace: store.add(trace))
