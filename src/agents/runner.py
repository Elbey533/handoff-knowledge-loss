"""Runs chains: expands a config into chain specifications, schedules batches, writes traces.

Each chain is a coroutine.  The scheduler advances all chains of one model until every one of
them waits for a model response, then serves the waiting requests from the cache or the GPU.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Generator, Iterable

from ..benchmark.generator import build_benchmark, render_spec, select_tasks
from ..benchmark.schema import Task, stable_hash, stable_id
from ..evaluation.verifiers import parse_decision_sheet, probe_options, score_probe
from ..models.compressor import Compressor
from ..models.llm_backend import Backend, LLMRequest, LLMResponse, ResponseCache
from .handoff_protocols import PROTOCOLS, ROLES, ChainEnv, build_ledger, quote
from .topologies import run_topology


class TimeBudgetExceeded(Exception):
    """Raised between two batches when --max-hours is reached.  The run can be resumed."""


@dataclass(frozen=True)
class ChainSpec:
    experiment: str
    model: str
    task_id: str
    seed: int
    protocol: str
    topology: str
    spec_length: str
    budget: int
    k_max: int
    final_ks: tuple[int, ...]          # stages after which an executor fills in the decision sheet
    controls: bool = False             # also probe the full specification (k=0) and an empty message
    framework: str = "native"
    hub_memory: str = "spec"
    temperature: float = 0.7
    top_p: float = 0.9
    ledger_budget: int = 256

    @property
    def chain_id(self) -> str:
        return stable_id(*(v for k, v in sorted(asdict(self).items())))


def expand_config(cfg: dict, only: Iterable[str] | None = None) -> list[ChainSpec]:
    """Cartesian product of every experiment block in a config."""
    chains, only = [], set(only) if only else None
    decoding = cfg.get("decoding", {})
    for exp in cfg["experiments"]:
        if not exp.get("enabled", True) or only and exp["name"] not in only:
            continue
        tasks = select_tasks(exp["tasks"]["split"], exp["tasks"].get("n"))
        budgets = exp.get("budgets", [cfg["message_budget"]])
        for budget in budgets:
            for model in exp["models"]:
                for topology in exp.get("topologies", ["linear"]):
                    for protocol in exp["protocols"]:
                        if protocol not in PROTOCOLS:
                            raise ValueError(f"{exp['name']}: unknown protocol {protocol}")
                        for task in tasks:
                            for seed in exp["seeds"]:
                                chains.append(ChainSpec(
                                    experiment=exp["name"], model=model, task_id=task.id, seed=seed, protocol=protocol,
                                    topology=topology, spec_length=exp.get("spec_length", "short"), budget=budget,
                                    k_max=exp["k_max"], final_ks=tuple(exp["final_ks"]),
                                    controls=exp.get("controls", False), framework=exp.get("framework", "native"),
                                    hub_memory=exp.get("hub_memory", "spec"),
                                    temperature=decoding.get("temperature", 0.7), top_p=decoding.get("top_p", 0.9),
                                    ledger_budget=cfg.get("ledger_budget", 256)))
    return chains


# ----------------------------------------------------------------------- final executor
def decision_sheet_prompt(task: Task, seed: int, message: str, ledger: str | None) -> tuple[str, list[str]]:
    """Prompt of the final executor and the requirement ids in question order."""
    reqs = list(task.requirements)
    random.Random(stable_hash("sheet", task.id, seed)).shuffle(reqs)
    lines = []
    for i, r in enumerate(reqs, 1):
        if r.category == "numerical":
            lines.append(f"{i}. {r.probe['q']} (number)")
        else:
            options = "  ".join(f"{'abcd'[j]}) {o}" for j, o in enumerate(probe_options(r, seed)))
            lines.append(f"{i}. {r.probe['q']} {options}")
    known = f"\nConstraint ledger:\n{quote(ledger)}\n" if ledger else ""
    prompt = (f"You are the Executor in a team of AI agents. {ROLES['Executor']}\n\n"
              f"You received this handoff message:\n{quote(message or '(empty message)')}\n{known}\n"
              f"Fill in the decision sheet. Use only what you received. If it does not contain the answer, "
              f"answer 'not specified'.\n\n" + "\n".join(lines)
              + "\n\nReply with one line per question in the form \"number: answer\", where the answer is a letter, "
                "or a number for questions marked (number). No explanations.")
    return prompt, [r.id for r in reqs]


def _probe_result(task: Task, seed: int, ids: list[str], res: LLMResponse) -> dict:
    answers = parse_decision_sheet(res.text, len(ids))
    return {"raw": res.text, "in": res.prompt_tokens, "out": res.completion_tokens,
            "outcome": {rid: score_probe(task.requirement(rid), a, seed) for rid, a in zip(ids, answers)}}


# --------------------------------------------------------------------------------- chain
def chain_coroutine(cs: ChainSpec, task: Task, backend: Backend, compressor: Compressor | None) -> Generator:
    """Yields lists of LLMRequest, receives lists of LLMResponse, returns the trace of the chain."""
    protocol = PROTOCOLS[cs.protocol]
    spec, positions = render_spec(task, cs.seed, cs.spec_length)
    env = ChainEnv(backend.count_tokens, backend.truncate, compressor, cs.budget, cs.ledger_budget,
                   (task.id, cs.seed, cs.spec_length), cs.temperature, cs.top_p)
    ledger, setup_calls = None, []
    if protocol.ledger:
        ledger, call = yield from build_ledger(env, spec)
        setup_calls.append(call)
    messages = yield from run_topology(cs.topology, env, protocol, spec, ledger, task.index, cs.k_max,
                                       set(cs.final_ks), hub_memory=cs.hub_memory)
    probes = yield from run_probes(cs, task, spec, ledger, messages)
    return make_trace(cs, task, backend, spec, positions, ledger, setup_calls, messages, probes)


def run_probes(cs: ChainSpec, task: Task, spec: str, ledger: str | None, messages: list[dict]) -> Generator:
    targets = [(str(m["k"]), m["body"], ledger) for m in messages if m["kind"] == "final" and m["k"] in cs.final_ks]
    if cs.controls:
        targets += [("0", spec, None), ("blank", "", None)]
    prompts = [decision_sheet_prompt(task, cs.seed, text, led) for _, text, led in targets]
    answers = yield [LLMRequest(p, 120, 0, "probe", temperature=0.0) for p, _ in prompts]
    return {name: _probe_result(task, cs.seed, ids, res)
            for (name, _, _), (_, ids), res in zip(targets, prompts, answers)}


def make_trace(cs: ChainSpec, task: Task, backend: Backend, spec: str, positions: dict, ledger: str | None,
               setup_calls: list[dict], messages: list[dict], probes: dict) -> dict:
    return {"chain_id": cs.chain_id, **asdict(cs), "backend": backend.signature, "domain": task.domain,
            "split": task.split, "source": task.source, "spec": spec, "spec_tokens": backend.count_tokens(spec),
            "positions": positions, "ledger": ledger, "setup_calls": setup_calls, "messages": messages,
            "probes": probes}


# ----------------------------------------------------------------------------- scheduler
class Progress:
    def __init__(self, total: int, every: float = 30.0):
        self.total, self.every = total, every
        self.start = self.last = time.time()
        self.done = self.calls = self.tokens = self.cached = 0
        self.gen_seconds = 0.0

    def batch(self, responses: list[LLMResponse], seconds: float) -> None:
        self.calls += len(responses)
        self.tokens += sum(r.completion_tokens for r in responses)
        self.gen_seconds += seconds

    def show(self, waiting: int, force: bool = False) -> None:
        if force or time.time() - self.last >= self.every:
            self.last = time.time()
            speed = self.tokens / self.gen_seconds if self.gen_seconds else 0.0
            print(f"  {(self.last - self.start) / 60:6.1f} min | chains {self.done}/{self.total} | new calls {self.calls} "
                  f"| from cache {self.cached} | waiting {waiting} | {speed:.0f} tok/s", flush=True)


class Scheduler:
    def __init__(self, backend: Backend, cache: ResponseCache, chunk: int = 64, deadline: float | None = None,
                 verbose: bool = True):
        self.backend, self.cache, self.chunk, self.deadline, self.verbose = backend, cache, chunk, deadline, verbose

    def run(self, chains: dict[str, Generator], on_done: Callable[[str, dict], None]) -> Progress:
        progress = Progress(len(chains))
        waiting: dict[str, tuple[list[str], list[LLMRequest]]] = {}

        def advance(cid: str, send: list[LLMResponse] | None) -> None:
            while True:
                try:
                    requests = chains[cid].send(send)
                except StopIteration as stop:
                    waiting.pop(cid, None)
                    progress.done += 1
                    on_done(cid, stop.value)
                    return
                keys = [self.cache.key(self.backend.signature, r) for r in requests]
                hits = [self.cache.get(k) for k in keys]
                progress.cached += sum(h is not None for h in hits)
                if all(h is not None for h in hits):
                    send = hits
                    continue
                waiting[cid] = (keys, requests)
                return

        for cid in list(chains):
            advance(cid, None)
        while waiting:
            todo: dict[str, LLMRequest] = {}
            for keys, requests in waiting.values():
                todo.update({k: r for k, r in zip(keys, requests) if self.cache.get(k) is None})
            # Similar lengths share a batch, which keeps padding low.
            ordered = sorted(todo.items(), key=lambda kr: (kr[1].max_new_tokens, len(kr[1].prompt)))
            for i in range(0, len(ordered), self.chunk):
                if self.deadline and time.time() > self.deadline:
                    raise TimeBudgetExceeded
                part, t0 = ordered[i:i + self.chunk], time.time()
                responses = self.backend.generate([r for _, r in part])
                self.cache.put([(k, r, s) for (k, r), s in zip(part, responses)], self.backend.signature)
                progress.batch(responses, time.time() - t0)
                if self.verbose:
                    progress.show(len(ordered) - i - len(part))
            for cid in list(waiting):
                keys, _ = waiting[cid]
                advance(cid, [self.cache.get(k) for k in keys])
        if self.verbose:
            progress.show(0, force=True)
        return progress


# -------------------------------------------------------------------------------- traces
class TraceStore:
    """One JSONL shard per session; finished chains are skipped when a run is resumed."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{time.time_ns()}.jsonl"
        self.finished = {t["chain_id"] for t in read_traces(self.dir)}

    def add(self, trace: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
        self.finished.add(trace["chain_id"])


def read_traces(directory: Path) -> list[dict]:
    traces: dict[str, dict] = {}
    for shard in sorted(Path(directory).glob("*.jsonl")):
        with shard.open(encoding="utf-8") as f:
            for line in f:
                try:
                    t = json.loads(line)
                except json.JSONDecodeError:
                    continue               # last line of a killed session
                traces[t["chain_id"]] = t
    return list(traces.values())


def run_chains(chains: list[ChainSpec], backend: Backend, compressor: Compressor | None, cache: ResponseCache,
               store: TraceStore, chunk: int = 64, deadline: float | None = None) -> Progress | None:
    """Run all unfinished native chains of one model."""
    tasks = build_benchmark()
    todo = {c.chain_id: chain_coroutine(c, tasks[c.task_id], backend, compressor)
            for c in chains if c.chain_id not in store.finished}
    if not todo:
        return None
    return Scheduler(backend, cache, chunk, deadline).run(todo, lambda _, trace: store.add(trace))
