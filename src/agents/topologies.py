"""Communication topologies (Task 4).

k is the number of agent stages between the specification and the final executor, so a linear
chain has exactly k handoffs.  `depth` is the number of times the requirements have been
rewritten on their way into a message.

linear        spec -> A1 -> A2 -> ... -> Ak -> executor                     depth of m_k = k
hub           a manager keeps the specification, assigns one stage at a      depth = 1, but the manager's
              time and collects short reports                                context grows with every report
hierarchical  a root manager briefs team leads, each lead runs two stages    depth = 2

The manager and the root keep the specification, as orchestrators usually do.  With
hub_memory="summary" they only keep their own last message, i.e. their memory is bounded.

All generators record every message.  Records with kind "final" are the messages an executor
would receive after k stages; they are the basis of retention curves over k.
"""
from __future__ import annotations

from typing import Generator

from ..models.llm_backend import LLMRequest
from .handoff_protocols import (WORKER_ROLES, ChainEnv, Handoff, ProtocolSpec, report_prompt, send_handoff)

TOPOLOGIES = ("linear", "hub", "hierarchical")


def role_at(stage: int, rotation: int) -> str:
    """Roles rotate over tasks, so agent role and chain position are not confounded."""
    return WORKER_ROLES[(stage + rotation) % len(WORKER_ROLES)]


def _record(h: Handoff, k: int, kind: str, depth: int, sender: str, receiver: str) -> dict:
    return {"k": k, "kind": kind, "depth": depth, "sender": sender, "receiver": receiver, "body": h.body,
            "tokens": h.tokens, "truncated": h.truncated, "parse_ok": h.parse_ok,
            "verifier_missing": h.verifier_missing, "addendum": h.addendum, "calls": h.calls}


def _report(env: ChainEnv, worker: str, manager: str, assignment: str, ledger: str | None, where: object) -> Generator:
    req = env.request(report_prompt(worker, manager, assignment, ledger), 70, "report", where)
    (res,) = yield [req]
    return res.text, {"purpose": "report", "in": res.prompt_tokens, "out": res.completion_tokens}


def _with_reports(text: str, reports: list[str]) -> str:
    return text if not reports else text + "\n\nReports received so far:\n" + "\n".join(f"- {r}" for r in reports)


def run_linear(env: ChainEnv, protocol: ProtocolSpec, spec: str, ledger: str | None, rotation: int, k_max: int,
               final_ks: set[int]) -> Generator:
    records, context, source = [], spec, "task brief"
    for k in range(1, k_max + 1):
        sender, receiver = role_at(k - 1, rotation), role_at(k, rotation)
        h = yield from send_handoff(env, protocol, spec, context, source, sender, receiver, ledger, k)
        records.append(_record(h, k, "final", k, sender, receiver))
        context, source = h.body, "handoff message"
    return records


def run_hub(env: ChainEnv, protocol: ProtocolSpec, spec: str, ledger: str | None, rotation: int, k_max: int,
            final_ks: set[int], hub_memory: str = "spec") -> Generator:
    records, reports, memory = [], [], spec
    for k in range(0, k_max + 1):
        context = _with_reports(memory, reports)
        if k in final_ks and k > 0:
            h = yield from send_handoff(env, protocol, spec, context, "task brief", "Manager", "Executor", ledger,
                                        f"final{k}")
            records.append(_record(h, k, "final", 1, "Manager", "Executor"))
        if k == k_max:
            break
        worker = role_at(k, rotation)
        h = yield from send_handoff(env, protocol, spec, context, "task brief", "Manager", worker, ledger, k + 1)
        records.append(_record(h, k + 1, "assignment", 1, "Manager", worker))
        text, call = yield from _report(env, worker, "Manager", h.body, ledger, k + 1)
        records[-1]["calls"].append(call)
        reports.append(f"{worker}: {text}")
        if hub_memory == "summary":
            memory = h.body
    return records


def run_hierarchical(env: ChainEnv, protocol: ProtocolSpec, spec: str, ledger: str | None, rotation: int, k_max: int,
                     final_ks: set[int], hub_memory: str = "spec") -> Generator:
    if k_max % 2 or any(k % 2 for k in final_ks):
        raise ValueError("the hierarchical topology has teams of two stages; k must be even")
    records, summaries, memory = [], [], spec
    for k in range(0, k_max + 1, 2):
        h = yield from send_handoff(env, protocol, spec, _with_reports(memory, summaries), "task brief", "Manager",
                                    "Team lead", ledger, f"lead{k}")
        records.append(_record(h, k, "briefing", 1, "Manager", "Team lead"))
        briefing, team_reports = h.body, []
        if hub_memory == "summary":
            memory = briefing
        if k in final_ks and k > 0:
            h = yield from send_handoff(env, protocol, spec, briefing, "briefing", "Team lead", "Executor", ledger,
                                        f"final{k}")
            records.append(_record(h, k, "final", 2, "Team lead", "Executor"))
        if k == k_max:
            break
        for stage in (k + 1, k + 2):
            worker = role_at(stage - 1, rotation)
            h = yield from send_handoff(env, protocol, spec, _with_reports(briefing, team_reports), "briefing",
                                        "Team lead", worker, ledger, stage)
            records.append(_record(h, stage, "assignment", 2, "Team lead", worker))
            text, call = yield from _report(env, worker, "Team lead", h.body, ledger, stage)
            records[-1]["calls"].append(call)
            team_reports.append(f"{worker}: {text}")
        text, call = yield from _report(env, "Team lead", "Manager", _with_reports(briefing, team_reports), ledger,
                                        f"team{k}")
        records[-1]["calls"].append(call)
        summaries.append(f"Team {k // 2 + 1}: {text}")
    return records


def run_topology(name: str, *args, hub_memory: str = "spec") -> Generator[list[LLMRequest], list, list[dict]]:
    if name == "linear":
        return run_linear(*args)
    if name == "hub":
        return run_hub(*args, hub_memory=hub_memory)
    if name == "hierarchical":
        return run_hierarchical(*args, hub_memory=hub_memory)
    raise ValueError(f"unknown topology: {name}")
