import pytest

pytest.importorskip("autogen_agentchat")

from src.agents.autogen_adapter import run_autogen_chains
from src.agents.runner import ChainSpec, TimeBudgetExceeded, TraceStore, read_traces
from src.benchmark.generator import render_spec, select_tasks
from src.models.llm_backend import ResponseCache
from tests.fakes import FakeBackend

TASKS = select_tasks("main", 4)


def chains(protocol="free_form"):
    return [ChainSpec("E7", "fake", t.id, 0, protocol, "linear", "short", 600, 3, (3,), framework="autogen")
            for t in TASKS]


def reply(r):
    if r.purpose == "probe":
        return ""
    return "after " + r.prompt.rsplit(":\n", 1)[1]


def test_autogen_passes_only_the_last_message(tmp_path):
    backend, store = FakeBackend(reply), TraceStore(tmp_path / "t")
    run_autogen_chains(chains(), backend, ResponseCache(tmp_path / "c"), store)
    traces = read_traces(tmp_path / "t")
    assert len(traces) == 4
    for t in traces:
        task = next(x for x in TASKS if x.id == t["task_id"])
        text, _ = render_spec(task, 0, "short")
        assert [m["k"] for m in t["messages"]] == [1, 2, 3]
        assert t["messages"][2]["body"] == "after after after " + text
        assert set(t["probes"]) == {"3"}
    handoffs = [c for c in backend.calls if c.purpose == "handoff"]
    assert len(handoffs) == 12
    for c in handoffs:                      # one incoming message per agent, no shared transcript
        assert c.prompt.count("Message from ") == 1
    assert max(backend.batches) == 4        # flows share batches

    again = FakeBackend(reply)
    run_autogen_chains(chains(), again, ResponseCache(tmp_path / "c"), TraceStore(tmp_path / "t"))
    assert not again.calls


def test_autogen_stops_at_the_deadline(tmp_path):
    with pytest.raises(TimeBudgetExceeded):
        run_autogen_chains(chains(), FakeBackend(reply), ResponseCache(tmp_path / "c"), TraceStore(tmp_path / "t"),
                           deadline=1.0)


def test_unsupported_protocol_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_autogen_chains(chains("structured_full"), FakeBackend(), ResponseCache(tmp_path / "c"),
                           TraceStore(tmp_path / "t"))
