import json

import pytest

from src.agents.handoff_protocols import (PROTOCOLS, ChainEnv, canonical_json, critical_statements,
                                          lightweight_check, send_handoff)
from src.agents.runner import (ChainSpec, Scheduler, TimeBudgetExceeded, TraceStore, decision_sheet_prompt,
                               expand_config, read_traces, run_chains)
from src.benchmark.generator import build_benchmark, render_spec, select_tasks
from src.evaluation.verifiers import verify
from src.models.compressor import ExtractiveCompressor
from src.models.llm_backend import LLMRequest, LLMResponse, ResponseCache
from tests.fakes import FakeBackend, echo, received, structured_echo

TASK = select_tasks("main", 4)[0]


def spec(**kw) -> ChainSpec:
    base = dict(experiment="T", model="fake", task_id=TASK.id, seed=0, protocol="free_form", topology="linear",
                spec_length="short", budget=600, k_max=3, final_ks=(1, 3))
    return ChainSpec(**{**base, **kw})


def run(chains, backend, tmp_path, **kw):
    store = TraceStore(tmp_path / "traces")
    progress = run_chains(chains, backend, ExtractiveCompressor(), ResponseCache(tmp_path / "cache"), store, **kw)
    return read_traces(tmp_path / "traces"), progress


def drive(coroutine, backend):
    send = None
    while True:
        try:
            send = backend.generate(coroutine.send(send))
        except StopIteration as stop:
            return stop.value


# ------------------------------------------------------------------ protocols
def test_canonical_json():
    text, ok = canonical_json('Sure!\n```json\n{"hard_constraints": ["a"], "numerical_values": {"cap": 5}, '
                              '"prohibitions": "no red", "extra": 1}\n```')
    assert ok and json.loads(text) == {"hard_constraints": ["a"], "numerical_values": ["cap: 5"], "exceptions": [],
                                       "prohibitions": ["no red"], "open_questions": [], "current_state": []}
    assert canonical_json("just prose") == ("just prose", False)


@pytest.mark.parametrize("protocol", list(PROTOCOLS))
def test_lossless_agents_lose_nothing(protocol, tmp_path):
    """If every agent copies what it received, every protocol and topology must report full retention."""
    backend = FakeBackend(structured_echo if protocol.startswith("structured") else echo)
    chains = [spec(protocol=protocol, topology=t, k_max=4, final_ks=(2, 4))
              for t in ("linear", "hub", "hierarchical")]
    traces, _ = run(chains, backend, tmp_path)
    assert len(traces) == 3
    for t in traces:
        assert {m["k"] for m in t["messages"] if m["kind"] == "final"} == ({1, 2, 3, 4} if t["topology"] == "linear"
                                                                          else {2, 4})
        for m in t["messages"]:
            for r in TASK.requirements:
                assert verify(r, m["body"]).preserved, (protocol, t["topology"], m["kind"], r.text, m["body"])


def test_message_budget_is_enforced(tmp_path):
    for protocol in ("free_form", "compression", "structured"):
        backend = FakeBackend(structured_echo if protocol == "structured" else echo)
        traces, _ = run([spec(protocol=protocol, budget=40)], backend, tmp_path / protocol)
        for m in traces[0]["messages"]:
            assert m["tokens"] <= 40
            assert m["tokens"] == backend.count_tokens(m["body"])
            if protocol != "compression":
                assert m["k"] > 1 or m["truncated"]


def test_agents_only_see_their_predecessor(tmp_path):
    """A requirement lost at hop 1 must not reach later prompts of a linear chain."""
    def lossy(r: LLMRequest) -> str:
        return "Nothing to add." if r.purpose == "handoff" else echo(r)
    backend = FakeBackend(lossy)
    run([spec()], backend, tmp_path)
    text, _ = render_spec(TASK, 0, "short")
    later = [c for c in backend.calls if c.purpose == "handoff"][1:]
    assert len(later) == 2
    for c in later:
        assert received(c.prompt) == "Nothing to add."
        assert not any(line in c.prompt for line in text.split("\n\n")[2:])


def test_lightweight_check_uses_specification_only():
    text, _ = render_spec(TASK, 0, "short")
    statements = critical_statements(text)
    flagged = {r.id for r in TASK.requirements if any(r.text in s or s in r.text for s in statements)}
    assert {r.id for r in TASK.requirements if r.category != "background"} <= flagged
    assert lightweight_check(statements, text) == []
    assert lightweight_check(statements, "Nothing to add.") == statements


def test_verifier_revision_is_kept_only_if_it_helps():
    text, _ = render_spec(TASK, 0, "short")
    b = FakeBackend()
    env = ChainEnv(b.count_tokens, b.truncate, None, 600)
    for revision, kept in ((text, True), ("Still nothing.", False)):
        b.reply = lambda r: revision if r.purpose == "revise" else "Nothing to add."
        h = drive(send_handoff(env, PROTOCOLS["structured_verify"], text, text, "task brief", "Planner", "Editor",
                               None, 1), b)
        assert (h.body == revision) is kept
        assert h.verifier_missing[0] > 0 and (h.verifier_missing[1] == 0) is kept


def test_confirmation_adds_a_correction():
    b = FakeBackend(lambda r: "The budget is 900 AZN." if r.purpose == "check" else echo(r))
    env = ChainEnv(b.count_tokens, b.truncate, None, 600)
    h = drive(send_handoff(env, PROTOCOLS["structured_confirm"], "x", "Some context.", "task brief", "Planner",
                           "Editor", None, 1), b)
    assert h.addendum == "The budget is 900 AZN." and h.body.endswith(h.addendum)
    assert [c["purpose"] for c in h.calls] == ["handoff", "restate", "check"]


# --------------------------------------------------------------- decision sheet
def test_decision_sheet_scores_a_perfect_reader(tmp_path):
    from src.evaluation.verifiers import probe_options
    chain = spec(controls=True)
    prompt, ids = decision_sheet_prompt(TASK, 0, "m", None)
    assert sorted(ids) == sorted(r.id for r in TASK.requirements) and len(ids) == 10
    lines = []
    for i, rid in enumerate(ids, 1):
        r = TASK.requirement(rid)
        answer = r.probe["value"] if r.category == "numerical" else \
            "abcd"[probe_options(r, 0).index(r.probe["answer"])]
        lines.append(f"{i}: {answer}")
    backend = FakeBackend(lambda r: "\n".join(lines) if r.purpose == "probe" else echo(r))
    traces, _ = run([chain], backend, tmp_path)
    assert set(traces[0]["probes"]) == {"1", "3", "0", "blank"}
    assert set(traces[0]["probes"]["3"]["outcome"].values()) == {"correct"}


# --------------------------------------------------------- scheduling and resuming
def test_resume_gives_the_same_result(tmp_path):
    chains = [spec(task_id=t.id, seed=s, protocol=p) for t in select_tasks("main", 4) for s in (0, 1)
              for p in ("free_form", "compression")]
    complete, _ = run(chains, FakeBackend(), tmp_path / "a")

    class Dies(FakeBackend):
        def generate(self, requests):
            if len(self.batches) == 3:
                raise KeyboardInterrupt
            return super().generate(requests)
    with pytest.raises(KeyboardInterrupt):
        run(chains, Dies(), tmp_path / "b", chunk=5)
    rest = FakeBackend()
    resumed, _ = run(chains, rest, tmp_path / "b", chunk=5)
    key = lambda t: t["chain_id"]
    assert sorted(resumed, key=key) == sorted(complete, key=key)
    again, progress = run(chains, rest, tmp_path / "b")
    assert progress is None and len(again) == len(chains)


def test_cache_survives_a_truncated_line(tmp_path):
    cache = ResponseCache(tmp_path)
    r = LLMRequest("p", 5, 1, "handoff")
    cache.put([(cache.key("m", r), r, LLMResponse("ok", 1, 1, False))], "m")
    shard = next(tmp_path.glob("*.jsonl"))
    shard.write_text(shard.read_text(encoding="utf-8") + '{"key": "abc", "te', encoding="utf-8")
    assert len(ResponseCache(tmp_path)) == 1


def test_time_budget_stops_cleanly(tmp_path):
    with pytest.raises(TimeBudgetExceeded):
        Scheduler(FakeBackend(), ResponseCache(tmp_path), deadline=1.0).run(
            {"x": (x for x in [[LLMRequest("p", 5, 1, "handoff")]])}, lambda *_: None)


def test_cache_key_separates_what_matters():
    base = dict(prompt="p", max_new_tokens=5, seed=1, purpose="handoff")
    key = lambda sig="m", **kw: ResponseCache.key(sig, LLMRequest(**{**base, **kw}))
    assert len({key(), key(sig="n"), key(prompt="q"), key(seed=2), key(temperature=0.2)}) == 5
    assert key(temperature=0.0, seed=1) == key(temperature=0.0, seed=2)


def test_first_hop_is_shared_between_ablations(tmp_path):
    """Common random numbers: protocols that send the same first prompt get the same first message."""
    chains = [spec(protocol=p) for p in ("structured", "structured_confirm", "structured_verify")]
    backend = FakeBackend(structured_echo)
    run(chains, backend, tmp_path)
    first = [c for c in backend.calls if c.purpose == "handoff" and "task brief" in c.prompt]
    assert len(first) == 1


# ---------------------------------------------------------------------- configs
def test_configs_expand(tmp_path):
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    tasks = build_benchmark()
    for name, budget in (("pilot", 160), ("full_experiment", 160), ("fast_final", 160)):
        cfg = yaml.safe_load((root / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
        cfg["message_budget"] = budget
        chains = expand_config(cfg)
        assert len({c.chain_id for c in chains}) == len(chains)
        assert {c.model for c in chains} <= set(cfg["models"])
        splits = {tasks[c.task_id].split for c in chains}
        assert splits == ({"pilot"} if name == "pilot" else {"main", "heldout"})
        assert "E6" not in {c.experiment for c in chains}
