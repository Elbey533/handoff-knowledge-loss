"""Run the pilot or the full experiment.

    python scripts/run_experiments.py --pilot --dry-run        number of calls, no model is loaded
    python scripts/run_experiments.py --pilot                  pilot
    python scripts/run_experiments.py --only E1                one block of the full experiment
    python scripts/run_experiments.py --max-hours 3            stop cleanly after three hours

A run can be interrupted at any time.  The same command continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.runner import (ChainSpec, Scheduler, TimeBudgetExceeded, TraceStore, chain_coroutine,  # noqa: E402
                               expand_config, run_chains)
from src.benchmark.generator import build_benchmark  # noqa: E402
from src.models.compressor import build_compressor  # noqa: E402
from src.models.llm_backend import LLMResponse, ResponseCache, build_backend  # noqa: E402


def load_config(args: argparse.Namespace) -> dict:
    path = Path(args.config) if args.config else ROOT / "configs" / ("pilot.yaml" if args.pilot else "full_experiment.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if args.budget:
        cfg["message_budget"] = args.budget
    if cfg["message_budget"] == "from_pilot":
        calibration = Path(args.out) / "pilot" / "csv" / "calibration.json"
        if calibration.exists():
            cfg["message_budget"] = json.loads(calibration.read_text(encoding="utf-8"))["message_budget"]
            print(f"[config] message budget from the pilot: {cfg['message_budget']} tokens")
        elif args.dry_run:
            cfg["message_budget"] = 160
            print("[config] no pilot calibration yet, the estimate assumes 160 tokens per message")
        else:
            sys.exit(f"{calibration} not found. Run the pilot and scripts/export_results_csv.py --pilot first, "
                     f"or set --budget.")
    return cfg


# ------------------------------------------------------------------------------- dry run
class CountingBackend:
    """Answers with placeholder text of a plausible length.  Only counts; nothing is saved."""
    signature = "dry-run"

    @staticmethod
    def _text(r) -> str:
        # Distinct per request; identical answers would make later prompts collapse into one call.
        # A revision repeats the missing statements, so it is accepted and the chain continues from it.
        tail = r.prompt[r.prompt.rfind("not reflected in it:"):] if r.purpose == "revise" else ""
        return ResponseCache.key("dry-run", r)[:8] + " " + tail + " item" * int(r.max_new_tokens * 0.6)

    def generate(self, requests):
        return [LLMResponse(self._text(r), len(r.prompt) // 4, int(r.max_new_tokens * 0.6), False)
                for r in requests]

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def truncate(self, text: str, n: int) -> str:
        return text[:n * 4]


class NoCache:
    """Cache stand-in of the dry run: identical requests are counted once, as in a real run."""
    def __init__(self):
        self.seen: dict[str, LLMResponse] = {}
    key = staticmethod(ResponseCache.key)

    def get(self, key):
        return self.seen.get(key)

    def put(self, items, signature):
        self.seen.update({k: r for k, _, r in items})


class NoCompressor:
    name = "none"

    def compress(self, text, budget, count_tokens):
        return text[:budget * 4]


def dry_run(chains: list[ChainSpec]) -> None:
    tasks, groups = build_benchmark(), defaultdict(list)
    for c in chains:
        groups[c.experiment, c.model].append(c)
    print(f"\n{'block':14s}{'model':10s}{'chains':>8s}{'calls':>9s}{'output tokens':>15s}")
    total_calls = total_tokens = 0
    for (exp, model), group in groups.items():
        scheduler = Scheduler(CountingBackend(), NoCache(), verbose=False)
        coroutines = {c.chain_id: chain_coroutine(c, tasks[c.task_id], scheduler.backend, NoCompressor()) for c in group}
        progress = scheduler.run(coroutines, lambda *_: None)
        total_calls += progress.calls
        total_tokens += progress.tokens
        print(f"{exp:14s}{model:10s}{len(group):8d}{progress.calls:9d}{progress.tokens:15,d}")
    print(f"{'total':24s}{len(chains):8d}{total_calls:9d}{total_tokens:15,d}")
    print("Upper estimate: the verifier is assumed to request a revision every time. Divide the output tokens by "
          "the tokens per second reported in the pilot to get the GPU time.\n")


# ------------------------------------------------------------------------------ manifest
def environment() -> dict:
    import importlib.metadata as md
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "bitsandbytes", "accelerate", "autogen-agentchat", "anthropic", "openai"):
        try:
            info[package] = md.version(package)
        except md.PackageNotFoundError:
            pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    info["git_commit"] = git.stdout.strip() or None
    return info


def log_session(path: Path, cfg: dict, session: dict) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sessions": []}
    manifest["config"] = cfg
    manifest["sessions"].append(session)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", action="store_true", help="use configs/pilot.yaml")
    p.add_argument("--config", help="path of another config file")
    p.add_argument("--only", nargs="+", help="names of experiment blocks")
    p.add_argument("--models", nargs="+", help="restrict the run to these models")
    p.add_argument("--out", default=str(ROOT / "results"), help="output folder")
    p.add_argument("--budget", type=int, help="override the token budget of a message")
    p.add_argument("--max-hours", type=float, help="stop cleanly after this time")
    p.add_argument("--dry-run", action="store_true", help="count calls without loading a model")
    args = p.parse_args()

    cfg = load_config(args)
    chains = expand_config(cfg, args.only)
    if args.models:
        chains = [c for c in chains if c.model in args.models]
    if not chains:
        sys.exit("Nothing to run: check --only and --models.")
    if args.dry_run:
        return dry_run(chains)

    out = Path(args.out) / cfg["run_name"]
    store, deadline = TraceStore(out / "traces"), time.time() + args.max_hours * 3600 if args.max_hours else None
    chunk, finished_all = 96, True
    models = list(dict.fromkeys(c.model for c in chains))
    for model in models:
        group = [c for c in chains if c.model == model]
        open_chains = [c for c in group if c.chain_id not in store.finished]
        print(f"\n[{model}] {len(group)} chains, {len(group) - len(open_chains)} already finished")
        if not open_chains:
            continue
        started, backend = time.time(), build_backend(cfg["models"][model])
        cache = ResponseCache(out / "cache" / model)
        needs_compressor = any(c.protocol == "compression" for c in open_chains)
        compressor = build_compressor(cfg["compressor"]) if needs_compressor else None
        status, stats = "finished", {}
        try:
            # With merge_blocks all native blocks run side by side, which fills the GPU batches.
            def block_of(c: ChainSpec) -> str:
                return "all blocks" if cfg.get("merge_blocks") and c.framework == "native" else c.experiment
            for name in dict.fromkeys(block_of(c) for c in open_chains):
                block = [c for c in open_chains if block_of(c) == name]
                print(f" {name}: {len(block)} chains")
                if block[0].framework == "autogen":
                    from src.agents.autogen_adapter import run_autogen_chains
                    run_autogen_chains(block, backend, cache, store, chunk, deadline)
                else:
                    progress = run_chains(block, backend, compressor, cache, store, chunk, deadline)
                    stats[name] = {"new_calls": progress.calls, "new_tokens": progress.tokens,
                                   "generation_seconds": round(progress.gen_seconds, 1)}
        except (TimeBudgetExceeded, KeyboardInterrupt) as stop:
            status, finished_all = "stopped", False
            print(f"\n[{model}] stopped ({type(stop).__name__}). Run the same command again to continue.")
        finally:
            log_session(out / "manifest.json", cfg, {
                "model": model, "backend": backend.signature, "status": status, "blocks": stats,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
                "minutes": round((time.time() - started) / 60, 1), "environment": environment()})
            backend.close()
        if status == "stopped":
            break
    done = sum(c.chain_id in store.finished for c in chains)
    print(f"\n{done} of {len(chains)} chains finished. Output: {out}")
    if finished_all:
        print(f"Next step: python scripts/export_results_csv.py --run {cfg['run_name']}")


if __name__ == "__main__":
    main()
