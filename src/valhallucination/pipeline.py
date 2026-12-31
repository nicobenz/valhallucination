"""Runs the training stages in order and skips the ones that are up to date.

A stage is up to date when it finished successfully before (it has a stamp in
``.pipeline/``), all its outputs exist, and none of its inputs changed since.
Rerunning a stage therefore makes every later stage that uses its outputs
stale, as in ``make``.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Stage:
    name: str
    issue: int
    help: str
    inputs: tuple[str, ...]  # keys of [paths]
    outputs: tuple[str, ...]
    gpu: bool = False


STAGES: tuple[Stage, ...] = (
    Stage("fetch", 4, "fetch pilot texts from heimskringla.no", (), ("raw",)),
    Stage("clean", 5, "strip markup, normalize to NFC", ("raw",), ("clean_texts",)),
    Stage("chunk", 6, "chunk into stage1.jsonl + eval split", ("clean_texts",), ("stage1", "stage1_eval")),
    Stage("baseline", 3, "run test prompts on untrained Gemma 4", ("prompts",), ("baseline",), gpu=True),
    Stage("pretrain", 9, "stage 1: continued pretraining", ("stage1", "stage1_eval"), ("stage1_adapter",), gpu=True),
    Stage("sft", 12, "stage 2: Q&A fine-tuning", ("stage1_adapter", "stage2"), ("sft_adapter",), gpu=True),
    Stage("dpo", 14, "stage 3: Direct Prophecy Optimisation", ("sft_adapter", "dpo"), ("dpo_adapter",), gpu=True),
    Stage("evaluate", 19, "run test prompts on the final model", ("prompts", "dpo_adapter"), ("final_eval",), gpu=True),
)

# Hand-made inputs no stage produces, and the issue that creates each one.
CURATED = {"prompts": 3, "stage2": 11, "dpo": 13}

STAMP_DIR = ".pipeline"


class PipelineError(Exception):
    pass


@dataclass
class Context:
    root: Path
    config: dict[str, Any]
    paths: dict[str, Path]


def load_context(config_file: Path) -> Context:
    config_file = config_file.resolve()
    with config_file.open("rb") as f:
        config = tomllib.load(f)
    root = config_file.parent
    paths = {key: root / value for key, value in config.get("paths", {}).items()}
    return Context(root, config, paths)


def _files(path: Path) -> list[Path]:
    """Files that count as content (a lone .gitkeep doesn't)."""
    if path.is_file():
        return [path]
    if path.is_dir():
        return [p for p in path.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    return []


def _newest_mtime(path: Path) -> float:
    return max((p.stat().st_mtime for p in _files(path)), default=0.0)


def _stamp(ctx: Context, stage: Stage) -> Path:
    return ctx.root / STAMP_DIR / f"{stage.name}.done"


def stage_status(ctx: Context, stage: Stage, stages: tuple[Stage, ...] = STAGES) -> str:
    """'done', 'pending', or 'blocked: <reason>'."""
    produced = {key for s in stages for key in s.outputs}
    for key in stage.inputs:
        if key not in produced and not _files(ctx.paths[key]):
            made_in = f", made in #{CURATED[key]}" if key in CURATED else ""
            return f"blocked: missing {ctx.paths[key].relative_to(ctx.root)}{made_in}"
    stamp = _stamp(ctx, stage)
    if not stamp.exists() or not all(_files(ctx.paths[k]) for k in stage.outputs):
        return "pending"
    if any(_newest_mtime(ctx.paths[k]) > stamp.stat().st_mtime for k in stage.inputs):
        return "pending"
    return "done"


def select(stages: tuple[Stage, ...], start: str | None, stop: str | None) -> list[Stage]:
    names = [s.name for s in stages]
    for name in (start, stop):
        if name is not None and name not in names:
            raise PipelineError(f"unknown stage {name!r}; stages: {', '.join(names)}")
    i = names.index(start) if start else 0
    j = names.index(stop) + 1 if stop else len(names)
    if i >= j:
        raise PipelineError(f"--from {start} comes after --to {stop}")
    return list(stages[i:j])


def is_implemented(stage: Stage) -> bool:
    return importlib.util.find_spec(f"valhallucination.stages.{stage.name}") is not None


def check_gpu(ignore_ollama: bool) -> None:
    """Fail early, before any long CPU stage, if the GPU stages can't run."""
    import torch

    if not torch.cuda.is_available():
        raise PipelineError(
            "CUDA is not available. Check `nvidia-smi`; do not change the driver "
            "on the server, it is shared with Ollama."
        )
    if ignore_ollama or shutil.which("ollama") is None:
        return
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    loaded = [line.split()[0] for line in out.splitlines()[1:] if line.strip()]
    if loaded:
        raise PipelineError(
            f"Ollama has {', '.join(loaded)} loaded on the GPU. Free the memory with "
            f"`ollama stop {loaded[0]}` (the service keeps running), or pass --ignore-ollama."
        )


def run(
    ctx: Context,
    start: str | None = None,
    stop: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    ignore_ollama: bool = False,
    stages: tuple[Stage, ...] = STAGES,
) -> None:
    selected = select(stages, start, stop)
    selected_names = {s.name for s in selected}
    statuses = {s.name: stage_status(ctx, s, stages) for s in selected}
    # A stage reruns if it is pending, forced, or an earlier selected stage will
    # rerun and produce one of its inputs.
    will_run: list[Stage] = []
    rerun_outputs: set[str] = set()
    for s in selected:
        if force or statuses[s.name] != "done" or rerun_outputs & set(s.inputs):
            will_run.append(s)
            rerun_outputs.update(s.outputs)

    for s in stages:
        if s.name not in selected_names:
            mark = "  skip "
        elif s in will_run:
            mark = "  run  " if not statuses[s.name].startswith("blocked") else "  ✗    "
        else:
            mark = "  done "
        todo = "" if is_implemented(s) else f"  [not implemented, #{s.issue}]"
        note = f"  ({statuses[s.name]})" if statuses.get(s.name, "").startswith("blocked") else ""
        print(f"{mark}{s.name:<9} {s.help}{todo}{note}")

    if dry_run or not will_run:
        if not will_run:
            print("Everything is up to date.")
        return

    # Check everything up front so a long run doesn't fail halfway through.
    problems = [
        f"{s.name}: {statuses[s.name].removeprefix('blocked: ')}"
        for s in will_run if statuses[s.name].startswith("blocked")
    ] + [f"{s.name}: not implemented yet (see #{s.issue})" for s in will_run if not is_implemented(s)]
    if problems:
        raise PipelineError("cannot run the pipeline:\n  " + "\n  ".join(problems)
                            + "\nUse --to to run only the earlier stages.")
    if any(s.gpu for s in will_run):
        check_gpu(ignore_ollama)

    for s in will_run:
        print(f"\n==> {s.name}: {s.help}")
        stamp = _stamp(ctx, s)
        stamp.unlink(missing_ok=True)
        importlib.import_module(f"valhallucination.stages.{s.name}").run(ctx)
        missing = [k for k in s.outputs if not _files(ctx.paths[k])]
        if missing:
            raise PipelineError(f"stage {s.name!r} finished without writing {', '.join(missing)}")
        stamp.parent.mkdir(exist_ok=True)
        stamp.touch()
    print("\nPipeline finished.")
