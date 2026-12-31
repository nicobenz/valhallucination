import importlib.machinery
import os
import sys
import types
from pathlib import Path

import pytest

from valhallucination import pipeline
from valhallucination.pipeline import Context, PipelineError, Stage

STAGES = (
    Stage("a", 1, "make a", (), ("a",)),
    Stage("b", 2, "make b from a + curated", ("a", "curated"), ("b",)),
    Stage("c", 3, "make c from b", ("b",), ("c",)),
)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    calls = []
    for s in STAGES:
        def run(ctx, name=s.name):
            calls.append(name)
            (ctx.paths[name]).write_text(name)
        mod = types.ModuleType(f"valhallucination.stages.{s.name}")
        mod.__spec__ = importlib.machinery.ModuleSpec(mod.__name__, None)
        mod.run = run
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    paths = {k: tmp_path / k for k in ("a", "b", "c", "curated")}
    paths["curated"].write_text("hand-made")
    c = Context(tmp_path, {}, paths)
    c.calls = calls
    return c


def run(ctx, **kw):
    pipeline.run(ctx, stages=STAGES, **kw)


def test_runs_all_then_skips(ctx):
    run(ctx)
    assert ctx.calls == ["a", "b", "c"]
    run(ctx)
    assert ctx.calls == ["a", "b", "c"]


def test_changed_input_reruns_downstream(ctx):
    run(ctx)
    later = os.stat(ctx.paths["curated"]).st_mtime + 10
    os.utime(ctx.paths["curated"], (later, later))
    run(ctx)
    assert ctx.calls[3:] == ["b", "c"]


def test_force_one_stage_reruns_downstream(ctx):
    run(ctx)
    run(ctx, start="b", stop="b", force=True)
    assert ctx.calls[3:] == ["b"]
    run(ctx)  # c is now stale because b is newer
    assert ctx.calls[4:] == ["c"]


def test_missing_curated_input_blocks(ctx):
    ctx.paths["curated"].unlink()
    with pytest.raises(PipelineError, match="missing curated"):
        run(ctx)
    assert ctx.calls == []  # fails before running anything
    run(ctx, stop="a")
    assert ctx.calls == ["a"]


def test_failed_stage_is_not_marked_done(ctx, monkeypatch):
    def boom(ctx):
        ctx.paths["b"].write_text("partial")
        raise RuntimeError("crash")
    monkeypatch.setattr(sys.modules["valhallucination.stages.b"], "run", boom)
    with pytest.raises(RuntimeError):
        run(ctx)
    assert pipeline.stage_status(ctx, STAGES[1], STAGES) == "pending"


def test_unimplemented_stage_stops_with_issue(ctx, monkeypatch):
    monkeypatch.delitem(sys.modules, "valhallucination.stages.c")
    with pytest.raises(PipelineError, match="c: not implemented yet \\(see #3\\)"):
        run(ctx)
    assert ctx.calls == []


def test_dry_run_runs_nothing(ctx):
    run(ctx, dry_run=True)
    assert ctx.calls == []


def test_gitkeep_does_not_count_as_output(ctx):
    d = ctx.paths["a"]
    d.mkdir()
    (d / ".gitkeep").touch()
    assert pipeline._files(d) == []


def test_real_config_matches_stages():
    ctx = pipeline.load_context(Path(__file__).parents[1] / "pipeline.toml")
    for s in pipeline.STAGES:
        for key in s.inputs + s.outputs:
            assert key in ctx.paths, f"{s.name}: {key} missing from [paths]"
