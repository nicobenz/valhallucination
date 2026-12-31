"""Pipeline stages.

Each stage is a module named after the stage (e.g. ``fetch.py``) with a
``run(ctx: valhallucination.pipeline.Context) -> None`` function. It reads
``ctx.paths[...]`` for its inputs and writes its outputs there. Import heavy
libraries (torch, unsloth) inside ``run`` so the CLI stays fast.
"""
