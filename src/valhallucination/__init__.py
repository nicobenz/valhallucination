import argparse
import sys
from pathlib import Path


def main() -> None:
    from valhallucination import pipeline

    names = [s.name for s in pipeline.STAGES]
    parser = argparse.ArgumentParser(
        prog="loki", description="Valhallucination training pipeline. Loki, god of lies, runs it."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the training pipeline, skipping up-to-date stages")
    run.add_argument("--from", dest="start", choices=names, help="first stage to consider")
    run.add_argument("--to", dest="stop", choices=names, help="last stage to consider")
    run.add_argument("--only", choices=names, help="consider just this stage")
    run.add_argument("--force", action="store_true", help="rerun selected stages even if up to date")
    run.add_argument("--dry-run", action="store_true", help="show the plan without running anything")
    run.add_argument("--ignore-ollama", action="store_true", help="don't stop if Ollama has a model on the GPU")
    run.add_argument("--config", type=Path, default=Path("pipeline.toml"))

    status = sub.add_parser("status", help="show which stages are done")
    status.add_argument("--config", type=Path, default=Path("pipeline.toml"))

    args = parser.parse_args()
    try:
        ctx = pipeline.load_context(args.config)
        if args.command == "status":
            pipeline.run(ctx, dry_run=True)
        else:
            start, stop = (args.only, args.only) if args.only else (args.start, args.stop)
            pipeline.run(ctx, start, stop, force=args.force, dry_run=args.dry_run,
                         ignore_ollama=args.ignore_ollama)
    except (pipeline.PipelineError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
