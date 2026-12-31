"""Download the Gemma 4 base and instruct checkpoints named in pipeline.toml (#2).

    uv run scripts/download_models.py           # download both
    uv run scripts/download_models.py --vram    # then load each in 4-bit and report VRAM

Gemma 4 is Apache 2.0 and not gated, so no login is needed. If a checkpoint in
pipeline.toml ever is gated, accept its license on huggingface.co and run
`uv run hf auth login`.

Files go to the Hugging Face cache (~/.cache/huggingface, or $HF_HOME), where
Unsloth and transformers find them, not into checkpoints/.
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

ROOT = Path(__file__).resolve().parent.parent
# Weights and tokenizer only: skip other formats some repos ship alongside.
IGNORE = ["*.gguf", "*.pth", "original/*", "*.onnx"]


def gib(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def download(repo: str) -> Path:
    try:
        path = Path(snapshot_download(repo, ignore_patterns=IGNORE))
    except GatedRepoError:
        raise SystemExit(
            f"{repo} is gated. Accept the license at https://huggingface.co/{repo} "
            "and log in with `uv run hf auth login`, then run this again."
        ) from None
    except RepositoryNotFoundError:
        raise SystemExit(f"{repo} not found. Check [model] in pipeline.toml.") from None
    size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    print(f"  {repo}: {gib(size)} in {path}")
    return path


def measure_vram(repo: str, max_seq_length: int) -> None:
    """Peak VRAM for loading in 4-bit. Training needs more; #9 measures that."""
    import torch
    from unsloth import FastLanguageModel

    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = FastLanguageModel.from_pretrained(
        repo, max_seq_length=max_seq_length, load_in_4bit=True
    )
    peak = torch.cuda.max_memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    print(f"  {repo}: peak {gib(peak)} of {gib(total)} after loading in 4-bit")
    del model, tokenizer
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vram", action="store_true", help="load each model in 4-bit and report peak VRAM")
    args = parser.parse_args()

    with (ROOT / "pipeline.toml").open("rb") as f:
        config = tomllib.load(f)
    repos = [config["model"][k] for k in ("base", "instruct")]
    if not all(repos):
        raise SystemExit("Set [model] base and instruct in pipeline.toml first.")

    print("Downloading:")
    for repo in repos:
        download(repo)
    if args.vram:
        print("Measuring VRAM:")
        for repo in repos:
            measure_vram(repo, config["stage1"]["max_seq_length"])


if __name__ == "__main__":
    main()
