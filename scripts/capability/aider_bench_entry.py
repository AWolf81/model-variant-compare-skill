#!/usr/bin/env python3
"""Runs Aider's benchmark/benchmark.py with a model metadata file (used by aider_bench.sh).

benchmark.py loads model *settings* (--read-model-settings) but only aider's built-in model
*metadata*, so an unknown local model has no context window (max_input_tokens 0: aider never warns
and keeps chat history at the 1K floor). This wrapper registers our metadata JSON first, then hands
the command line to benchmark.py's own typer app unchanged.

    python aider_bench_entry.py --model-metadata META.json -- <benchmark.py args>

AIDER_DIR (default /aider, the path inside the Docker image) is the pinned aider checkout.
From the runpod-supermuse-glimmer harness; the checkout path is now an env var so the same file works
in the Docker image and in a venv on a pod.
"""
import os
import sys

AIDER_DIR = os.environ.get("AIDER_DIR", "/aider")
sys.path.insert(0, os.path.join(AIDER_DIR, "benchmark"))  # benchmark.py imports its siblings


def main():
    argv = sys.argv[1:]
    meta = None
    if argv[:1] == ["--model-metadata"]:
        meta, argv = argv[1], argv[2:]
    if argv[:1] == ["--"]:
        argv = argv[1:]

    from aider import models

    if meta:
        loaded = models.register_litellm_models([meta])
        if not loaded:
            sys.exit(f"model metadata not loaded: {meta}")
        print(f"[entry] model metadata: {meta}", flush=True)

    import benchmark

    sys.argv = ["benchmark.py"] + argv
    code = 0
    try:
        benchmark.app()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    # benchmark.py leaves a non-daemon thread behind (litellm/aider background worker), so a normal
    # interpreter exit hangs forever after the final stats. Results are already on disk.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
