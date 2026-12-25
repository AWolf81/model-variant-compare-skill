# Python-only variant of Aider's benchmark image (aider repo benchmark/Dockerfile).
#
# The official image also installs Go, Rust, Node, OpenJDK 21 and Boost for the other polyglot
# languages (~10+ GB, two of them via remote installer scripts). The capability pack only runs the 34
# Python exercises, which need Python + pytest, so the image keeps what the official one uses for
# Python: CPython 3.11 and `pip install -e /aider[dev]` (pinned requirements-dev.txt), with the aider
# checkout copied in at /aider like the original. (From the runpod-supermuse-glimmer harness.)
#
# Build context = the pinned aider clone (scripts/capability/aider_bench.sh builds it on demand):
#   docker --context default build -f assets/capability/aider.Dockerfile -t aider-bench-py:<sha7> <aider clone>
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /aider
RUN pip install --no-cache-dir --upgrade pip uv \
    && uv pip install --system --no-cache-dir -e "/aider[dev]"
# The container runs as the host user (so run dirs on the bind mount are not root-owned);
# let any uid read the root-owned /aider git repo (benchmark.py records its commit hash).
RUN git config --system --add safe.directory '*'
WORKDIR /aider
