# Timbal with both provider SDKs removed

**P2 — Memory and first text.** A worker that had served both providers used
48.0 MiB less resident memory with HTTPX (37%). First text on a fresh worker
arrived 28% sooner for Claude Haiku 4.5 and 64% sooner for GPT-4.1 mini.
The first request accounts for most of the benefit. Both SDK imports were
already lazy in the reference implementation.

**P3 — Warm traffic.** Live warm calls were mixed. The HTTPX build finished
the median warm OpenAI stream 57 ms later. With identical captured bytes,
the warm saving was about 0.3 ms per Anthropic stream and 2.2 ms per OpenAI
stream. This sample supports a change for memory and cold latency. It does
not establish a sustained throughput gain.

[Individual measurements and package sizes](results/providers.json) include
each worker, each request time and both provider orders. Warm and concurrent
request arrays preserve submission order. Repeated usage values are stored once
per worker after checking equality. The second provider has its own usage.

## Live single-provider workers

Each column has six fresh server processes. In each pair the first build
alternated. After readiness each worker received one cold `/stream`, two
warm `/stream` and two warm `/run` requests. All 120 requests returned
`TIMBAL OK`. Claude Haiku 4.5 returned 21 input and 7 output tokens each
time. GPT-4.1 mini returned 20 input and 4 output tokens. The driver checked
the run ID, terminal status, answer, model-specific usage and streamed text.

| Median | Claude SDK | Claude HTTPX | GPT SDK | GPT HTTPX |
| --- | ---: | ---: | ---: | ---: |
| Launch to ready (ms) | 447 | 508 | 433 | 451 |
| Cold first SSE event (ms) | 211 | 54 | 396 | 56 |
| Cold first nonempty text (ms) | 656 | 474 | 915 | 334 |
| Cold stream complete (ms) | 682 | 491 | 970 | 604 |
| Launch to first text (ms) | 1,103 | 994 | 1,373 | 778 |
| Slowest health check during cold stream (ms) | 205 | 43 | 393 | 46 |
| Warm first nonempty text (ms) | 405 | 403 | 244 | 242 |
| Warm stream complete (ms) | 425 | 414 | 488 | 545 |
| Warm run complete (ms) | 411 | 401 | 521 | 526 |
| RSS at readiness (MiB) | 71.3 | 71.6 | 71.5 | 71.6 |
| RSS after first stream (MiB) | 89.4 | 79.3 | 117.9 | 79.6 |
| RSS after warm requests (MiB) | 89.5 | 79.4 | 118.2 | 79.6 |

HTTPX won cold first text in five of six Anthropic pairs and all six OpenAI
pairs. Pooled median readiness across the two live series was 444 ms with
SDKs and 485 ms with HTTPX. In the separate replay series it was 428 ms and
424 ms. There is no consistent startup improvement before the first request.

Launch to first text uses the median of each worker's readiness time plus its
own cold time to first text. This excludes the deliberate pause to sample
memory. The first SSE event can be a lifecycle notification. Health checks
used another connection approximately every 10 ms while the stream ran.

## Both providers on one worker

Six more pairs each served two real streams, one per provider, with the
second model selected on the request. Three pairs started with each model.
All 24 requests passed the model-specific usage and answer checks.

| Median | Both SDKs | Neither SDK |
| --- | ---: | ---: |
| RSS after Claude then GPT (MiB) | 128.4 | 80.2 |
| RSS after GPT then Claude (MiB) | 128.3 | 80.4 |
| RSS after both, pooled (MiB) | 128.3 | 80.3 |
| First GPT text after Claude (ms) | 887 | 304 |
| First Claude text after GPT (ms) | 614 | 401 |

The driver sampled process RSS via `ps` 200 ms after each checkpoint.
RSS includes shared pages. One HTTPX sample fell to 68.8 MiB after the
second provider, below its readiness sample. It is included in the median.
The other five were between 80.2 and 80.5 MiB. Some mixed-provider samples
overlapped the offline test run. Treat these numbers as local observations.

## Additional live checks

One pair per case. Each tool turn invoked a local lookup exactly once and
returned the correct code. Each concurrent batch followed one cold stream.
These single samples check functionality and do not establish a ranking.

| Case | Both SDKs | Neither SDK |
| --- | ---: | ---: |
| Claude tool turn, including final answer | 1,284 ms | 1,073 ms |
| GPT tool turn, including final answer | 4,104 ms | 2,153 ms |
| Claude four concurrent warm streams, batch complete | 453 ms | 453 ms |
| GPT four concurrent warm streams, batch complete | 655 ms | 790 ms |

## Fixed-response replay

One live capture per model supplied 1,247 bytes for Anthropic Messages and
6,301 bytes for OpenAI Responses. Both builds replayed the same respective
body in a single buffer at the HTTPX transport boundary with dummy keys.
The incoming TCP connection, Timbal server, agent, request construction,
SSE decoding, collector and response serialization ran normally. This
excludes upstream network and generation time. Four alternating pairs
handled one cold stream and 30 warm requests per endpoint per worker,
giving 120 warm observations per endpoint per build per provider.

| Median (ms) | Claude SDK | Claude HTTPX | GPT SDK | GPT HTTPX |
| --- | ---: | ---: | ---: | ---: |
| Cold stream complete | 213.51 | 54.46 | 582.50 | 52.68 |
| Warm stream complete | 3.02 | 2.71 | 5.00 | 2.83 |
| Warm run complete | 2.23 | 2.08 | 4.60 | 2.19 |

## Installation footprint

These are clean wheel installations. Linux uses x86-64 manylinux wheels
installed into a separate target on macOS. Timings and RSS are macOS only.
The [size driver](bench_size.py) sums files in distribution RECORDs excluding
bytecode, Python and the OS. Compressed sizes use tar and gzip level 6.

| Metric | Both SDKs | Neither SDK |
| --- | ---: | ---: |
| Timbal wheel alone (MiB) | 1.82 | 1.82 |
| macOS base installation (MiB) | 50.68 | 44.25 |
| macOS server installation (MiB) | 52.81 | 46.37 |
| macOS server compressed (MiB) | 15.16 | 14.02 |
| Linux base installation (MiB) | 67.02 | 60.49 |
| Linux server installation (MiB) | 68.80 | 62.26 |
| Linux server compressed (MiB) | 17.99 | 16.80 |
| Server distributions including Timbal | 47 | 40 |
| Server files | 3,448 | 1,747 |

The wheel grew by 2,706 bytes. The runtime drops `anthropic`, `openai`,
`distro`, `docstring-parser`, `jiter`, `sniffio` and `tqdm`. HTTPX and
httpx-sse were already installed in the reference server. All shared
distribution versions matched. The SDKs remain in the development group
for reference fixtures and benchmarks.

## Scope and rollout

Both builds used Timbal 3.0.0b1, Python 3.12.8 on macOS arm64, Uvicorn 0.41.0,
HTTPX 0.28.1, precompiled bytecode and the same faster YAML loader. The SDK
reference is tag `v3.0.0b1` at `47b3f92f` with that loader, OpenAI 2.24.0
and Anthropic 0.84.0. The comparison used one local `python -m timbal.server`
worker per process with a clean home and direct provider credentials. The
driver isolated each installation with `-S -B` and checked module availability.
The [OpenAI-only experiment](OPENAI.md) was a separate run.

**P2 — Compatibility.** HTTPX uses Timbal's retry settings and its own
exception types. The SDKs could retry internally even when this benchmark
set Timbal's retries to zero. The [follow-up integration tests](INTEGRATION.md)
cover both platform proxies, images, structured output, retries and stream
cancellation. They uncovered a proxy header issue and gaps in retry handling.
The measurements above predate those fixes. The size measurements include
the earlier Messages cleanup on early close. The live timings cover short
prompts with direct provider credentials.

## Reproduce

From the experiment worktree, prepare two clean build trees and target
directories. The lock export includes development pins to constrain the
reference SDKs. Only each wheel's server dependencies are installed.

```bash
uv sync --frozen --extra server
work=$(mktemp -d)
mkdir "$work/sdk-src" "$work/httpx-src"
git archive v3.0.0b1 python/timbal pyproject.toml README.md LICENSE | tar -xf - -C "$work/sdk-src"
cp python/timbal/core/models.py "$work/sdk-src/python/timbal/"
cp -R "$work/sdk-src/." "$work/httpx-src/"
cp pyproject.toml "$work/httpx-src/"
cp -R python/timbal/. "$work/httpx-src/python/timbal/"
uv export --frozen --extra server --group dev --no-emit-project --no-hashes > "$work/constraints.txt"
for arm in sdk httpx; do
  SETUPTOOLS_SCM_PRETEND_VERSION=3.0.0b1 uv build --wheel --out-dir "$work/$arm-dist" "$work/$arm-src"
  wheel="$work/$arm-dist/timbal-3.0.0b1-py3-none-any.whl[server]"
  uv pip install --python .venv/bin/python --target "$work/$arm" --compile-bytecode \
    -c "$work/constraints.txt" "$wheel"
  uv pip install --python .venv/bin/python --target "$work/$arm-linux" --only-binary=:all: \
    --python-platform x86_64-manylinux_2_28 -c "$work/constraints.txt" "$wheel"
  .venv/bin/python benchmarks/live_http/bench_size.py "$work/$arm"
  .venv/bin/python benchmarks/live_http/bench_size.py "$work/$arm-linux" --linux
done
```

The commands below **make billable API calls**. Export `ANTHROPIC_API_KEY`
and `OPENAI_API_KEY` or add `--env-file /path/to/.env` to the driver.
Each invocation prints one JSON record per worker. Replay makes one live
capture per invocation. Use the first command inside the loop alone for
the main 60-call comparison per provider.

```bash
compare_provider_builds() {
  .venv/bin/python benchmarks/live_http/compare_providers.py \
    --sdk "$work/sdk" --httpx "$work/httpx" "$@"
}
claude=anthropic/claude-haiku-4-5
gpt=openai/gpt-4.1-mini
for model in "$claude" "$gpt"; do
  compare_provider_builds --live "$model" --pairs 6 --warm 2
  compare_provider_builds --live "$model" --tool --warm 0
  compare_provider_builds --live "$model" --burst 4 --warm 0
  compare_provider_builds --live "$model" --replay --pairs 4 --warm 30
done
compare_provider_builds --live "$claude" --then "$gpt" --pairs 3 --warm 0
compare_provider_builds --live "$gpt" --then "$claude" --pairs 3 --warm 0
```
