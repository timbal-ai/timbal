# Provider initialization and streaming replay at 128 concurrent requests

The reference is the performance branch at `a0fbffe9`, including the merge of
`main` at `838edef9`. The combined build is `49e3f07f`. All variants use
the same SDK-free `timbal[server]` installation. The
[comparison driver](compare_streams.py) starts a separate
Uvicorn worker, an OpenAI Responses and Anthropic Messages fixture in
another process, and a load generator. All traffic stays on loopback.
These timings include HTTP, parsing, scheduling and streaming. Live model
inference, external networks and the hosted platform are outside the test.

## What changed

- **trust** moves certificate loading on a cold provider lookup to the
  executor. Overlapping loads with matching loop and trust settings share
  the [same pending work](../../python/timbal/core/_http_trust.py) as MCP.
  A cancellation stops only that caller. A later miss loads the trust store
  again. The [client cache](../../python/timbal/core/llm/clients.py) still
  separates credentials, routes and providers. The router and voice warmup
  recheck it on return, before constructing a client. A warm hit does
  no executor work. The synchronous helper for explicit preloading remains
  available.
- **replay** stores the original lengths of compact [HTTP log](../../python/timbal/server/jobs.py)
  entries in an unsigned 64-bit array. This removes one retained Python
  integer for each length above the small-integer cache. The log still
  counts the full payload after prefix sharing, keeps an oversized last
  event and preserves reader cursors and eviction rules.
- **both** applies both changes. Pool sizes, timeouts, admission, GC settings
  and replay limits are unchanged. The beta wheel grew from 1,914,563
  to 1,915,378 bytes (+815 bytes), with no new dependencies. We checked
  the packaged Python runtime against the sources used in the combined build.

## Measurements

One arm64 Mac, Python 3.12.8, Uvicorn 0.41.0, HTTPX 0.28.1 and httpcore 1.0.9.
The first burst starts after the application is ready with zero provider clients.
Each trial starts a fresh worker and fixture. Target order reverses each round.
The first nonempty text delta is timed from the start of the client request.
Each burst sends 64 requests per provider using 16 persistent downstream clients.
One reader in eight disconnects after first text and finishes through paginated
replay. The driver validates sequence numbers, run IDs, exact output and usage.
The two workloads use one or 16 keys per provider. Reusing the keys in every
burst exercises the original provider connections.

Tables show the median of per-burst percentiles in milliseconds. Cold covers
the first burst of each trial. Warm covers all subsequent bursts. Throughput
is the median of 128 divided by warm burst wall time. RSS is median worker
resident memory after the last burst, before the 300-second expiry. The server
keeps up to 50,000 events and 32 MiB per job. RSS includes pools and the
Python allocator. Each burst ends with zero running jobs, zero busy or
queued upstream connections and 128 idle connections.

### HTTP, four rounds per build and workload

Five bursts per trial, with an initial unique text fragment and 128 more
deltas spaced 8 ms apart. Every worker retained 640 jobs and 86,080 events
at the final sample.

| Provider clients | Build | Cold p50 | Cold p95 | Warm p50 | Warm p95 | Warm streams/s | Final RSS MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | base | 233.2 | 320.4 | 175.3 | 293.4 | 90.2 | 107.0 |
| 2 | trust | 209.2 | 291.8 | 161.9 | 277.9 | 91.3 | 107.1 |
| 2 | replay | 232.5 | 319.6 | 165.2 | 282.5 | 90.4 | 104.4 |
| 2 | both | 204.3 | 286.6 | 172.4 | 290.7 | 89.4 | 104.7 |
| 32 | base | 624.4 | 669.0 | 174.8 | 233.7 | 92.9 | 130.8 |
| 32 | trust | 203.7 | 236.9 | 182.4 | 245.1 | 92.3 | 107.6 |
| 32 | replay | 622.0 | 663.2 | 173.4 | 242.4 | 92.6 | 128.3 |
| 32 | both | 189.5 | 228.6 | 179.2 | 243.6 | 92.5 | 104.9 |

**P2 — Loading certificates dominated the first burst across many credentials.**
At 32 clients, changing only initialization saved 432 ms at cold p95 and
23.2 MiB of final RSS. The much smaller two-client result is the relevant
comparison for a deployment with one key per vendor. These numbers measure
cold provider pools in a ready HTTP server. They exclude process startup.

**P2 — Packed replay saved about 2.5 MiB per 86,080 retained events.**
Across the two workloads the replay-only build retained about 85,000
fewer Python allocation blocks than the reference. The recorded payload
was still about 23.7 MiB. The benefit varies with the number and length
of retained payloads. RSS is a snapshot, and allocator behavior can
change it even when the event count stays fixed.

### Verified provider HTTPS, four rounds per build and workload

The provider served HTTPS using an ephemeral loopback certificate appended
to the standard CA bundle for verification. Each trial ran four bursts of
128 streams with 64 extra deltas. The downstream server still used HTTP.

| Provider clients | Build | Cold p50 | Cold p95 | Warm p50 | Warm p95 | Warm streams/s | Final RSS MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | base | 279.7 | 333.8 | 201.3 | 349.4 | 138.7 | 104.7 |
| 2 | both | 270.6 | 297.4 | 187.3 | 351.8 | 140.9 | 104.1 |
| 32 | base | 722.7 | 763.8 | 201.8 | 295.4 | 147.8 | 130.3 |
| 32 | both | 272.8 | 325.5 | 199.3 | 291.6 | 148.7 | 105.3 |

**P2 — The reduction on cold pools survived real TLS handshakes.** At
32 clients, cold p95 fell by 438 ms. Warm p95 changed by +2.3 ms at
two clients and −3.9 ms at 32 clients. Throughput rose slightly in both
workloads. Absolute throughputs across tables differ with stream length.

### Warm first-text follow-up

**P3 — The first 32-client HTTP comparison showed a 9.9 ms increase in warm
p95.** The 16 warm bursts per build ranged from 219 to 316 ms for the
reference and 211 to 288 ms with both changes. To check for a repeatable
difference, we alternated reference and combined builds in six pairs of
nine bursts using 64 extra deltas. We also repeated the original five
bursts of 128 extra deltas in four fresh pairs at 32 clients.

| 32 clients, warm HTTP | Bursts per build | Base p95 | Both p95 | Base streams/s | Both streams/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 extra deltas | 48 | 242.6 | 240.0 | 156.7 | 155.2 |
| 128 extra deltas, repeat | 16 | 262.5 | 251.6 | 90.8 | 91.1 |
| 128 extra deltas, original and repeat | 32 | 244.9 | 247.0 | 92.2 | 92.3 |

The first comparison and its repeat went in opposite directions. Pooling
the 128-delta bursts gives a 2.1 ms difference (+0.9%). For each of the
eight pairs, we also subtracted the reference worker's median warm p95
from its paired worker's median. Those differences ranged from −45.6 to
+20.6 ms. With 64 extra deltas, the combined build was 2.6 ms faster by
the burst median. These runs show no consistent warm slowdown across
workloads. They cannot exclude a small difference.

We kept all trials. In one repeat, reference RSS dropped from 116.4 to
92.0 MiB between bursts even as the number of retained events grew.
We cannot attribute the drop from the samples. The original matrix and
the repeat both show about 26 MiB lower median RSS with 32 clients.

## Connections and recovery

**P2 — All 68 workers reached 128 overlapping upstream streams.** Across
47,616 completed requests in 372 bursts, each worker used exactly 128
distinct upstream TCP peers. After the first burst the same connection set
served another 38,912 requests. Across all bursts, 5,952 downstream
readers disconnected and finished by replay. Reader disconnects leave
the upstream run active.

We tested explicit cancellation separately because interrupting an unfinished
HTTP/1.1 response can close its socket. A fresh worker for each build
alternated five bursts of 128 immediate cancellations with five bursts
of 128 completions. All 640 cancellations per build returned HTTP 204
and interrupted the corresponding provider stream. Both workers reached
zero upstream sockets, clients, pending requests and running jobs after
12 seconds idle, while the finished logs remained available. The final
two probes succeeded. Cancellation p95 was 46.7 ms on the reference and
45.2 ms with both changes. First-text p95 on recovery bursts was 326.1 and
311.3 ms respectively. This is a cleanup test with one trial per build.
It does not establish a cancellation speedup or long-term memory behavior.

## Regression coverage

The selected provider, HTTP, replay, tracing, voice and MCP suites passed
1,667 tests with four integration cases deselected. The 31 offline provider
shape tests also passed with `TIMBAL_SHAPE_CASES=32`. They compare the
Timbal and development SDK decoders on fragmented responses. The new
tests cover a cancelled waiter during a 128-way cold lookup, credential
and pool isolation, CA overrides, recovery after failed certificate loading,
voice warmup reuse and repeated eviction of compact logs.

## Reproduce

Run from the checkout containing these changes. Use a development environment
with the server extra and OpenSSL for the HTTPS test. The benchmark uses
separate install directories and always precompiles all packages in each
directory. This avoids comparing a bytecode cache hit to compilation at import.
The reference sources come from git, so the current checkout stays intact.

```bash
work=$(mktemp -d)
py="$PWD/.venv/bin/python"
mkdir -p "$work/src"
git archive a0fbffe9 pyproject.toml README.md LICENSE python/timbal | tar -x -C "$work/src"
uv export --frozen --extra server --no-emit-project --no-hashes > "$work/constraints.txt"
SETUPTOOLS_SCM_PRETEND_VERSION=3.0.0b1 uv build --wheel --out-dir "$work/dist" "$work/src"
wheel=$(find "$work/dist" -name 'timbal-*.whl' -print -quit)
uv pip install --python "$py" --target "$work/driver" psutil==7.2.2
uv pip install --python "$py" --target "$work/base" -c "$work/constraints.txt" "$wheel[server]"
for target in trust replay both; do
  cp -R "$work/base" "$work/$target"
  if [ "$target" != replay ]; then
    cp python/timbal/core/_http_trust.py python/timbal/core/mcp_transport.py "$work/$target/timbal/core/"
    cp python/timbal/core/llm/{anthropic_http,clients,http_transport,openai_http,router}.py "$work/$target/timbal/core/llm/"
  fi
  if [ "$target" != trust ]; then
    cp python/timbal/server/jobs.py "$work/$target/timbal/server/"
  fi
done
"$py" -S -m compileall -q -f "$work"/{base,trust,replay,both}
compare_streams() {
  PYTHONPATH="$work/driver" "$py" -B benchmarks/live_http/compare_streams.py "$@"
}
compare_streams "$work"/{base,trust,replay,both} --output "$work/matrix.jsonl"
compare_streams "$work"/{base,both} --tls --rounds 4 --waves 4 --chunks 64 --output "$work/tls.jsonl"
compare_streams "$work"/{base,both} --keys 16 --rounds 6 --waves 9 --chunks 64 --output "$work/warm.jsonl"
compare_streams "$work"/{base,both} --keys 16 --rounds 4 --waves 5 --chunks 128 --output "$work/matched.jsonl"
for target in base both; do
  PYTHONPATH="$work/driver" "$py" -B benchmarks/live_http/stress_server.py \
    --target "$work/$target" --diagnose --fixed-rate --interval 0.3 --concurrency 128 \
    --cooldown 12 --trace-sockets --reuse --pools 32 --client-ttl 1 --recovery \
    --chunks 64 --waves 10 --output "$work/recovery-$target.json"
done
```

The [results archive](results/provider-init.json) contains the per-burst
timings, worker samples and provider counters. Series start with the cold
burst. The recovery test has its own warmup and cleanup probes.
