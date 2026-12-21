# Optional Zstandard for platform trace reads

**P3 — The Linux server install shrank 37.2%.** The [previous
build](STREAM_PRESSURE.md) at `521355db` required `httpx[zstd]`. The
updated build at `d236d061` requires `httpx` and offers `timbal[zstd]`.
Both are SDK-free builds of Timbal 3.0.0b1. The change is confined to
packaging. HTTPX negotiates and decodes responses in both versions.

Use `pip install "timbal[server,zstd]"` to keep Zstandard on a server.
The `all` extra includes it. If another package installs `zstandard`,
HTTPX can still advertise it. Trace uploads negotiate gzip separately.

## Real platform reads

**P3 — All 72 trace reads passed on the production platform.** I used
the three archived TestModel runs in the
[trace storage report](../../rfcs/platform-trace-storage-sdk-results.md).
No runs were created or changed. The [check](check_trace_reads.py) disables
the process trace cache, requires a network response for each read and
exercises the real [platform provider](../../python/timbal/state/tracing/providers/platform.py).
For every run it requests the full trace, the advertised `select=resume`
projection, then another strict full read. These returned eight, one
and eight spans respectively. The trace JSON, parent identifiers and
reconstructed spans agreed across all installations for each projection.

The following totals cover nine GETs each. I checked the base and server
installations separately, using the previous server as the reference
in both passes. Both passes returned the same sizes and encodings.
The identity control explicitly requested uncompressed responses.

| Install | Advertised encodings | Response | HTTP body bytes |
| --- | --- | --- | ---: |
| Checkpoint | gzip, deflate, zstd | zstd | 10,568 |
| Default | gzip, deflate | gzip | 14,431 |
| Zstandard extra | gzip, deflate, zstd | zstd | 10,568 |
| Identity control | identity | identity | 76,222 |

**P3 — Gzip transferred 36.6% more bytes than Zstandard** for this mix,
while still saving 81.1% against identity. The three full responses
totalled 5,684 bytes with gzip and 4,070 with Zstandard. The three
projections totalled 3,063 and 2,428 bytes. The sample covers small,
similar traces from one platform host. It cannot characterize compression
ratios for large tools or guarantee negotiation on a custom proxy that
forces Zstandard. Keep the extra for those proxies and consider it for
applications that load many long conversations.

## Size, startup and memory

The table sums installed distribution files excluding bytecode. The
archive column uses sorted tar entries and gzip level 6. The Linux
targets use x86-64 manylinux wheels, the macOS targets use arm64 wheels.
Both use CPython 3.12 and the same dependency versions. The base install
dropped from 34 distributions to 33 and the server from 39 to 38.
Timbal's own wheel grew by 44 bytes. Removing the native dependency from
the default install accounts for the footprint reduction.

| Install | Installed MiB before → after | Archive MiB before → after |
| --- | ---: | ---: |
| Linux base | 59.36 → 36.60 | 16.12 → 10.83 |
| Linux server | 61.16 → 38.39 | 16.58 → 11.29 |
| macOS base | 43.12 → 41.38 | 13.19 → 12.58 |
| macOS server | 45.27 → 43.53 | 13.79 → 13.18 |

**P3 — Cold start and resident memory changed little on macOS.** The
[driver](bench_zstd_startup.py) interleaved 18 fresh processes per build
in all six launch orders, repeated three times. It used the real
`python -m timbal.server` with precompiled bytecode, isolated imports
and TestModel. Readiness runs from process launch through a successful
health check. The first stream is a separate local HTTP request with
validated output. RSS was sampled 200 ms after each milestone.

| Median on macOS arm64, Python 3.12.8 | Checkpoint | Default | With extra |
| --- | ---: | ---: | ---: |
| Ready, ms | 424.6 | 419.0 | 426.0 |
| First local stream, ms | 7.7 | 8.8 | 8.3 |
| RSS at readiness, MiB | 71.19 | 70.93 | 71.22 |
| RSS after stream, MiB | 71.40 | 71.16 | 71.45 |

The default reached readiness sooner in 11 of 18 paired rounds. The
5.6 ms difference between medians is smaller than the 10 ms retry
interval for the readiness probe. Launches ranged from 394 to 1,306 ms.
These results do not establish a reliable startup speedup. Linux was
measured for disk size only.

A separate 18 rounds of `-X importtime` showed that `import timbal` alone
did not load Zstandard in any install. Importing `Agent` loaded HTTPX.
Median cumulative time under `httpx._decoders` fell from 1.79 ms to
0.38 ms and returned to 1.73 ms with the extra. HTTPX still checks for
the optional package when absent. These profiles are separate from
the server timings.

## Verification and reproduction

The selected platform, tracing, HTTP and provider suites passed 1,252
tests, with two Windows-only skips and seven deselected integration
cases. The [compression regression test](../../python/tests/state/tracing/providers/test_platform_compression.py)
also ran in clean base and server targets, each with and without the
extra. All four passed gzip and identity. The two opt-in installs also
passed Zstandard. Frozen dependency exports include `zstandard` for
`zstd` and `all` and omit it for base and `server`.

Build the [isolated wheels](INTEGRATION.md#repeat-the-checks) from both
revisions with the same beta version. Point `old` and `new` to the wheels.
Use a single constraints file with the locked Zstandard version for
all targets. The driver requires the development environment with the
server extra. Run from the updated checkout.

```bash
work=$(mktemp -d)
py=.venv/bin/python
uv export --frozen --extra server --extra zstd --no-dev --no-emit-project --no-hashes > "$work/constraints.txt"
install_target() {
  uv pip install --python "$py" --target "$work/$1" -c "$work/constraints.txt" "$2"
  "$py" -S -m compileall -q "$work/$1"
}
install_target checkpoint "$old[server]"
install_target default "$new[server]"
install_target extra "$new[server,zstd]"
install_target base "$new"
install_target opt "$new[zstd]"
"$py" benchmarks/live_http/bench_zstd_startup.py --checkpoint "$work/checkpoint" --default "$work/default" --extra "$work/extra" --rounds 18 --output "$work/startup.json"
"$py" benchmarks/live_http/bench_size.py "$work/default"
PYTHONPATH="$work/default" "$py" -SB -X importtime -c 'from timbal import Agent'
```

For the Linux size checks add `--python-platform x86_64-manylinux_2_28`
and `--only-binary=:all:` to the installation command and pass `--linux` to
`bench_size.py`. For read-only live checks configure a matching Timbal
profile, set `TIMBAL_APP_ID` and supply a comma-separated
`TIMBAL_TRACE_RUN_IDS` of immutable test runs. Select a host that
advertises resume projections.

```bash
"$py" benchmarks/live_http/check_trace_reads.py --checkpoint "$work/checkpoint" --default "$work/default" --extra "$work/extra" --output "$work/server-live.json"
"$py" benchmarks/live_http/check_trace_reads.py --checkpoint "$work/checkpoint" --default "$work/base" --extra "$work/opt" --output "$work/base-live.json"
```

The [measurements](results/trace-compression.json) include the per-process
timings, distribution totals, encoding headers and byte counts. They omit
credentials, trace contents, run IDs and comparison digests.
