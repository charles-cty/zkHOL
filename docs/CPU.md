# CPU proving and memory limits

Use the automatic settings first. The CPU prover selects AVX-512F, AVX2 or scalar arithmetic at runtime. It plans the proof layout before it samples global challenges.

```sh
cargo build --release --locked -p zkhol-cli
target/release/zkhol bench --steps 16383 --fib-n 20
ZKHOL_PROFILE=1 target/release/zkhol bench --steps 16383 --fib-n 20 --ram-budget-mb 64
```

| Control | Effect |
|---|---|
| `--ram-budget-mb N` | Sets a process memory target in MiB for the CLI. The runtime uses the smaller of this value and its initial safe estimate. Zero means zero available bytes. |
| `prove --max-segment-rows N` or `bench --segment-rows N` | Caps the number of HOL proof steps per segment. The planner can use fewer steps. |
| `RAYON_NUM_THREADS` | Sets the worker pool size. |
| `ZKHOL_PROFILE=1` | Reports main commitment time, cache use and chip timings to stderr. Concurrent chip times can overlap. |
| `ZKHOL_SPILL_DIR` | Selects an existing parent directory for a temporary spill store. Choose a local disk with sufficient space. Linux rejects spills to detected tmpfs or ramfs volumes. |

The CLI reports the requested and effective target, peak process RSS, peak resident table capacity, peak planned allocations and cumulative disk reads and writes. These measurements overlap. Do not add them. RSS includes allocator retention. Linux cgroups can also charge the file cache and other processes.

## How the prover uses memory

1. On Linux the runtime reads available host RAM, current RSS, the remaining address space and visible cgroup limits. It uses the smaller applicable allowance. It reserves one eighth of the available OS allowance as a margin, with bounds of 2 and 512 MiB. If OS signals are unavailable, the initial fallback allowance is 256 MiB before the margin.
2. The planner checks padded power-of-two domains, proof storage, worker scratch space and IR size. The bridge in `bench` adds one HOL step. A request for 4,096 chain steps thus produces 4,097 HOL steps. A separate tail can avoid an 8,192-row domain.
3. Lowering stores immutable digest inputs once per DAG node. It counts lookup reads before it can spill a completed proof segment. The first segment also contains the global type, term, computation and semantic tables. Their sizes can exceed the step cap.
4. The prover commits every active main table in canonical order. It reuses transform plans, shift powers, coefficients, LDE matrices and trees when memory permits. It issues global challenges only after all main roots enter the transcript.
5. The scheduler reserves bytes before dispatch. It groups small independent chips and lets large chips use the worker pool for columns and blocks. LogUp blocks write disjoint ranges. The merge adds the exclusive prefix from previous blocks. OOD evaluation shares powers of each point across columns.
6. When less memory is available, the scheduler stops cache growth, drops optional commitments and reduces concurrent work. It can recompute a main commitment and checks the resulting root. When a full LDE matrix exceeds the allowance, it transforms one column at a time. It reads CRC-checked tiles of 4,096 rows for hashing, AIR and DEEP. AIR reads the next four rows across tile boundaries, including the wrap to row zero.
7. The CLI writes the binary proof body to a temporary file in the output directory. It replaces the destination only after the write and flush succeed. It keeps the transparent v5 format and query count. Different segment layouts can produce different valid bytes.

The governor uses pressure thresholds of 60%, 75%, 85% and 95% for cache limits, eviction, aggressive spilling and critical pressure. Byte reservations apply at all levels. Lowering starts spilling cold segments below one third free and stops above one half free.

## Limits

The target is an admission estimate. Use an OS limit for isolation. The parser, HOL kernel, public statement, allocator overhead and external processes can change memory use between samples. The public statement and all segment proofs remain in memory. The active input table, coefficient columns, NTT plans, Merkle trees and FRI layers must still fit. Disk mode bounds the LDE matrices. It cannot admit an arbitrarily large single chip. On insufficient headroom the CLI reports the phase and required and available bytes. Reduce the workload or supply more memory if a fixed table exceeds the minimum.

For library use, share one runtime and budget across simultaneous jobs. Use `schedule::segment_rows`, `RelationalIrProgram::try_lower`, `check_bus_conservation(Some(&rt.ssd))` and `prove_zkhol_program`. Keep the store alive throughout the IR lifetime. The legacy `lower` wrapper expects success and can panic on admission failure. `cpu_with_budget` uses a workspace allowance. `auto` also considers process RSS. Direct field primitives and the single-chip convenience function have no runtime governor.

The IR now stores private DAG records in place of the three public expanded AST vectors. Public statement ASTs are unchanged. The scheduler replaces the old column-only row estimate. Callers that match pressure levels must handle the additional levels.

## Checks

```sh
cargo test --workspace --locked
cargo build --locked -p zkhol-verifier
bash scripts/check_cpu_memory.sh
```

The last command needs a release CLI, cgroup v2 and a systemd user manager with delegated memory control. It runs separate scopes with swap disabled. It defaults to 12 workers unless you set `RAYON_NUM_THREADS`. It checks the memory and swap limits, exit status and OOM events. Scopes below 48 MiB can return a controlled memory error. See the [measurements](BASELINE.md) for the tested configurations.
