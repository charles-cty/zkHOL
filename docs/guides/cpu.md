# CPU proving and memory

Start with the automatic settings. The prover chooses arithmetic kernels at runtime and checks the proof workspace against available memory. Use a RAM target to control how much work the scheduler admits. Use an operating system limit for isolation.

```sh
cargo build --locked --release -p zkhol-cli
target/release/zkhol hardware-info
target/release/zkhol bench --steps 16383 --fib-n 20
ZKHOL_PROFILE=1 target/release/zkhol bench --steps 16383 --fib-n 20 --ram-budget-mb 64
```

## Set resource limits

| Control | Effect |
| --- | --- |
| `--ram-budget-mb N` | Sets the CLI process target in MiB. The runtime uses the smaller of this value and its initial safe estimate. Zero permits zero bytes. |
| `prove --recursive` | Gives each rule segment its own proof and combines the segments in a binary tree. |
| `prove --max-segment-rows N` | Caps the number of HOL steps in each lowering segment. |
| `bench --segment-rows N` | Applies the same cap to a synthetic workload. The computation adds one HOL step to `--steps`. |
| `RAYON_NUM_THREADS` | Sets the worker count. |
| `ZKHOL_SPILL_DIR` | Selects an existing parent directory for temporary tables. Use a local disk with enough space. Linux rejects detected tmpfs and ramfs volumes. |
| `ZKHOL_PROFILE=1` | Writes commitment times, cache use and individual table timings to standard error. Concurrent times can overlap. |

On Linux the runtime checks available host RAM, process resident set size (RSS), address space and visible cgroup limits. It reserves one eighth of the available allowance as a margin, with a minimum of 2 MiB and a maximum of 512 MiB.

## Plan segments and storage

The [planner](../../crates/zkhol-zk/src/schedule.rs) first tries the requested segment size. If the estimate exceeds 80% of the available budget, it tries smaller powers of two. It estimates lowering and proving separately. The larger estimate controls admission. Very small segments increase the number of table headers and the storage for alignment and padding.

For example, 4,096 chain steps plus one computation produce 4,097 HOL steps. A cap of 1,024 gives four full segments and a last segment with one step. In direct mode, all five supply a single 8,192-row rule domain. The prover checks the padding in each input, reads the active rows directly into the transform buffers and adds zeros at the end of the domain. It keeps no separate merged rule table.

In [recursive mode](../design/aggregation.md), the same example gives five independent rule proofs. The planner checks a leaf workspace and the pending proofs before selecting the cap. After lowering, the prover builds the key for each distinct parent shape. It checks the parent workspace against the RAM target and can spill cold inputs. It reserves each leaf's input transfer, plan, workspace and output before parallel dispatch. Under pressure, the batch shrinks to one worker. A completed batch enters the reduction in step order.

The first segment includes global type, term, computation and semantic tables. These tables can exceed the step cap. After counting lookup reads, the prover can write completed segments to disk. During lowering, it starts moving cold segments to disk below one third free memory and stops above one half. Before proving, it checks the actual global table heights. If more space is necessary, it writes rule inputs to disk in reverse segment order. It can read a range of a spilled column without loading the entire table.

The [ZK profile](../design/zero-knowledge.md) adds padding and a hiding commitment per active table. The scheduler can cache that commitment or regenerate it from its seed. It reserves memory before it assigns work. At 60%, 75%, 85% and 95% pressure it limits cache growth, evicts data, increases disk use and enters critical pressure, respectively. It checks the root of each recomputed commitment against the root in the transcript.

For a large low-degree extension (LDE), the prover can transform one column at a time. It reads tiles of 4,096 rows with CRC32 checks for hashing, AIR and DEEP. Each AIR tile includes the next four rows for transitions. The last tile wraps to row zero.

## CPU execution

On x86-64, the runtime detects AVX-512F and AVX2 for batches of 16 and 8 field elements. Small batches use scalar arithmetic. Packed values use Montgomery form in registers. Stored columns and proofs use canonical field elements.

Rayon groups small independent tables and distributes work on large tables by column or block. Each Poseidon2 lane hashes one row or one pair of Merkle children. Number-theoretic transforms (NTTs) use register shuffles for the first three stages and slice operations for larger stages. For split rule inputs, each LogUp task processes at most 4,096 rows in one segment. The table reservation covers one task. The scheduler reserves additional buffers up to the worker count and the number of remaining tiles. Each task computes a local exclusive prefix sum. The prover adds the preceding totals in step order and fills the final padding with the accumulated total.

## Read the memory report

The CLI reports the requested and effective targets, peak RSS, peak table capacity, peak planned allocations and total disk reads and writes. The peaks overlap. Do not add them. RSS includes memory retained by the allocator. Linux cgroups can also charge the file cache and other processes.

If a job exceeds the available memory, check the reported phase and byte counts. The segment cap limits input storage and lookup work per task. In direct mode, coefficient columns, transform plans, Merkle trees and FRI layers scale with the [logical domain](../design/zero-knowledge.md#proof-domains). In recursive mode, the largest parent or global table can determine the memory requirement. If the smallest workspace exceeds the available budget, reduce the input or increase available memory.

For Rust applications, share a runtime and budget across concurrent jobs. Use `schedule::segment_rows`, `RelationalIrProgram::try_lower`, `check_bus_conservation(Some(&rt.ssd))` and `prove_zkhol_program`. For independent proofs, use `schedule::recursive_segment_rows` and the [recursive API](../design/aggregation.md#rust-api). Keep the store alive for the lifetime of the IR. The `cpu_with_budget` constructor sets a workspace allowance. The `auto` constructor also accounts for process RSS.

## Check memory limits

Run the [memory check](../../scripts/check_cpu_memory.sh) with a release CLI, cgroup v2 and a systemd user manager with delegated memory control.

```sh
bash scripts/check_cpu_memory.sh
```

The script runs separate scopes with swap disabled and checks memory limits, exit status and out-of-memory events. It uses 12 workers unless you set `RAYON_NUM_THREADS`. See [CPU measurements](../performance/benchmarks.md#cpu-workloads) for examples of segment and RAM settings.
