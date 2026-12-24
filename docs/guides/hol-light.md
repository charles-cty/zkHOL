# Import HOL Light proofs from HOLTrace

Use an uncompressed [HOLTrace 1](https://holtrace.cr.yp.to/format.html) file. Both CPU and CUDA provers run the bundled HOLTrace C tools on the host. An existing trace requires no HOL Light installation, OCaml session or format conversion. To record new proofs from ML source, follow the upstream [holtrace-save instructions](https://holtrace.cr.yp.to/save.html).

## Prove a selected theorem

Run these commands from the repository root with a Rust toolchain and a C17 compiler. For CUDA, add `--features cuda` to the CLI build as described in the [CUDA guide](cuda.md). Build the standalone verifier separately.

```sh
cargo build --locked --release -p zkhol-cli
cargo build --locked --release -p zkhol-verifier
target/release/zkhol prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP --statement-only -o abs-statement.json
```

Review the signatures, definitions, assumptions and theorem statements. Keep the approved JSON separate from the proof. See the [trust model](../design/trust-model.md).

```sh
target/release/zkhol prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP -o abs.zkhol
target/release/zkhol-verify abs.zkhol --statement abs-statement.json --deny-axioms
```

The CLI detects HOLTrace input by the `.50` extension or the `HOLTrace 1` header. Each trace must start with `HOLTrace 1` followed by LF. Use `--format holtrace` to require this format. Preserve the final LF and all other bytes. Rust callers can use [`zkhol_hol::import_holtrace`](../../crates/zkhol-hol/src/frontend/holtrace.rs).

- Repeat `--theorem NAME` to select multiple named theorems. Use the same selection for the statement and proof. Selected results follow the order of the names in the pruned trace.
- Without a selection the importer builds the full trace and exports all named theorems. If no names occur, it exports the last theorem as `HOLTRACE_<id>` using its zero-based ID.
- Each name must be unique. Several names can refer to one theorem. An unknown or repeated selection stops import.

## Checks and resource use

1. The bundled [holtrace-verify](../../crates/zkhol-hol/holtrace/README.md) checks the entire input, including inference results, before the prover builds any witnesses.
2. For a selection, `holtrace-prune` keeps the selected proofs and their dependencies. The C checker checks the resulting bytes again. Any tool failure stops import.
3. The HOL+ kernel builds the [proof graph](../design/architecture.md#proof-construction) and witnesses from these bytes. It compares each theorem's conclusion and hypotheses with its `t` record. The prover uses the same graph on both backends. The standalone verifier reads the proof and approved statement independently.

Use trusted input or an isolated virtual machine. The HOLTrace project classifies [the C checker](https://holtrace.cr.yp.to/verify.html) and [pruner](https://holtrace.cr.yp.to/prune.html) as experimental tools. The CLI runs them in separate processes from a private temporary directory. This requires a writable temporary directory that permits execution. The processes have their own memory usage outside the prover's table budget. Leave enough RAM for the C tools to read the full input. Selection reduces the size of the Rust proof graph and STARK workload.

## Symbols and axioms

The importer shares `bool`, `fun` and `=` with HOL+. It prefixes the other HOL Light type constructors and constants with `hol_light.`, including `ind` and the choice operator `@`. The [type definition example](../../examples/hol_light_typedef.50) uses both `A` and `D` for a polymorphic type.

Every imported `X` record creates a public axiom. The importer uses its theorem name when available or `HOLTRACE_AXIOM_<line>` otherwise. If a theorem has several names, a standard axiom label takes priority. Import one self-contained file at a time. An axiom that refers to an earlier segment remains a public assumption.

The verifier prints the list and checks it against the approved statement by default. Use `--deny-axioms` for an empty list. With `--hol-light-axioms`, the verifier accepts each of the following at most once, with the exact label and typed proposition. This optional restriction requires `--statement`.

| Label | Source proposition |
|---|---|
| `ETA_AX` | `!t:A->B. (\x. t x) = t` |
| `SELECT_AX` | `!P (x:A). P x ==> P ((@) P)` |
| `INFINITY_AX` | `?f:ind->ind. ONE_ONE f /\ ~(ONTO f)` |

The caller approves the meanings of the source symbols through the approved theory. The policy checks the typed AST, including binder indices. Display strings play no role in acceptance.

## Prepare the HOL Light library

Download and unpack the [upstream library](https://holtrace.cr.yp.to/hol_lib.50.zst) to use the same input as the [benchmarks](../performance/benchmarks.md). Run these commands from the repository root.

```sh
curl -fSLO https://holtrace.cr.yp.to/hol_lib.50.zst
echo '75add4792ada5385bd7b06e2495c070565fa3f6ce2b2e6bffe1a429429e33bc9  hol_lib.50.zst' | sha256sum -c -
zstd -d hol_lib.50.zst
```

The [library check](../../scripts/check_hol_light.py) selects `LEFT_OR_DISTRIB`, `PAIR_EQ` and `NOT_SUC`. The `--full` option adds `ADD_CLAUSES`, `APPEND` and `IMAGE_INTERS`. The script checks names, axioms and type definitions, then verifies the proof against a statement from the same source.

```sh
python3 scripts/check_hol_light.py hol_lib.50
python3 scripts/check_hol_light.py hol_lib.50 --full --cuda
```

## Measure import time

```sh
ZKHOL_PROFILE=1 target/release/zkhol prove hol_lib.50 --theorem PAIR_EQ -o pair.zkhol
```

The report separates the full C check, theorem selection, recheck and HOL+ replay. Selection includes name validation. Device setup can overlap import. The `Setup and import` interval includes both tasks. `Runtime wait` measures the delay between import completion and the start of compute witness generation.

For repeated work, save a checked, pruned file and use the same theorem names for export. Approve the statement against the original library. The importer checks each supplied file on every run.
