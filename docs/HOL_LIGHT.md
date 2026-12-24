# Import HOL Light proofs from HOLTrace

Use an uncompressed [HOLTrace 1](https://holtrace.cr.yp.to/format.html) file. Both CPU and CUDA provers run the bundled HOLTrace C tools on the host. An existing trace requires no HOL Light installation, OCaml session or format conversion. To record new proofs from ML source, follow the upstream [holtrace-save instructions](https://holtrace.cr.yp.to/save.html).

## Prove a selected theorem

Build the CLI with a C17 compiler. For CUDA, add `--features cuda` to the CLI build as described in the [GPU guide](GPU.md). Build the standalone verifier separately.

```bash
cargo build --locked --release -p zkhol-cli
cargo build --locked --release -p zkhol-verifier
target/release/zkhol prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP --statement-only -o expected.json
```

Review the signatures, definitions, assumptions and theorem statements. Pin the approved JSON independently of the proof. See the [trust model](TRUST_MODEL.md).

```bash
target/release/zkhol prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP -o abs.zkhol
target/release/zkhol-verify abs.zkhol --statement expected.json --deny-axioms
```

The CLI recognizes the `.50` extension and the `HOLTrace 1` header. Use `--format holtrace` to require this format. Preserve the final LF and all other bytes. The Rust entry point is `zkhol_hol::import_holtrace(&mut kernel, source, &names)`.

- Repeat `--theorem NAME` to select multiple named theorems. Use the same selection for the statement and proof. Selected results follow the order of the names in the pruned trace.
- Without a selection the importer builds the full trace and exports all named theorems. If no names occur, it exports the last theorem as `HOLTRACE_<id>` using its zero-based ID.
- A name must be unique. Several names can refer to one theorem. An unknown or repeated selection stops import.

## Checks and resource use

1. The bundled [holtrace-verify](../crates/zkhol-hol/holtrace/README.md) checks the entire input, including inference results, before the prover builds any witnesses.
2. For a selection, `holtrace-prune` keeps the selected proofs and their dependencies. The C checker checks the resulting bytes again. Any tool failure stops import.
3. The HOL+ kernel builds the typed DAG and witnesses from these bytes. It compares each theorem's conclusion and hypotheses with its `t` record. The prover uses the same DAG on both backends. The standalone verifier reads the v5 proof and approved statement independently.

Use trusted input or an isolated VM. Upstream classifies [the C checker](https://holtrace.cr.yp.to/verify.html) and [pruner](https://holtrace.cr.yp.to/prune.html) as experimental tools. The CLI runs them in separate processes from a private temporary directory. This requires a writable temporary directory that permits execution. The processes have their own memory usage outside the prover's table budget. Leave enough RAM for the C tools to read the full input. Selection reduces the size of the Rust DAG and STARK workload.

## Measure preprocessing

Use the [paired CPU and CUDA benchmark](HOLTRACE_PERFORMANCE.md) for complete proof and independent verification times. The profile includes source rule counts, witness counts, active and padded rows, column counts and per-chip times.

Set `ZKHOL_PROFILE=1` to print elapsed times to standard error on either backend.

```bash
ZKHOL_PROFILE=1 target/release/zkhol prove hol_lib.50 --theorem PAIR_EQ -o pair.zkhol
```

The HOLTrace report breaks down the import time into full C verification, selection and recheck, and HOL+ replay. The selection interval includes validation of the original names. The CLI report includes import, optional compute witness generation, lowering, proving and finalization. Lowering includes segment planning and release of the kernel. Finalization includes release of the tables and writing the certificate. The file read precedes import. Device initialization can overlap import. `Setup and import` includes both tasks. `Runtime wait` measures the time from import completion to the start of compute witness generation. These intervals overlap other timings.

For repeated runs with the same selection, you can keep a checked, pruned `.50` file. Pin the statement against the original library and use the same theorem names to select exports. The importer checks every supplied file on each run.

## Library regression

Use the [upstream library](https://holtrace.cr.yp.to/hol_lib.50.zst) with SHA-256 digest `75add4792ada5385bd7b06e2495c070565fa3f6ce2b2e6bffe1a429429e33bc9` for the compressed file.

```bash
curl -fSLO https://holtrace.cr.yp.to/hol_lib.50.zst
echo '75add4792ada5385bd7b06e2495c070565fa3f6ce2b2e6bffe1a429429e33bc9  hol_lib.50.zst' | sha256sum -c -
zstd -d hol_lib.50.zst
python3 scripts/check_hol_light.py hol_lib.50
python3 scripts/check_hol_light.py hol_lib.50 --full --cuda
```

The script checks `LEFT_OR_DISTRIB`, `PAIR_EQ` and `NOT_SUC`. Use `--full` to include `ADD_CLAUSES`, `APPEND` and `IMAGE_INTERS`. It checks the export names, standard axiom dependencies and type definitions, then verifies the proof against a separately generated statement. Both runs use the same source for regression testing.

The offline examples for `ABS_SIMP` and the three axioms come from this library. Regenerate them with upstream HOLTrace 20261122.

```bash
holtrace-prune ABS_SIMP < hol_lib.50 > examples/hol_light_abs_simp.50
holtrace-prune ETA_AX SELECT_AX INFINITY_AX < hol_lib.50 > examples/hol_light_axioms.50
```

## Symbols and axioms

The importer shares `bool`, `fun` and `=` with HOL+. It prefixes the other HOL Light type constructors and constants with `hol_light.`, including `ind` and the choice operator `@`. The [type definition example](../examples/hol_light_typedef.50) uses both `A` and `D` for a polymorphic type.

Every imported `X` record creates a public axiom. The importer uses its theorem name when available or `HOLTRACE_AXIOM_<line>` otherwise. If a theorem has several names, a standard axiom label takes priority. Import one self-contained file at a time. An axiom that refers to an earlier segment remains a public assumption.

The verifier prints the list and checks it against the pinned statement by default. Use `--deny-axioms` for an empty list. With `--hol-light-axioms`, the verifier accepts each of the following at most once, with the exact label and typed proposition. This optional restriction requires `--statement`.

| Label | Source proposition |
|---|---|
| `ETA_AX` | `!t:A->B. (\x. t x) = t` |
| `SELECT_AX` | `!P (x:A). P x ==> P ((@) P)` |
| `INFINITY_AX` | `?f:ind->ind. ONE_ONE f /\ ~(ONTO f)` |

The caller approves the meanings of the source symbols through the pinned theory. The policy checks the typed AST, including binder indices. Display strings play no role in acceptance.
