# Replay HOL Light proofs

zkHOL records HOL Light kernel calls during a fresh OCaml session. The exporter writes the selected proof DAG, its declarations and definitions, and the original judgements to a single `.trace` file. The standard HOL+ kernel replays the trace. HOL Light can keep its own source names for types and constants.

## Run the exporter

Use trusted ML sources. The script executes the library and each file specified with `--load`. It keeps the derivations in memory until the session exits. Restrict the session with `--through` when possible.

The tested setup uses OCaml 4.14.1, ocamlfind, Camlp5 8.02, camlp-streams, Zarith, Python 3 and [HOL Light fefc2bf](https://github.com/jrh13/hol-light/tree/fefc2bfafcacbd9784decf48ec56ddc003bb5da8). Use the same OCaml environment for the build and the exporter.

```bash
export HOLLIGHT_DIR=/path/to/hol-light
make -C "$HOLLIGHT_DIR" pa_j.cmo bignum.cmo hol_loader.cmo
python3 scripts/export_hol_light.py --through nums.ml -o sample.trace PAIR_EQ NOT_SUC
cargo build --release --locked -p zkhol-cli
cargo build --release --locked -p zkhol-verifier
target/release/zkhol prove sample.trace --statement-only -o expected.json
```

Review the exported statements, signatures, equations and axioms from the trusted run. Pin the reviewed JSON independently of the proof file. See [the trust model](TRUST_MODEL.md).

```bash
target/release/zkhol prove sample.trace -o sample.zkhol
target/release/zkhol-verify sample.zkhol --statement expected.json
```

To export your own theorem, add `--load path/to/proof.ml` and specify its top-level OCaml name. Repeat `--load` for more files. The default session loads the modules in `hol_lib.ml` through `define.ml`. Use `--build-dir` if the three compiled objects are outside the source directory. The script loads the recorder immediately after `fusion.ml`. A saved sequent alone lacks the proof steps required for replay.

## Run the live regression

```bash
python3 scripts/check_hol_light.py
python3 scripts/check_hol_light.py --full
```

The first test loads through `nums.ml` and checks `PAIR_EQ`, `NOT_SUC` and `LEFT_OR_DISTRIB`. The second loads the standard library through `define.ml` and also checks `ADD_CLAUSES`, `APPEND` and `IMAGE_INTERS`. It checks the product, natural number and list type definitions. Each test builds the CLI and standalone verifier separately, generates a local statement, proves the selected results and verifies the proof. The tests use a single trusted source for both runs. They cover a sample of the library.

The workspace tests use [a small recorded trace](../examples/hol_light_axioms.trace) without OCaml. Regenerate it with the tested HOL Light revision.

```bash
python3 scripts/export_hol_light.py --through nums.ml -o examples/hol_light_axioms.trace ETA_AX SELECT_AX INFINITY_AX
```

## Trace instructions

Each result ID is fresh. References use previously assigned IDs. A line starting with `#` is a comment. In the HOL Light profile, use percent-encoded UTF-8 bytes for whitespace, `%` and `#` inside names. The optional first line `PROFILE HOL_LIGHT` selects the source namespace. Without it the importer uses the native HOL+ environment.

| Instruction | Meaning |
|---|---|
| `NEW_TYPE name arity` | Declare a fresh primitive type constructor. |
| `NEW_CONSTANT name t` | Declare a fresh constant with type scheme `t`. |
| `t = TYVAR A`, `t = TYAPP name [t1 ...]` | Create a type variable or apply a type constructor. |
| `m = VAR x t`, `m = CONST c t` | Create a free variable or a typed constant instance. |
| `m = COMB f x`, `m = EQ x y`, `m = ABS x t body` | Build an application, equality or abstraction. |
| `p = REFL m`, `p = BETA m`, `p = ASSUME m` | Apply a rule to a term. |
| `p = TRANS a b`, `p = MK_COMB a b`, `p = EQ_MP a b`, `p = DEDUCT_ANTISYM a b` | Combine two earlier theorems. |
| `p = ABS_THM x t a` | Abstract a free variable in an equality theorem. |
| `p = INST a [variable image ...]` | Apply simultaneous term substitutions by term ID. |
| `p = INST_TYPE a [variable image ...]` | Apply simultaneous type substitutions by type ID. |
| `p = NEW_BASIC_DEFINITION c t rhs` | Define a fresh constant and bind its equation. |
| `p = TYPEDEF q name abs rep nonempty` | Bind the two [type definition theorems](HOL_SEMANTICS.md). The second ID is optional. |
| `p = AXIOM label m` | Record an explicit public axiom. |
| `CHECK p conclusion [hyp ...]` | Compare the reconstructed conclusion and hypothesis set with source term IDs. |
| `EXPORT p [name]` | Publish a theorem with an optional source name. |

The exporter reverses HOL Light substitution pairs to put each variable first. It keeps the first image of each variable and omits nonvariable type keys, as in `fusion.ml`. It records each selected theorem and its dependencies once. Missing proof steps and unrecorded declarations stop export. `CHECK` runs during import. The verifier checks the approved public statement.

## Symbols and axioms

The source starts with `bool`, `fun` and `=`. All other source types and constants receive the prefix `hol_light.` in the public theory. For example, `hol_light.prod` retains its own representation functions. Native `pair` and the numeric computation backend keep their existing signatures. The exporter carries a dependency on a declaration even when the proof uses a constant only as a term.

The exporter records all axiom dependencies of the selected derivations. The three standard axioms keep their names. For a custom axiom, select its OCaml binding as an additional export to use that name. Otherwise, the exporter assigns a trace-local label such as `HOL_LIGHT_AXIOM_m1`. The proposition identifies the assumption even when the label changes.

The verifier prints the list and checks it against the pinned statement by default. Use `--deny-axioms` for an empty list. With `--hol-light-axioms`, the verifier accepts each of the following at most once, with the exact label and typed proposition. This optional restriction requires `--statement`.

| Label | Source proposition |
|---|---|
| `ETA_AX` | `!t:A->B. (\x. t x) = t` |
| `SELECT_AX` | `!P (x:A). P x ==> P ((@) P)` |
| `INFINITY_AX` | `?f:ind->ind. ONE_ONE f /\ ~(ONTO f)` |

The caller approves the meanings of the source symbols through the pinned theory. The policy checks the typed AST, including binder indices. Display strings play no role in acceptance.
