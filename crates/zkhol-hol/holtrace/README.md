# HOLTrace C tools

Source archive from D. J. Bernstein, [HOLTrace 20261122](https://holtrace.cr.yp.to/holtrace-20261122.tar.gz).
The SHA-256 digest is `7e6cf89f7482cfebbd405d5e87fd26e14771872c17eb3707f87fdfa02ea8c878`.
See the [upstream license](LICENSE.md).

The frontend builds `holtrace-verify` and `holtrace-prune` as separate programs.
Each process reads a snapshot from standard input and exits after one run.
The Unix build uses upstream resource limits without libseccomp.

Local changes for integration include the following.

- `io.c` replaces upstream `in.c` and `out.c` with binary standard I/O for pipes.
- `vector.h` uses `realloc` after the upstream size check for C17 portability.
  It clears gaps on sparse writes. Appends overwrite their own slots, and
  truncation makes discarded slots inaccessible to reads.
- The pruner permits a declaration after a case label in C17. The verifier
  uses a portable unused-parameter annotation on MSVC.
- Both tools use `dict.h` to index names and compare complete keys on hash
  collisions. The verifier stores offsets into its string buffer. The pruner
  indexes definitions and requested theorem names in the input and arguments.
- The verifier matches equality operands, applications and binders directly
  against the typed term DAG for B, E, F, R, V and Z. The pruner merges the
  source offsets of types, terms, theorems and inferences in input order.
- The verifier rejects missing numeric digits and extra arguments on `;`
  before any pruning. Whitespace at the ends of source lines was removed.

See the [import guide](../../../docs/guides/hol-light.md) for usage and input trust.
