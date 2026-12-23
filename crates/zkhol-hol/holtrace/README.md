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
- The pruner permits a declaration after a case label in C17. The verifier
  uses a portable unused-parameter annotation on MSVC.
- The verifier rejects missing numeric digits and extra arguments on `;`
  before any pruning. Whitespace at the ends of source lines was removed.

See the [import guide](../../../docs/HOL_LIGHT.md) for usage and input trust.
