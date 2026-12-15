# Implementation notes

How qc-ring computes its products and powers, with the measurements
behind its choices. The [crate documentation](https://docs.rs/qc-ring)
describes the API; [constant-time.md](constant-time.md) records what
has been checked about timing.

The product comes from Toom-3 on 64-bit words from 28 words up
(Bodrato's points 0, 1, x, x + 1 and infinity, so that it needs only XOR
and shifts) and recursive Karatsuba below that. The top Toom-3 level
reduces each of its five partial products modulo `x^r - 1` into `out` as
soon as it is known, so the full product is never stored, and the
padding bits of the operands are masked as they are read rather than in
copies. The levels below keep part of their work in their own output
(for Karatsuba, Thomé's layout). The base case depends on the target's
word size:

- 64-bit targets: masked shift-and-add on up to 8 words, written so the
  compiler can vectorize it.
- 32-bit targets: the comb method on 32-bit words, up to 3 64-bit words,
  so that no 64-bit shift has to be emulated. On Arm, 3-word operands
  take one Karatsuba step over three 3-word combs, which fit in its
  registers.

Instructions and stack per `mul` under QEMU 8.2.2 (`ct/check-qemu.sh`,
Rust 1.100.1, release, version 0.1.2, 2026-12-11), and the scratch it
needs on these 32-bit targets (`Ring::scratch_words`):

| `r` | RV32I | Cortex-M3 | Stack, RV32I | Stack, Cortex-M3 | Scratch |
|---|---|---|---|---|---|
| 12323 | 3.53 M | 3.93 M | 1040 B | 1060 B | 5648 B |
| 17669 | 5.92 M | 6.57 M | 1072 B | 1052 B | 8304 B |
| 24659 | 9.41 M | 11.1 M | 1092 B | 1088 B | 11456 B |
| 35851 | 17.3 M | 19.3 M | 1184 B | 1196 B | 16528 B |
| 40973 | 20.4 M | 23.0 M | 1204 B | 1232 B | 18912 B |
| 57637 | 33.6 M | 37.6 M | 1236 B | 1224 B | 26720 B |

In the same runs, `invert` took 63.0 M (RV32I) and 70.7 M (Cortex-M3)
instructions at r = 12323, and 420 M and 476 M at r = 40973.
`Ring::mul_vartime`, whose table is on the stack, used 1696 to 1964
bytes of stack on RV32I and 1604 to 1824 on Cortex-M3 across the six
lengths.

These are instruction counts, not cycles: QEMU does not model the
pipeline or memory of a real core.

## Carry-less multiply

Where the CPU has a carry-less multiply instruction, the base case uses
it instead, on up to 20 words, and the product is Karatsuba alone:
Toom-3 over this base case was slower at every length measured. The top
Karatsuba level then reduces its three partial products into `out` as
they are known, as the top Toom-3 level does, and operand padding is
masked as it is read, down to the base case. The instruction is
PCLMULQDQ on x86-64 and PMULL on AArch64.

The choice is made at compile time when the build enables the target
feature: `-C target-feature=+pclmulqdq` or a `-C target-cpu` that has it
(such as `native` on most x86-64 CPUs since 2010), or the `aes` feature on
AArch64, which Rust's `aarch64-apple-darwin` target enables by default.
The build then runs only on CPUs with the instruction, and makes no check.

Otherwise the choice is made at run time, through the `cpufeatures`
crate, on x86-64 with an operating system (CPUID; not SGX or UEFI) and on
64-bit AArch64 Linux and Android (`getauxval`, which links the C library
through `libc`; not ILP32). The answer is cached in an atomic: the CPU is
queried on the first product, or by each of several threads that make
their first products at the same time, and later products read the
cached answer and choose the base case from it. The choice depends only
on the CPU, never on the operands. Other targets, and CPUs without the
instruction, use the portable base case, and with run-time selection
`Ring::scratch_words` covers both.

Build with `--cfg qc_ring_backend="portable"` (for example
`RUSTFLAGS='--cfg qc_ring_backend="portable"'`) to use the portable base
case on every CPU, without the run-time check and without any `unsafe`
code in the library.

The base case splits the operands into lanes of two words and multiplies
each pair of lanes with three carry-less multiplies (one Karatsuba step).
Its `unsafe` blocks call `core::arch` intrinsics on values, and the
kernel compiled for the instruction.

Median time per call on x86-64 (Intel Core Ultra 5 238V, Rust 1.100.1,
one core pinned, 2026-12-11, version 0.1.2), the middle of three runs
of `examples/bench.rs`:

```text
taskset -c 2 cargo run --release --example bench -- [vartime | invert | square_n] r...
```

The first column is the build with `--cfg qc_ring_backend="portable"`,
the second the build with `-C target-feature=+pclmulqdq`; in each
column, the medians of the three runs differed by up to 9%:

| `r` | `mul`, portable | `mul`, PCLMULQDQ |
|---|---|---|
| 12323 | 153 us | 4.0 us |
| 17669 | 257 us | 7.0 us |
| 24659 | 472 us | 12.7 us |
| 35851 | 739 us | 23.1 us |
| 40973 | 928 us | 28.1 us |
| 57637 | 1.50 ms | 48.5 us |

The medians of the default build, which selects the base case at run
time, were within 2% of those of the PCLMULQDQ build at each of these
lengths.

In the same runs, `invert` took 0.17, 0.46 and 0.93 ms at r = 12323,
24659 and 40973 with PCLMULQDQ, in the default build as well, against
2.72, 9.21 and 19.1 ms in the portable build.

## Public operand

`Ring::mul_vartime` and `Ring::mul_acc_vartime` run the same
recursion as `Ring::mul` over another base case wherever the portable
base case would run: in builds without the carry-less multiply, and in
builds that select it at run time on CPUs without it. Where the
carry-less multiply runs, they are `Ring::mul` and `Ring::mul_acc`.
For pieces `a` and `b` of up to 8 words (3 on 32-bit targets), the table
base case fills a table with the 16 products of `a` by the polynomials
of degree below 4, then, for each 4-bit window of `b` from the top,
shifts the sum by 4 bits and adds the rows the windows select (the comb
method with a window of 4 bits). The rows hold secret data; only their
addresses depend on `b`. Every level of the recursion, Toom-3 and
Karatsuba, splits, evaluates and sums the two operands separately, so
the pieces of `b` are sums of shifted words of `public_b`, and public,
and `a` only moves through XOR and shifts by public amounts. The table
is built from the operand that may be secret, not indexed by it:
building it from `public_b` and indexing it by `a` would cost the same
but put the secret in the addresses. Words are 32 bits on 32-bit
targets, as in the portable base case.

Median time per call on x86-64 with the portable base case forced (the
same runs as above):

| `r` | `mul`, portable | `mul_vartime`, portable |
|---|---|---|
| 12323 | 153 us | 27.2 us |
| 17669 | 257 us | 50.7 us |
| 24659 | 472 us | 80.2 us |
| 35851 | 739 us | 139 us |
| 40973 | 928 us | 162 us |
| 57637 | 1.50 ms | 287 us |

That is 4.9 to 5.9 times faster, run by run. With PCLMULQDQ, `mul_vartime`
is `mul`, and its medians were within 5% of those of `mul` in the default
build. In the QEMU runs of the instruction table above, `mul` took
1.89 to 2.17 times as many instructions as `mul_vartime` on RV32I and 2.13
to 2.36 times as many on Cortex-M3, at each of its six lengths. With both in
one program the library code is 13.3 KB larger on RV32I (30,236 bytes
against 16,892 for the code before `mul_vartime`, both built the same day)
and 11.5 KB larger on Cortex-M3 (27,898 against 16,378).

## Powers of two

`Ring::square_n` permutes coefficients: for odd `r`, coefficient `j`
of `a^(2^n)` is coefficient `j 2^-n mod r` of `a`, so each output word
is gathered from its source bits and written once (Drucker, Gueron and
Kostic, "Fast polynomial inversion for post quantum QC-MDPC
cryptography", CSCML 2020). The source positions are computed by
additions mod `r`, not stored. `Ring::invert` squares repeatedly
instead for exponents below 8, where that is cheaper. Median time of
`square_n` with `n = r / 2` (`examples/bench.rs square_n`, the PCLMULQDQ
build in the same runs as the x86-64 table above), and instructions
under QEMU (version 0.1.2, 2026-12-11, as above):

| `r` | x86-64 | RV32I | Cortex-M3 |
|---|---|---|---|
| 12323 | 6.9 us | 260 k | 341 k |
| 24659 | 14.9 us | 521 k | 680 k |
| 40973 | 25.2 us | 868 k | 1.13 M |

The medians of the portable and default builds were within 5% of these
times.
