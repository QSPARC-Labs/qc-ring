# Security Policy

## Supported Versions

Security fixes go into the latest release only.

## Reporting a Vulnerability

Report vulnerabilities privately through GitHub: open the repository's
Security tab and choose "Report a vulnerability". Please do not open a
public issue.

## Scope

In scope:

- Wrong results from any operation.
- Timing that depends on secret operands: a branch, memory address or
  variable-time instruction that depends on the value of an element.
- Operand-derived data left in scratch, or in the stack buffers the crate
  documents as zeroed, after a call returns.

Out of scope:

- Power, electromagnetic and fault-injection attacks. The crate does not
  mask or randomize its operations.
- Timing that depends only on public values: `r`, buffer lengths and the
  exponent passed to `square_n`.
- Copies the compiler keeps in registers or spills to the stack.
