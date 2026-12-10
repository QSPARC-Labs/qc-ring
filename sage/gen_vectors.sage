# Generate test vectors for qc-ring with SageMath's own GF(2)[x] arithmetic.
#
# Usage: sage sage/gen_vectors.sage > tests/vectors/sage.txt
#
# Each data line is "r a b c" with c = a * b mod (x^r - 1). Each polynomial
# is the hexadecimal integer sum(coefficient_i * 2^i), so x^0 is bit 0,
# matching the crate's packed layout.

set_random_seed(20261209)
R.<x> = GF(2)[]

def to_hex(p):
    return "%x" % ZZ([int(c) for c in p.list()] or [0], 2)

def emit(r, a, b):
    # Inputs must be ring elements (degree below r); the crate treats
    # higher bits as padding and ignores them.
    assert a.degree() < r and b.degree() < r, (r, a.degree(), b.degree())
    c = (a * b) % (x^r - 1)
    print(r, to_hex(a), to_hex(b), to_hex(c))

print("# qc-ring vectors from %s, seed 20261209" % version())
for r in [1, 2, 3, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511, 512, 513, 577, 1000, 4096, 17669, 35851, 57637, 9851, 19867, 31357]:
    for _ in range(3):
        emit(r, R.random_element(degree=(0, r - 1)), R.random_element(degree=(0, r - 1)))
    emit(r, x^(r - 1), x^(1 % r))               # wraparound: x^r = 1
    ones = sum(x^i for i in range(r))
    emit(r, ones, ones)                         # all ones times all ones
    emit(r, R.random_element(degree=(0, r - 1)), R(0))  # zero operand
