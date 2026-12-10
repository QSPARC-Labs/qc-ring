# Generate square, square_n and invert vectors for qc-ring with SageMath.
#
# Usage: sage sage/gen_power_vectors.sage > tests/vectors/sage_power.txt
#
# Data lines, with each polynomial written as in gen_vectors.sage (the
# hexadecimal integer sum(coefficient_i * 2^i)):
#
#   sq r a c      c = a^2 mod (x^r - 1)
#   sqn r n a c   c = a^(2^n) mod (x^r - 1)
#   inv r a c     c = a^-1 mod (x^r - 1), or "none" if a is not invertible

set_random_seed(20261210)
R.<x> = GF(2)[]

def to_hex(p):
    return "%x" % ZZ([int(c) for c in p.list()] or [0], 2)

def element(r):
    return R.random_element(degree=(0, r - 1))

def odd_weight(r):
    a = element(r)
    if sum(int(c) for c in a.list()) % 2 == 0:
        a += 1
    return a

def emit_square(r, a):
    m = x^r - 1
    print("sq", r, to_hex(a), to_hex((a * a) % m))
    for n in sorted(set([0, 1, 2, 5, r - 1, r, 2 * r + 1, 1000])):
        print("sqn", r, n, to_hex(a), to_hex(power_mod(a, 2^n, m)))

def emit_inverse(r, a):
    m = x^r - 1
    if gcd(a, m) == 1:
        print("inv", r, to_hex(a), to_hex(inverse_mod(a, m)))
    else:
        print("inv", r, to_hex(a), "none")

print("# qc-ring power vectors from %s, seed 20261210" % version())

# Squaring: one word, partial and whole last words, even r, HQC lengths.
for r in [1, 2, 3, 63, 64, 65, 128, 1000, 4096, 17669]:
    emit_square(r, element(r))

# Inversion: primes r for which 2 is primitive mod r, up to BIKE-L1.
# tests/bike.rs covers the larger BIKE lengths with the official keys.
# Three odd-weight elements, one even-weight element, and
# (x^r - 1) / (x - 1), which has odd weight but no inverse.
for r in [3, 5, 11, 13, 19, 29, 37, 53, 59, 61, 67, 83, 101, 107, 12323]:
    for _ in range(3):
        emit_inverse(r, odd_weight(r))
    emit_inverse(r, odd_weight(r) + 1)
    emit_inverse(r, sum(x^i for i in range(r)))
