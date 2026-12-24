"""Small check of the Pauli formula for marginals against a state vector (runs in a second)."""
import numpy as np
from experiments import haar, product_vec, g0_circuit, rows_and_invcols, block_table, marginal_from_tables
rng = np.random.default_rng(0)
n, b, e = 8, 2, 3
U = haar(4, rng)
psis = []
for j in range(n // b):
    qs = rng.normal(size=(b, 2)) + 1j*rng.normal(size=(b, 2))
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    psis.append(U @ product_vec(qs))
ops = g0_circuit(n, rng)
row, col = rows_and_invcols(n, ops)
v = np.array([1], dtype=complex)
for p in psis:
    v = np.kron(p, v)
out = np.zeros_like(v)
for x in range(2**n):
    y = sum((bin(row[i] & x).count('1') & 1) << i for i in range(n))
    out[y] += v[x]
for trial in range(20):
    E = [int(i) for i in rng.permutation(n)[:e]]
    rest = [i for i in range(n) if i not in E]
    M = np.zeros((2**e, 2**len(rest)), dtype=complex)
    for y in range(2**n):
        a = sum(((y >> q) & 1) << k for k, q in enumerate(E))
        c = sum(((y >> q) & 1) << k for k, q in enumerate(rest))
        M[a, c] = out[y]
    ev = np.linalg.eigvalsh(M @ M.conj().T)
    T = [block_table(p, b) for p in psis]
    tr, sq, lo, hi = marginal_from_tables(T, b, row, col, E)
    d = 2**e
    assert abs(np.abs(ev - 1/d).sum() - tr) < 1e-10
    assert abs(ev.min()*d - lo) < 1e-10 and abs(ev.max()*d - hi) < 1e-10
    assert abs(d*np.sum((ev - 1/d)**2) - sq) < 1e-10
print("marginal formula agrees with the state vector on 20 sets")
