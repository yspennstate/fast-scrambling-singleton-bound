"""Numerical experiments of the paper. Each run prints its results; the printed
output of all five is kept in run_output.txt, which make_figs.py reads.

    python experiments.py spread | excess | block | marg | rot

Seeds are fixed (spread 1, excess 2, block 3, marg 4, rot 5). On one server core
the runs took about 80 s, 50 s, 15 min, 10 min and 70 s.
"""
import itertools, json, math, sys, time
import numpy as np

# ---------- binary layers ----------
GL2 = [((1,0),(0,1)),((0,1),(1,0)),((1,1),(0,1)),((1,0),(1,1)),((0,1),(1,1)),((1,1),(1,0))]

def g0_circuit(n, rng, C=2.0, C0=4.0):
    """CNOT list (target, source) for G0 = F0 T0: three sparse shears, then random matching layers."""
    ops = []
    x = n // 2
    X = list(range(x)); Y = list(range(x, n))
    def shear(tg, sr):
        M = rng.random((len(tg), len(sr))) < min(C0 / n, 0.5)
        for i, t in enumerate(tg):
            for j, s in enumerate(sr):
                if M[i, j]: ops.append((t, s))
    shear(Y, X); shear(X, Y); shear(Y, X)
    for _ in range(math.ceil(C * math.log2(n))):
        p = rng.permutation(n)
        for i in range(0, n - 1, 2):
            a, b = int(p[i]), int(p[i+1])
            m = GL2[rng.integers(6)]
            # decompose m into CNOTs / swaps acting on (a,b)
            seq = {0: [], 1: [(a,b),(b,a),(a,b)], 2: [(a,b)], 3: [(b,a)],
                   4: [(b,a),(a,b)], 5: [(a,b),(b,a)]}[GL2.index(m)]
            ops.extend(seq)
    return ops

def rows_and_invcols(n, ops):
    row = [1 << i for i in range(n)]
    col = [1 << i for i in range(n)]
    for t, s in ops:
        row[t] ^= row[s]      # new output t = old t + old s
        col[s] ^= col[t]      # inverse gets the same CNOT on the right
    return row, col

def rank_gf2(vecs):
    basis = {}
    r = 0
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in basis: v ^= basis[h]
            else:
                basis[h] = v; r += 1; break
    return r

# ---------- experiment 1: weight spreading ----------
def spread(rng):
    out = {}
    for n, trials in [(10**3, 200), (10**4, 200), (10**5, 100), (10**6, 40)]:
        T = 56
        W = np.zeros((trials, T + 1))
        for tr in range(trials):
            v = np.zeros(n, dtype=np.int8); v[0] = 1
            W[tr, 0] = 1.0 / n
            for t in range(1, T + 1):
                p = rng.permutation(n)
                a, b = p[0::2], p[1::2]
                act = (v[a] | v[b]).astype(bool)
                c = rng.integers(1, 4, size=int(act.sum()))
                v[a[act]] = c & 1
                v[b[act]] = c >> 1
                W[tr, t] = v.sum() / n
        out[str(n)] = {"trials": trials,
                       "median": np.median(W, 0).tolist(),
                       "lo": np.quantile(W, 0.05, 0).tolist(),
                       "hi": np.quantile(W, 0.95, 0).tolist(),
                       "t_quarter": [int(np.argmax(w > 0.25)) if (w > 0.25).any() else -1 for w in W]}
    print("SPREAD " + json.dumps(out), flush=True)

# ---------- experiment 2: intersection excess ----------
def excess(rng):
    out = []
    f = 0.45
    for n in [64, 128, 256, 512, 1024, 2048]:
        rec = {"n": n}
        for name, C0, C in [("sparse", 8.0, 2.0)]:
            ops = g0_circuit(n, rng, C=C, C0=C0)
            row, col = rows_and_invcols(n, ops)
            e = int(f * n)
            full = (1 << n) - 1
            res = {}
            trials = 200 if n <= 512 else 60
            for frac in [0.35, 0.45, 0.55, 0.65, 0.75]:
                s = int(frac * n)
                worst = 0; hist = []
                for _ in range(trials):
                    E = rng.permutation(n)[:e]; S = rng.permutation(n)[:s]
                    Smask = 0
                    for i in S: Smask |= 1 << int(i)
                    Eset = set(int(i) for i in E)
                    comp = [i for i in range(n) if i not in Eset]
                    # X labels: {v supported on S : G v supported on E}
                    dimx = s - rank_gf2([row[i] & Smask for i in comp])
                    # Z labels: {z supported on S : G^{-T} z supported on E}
                    dimz = s - rank_gf2([col[i] & Smask for i in comp])
                    for d in (dimx, dimz):
                        hist.append(d - max(0, e + s - n))
                res[str(frac)] = {"max_excess": int(max(hist)), "mean_excess": float(np.mean(hist))}
            rec[name] = res
        out.append(rec)
        print("EXCESSROW " + json.dumps(rec), flush=True)
    print("EXCESS " + json.dumps(out), flush=True)

# ---------- blocks ----------
I2 = np.eye(2, dtype=complex)
XX = np.array([[0,1],[1,0]], dtype=complex)
ZZ = np.diag([1,-1]).astype(complex)

def haar(d, rng):
    q, r = np.linalg.qr((rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d))) / math.sqrt(2))
    return q * (np.diag(r) / np.abs(np.diag(r)))

def popc(a):
    a = np.asarray(a, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a).astype(np.int64)
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
    a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)

def all_paulis_apply(U, b, xs, zs):
    """M = U^* P U for Hermitian Paulis P(x,z) = i^{|x&z|} X^x Z^z, bit q of x is qubit q."""
    D = 1 << b
    r = np.arange(D, dtype=np.uint64)
    out = np.empty((len(xs), D, D), dtype=complex)
    for k, (x, z) in enumerate(zip(xs, zs)):
        sign = 1 - 2 * (popc(r & np.uint64(z)) & 1)
        phase = 1j ** (popc(np.uint64(x) & np.uint64(z)) % 4)
        PU = np.empty((D, D), dtype=complex)
        PU[(r ^ np.uint64(x)).astype(np.int64)] = phase * sign[:, None] * U
        out[k] = U.conj().T @ PU
    return out

def product_vec(qs):
    v = np.array([1], dtype=complex)
    for q in qs:                      # qubit 0 = lowest bit
        v = np.kron(q, v)
    return v

def maximise_products(Ms, b, rng, restarts=3, sweeps=25):
    """max over product phi of |<phi|M|phi>| for a batch of Hermitian M; returns values and maximisers."""
    B = len(Ms)
    best = np.zeros(B); arg = np.zeros((B, b, 2), dtype=complex)
    for sgn in (1, -1):
        for _ in range(restarts):
            q = rng.normal(size=(B, b, 2)) + 1j*rng.normal(size=(B, b, 2))
            q /= np.linalg.norm(q, axis=2, keepdims=True)
            val = np.zeros(B)
            for _ in range(sweeps):
                for j in range(b):
                    lo = np.ones((B, 1), dtype=complex)
                    for i in range(j):
                        lo = (q[:, i, :, None] * lo[:, None, :]).reshape(B, -1)
                    hi = np.ones((B, 1), dtype=complex)
                    for i in range(j + 1, b):
                        hi = (q[:, i, :, None] * hi[:, None, :]).reshape(B, -1)
                    T = sgn * Ms.reshape(B, hi.shape[1], 2, lo.shape[1], hi.shape[1], 2, lo.shape[1])
                    A = np.einsum("kh,kl,khalgbm,kg,km->kab", hi.conj(), lo.conj(), T, hi, lo, optimize=True)
                    w, v = np.linalg.eigh(A)
                    q[:, j] = v[:, :, 1]
                    val = w[:, 1]
            better = val > best
            best[better] = val[better]; arg[better] = q[better]
    return best, arg

def block_lemma(rng):
    out = []
    for b in [1, 2, 3, 4, 5, 6, 7]:
        worst = []
        samples = 5 if b <= 5 else (3 if b == 6 else 1)
        for s in range(samples):
            U = haar(1 << b, rng)
            pairs = [(x, z) for x in range(1 << b) for z in range(1 << b) if x or z]
            top = 0.0
            chunk = 128
            for c in range(0, len(pairs), chunk):
                xs, zs = zip(*pairs[c:c+chunk])
                Ms = all_paulis_apply(U, b, xs, zs)
                v, _ = maximise_products(Ms, b, rng, restarts=2, sweeps=12)
                top = max(top, float(v.max()))
            # typical background: |0...0> and random products
            e0 = np.zeros(1 << b, dtype=complex); e0[0] = 1
            typ = 0.0
            for c in range(0, len(pairs), chunk):
                xs, zs = zip(*pairs[c:c+chunk])
                Ms = all_paulis_apply(U, b, xs, zs)
                typ = max(typ, float(np.abs(Ms[:, 0, 0]).max()))
            worst.append((top, typ))
            print("BLOCKROW", b, s, top, typ, flush=True)
        out.append({"b": b, "worst": [w[0] for w in worst], "zero_input": [w[1] for w in worst]})
        print("BLOCKPART " + json.dumps(out), flush=True)
    print("BLOCK " + json.dumps(out), flush=True)

# ---------- experiment 4: exact marginals of the block + G0 circuit ----------
def block_table(psi, b):
    """table[x, z] = <psi| P(x,z) |psi> for the Hermitian Pauli P(x,z)."""
    D = 1 << b
    r = np.arange(D)
    H = np.array([[1]])
    for _ in range(b):
        H = np.block([[H, H], [H, -H]])
    T = np.empty((D, D))
    for x in range(D):
        g = np.conj(psi[r ^ x]) * psi           # <psi|X^x Z^z|psi> = sum_r conj(psi[r^x]) (-1)^{z.r} psi[r]
        vals = H @ g
        ph = 1j ** (popc(np.uint64(x) & r.astype(np.uint64)) % 4)
        T[x] = (ph * vals).real
    return T

def subset_xor(cols):
    out = np.zeros(1, dtype=np.uint64)
    for c in cols:
        out = np.concatenate([out, out ^ np.uint64(c)])
    return out

def marginal_from_tables(tables, b, row, col, E):
    e = len(E); d = 1 << e
    xpull = subset_xor([col[i] for i in E])      # G^{-1} x
    zpull = subset_xor([row[i] for i in E])      # G^T z
    idx = np.arange(d, dtype=np.uint64)
    rho = np.zeros((d, d), dtype=complex)
    H = np.array([[1.0]])
    for _ in range(e):
        H = np.block([[H, H], [H, -H]])
    sq = 0.0
    mask = np.uint64((1 << b) - 1)
    for x in range(d):
        X = xpull[x]
        val = np.ones(d)
        for j, T in enumerate(tables):
            xb = int((X >> np.uint64(j*b)) & mask)
            zb = ((zpull >> np.uint64(j*b)) & mask).astype(np.int64)
            val *= T[xb][zb]
        xz = popc(np.uint64(x) & idx)
        xz2 = popc(X & zpull)
        coeff = val * (1j ** ((xz - xz2) % 4))       # <G^* P(x,z) G>
        sq += float(np.sum(val**2))
        # rho = 2^{-e} sum <P> P, P(x,z)|r> = i^{|x&z|} (-1)^{z.r} |r^x>
        a = coeff * (1j ** (xz % 4))
        col_vals = H @ a
        r = np.arange(d)
        rho[r ^ x, r] = col_vals / d
    ev = np.linalg.eigvalsh(rho)
    return float(np.abs(ev - 1.0/d).sum()), float(sq - 1.0), float(ev.min()*d), float(ev.max()*d)

def marginals(rng):
    out = []
    for b in [1, 3, 6]:
        if b == 1:
            U = haar(2, rng)
        else:
            U = haar(1 << b, rng)
        # worst product input found for this block
        pairs = [(x, z) for x in range(1 << b) for z in range(1 << b) if x or z]
        best = 0.0; bestq = None
        for c in range(0, len(pairs), 128):
            xs, zs = zip(*pairs[c:c+128])
            Ms = all_paulis_apply(U, b, xs, zs)
            v, a = maximise_products(Ms, b, rng, restarts=2, sweeps=12)
            k = int(v.argmax())
            if v[k] > best:
                best = float(v[k]); bestq = a[k]
        adv = U @ product_vec(bestq)
        for n in [12, 18, 24, 30, 36, 42, 48, 54]:
            e = n // 5
            res = {"b": b, "n": n, "e": e, "block_worst": best}
            for kind in ["random", "adversarial"]:
                worst_tr = 0.0; worst_sq = 0.0; trs = []
                for inst in range(3):
                    ops = g0_circuit(n, rng)
                    row, col = rows_and_invcols(n, ops)
                    nb = n // b
                    if kind == "random":
                        tables = []
                        for j in range(nb):
                            qs = rng.normal(size=(b, 2)) + 1j*rng.normal(size=(b, 2))
                            qs /= np.linalg.norm(qs, axis=1, keepdims=True)
                            tables.append(block_table(U @ product_vec(qs), b))
                    else:
                        T = block_table(adv, b); tables = [T]*nb
                    nsets = 40 if e <= 8 else 12
                    for _ in range(nsets):
                        E = [int(i) for i in rng.permutation(n)[:e]]
                        tr, sq, lo, hi = marginal_from_tables(tables, b, row, col, E)
                        trs.append(tr); worst_tr = max(worst_tr, tr); worst_sq = max(worst_sq, sq)
                res[kind] = {"max_tr": worst_tr, "median_tr": float(np.median(trs)), "max_sumsq": worst_sq}
            res["haar_pred"] = 8/(3*math.pi) * 2**((2*e - n)/2)
            out.append(res)
            print("MARGROW " + json.dumps(res), flush=True)
    print("MARG " + json.dumps(out), flush=True)

# ---------- experiment 5: the rotation between two Clifford circuits ----------
def rotation(rng):
    n = 16; e = 4
    H = np.array([[1,1],[1,-1]], dtype=complex)/math.sqrt(2)
    S = np.diag([1, 1j])
    CX = np.eye(4, dtype=complex)[[0,1,3,2]]
    CXr = np.eye(4, dtype=complex)[[0,3,2,1]]
    gens = [np.kron(H, I2), np.kron(I2, H), np.kron(S, I2), np.kron(I2, S), CX, CXr]
    def rand_cliff2():
        g = np.eye(4, dtype=complex)
        for _ in range(60):
            g = gens[rng.integers(len(gens))] @ g
        return g
    def circuit():
        layers = []
        for _ in range(12):
            p = rng.permutation(n)
            layers.append([(int(p[i]), int(p[i+1]), rand_cliff2()) for i in range(0, n, 2)])
        return layers
    def apply(psi, layers):
        for layer in layers:
            for a, b, g in layer:
                t = psi.reshape([2]*n)
                t = np.moveaxis(t, (a, b), (0, 1)).reshape(4, -1)
                t = (g @ t).reshape([2]*n)
                psi = np.moveaxis(t, (0, 1), (a, b)).reshape(-1)
        return psi
    n_axis = (XX + np.array([[0,-1j],[1j,0]]) + ZZ)/math.sqrt(3)
    thetas = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.2]
    out = []
    subsets = list(itertools.combinations(range(n), e))
    for seed in range(4):
        C1 = circuit(); C2 = circuit()
        start = np.zeros(1 << n, dtype=complex); start[0] = 1
        phi = apply(start, C1)
        rows = []
        for th in thetas:
            u = math.cos(th/2)*I2 - 1j*math.sin(th/2)*n_axis
            t = phi.reshape([2]*n)
            for q in range(n):
                t = np.moveaxis(np.tensordot(u, t, axes=([1],[q])), 0, q)
            psi = apply(t.reshape(-1), C2)
            T = psi.reshape([2]*n)
            lo, hi, tr = 1.0, 1.0, 0.0
            for E in subsets:
                M = np.moveaxis(T, E, range(e)).reshape(1 << e, -1)
                ev = np.linalg.eigvalsh(M @ M.conj().T) * (1 << e)
                lo = min(lo, ev[0]); hi = max(hi, ev[-1]); tr = max(tr, np.abs(ev - 1).mean())
            rows.append({"theta": th, "min_eig": float(lo), "max_eig": float(hi), "max_tr": float(tr)})
            print("ROTROW", seed, th, lo, hi, tr, flush=True)
        out.append(rows)
    haar_rows = []
    for seed in range(4):
        psi = rng.normal(size=1 << n) + 1j*rng.normal(size=1 << n); psi /= np.linalg.norm(psi)
        T = psi.reshape([2]*n)
        lo, hi, tr = 1.0, 1.0, 0.0
        for E in subsets:
            M = np.moveaxis(T, E, range(e)).reshape(1 << e, -1)
            ev = np.linalg.eigvalsh(M @ M.conj().T) * (1 << e)
            lo = min(lo, ev[0]); hi = max(hi, ev[-1]); tr = max(tr, np.abs(ev - 1).mean())
        haar_rows.append({"min_eig": float(lo), "max_eig": float(hi), "max_tr": float(tr)})
    print("ROT " + json.dumps({"n": n, "e": e, "runs": out, "haar": haar_rows}), flush=True)

if __name__ == "__main__":
    which = sys.argv[1]
    rng = np.random.default_rng({"spread": 1, "excess": 2, "block": 3, "marg": 4, "rot": 5}[which])
    t0 = time.time()
    {"spread": spread, "excess": excess, "block": block_lemma, "marg": marginals, "rot": rotation}[which](rng)
    print("DONE", which, round(time.time() - t0, 1), flush=True)
