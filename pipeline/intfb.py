"""Exact-integer reference simulator of the filter net (numpy, int64 only; same numbers every run).
Per 4 ms bin, in order:
 1 drive    d[c] = sum of Win[i, c] over the input channels i that spiked   (20 channels, Win 6-bit signed, |w| <= 31)
 2 filters  Z_j += in_j - (Z_j >> k_j);  S_j = Z_j >> k_j    (leaky average in "gain form" = remainder carried)
            in_1 = d << F, in_2 = S_1, in_3 = S_2, in_4 = S_3  (cascade, k = 3, 4, 5, 6); slow: in_5 = d << F, k = 8
 3 features f = clip((S_j + 2^(m_j - 1)) >> m_j, -128, 127),  m_j = F - (8 - q_j), from S_1, S_2, S_4, S_5, q = 8,7,7,6
 4 layer 1  a1 = f @ W1   (W1 in {0, +-1, +-2, +-4}: shift-and-add);  h1 = clip((a1 + 8) >> 4, 0, 127)
 5 layer 2  a2 = h1 @ W2  (same weight set);                           h2 = clip((a2 + 8) >> 4, 0, 127)
 6 read-out taps D_r = h2 @ V_r, integrators with k = 0, 3, 5, shifts, sum, output high-pass (joint.py / hc.c ro).
Matrix products run in float64 BLAS: every partial sum is an integer far below 2^53, so the result is exact and
independent of summation order (selftest compares with int64 matmul)."""
import numpy as np
K = (3, 4, 5, 6, 8); QS = (8, 7, 7, 6); TAPS = (0, 1, 3, 4); F_BITS = 8

def imm(a, b):
    """Exact integer matrix product via float64 (all |values| << 2^53)."""
    return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)

def drive(x, Win): return imm(x, Win)

def filters(d, F=F_BITS):
    """d (T, C) int64 drive, from reset. Returns S (5, T, C): outputs of the 4 cascade stages and the slow stage.
    Loops over bins, vectorised over channels (several nets can be run side by side as extra columns).
    |Z_j| <= (|S_j| + 1) << k_j, so the register widths follow from S."""
    T, C = d.shape; z = np.zeros((5, C), np.int64); S = np.empty((5, T, C), np.int64); dF = d << F
    z0, z1, z2, z3, z4 = z; S0, S1, S2, S3, S4 = S
    for t in range(T):
        x = dF[t]
        z0 += x - (z0 >> 3); s = z0 >> 3; S0[t] = s
        z1 += s - (z1 >> 4); s = z1 >> 4; S1[t] = s
        z2 += s - (z2 >> 5); s = z2 >> 5; S2[t] = s
        z3 += s - (z3 >> 6); S3[t] = z3 >> 6
        z4 += x - (z4 >> 8); S4[t] = z4 >> 8
    return S

def features(S, F=F_BITS):
    """S (5, T, C) -> f (T, 4C) int64, blocks [S1 | S2 | S4 | slow] of C channels; plus the count of clipped values."""
    out, clips = [], 0
    for j, q in zip(TAPS, QS):
        m = F - (8 - q); v = (S[j] + (1 << (m - 1))) >> m; clips += int(((v > 127) | (v < -128)).sum()); out.append(np.clip(v, -128, 127))
    return np.concatenate(out, 1), clips

def layer(x, W):
    a = imm(x, W); return np.clip((a + 8) >> 4, 0, 127), a

def run(x, net, F=F_BITS):
    """x (T, 96) bool spikes from reset; net = dict(Win, W1, W2). Returns h2 (T, 48) and a dict of all registers."""
    d = drive(x, net["Win"]); S = filters(d, F); f, fc = features(S, F); h1, a1 = layer(f, net["W1"]); h2, a2 = layer(h1, net["W2"])
    return h2, dict(x=x, d=d, S=S, f=f, fclips=fc, a1=a1, h1=h1, a2=a2, h2=h2)

def ranges(R):
    """Largest |value| of each register and the signed width it needs."""
    b = lambda m: int(m).bit_length() + 1
    o = {"drive d": int(np.abs(R["d"]).max())}
    for j, k in enumerate(K):
        m = int(np.abs(R["S"][j]).max()); o[f"filter out S{j+1} (k={k})"] = m; o[f"filter state Z{j+1} (k={k}) bound"] = (m + 1) << k
    o["features f (before clip)"] = int(max(np.abs(R["f"]).max(), 0)); o["layer-1 sum a1"] = int(np.abs(R["a1"]).max())
    o["h1"] = int(R["h1"].max()); o["layer-2 sum a2"] = int(np.abs(R["a2"]).max()); o["h2"] = int(R["h2"].max())
    return {k: (v, b(v)) for k, v in o.items()}

def changes(R, net):
    """Adds per bin when only changed values are passed on (mean and worst bin).
    drive: one add per (spiking input, non-zero weight); filters: 2 adds per stage and channel, every bin (5 x 20);
    feature rounding: 1 add per feature; layer 1: for each changed feature one add per non-zero weight in its row
    (a1 is kept as a running sum, updated by the change); h1 rounding: 1 add per a1 that changed; same for layer 2;
    read-out: for each changed h2 one add per tap weight (3 taps x 2 axes = 6)."""
    x = R["x"]; T = len(x); B1 = (net["W1"] != 0).astype(np.int64); B2 = (net["W2"] != 0).astype(np.int64)
    ch = lambda v: np.vstack([v[:1] != 0, v[1:] != v[:-1]]).astype(np.int64)
    df, dh1, dh2 = ch(R["f"]), ch(R["h1"]), ch(R["h2"])
    parts = dict(drive=x.astype(np.int64) @ (net["Win"] != 0).sum(1), filters=np.full(T, 2 * 5 * 20), feature_round=np.full(T, 80),
                 layer1=df @ B1.sum(1), h1_round=((df @ B1) > 0).sum(1), layer2=dh1 @ B2.sum(1), h2_round=((dh1 @ B2) > 0).sum(1), readout=dh2.sum(1) * 6)
    tot = sum(parts.values())
    out = {k: (round(float(v.mean()), 1), int(v.max())) for k, v in parts.items()}; out["TOTAL"] = (round(float(tot.mean()), 1), int(tot.max()))
    out["changed f, h1, h2 per bin (mean)"] = tuple(round(float(v.sum(1).mean()), 1) for v in (df, dh1, dh2))
    out["dense, no skipping (mean)"] = round(float(parts["drive"].mean() + 200 + 80 + B1.sum() + 96 + B2.sum() + 48 + 48 * 6), 1)
    return out

def selftest(x, net, F=F_BITS):
    """Bit-identity: two runs agree; BLAS products equal int64 products; filters equal a plain python-int loop."""
    h2a, R = run(x, net, F); h2b, _ = run(x, net, F); ok = [bool((h2a == h2b).all())]
    ok.append(bool((R["a1"] == R["f"] @ net["W1"]).all() and (R["a2"] == R["h1"] @ net["W2"]).all() and (R["d"] == x.astype(np.int64) @ net["Win"]).all()))
    zz = [[0] * 5 for _ in range(3)]; ok3 = True
    for t in range(min(len(x), 3000)):
        for c in range(3):
            v = int(R["d"][t, c]) << F; s = None
            for j, k in enumerate(K):
                i_ = v if j in (0, 4) else s
                zz[c][j] = zz[c][j] - (zz[c][j] >> k) + i_; s = zz[c][j] >> k
                ok3 &= bool(s == R["S"][j, t, c])
    ok.append(ok3); return ok
