#!/usr/bin/env python3
"""Fit the joint integer read-out of the hybrid on the TRAINING and VALIDATION blocks and write the session models.

Usage: fit_joint.py <data dir> <models dir>
Reads <models dir>/<session>/model.npz (the spiking network, export.py) and <models dir>/fb.npz (the filter network,
train_fb.py); writes <models dir>/<session>/hybrid.npz (everything the generator and hyb_model.py need).
Taps: the spiking network's spikes through integrators with leak shifts 4, 6, 8 (limits 2^(11+k)), the filter
network's hidden layer 2 directly and through integrators with leak shifts 3 and 5. A ridge regression (penalty 1.0
per bin, every feature scaled to unit variance; 5000 silent bins of weight 10 pull the output to rest at the mean
velocity) on float features; one output shift per tap shared by the sessions (from the largest weights); int8 weights
with a clip level per axis chosen on the fitted blocks; the affine read-out fitted on the integer outputs."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_m2 import M2, readout_only, r2_neurobench  # noqa: E402
import intfb  # noqa: E402
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
K2, KF, HP = (4, 6, 8), (0, 3, 5), 11
LAM, NB, NW = 1.0, 5000, 10.0
CLIPS = (1.0, .7, .5, .35, .25, .18, .125)
data, mdir = Path(sys.argv[1]), Path(sys.argv[2])
fb = np.load(mdir / "fb.npz"); net = dict(Win=fb["Win"], W1=fb["W1"], W2=fb["W2"])
def leak(X, k):
    """float leaky features, gain form: F[t] = (1 - 2^-k) F[t-1] + X[t] (from rest)"""
    a = 1.0 - 1.0 / float(1 << k); st = np.zeros(X.shape[1]); F = np.empty_like(X)
    for t in range(len(X)):
        st = a * st + X[t]; F[t] = st
    return F
def snn_spikes(z, x):
    H = z["W1"].shape[1]
    return M2(z["W1"], z["Wr"], z["B"], np.zeros((3, H, 2), np.int64), z["k1"], np.array(K2), np.zeros(3, np.int64), 256, 14, 0).run(x, True)[2]
def feats(S, h2):
    S = S.astype(np.float64); h = h2.astype(np.float64)
    return np.concatenate([leak(S, k) for k in K2] + [h] + [leak(h, k) for k in KF[1:]], 1)
def int_out(S, h2, q, sh):
    """the circuit's output on a block from reset, before the affine read-out (as hyb_model.py)"""
    ys = readout_only(S, np.stack(q[:3]), np.array(K2), np.array(sh[:3]), 0).astype(np.int64)
    u = [intfb.imm(h2, q[j]) for j in (3, 4, 5)]; T = len(S); yf = np.zeros((T, 2), np.int64)
    z3 = np.zeros(2, np.int64); z5 = np.zeros(2, np.int64)
    for t in range(T):
        z3 = z3 - (z3 >> 3) + u[1][t]; z5 = z5 - (z5 >> 5) + u[2][t]; yf[t] = (u[0][t] >> sh[3]) + (z3 >> sh[4]) + (z5 >> sh[5])
    y = ys + yf; Y = np.zeros_like(y); L = np.zeros(2, np.int64)
    for t in range(T):
        Y[t] = y[t] - (L >> HP); L += Y[t]
    return Y
def affine(Y, y): return np.round(np.stack([np.linalg.lstsq(np.stack([Y[:, c], np.ones(len(Y))], 1), y[:, c], rcond=None)[0] for c in range(2)]), 12)
def r2ax(y, p): return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
WS, SRC = [], []
for s in SESSIONS:
    z = np.load(mdir / s / "model.npz"); d = np.load(data / f"{s}.npz"); lo, hi = int(d["ind_train"][0]), int(d["ind_val"][-1]) + 1
    x = d["spikes"][lo:hi] > 0; y = d["vel"][lo:hi].astype(np.float64); H = z["W1"].shape[1]
    S, h2 = snn_spikes(z, x), intfb.run(x, net)[0]; x0 = np.zeros((NB, x.shape[1]), bool)
    F = feats(S, h2); Fn = feats(snn_spikes(z, x0), intfb.run(x0, net)[0]); n = len(y); ym = y.mean(0)
    s1 = F.sum(0) + NW * Fn.sum(0); s2 = F.T @ F + NW * (Fn.T @ Fn); sy = F.T @ y + NW * np.outer(Fn.sum(0), ym); del F
    w = float(n) + NW * NB; ys = y.sum(0) + NW * NB * ym; mu, yw = s1 / w, ys / w
    G = s2 - w * np.outer(mu, mu); b = sy - w * np.outer(mu, yw); var = np.clip(np.diag(G) / w, 1e-18, None)
    WS.append(np.linalg.solve(G + LAM * n * np.diag(var), b)); SRC.append((S, h2, y)); print(s, "ridge fitted", flush=True)
cols = [H] * 3 + [h2.shape[1]] * 3; o = np.cumsum([0] + cols)
m = np.array([[np.abs(w_[o[j]:o[j + 1]]).max(0) / np.abs(w_[o[0]:o[1]]).max(0) for j in range(6)] for w_ in WS])
sh = [int(np.clip(np.round(-np.log2(max(r, 1e-12))), 0, 24)) for r in m.max(axis=(0, 2))]
for i, s in enumerate(SESSIONS):
    S, h2, y = SRC[i]; z = np.load(mdir / s / "model.npz")
    scaled = [WS[i][o[j]:o[j + 1]] * 2.0 ** sh[j] for j in range(6)]; gm = np.max([np.abs(v).max(0) for v in scaled], 0)
    cand = {cl: [np.clip(np.rint(v / (gm * cl / 127)), -127, 127).astype(np.int64) for v in scaled] for cl in CLIPS}; r_ = {}
    for cl, q in cand.items():
        Y = int_out(S, h2, q, sh).astype(np.float64); r_[cl] = r2ax(y, affine(Y, y)[:, 0] * Y + affine(Y, y)[:, 1])
    sel = [max(CLIPS, key=lambda c: r_[c][a]) for a in range(2)]
    q = [np.stack([cand[sel[0]][j][:, 0], cand[sel[1]][j][:, 1]], 1) for j in range(6)]
    Y = int_out(S, h2, q, sh).astype(np.float64); ab = affine(Y, y)
    np.savez(mdir / s / "hybrid.npz", W1=z["W1"], Wr=z["Wr"], B=z["B"], k1=z["k1"], fWin=net["Win"], fW1=net["W1"], fW2=net["W2"],
             sh=np.array(sh), ab=ab, **{f"q{j}": q[j] for j in range(6)})
    print(s, "shifts", sh, "clips", sel, "fitted-block R2", round(float(r2ax(y, ab[:, 0] * Y + ab[:, 1]).mean()), 4), flush=True)
