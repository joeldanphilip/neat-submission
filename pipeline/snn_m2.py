#!/usr/bin/env python3
"""Integer reference model of the decoder circuit (rtl/neat_decoder.v), bit-exact, and the read-out fit of export.py.

Per 4 ms bin with the active channels c (ascending), all adds saturating, in this order:
  v[j] += W1[c][j]                      for every active channel c                    (V_BITS two's complement)
  v[j] += B[j]                          the session's bias row
  vl    = v - (v >> K1[j]);  s[j] = vl >= THETA;  v[j] = 0 if s[j] else vl           (leak, fire, reset)
  o[r][i] = o[r][i] - (o[r][i] >> K2[r])          for every read-out integrator r     (output leak)
  for every firing neuron k, ascending:  o[r][i] += W2[r][k][i]  and  v[j] += Wr[k][j]
  y[i]  = sum over r of (o[r][i] >> S2[r])                                            (the integrators combined)
  out[i] = y[i] - (lp[i] >> HP);  lp[i] += out[i]                                     (HP > 0: high-pass; else out = y)
The recurrent rows of the spikes of bin t are added right after the scan of bin t and take part in the leak and
threshold of bin t+1. The read-out has R leaky integrators per axis with different leak shifts K2[r] (time constants
2^K2 bins), each with its own weights; integrator r has 12 + K2[r] bits.
Weights: W1 int8 [96][H], Wr int8 [H][H] (shared, hardwired), B int8 [H], W2 int8 [R][H][2] (per session, loaded).
"""
from __future__ import annotations

import numpy as np

N_IN = 96


def sat(x, m):
    return np.clip(x, -m - 1, m)


class M2:
    def __init__(self, W1, Wr, B, W2, k1=4, k2=(4,), s2=(0,), theta=256, v_bits=14, hp=0):
        self.W1 = np.asarray(W1, dtype=np.int64)
        self.Wr = np.asarray(Wr, dtype=np.int64)
        self.B = np.asarray(B, dtype=np.int64)
        self.W2 = np.asarray(W2, dtype=np.int64)                     # (R, H, 2)
        self.H = self.W1.shape[1]
        self.R = self.W2.shape[0]
        self.k2 = np.asarray(k2, dtype=np.int64).reshape(self.R, 1)
        self.s2 = np.asarray(s2, dtype=np.int64).reshape(self.R, 1)
        self.o_max = (2 ** (11 + self.k2) - 1)                        # integrator r: 12 + K2[r] bits
        self.theta, self.hp = int(theta), int(hp)
        self.k1 = np.broadcast_to(np.asarray(k1, dtype=np.int64), (self.H,)).copy()
        self.v_max = 2 ** (v_bits - 1) - 1
        self.reset()

    def reset(self):
        self.v = np.zeros(self.H, dtype=np.int64)
        self.o = np.zeros((self.R, 2), dtype=np.int64)
        self.lp = np.zeros(2, dtype=np.int64)

    def hidden_step(self, active):
        """Events, bias, leak, fire, reset, recurrent rows. Returns the spike vector of the bin."""
        v = self.v
        for c in active:
            v = sat(v + self.W1[c], self.v_max)
        v = sat(v + self.B, self.v_max)
        vl = v - (v >> self.k1)
        s = vl >= self.theta
        v = np.where(s, 0, vl)
        for k in np.flatnonzero(s):
            v = sat(v + self.Wr[k], self.v_max)
        self.v = v
        return s

    def readout_step(self, s):
        o = self.o - (self.o >> self.k2)
        for k in np.flatnonzero(s):
            o = np.clip(o + self.W2[:, k, :], -self.o_max - 1, self.o_max)
        self.o = o
        y = (o >> self.s2).sum(0)
        if self.hp > 0:
            out = y - (self.lp >> self.hp)
            self.lp = self.lp + out
            return out
        return y

    def run(self, spikes_bool, return_spikes=False):
        """A block of bins from the reset state. Returns the outputs (T, 2), hidden spikes per bin (T,), and with
        return_spikes the spike raster (T, H)."""
        self.reset()
        T = spikes_bool.shape[0]
        Y = np.zeros((T, 2), dtype=np.int64)
        n = np.zeros(T, dtype=np.int64)
        raster = np.zeros((T, self.H), dtype=bool) if return_spikes else None
        for t in range(T):
            s = self.hidden_step(np.flatnonzero(spikes_bool[t]))
            Y[t] = self.readout_step(s)
            n[t] = s.sum()
            if return_spikes:
                raster[t] = s
        return (Y, n, raster) if return_spikes else (Y, n)


def readout_only(raster, W2, k2, s2, hp=0):
    """The read-out part of M2 on a given spike raster (T, H): outputs (T, 2)."""
    W2 = np.asarray(W2, dtype=np.int64)
    R = W2.shape[0]
    k2 = np.asarray(k2, dtype=np.int64).reshape(R, 1)
    s2 = np.asarray(s2, dtype=np.int64).reshape(R, 1)
    o_max = 2 ** (11 + k2) - 1
    o = np.zeros((R, 2), dtype=np.int64)
    lp = np.zeros(2, dtype=np.int64)
    Y = np.zeros((len(raster), 2), dtype=np.int64)
    for t in range(len(raster)):
        o = o - (o >> k2)
        for k in np.flatnonzero(raster[t]):
            o = np.clip(o + W2[:, k, :], -o_max - 1, o_max)
        y = (o >> s2).sum(0)
        if hp > 0:
            y = y - (lp >> hp)
            lp = lp + y
        Y[t] = y
    return Y


def r2_neurobench(pred, label):
    pred = np.asarray(pred, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    r = []
    for i in range(2):
        ss = np.sum((label[:, i] - pred[:, i]) ** 2)
        r.append(1.0 - ss / (label[:, i].var() * len(label)))
    return float(np.mean(r))


def spike_features(raster, k2, state=None):
    """F[t, j] = sum_m a^m s_j(t - m), a = 1 - 2^-k2: integrator k2 driven by neuron j alone, without the floor.
    state: the integrator values before the first bin (updated in place when given)."""
    a = 1.0 - 2.0 ** (-k2)
    F = np.zeros(raster.shape, dtype=np.float64)
    acc = np.zeros(raster.shape[1], dtype=np.float64) if state is None else state
    for t in range(len(raster)):
        acc *= a
        acc += raster[t]
        F[t] = acc
    return F


def feature_blocks(raster, k2, block=16384):
    """The features of all integrators, [F(k2[0]) | F(k2[1]) | ...], in blocks of bins: yields (start, F block)."""
    states = [np.zeros(raster.shape[1], dtype=np.float64) for _ in k2]
    for lo in range(0, len(raster), block):
        part = raster[lo:lo + block]
        yield lo, np.concatenate([spike_features(part, k, st) for k, st in zip(k2, states)], 1)


def fit_readout(raster, labels, k2, lam, null_raster=None, null_weight=0.0):
    """Ridge regression of the labels (T, 2) on the leaky-integrated spike trains (T, H) of all read-out integrators.
    Features are scaled to unit variance; the penalty is lam x T. With null_raster (the hidden spikes of a run without
    input events), its bins are added with the mean label as target and weight null_weight each: the read-out is then
    also fitted to stay at rest when the input is silent. Returns the weights per raw feature, w (R, H, 2), in label
    units per unit of integrator state."""
    n = len(raster)
    H = raster.shape[1]
    P = H * len(k2)
    s1, s2, sy = np.zeros(P), np.zeros((P, P)), np.zeros((P, 2))
    for lo, F in feature_blocks(raster, k2):
        s1 += F.sum(0)
        s2 += F.T @ F
        sy += F.T @ labels[lo:lo + len(F)]
    ym = labels.mean(0)
    wsum, ysum = float(n), labels.sum(0)
    if null_raster is not None and null_weight > 0:
        for lo, F in feature_blocks(null_raster, k2):
            s1 += null_weight * F.sum(0)
            s2 += null_weight * (F.T @ F)
            sy += null_weight * np.outer(F.sum(0), ym)
        wsum += null_weight * len(null_raster)
        ysum = ysum + null_weight * len(null_raster) * ym
    mu, yw = s1 / wsum, ysum / wsum
    G = s2 - wsum * np.outer(mu, mu)
    b = sy - wsum * np.outer(mu, yw)
    var = np.clip(np.diag(G) / wsum, 1e-18, None)
    W = np.linalg.solve(G + lam * n * np.diag(var), b)              # ridge on features scaled to unit variance
    return np.stack([W[r * H:(r + 1) * H] for r in range(len(k2))])


def output_shifts(ws, k2):
    """Shifts S2[r] shared by the sessions: integrator r is added as o[r] >> S2[r], so that the int8 weights of every
    integrator use their range. ws: list of float weights (R, H, 2), one per session."""
    m = np.array([[np.abs(w[r]).max(0) / np.abs(w[0]).max(0) for r in range(len(k2))] for w in ws])   # (S, R, 2)
    ratio = m.max(axis=(0, 2))                                       # largest weight of integrator r relative to r = 0
    return [int(np.clip(np.round(-np.log2(max(x, 1e-12))), 0, 16)) for x in ratio]


def quantise_readout(w, s2):
    """int8 weights W2 (R, H, 2) with W2[r] ~ w[r] 2^S2[r] / g, one gain g per axis (the affine read-out absorbs it)."""
    scaled = np.stack([w[r] * 2.0 ** s2[r] for r in range(len(s2))])
    g = np.abs(scaled).max(axis=(0, 1)) / 127.0
    return np.rint(scaled / g).astype(np.int64)
