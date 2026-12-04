#!/usr/bin/env python3
"""Build the circuit's parameters from the trained members (second half of the pipeline's train step).

Usage: export.py <model.pt of snn_train.py> <data dir> <out dir> [--k2 4,6,8] [--lam 1.0] [--hp 11] [--v_bits 14]
                 [--null_bins 5000] [--null_weight 10]
The members are joined into one network: their neurons side by side, Wr block-diagonal (each member's recurrence
stays inside the member). W1, Wr and the leak shifts K1 are shared by the sessions; the bias row is the session's.
The read-out is fitted to the circuit itself. For every session, the exact integer model of the hidden layer
(snn_m2.py) runs from the reset state over the training and validation blocks, and the weights of the R read-out
integrators are the ridge regression of the velocity on the integrators' responses to the hidden spikes (features
scaled to unit variance, penalty lam x number of bins). The hidden layer's response to a silent input (null_bins bins
without events, from reset) is added to the fit with the mean velocity as target and weight null_weight per bin, so
that the read-out rests when the input is silent. Then follow the output shifts S2 (shared by the sessions) and the
int8 read-out weights of each session; finally the exact integer read-out runs and the affine read-out (a, b per
axis) is fitted by least squares. Only the training and validation blocks are used.
Writes <out dir>/<session>/model.npz (W1, Wr, B, W2, k1, k2, s2, hp, v_bits, a, b) and <out dir>/export.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_m2 import M2, fit_readout, output_shifts, quantise_readout, r2_neurobench, readout_only  # noqa: E402

SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]


def joint_network(params, k1):
    """The members joined: W1 (96, H), Wr (H, H) block-diagonal, k1 (H,), B (sessions, H), all int64."""
    q = lambda w: torch.round(w.clamp(-127, 127)).numpy().astype(np.int64)
    members = range(params["w1"].shape[0])
    Wrs = [q(params["wr"][k]) for k in members]
    H = sum(len(w) for w in Wrs)
    Wr = np.zeros((H, H), dtype=np.int64)
    o = 0
    for w in Wrs:
        Wr[o:o + len(w), o:o + len(w)] = w
        o += len(w)
    return (np.concatenate([q(params["w1"][k]) for k in members], 1), Wr,
            np.concatenate([k1[k].numpy().astype(np.int64) for k in members]),
            np.concatenate([q(params["bias"][k]) for k in members], 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the trained members, model.pt of snn_train.py")
    ap.add_argument("data", type=Path, help="the folder of the prepared sessions")
    ap.add_argument("out", type=Path, help="the folder of the integer models, models/")
    ap.add_argument("--k2", default="4,6,8", help="leak shifts of the read-out integrators")
    ap.add_argument("--lam", type=float, default=1.0, help="ridge penalty per bin")
    ap.add_argument("--hp", type=int, default=11, help="shift of the output high-pass (0: none)")
    ap.add_argument("--v_bits", type=int, default=14, help="membrane width")
    ap.add_argument("--null_bins", type=int, default=5000, help="bins of the silent input in the read-out fit")
    ap.add_argument("--null_weight", type=float, default=10.0, help="weight of each of those bins")
    ap.add_argument("--round_to", type=int, default=1, help="round W1 and Wr to multiples of this number")
    ap.add_argument("--clips", default="1", help="clip factors tried for the read-out weights, per session and axis")
    a = ap.parse_args()
    clips = [float(c) for c in a.clips.split(",")]
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    K = ck["params"]["w1"].shape[0]
    k2 = [int(x) for x in a.k2.split(",")]
    W1, Wr, k1, Bs = joint_network(ck["params"], ck["k1"])
    if a.round_to > 1:                              # coarse weights: the low bits of every ROM column are zero
        top = (127 // a.round_to) * a.round_to
        W1, Wr = (np.clip(np.rint(w / a.round_to) * a.round_to, -top, top).astype(np.int64) for w in (W1, Wr))
    H = W1.shape[1]
    rasters, labels, ws = [], [], []
    for i, s in enumerate(SESSIONS):
        d = np.load(a.data / f"{s}.npz")
        tr, va = d["ind_train"], d["ind_val"]
        lo, hi = int(tr[0]), int(va[-1]) + 1
        assert int(va[0]) == int(tr[-1]) + 1, "the validation block must follow the training block"
        net = M2(W1, Wr, Bs[i], np.zeros((len(k2), H, 2)), k1, k2, [0] * len(k2), 256, a.v_bits, 0)
        _, n_spk, raster = net.run(d["spikes"][lo:hi] > 0, return_spikes=True)
        lab = d["vel"][lo:hi].astype(np.float64)
        null = None
        if a.null_bins > 0:                         # the hidden layer from reset, without any input event
            _, _, null = net.run(np.zeros((a.null_bins, 96), dtype=bool), return_spikes=True)
        ws.append(fit_readout(raster, lab, k2, a.lam, null, a.null_weight))
        rasters.append(raster)
        labels.append(lab)
        print(f"{s}: hidden layer run over {hi - lo} bins, {n_spk.mean():.2f} spikes per bin", flush=True)
    s2 = output_shifts(ws, k2)
    report = {"members": list(range(K)), "neurons": H, "k2": k2, "s2": s2, "hp": a.hp, "v_bits": a.v_bits,
              "lam": a.lam, "null_bins": a.null_bins, "null_weight": a.null_weight, "sessions": {}}
    for i, s in enumerate(SESSIONS):
        lab = labels[i]
        # the clip factor of each axis: the one whose exact integer read-out fits the training data best
        scaled = np.stack([ws[i][r] * 2.0 ** s2[r] for r in range(len(k2))])
        gm = np.abs(scaled).max(axis=(0, 1))
        cand, score = {}, {}
        for c in clips:
            cand[c] = np.clip(np.rint(scaled / (gm * c / 127)), -127, 127).astype(np.int64)
            Yc = readout_only(rasters[i], cand[c], k2, s2, a.hp).astype(np.float64)
            sc = []
            for ax in range(2):
                A = np.stack([Yc[:, ax], np.ones(len(Yc))], 1)
                sl, of = np.round(np.linalg.lstsq(A, lab[:, ax], rcond=None)[0], 12)
                res = ((lab[:, ax] - (sl * Yc[:, ax] + of)) ** 2).sum()
                sc.append(1 - res / ((lab[:, ax] - lab[:, ax].mean()) ** 2).sum())
            score[c] = sc
        sel = [max(clips, key=lambda c: score[c][ax]) for ax in range(2)]
        W2 = np.stack([cand[sel[ax]][:, :, ax] for ax in range(2)], 2)
        Y = readout_only(rasters[i], W2, k2, s2, a.hp)
        aa, bb = np.zeros(2), np.zeros(2)
        for c in range(2):
            A = np.stack([Y[:, c].astype(np.float64), np.ones(len(Y))], 1)
            aa[c], bb[c] = np.linalg.lstsq(A, lab[:, c], rcond=None)[0]
        aa, bb = np.round(aa, 12), np.round(bb, 12)
        report["sessions"][s] = {"r2_fit": r2_neurobench(aa * Y + bb, lab), "max_abs_out": int(np.abs(Y).max()),
                                 "a": aa.tolist(), "b": bb.tolist(), "clip": sel}
        out = a.out / s
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "model.npz", W1=W1.astype(np.int8), Wr=Wr.astype(np.int8), B=Bs[i].astype(np.int8),
                 W2=W2.astype(np.int8), k1=k1, k2=np.array(k2), s2=np.array(s2), hp=a.hp, v_bits=a.v_bits, a=aa, b=bb)
        print(f"{s}: R² over the training and validation blocks {report['sessions'][s]['r2_fit']:.4f}", flush=True)
    with open(a.out / "export.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
