#!/usr/bin/env python3
"""Train the hidden layer of the decoder (first half of the pipeline's train step).

K recurrent spiking networks (members, one per seed) are trained side by side on one CPU thread, with
backpropagation through time written out by hand (no autograd); the result is deterministic.
Each member has H leaky integrate-and-fire neurons with input weights W1 (96 x H), recurrent weights Wr (H x H) and
leak shifts K1 (one value per equal part of the member), shared by the sessions, and per session a bias row and a
read-out: R leaky integrators per axis with weights W2, then a gain and an offset per axis.
The forward pass uses integer weights in [-127, 127] (rounded, with a straight-through gradient) and the circuit's
leak with its floor; the spike has a fast-sigmoid surrogate gradient. It differs from the circuit in two points: the
membrane is not saturated, and the read-out integrators are linear (o = a o + d, without the floor of the shift).
export.py keeps W1, Wr, K1 and the bias rows and fits a new read-out to the exact integer model of the circuit.

Training data: chunks of L bins drawn uniformly from the training and validation blocks of the three sessions (the
test block is not used). Loss: mean squared error of the normalised velocity, without the first `warm` bins of a
chunk. Dropout on the drive of each neuron and bin; Adam with a cosine decay of the learning rate; the result is an
exponential moving average of the weights.
Writes <out>/model.pt (weights, leak shifts, label normalisation) and <out>/result.json (options, training log, R² of
the float network on the validation block, which is part of the training data).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
DEV = torch.device(os.environ.get("SNN_DEVICE", "cuda"))
from snn_m2 import r2_neurobench  # noqa: E402

SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
N_IN = 96            # input channels
THETA = 256          # firing threshold of the hidden neurons
WMAX = 127.0         # the weights are integers in [-WMAX, WMAX]
OUT_SCALE = 4096.0   # the sum of the read-out integrators is divided by this before the gain
LOG_EVERY = 500      # steps between two lines of the training log


def contiguous(ind):
    """A block given by its bin indices, as (first, end); the indices must be consecutive."""
    assert np.all(np.diff(ind) == 1)
    return int(ind[0]), int(ind[-1]) + 1


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with <session>.npz of the three sessions")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--seeds", default="1,2", help="one seed per member")
    ap.add_argument("--H", type=int, default=128, help="neurons per member")
    ap.add_argument("--k1", default="4,5,6", help="leak shifts of the hidden neurons, one per equal part of a member")
    ap.add_argument("--k2", default="4,6,8", help="leak shifts of the read-out integrators")
    ap.add_argument("--steps", type=int, default=1500, help="training steps")
    ap.add_argument("--chunks", type=int, default=21, help="chunks per session in a step")
    ap.add_argument("--L", type=int, default=256, help="bins per chunk")
    ap.add_argument("--warm", type=int, default=64, help="first bins of a chunk that are not in the loss")
    ap.add_argument("--lr", type=float, default=2.0, help="learning rate of the weights")
    ap.add_argument("--lr_end", type=float, default=0.05, help="final learning rate, as a fraction of --lr")
    ap.add_argument("--drop", type=float, default=0.1, help="dropout probability of the drive of a neuron in a bin")
    ap.add_argument("--w_init", type=float, default=40.0, help="standard deviation of the initial weights")
    ap.add_argument("--ema", type=float, default=0.99, help="decay of the moving average of the weights")
    ap.add_argument("--chan_drop", type=float, default=0.0, help="input-channel dropout probability per chunk")
    ap.add_argument("--rate_pen", type=float, default=0.0, help="firing-rate penalty weight")
    ap.add_argument("--speed_w", type=float, default=0.0, help="error weight 1 + speed_w * speed / median speed, at most 4, mean 1")
    ap.add_argument("--teacher", type=str, default="", help="npz with t0,t1,t2: out-of-fold teacher predictions for the training block (distillation)")
    ap.add_argument("--alpha", type=float, default=0.5, help="training target = alpha * teacher + (1 - alpha) * true velocity")
    ap.add_argument("--recency", type=float, default=0.0, help="half-life in bins: chunk starts are drawn with weight 0.5^(age/half-life)")
    ap.add_argument("--route", type=int, default=0, help="each input channel feeds this many of the members (0: all)")
    ap.add_argument("--block_drop", type=float, default=0.0, help="fraction of (row, 16-neuron block) pairs fixed at zero in w1 and wr")
    ap.add_argument("--clamp_w", action="store_true", help="keep the latent weights inside the clamp range")
    ap.add_argument("--wd", type=float, default=0.0, help="decoupled weight decay of w1 and wr, per unit of learning rate")
    ap.add_argument("--chunks_s", default="", help="chunks of each session in a step, e.g. 14,11,8 (default: --chunks each)")
    ap.add_argument("--aug", type=float, default=0.0, help="drift copies: each chunk and channel keeps 1-aug to 1 of its events")
    ap.add_argument("--grid8", type=float, default=0.0, help="train on multiples of 8 (w1, wr) from this fraction of the steps")
    ap.add_argument("--fit", choices=("train", "trainval"), default="train")
    ap.add_argument("--eval_every", type=int, default=125)
    ap.add_argument("--ckpt_every", type=int, default=250)
    return ap.parse_args()


class Trainer:
    """The K members side by side (the first dimension of every tensor), their Adam state and the moving average of
    their weights."""

    def __init__(self, a):
        seeds = [int(s) for s in a.seeds.split(",")]
        K, H, nS = len(seeds), a.H, len(SESSIONS)
        self.a, self.K, self.H, self.nS = a, K, H, nS
        k2 = [int(x) for x in a.k2.split(",")]
        self.k2 = torch.tensor([k2] * K, dtype=torch.float32)                # (K, R) leak shifts of the integrators
        self.R = self.k2.shape[1]
        self.alpha = 1.0 - 2.0 ** (-self.k2)                                  # (K, R) integrator factors
        self.cr = 2.0 ** (-(self.k2 - self.k2[:, :1]))                        # (K, R) weight of integrator r in Y
        k1s = [[int(x) for x in part.split(",")] for part in a.k1.split(";")]
        k1s = k1s * K if len(k1s) == 1 else k1s
        assert len(k1s) == K
        self.k1 = torch.tensor([[k1[(j * len(k1)) // H] for j in range(H)] for k1 in k1s], dtype=torch.float32)   # (K, H)
        self.inv_kd = 2.0 ** (-self.k1)                                       # (K, H)
        self.ck = 1.0 - self.inv_kd
        self.k2, self.alpha, self.cr, self.k1, self.inv_kd, self.ck = (z.to(DEV) for z in (self.k2, self.alpha, self.cr, self.k1, self.inv_kd, self.ck))
        self.drop = torch.full((K, 1, 1, 1), a.drop)

        def init(seed):
            g = torch.Generator().manual_seed(seed)
            w1 = torch.randn(N_IN, H, generator=g) * a.w_init
            wr = torch.randn(H, H, generator=g) * a.w_init
            w2 = torch.randn(nS, H, 2 * self.R, generator=g) * a.w_init
            return w1, wr, w2
        w1, wr, w2 = zip(*[init(s) for s in seeds])
        self.P = {"w1": torch.stack(w1), "wr": torch.stack(wr), "w2": torch.stack(w2),
                  "bias": torch.zeros(K, nS, H), "g": torch.ones(K, nS, 2), "b": torch.zeros(K, nS, 2)}
        self.P = {n: p.to(DEV) for n, p in self.P.items()}
        self.gen = torch.Generator().manual_seed(1000 + seeds[0])            # chunk positions and dropout masks
        # Adam state (two learning rates: the weights, and the read-out gain and offset)
        self.m = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.v = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.step_no = 0
        self.mask = {}
        K_, H_, I_ = self.P["w1"].shape[0], self.H, self.P["w1"].shape[1]
        if a.route > 0 or a.block_drop > 0:
            mi = torch.ones(K_, I_, H_); mr = torch.ones(K_, H_, H_)
            for k in range(K_):
                if a.route > 0:
                    keep = torch.tensor([((c - k) % K_) < a.route for c in range(I_)])
                    mi[k] *= keep[:, None].float()
                if a.block_drop > 0:
                    nb = (H_ + 15) // 16; g_ = torch.Generator().manual_seed(7000 + int(a.seeds.split(",")[k]))
                    mi[k] *= (torch.rand(I_, nb, generator=g_) >= a.block_drop).float().repeat_interleave(16, 1)[:, :H_]
                    mr[k] *= (torch.rand(H_, nb, generator=g_) >= a.block_drop).float().repeat_interleave(16, 1)[:, :H_]
            self.mask = {"w1": mi.to(DEV), "wr": mr.to(DEV)}
            for n_ in self.mask:
                self.P[n_].mul_(self.mask[n_])
        self.grid = False
        self.ema = {n: p.clone() for n, p in self.P.items()}

    def quant(self, P):
        """The weights as the circuit sees them: rounded to integers in [-WMAX, WMAX]."""
        q = lambda w: torch.round(w.clamp(-WMAX, WMAX))
        if self.grid:
            q8 = lambda w: torch.round(w.clamp(-120, 120) / 8) * 8
            return q8(P["w1"]), q8(P["wr"]), q(P["w2"]), q(P["bias"])
        return q(P["w1"]), q(P["wr"]), q(P["w2"]), q(P["bias"])

    def filt(self, D, adjoint=False):
        """Exponential filters along time of D (K, B, T, C), C = 2 R channels (integrator r, axis): causal
        o_t = sum_m a_r^m d_{t-m}, or the adjoint of that map."""
        K, B, T, C = D.shape
        j = torch.arange(T, device=D.device, dtype=D.dtype)
        al = self.alpha.to(D.dtype).repeat_interleave(2, dim=1).reshape(K * C, 1)        # per (member, channel)
        if adjoint:
            w = al ** j[None, :]                                               # w[j] = a^j, padded on the right
            pad = (0, T - 1)
        else:
            w = al ** (T - 1 - j)[None, :]                                     # w[j] = a^(T-1-j), padded on the left
            pad = (T - 1, 0)
        x = D.permute(1, 0, 3, 2).reshape(B, K * C, T)
        y = F.conv1d(F.pad(x, pad), w[:, None, :], groups=K * C)
        return y.reshape(B, K, C, T).permute(1, 0, 3, 2)

    def combine(self, Yc):
        """The output of a member from its integrators: (K, B, T, 2 R) -> (K, B, T, 2)."""
        K, B, T, C = Yc.shape
        return (Yc.reshape(K, B, T, self.R, 2) * self.cr.to(Yc.dtype)[:, None, None, :, None]).sum(3)

    def spread(self, GY):
        """The adjoint of combine: (K, B, T, 2) -> (K, B, T, 2 R)."""
        K, B, T, _ = GY.shape
        return (GY[:, :, :, None, :] * self.cr.to(GY.dtype)[:, None, None, :, None]).reshape(K, B, T, 2 * self.R)

    def forward(self, P, x, sess, train, keep=None):
        """x (K, B, T, 96) input events, sess (B,) session of each chunk, keep (K, B, T, H) dropout factors or None.
        Returns the prediction (K, B, T, 2), the spikes S (K, B, T, H), the membranes after the leak VL (K, B, T, H;
        only when train), the output of the integrators Y (K, B, T, 2) and the integer weights (W1, Wr, W2 of the
        chunks' sessions)."""
        W1, Wr, W2, Bi = self.quant(P)
        K, B, T, _ = x.shape
        cur = torch.einsum("kbti,kih->kbth", x, W1) + Bi[:, sess][:, :, None, :]
        v = torch.zeros(K, B, self.H, device=x.device)
        s = torch.zeros(K, B, self.H, device=x.device)
        inv_kd = self.inv_kd[:, None, :]
        Sl, VLl = [], []
        for t in range(T):
            drive = torch.baddbmm(cur[:, :, t], s, Wr)                         # the spikes of bin t-1 recur
            u = torch.addcmul(v, drive, keep[:, :, t]) if keep is not None else v + drive
            vl = u - torch.floor(u * inv_kd)                                   # leak: v - (v >> K1)
            s = (vl >= THETA).to(vl.dtype)
            v = vl - vl * s                                                    # reset of the neurons that fired
            Sl.append(s)
            if train:
                VLl.append(vl)
        S = torch.stack(Sl, 2)
        W2s = W2[:, sess]                                                      # (K, B, H, 2 R)
        D = torch.einsum("kbth,kbhc->kbtc", S, W2s)
        Y = self.combine(self.filt(D))
        pred = P["g"][:, sess][:, :, None, :] * Y / OUT_SCALE + P["b"][:, sess][:, :, None, :]
        return pred, S, (torch.stack(VLl, 2) if train else None), Y, (W1, Wr, W2s)

    def grads(self, x, y, sess):
        """One training batch: the loss and the hidden spikes per bin of each member, and the gradients of the latent
        weights (backpropagation through time)."""
        a, P = self.a, self.P
        K, B, T, _ = x.shape
        H, nS = self.H, self.nS
        keep = None
        if a.drop > 0:
            keep = (torch.rand(K, B, T, H, generator=self.gen) >= self.drop).to(DEV).to(x.dtype) / (1 - self.drop).to(DEV)
        if a.chan_drop > 0:
            x = x * (torch.rand(K, B, 1, N_IN, generator=self.gen) >= a.chan_drop).to(x)
        if a.aug > 0:
            p = 1 - a.aug * torch.rand(K, B, 1, N_IN, generator=self.gen)
            x = x * (torch.rand(K, B, T, N_IN, generator=self.gen) < p).to(x) / (1 - a.aug / 2)
        pred, S, VL, Y, (W1, Wr, W2s) = self.forward(P, x, sess, True, keep)
        err = pred - y
        err[:, :, :a.warm] = 0
        n = B * (T - a.warm) * 2
        ew = err
        if a.speed_w > 0:
            sp = y.norm(dim=3, keepdim=True)
            wt = (1 + a.speed_w * sp / sp.median().clamp_min(1e-3)).clamp(max=4.0)
            ew = err * (wt / wt.mean())
        loss = (err * ew).sum(dim=(1, 2, 3)) / n
        rate = S.sum(3).mean(dim=(1, 2))                                       # hidden spikes per bin, per member
        Gp = 2.0 * ew / n
        onehot = F.one_hot(sess, nS).to(x.dtype)                               # (B, nS)
        g_g = torch.einsum("kbtc,bs->ksc", Gp * Y / OUT_SCALE, onehot)
        g_b = torch.einsum("kbtc,bs->ksc", Gp, onehot)
        GY = Gp * P["g"][:, sess][:, :, None, :] / OUT_SCALE
        GD = self.filt(self.spread(GY), adjoint=True)
        g_w2 = torch.einsum("kbth,kbtc,bs->kshc", S, GD, onehot)
        GS = torch.einsum("kbtc,kbhc->kbth", GD, W2s)
        if a.rate_pen > 0:
            GS = GS + a.rate_pen / (B * T)
        X = (VL - THETA) / THETA
        SG = 1.0 / ((5.0 * X.abs() + 1.0) ** 2 * THETA)                        # surrogate derivative of the spike
        ck = self.ck[:, None, :]
        gv = torch.zeros(K, B, H, device=x.device)
        gdr = torch.zeros(K, B, H, device=x.device)
        WrT = Wr.transpose(1, 2).contiguous()
        out = [None] * T
        for t in range(T - 1, -1, -1):
            gs = torch.baddbmm(GS[:, :, t], gdr, WrT)
            s, vl = S[:, :, t], VL[:, :, t]
            dvl = gv - gv * s + (gs - gv * vl) * SG[:, :, t]
            gv = dvl * ck
            gdr = gv * keep[:, :, t] if keep is not None else gv
            out[t] = gdr
        GDR = torch.stack(out, 2)                                              # dL/d drive (K, B, T, H)
        g_w1 = torch.einsum("kbti,kbth->kih", x, GDR)
        g_bias = torch.einsum("kbth,bs->ksh", GDR, onehot)
        g_wr = torch.einsum("kbth,kbtj->khj", S[:, :, :-1], GDR[:, :, 1:])
        # straight-through: a latent weight gets the gradient of its integer weight inside the clamp range
        inr = lambda w: (w.abs() <= WMAX).to(w.dtype)
        G = {"w1": g_w1 * inr(P["w1"]), "wr": g_wr * inr(P["wr"]), "w2": g_w2 * inr(P["w2"]),
             "bias": g_bias * inr(P["bias"]), "g": g_g, "b": g_b}
        return loss, rate, G

    def adam(self, G, lr_w, lr_gb=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.step_no += 1
        c1, c2 = 1 - b1 ** self.step_no, 1 - b2 ** self.step_no
        for n, p in self.P.items():
            g = G[n]
            self.m[n].mul_(b1).add_(g, alpha=1 - b1)
            self.v[n].mul_(b2).addcmul_(g, g, value=1 - b2)
            lr = lr_gb if n in ("g", "b") else lr_w
            p.addcdiv_(self.m[n] / c1, (self.v[n] / c2).sqrt_().add_(eps), value=-lr)
            if self.a.wd > 0 and n in ("w1", "wr"):
                p.mul_(1 - lr * self.a.wd)
            if n in self.mask:
                p.mul_(self.mask[n])
            if self.a.clamp_w and n in ("w1", "wr", "w2", "bias"):
                p.clamp_(-WMAX, WMAX)
        d = min(self.a.ema, self.step_no / (9 + self.step_no))
        for n, p in self.P.items():
            self.ema[n].mul_(d).add_(p, alpha=1 - d)


def main():
    a = parse()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)
    S = []
    for name in SESSIONS:
        d = np.load(a.data / f"{name}.npz")
        tr, va = contiguous(d["ind_train"]), contiguous(d["ind_val"])
        assert tr[1] == va[0], "the validation block must follow the training block"
        fit = (tr[0], va[1] if a.fit == "trainval" else tr[1])                                                   # the training data
        X = d["spikes"][:va[1]].astype(np.float32)                             # the test block is not used
        V = d["vel"][:va[1]].astype(np.float32)
        mu = np.round(V[fit[0]:fit[1]].astype(np.float64).mean(0), 8).astype(np.float32)
        sd = np.round(V[fit[0]:fit[1]].astype(np.float64).std(0), 8).astype(np.float32)
        Vt = V
        if a.teacher:   # distillation: only the training block's targets change; mu, sd and all scoring use the true velocity
            assert a.fit == "train", "teacher targets exist for the training block only"
            t = np.load(a.teacher)[f"t{len(S)}"].astype(np.float32); assert t.shape == (tr[1] - tr[0], 2), t.shape
            Vt = V.copy(); Vt[tr[0]:tr[1]] = a.alpha * t + (1 - a.alpha) * V[tr[0]:tr[1]]
        Vn = ((Vt - mu) / sd).astype(np.float32)
        S.append({"V": V, "mu": mu, "sd": sd, "fit": fit, "va": va, "tr": tr,
                  "Xd": torch.from_numpy(X), "Yd": torch.from_numpy(Vn)})
    T_ = Trainer(a)
    K, nS = T_.K, T_.nS

    def evaluate(P, key="va", chunk=4096, warm=256, group=64):
        """R² of the float network on the validation block of every session (K, nS), and its hidden spikes per bin.
        The block runs in chunks of `chunk` bins from the reset state, each after `warm` bins of the input before it,
        `group` chunks at a time."""
        out, rates = np.zeros((K, nS)), np.zeros((K, nS))
        for i, s in enumerate(S):
            lo, hi = s[key]
            starts = list(range(lo, hi, chunk))
            full = np.zeros((K, hi - lo, 2))
            rate_sum, n_seq = np.zeros(K), 0
            per_call = max(1, group // K)
            for c0 in range(0, len(starts), per_call):
                st = starts[c0:c0 + per_call]
                idx = torch.arange(-warm, chunk)[None, :] + torch.tensor(st)[:, None]
                valid = (idx >= max(lo - warm, 0)) & (idx < hi)
                idx = idx.clamp(0, s["Xd"].shape[0] - 1)
                x = (s["Xd"][idx] * valid[..., None])[None].expand(K, -1, -1, -1).to(DEV)
                pred, Sp, _, _, _ = T_.forward(P, x, torch.full((len(st),), i, dtype=torch.long, device=DEV), False)
                pred = pred[:, :, warm:].cpu().numpy().astype(np.float64)
                for c, s0 in enumerate(st):
                    n = min(chunk, hi - s0)
                    full[:, s0 - lo:s0 - lo + n] = pred[:, c, :n]
                rate_sum += Sp.sum(3).mean(dim=(1, 2)).cpu().numpy() * len(st)
                n_seq += len(st)
            lab = s["V"][lo:hi].astype(np.float64)
            full = full * s["sd"] + s["mu"]
            for k in range(K):
                out[k, i] = r2_neurobench(full[k], lab)
            rates[:, i] = rate_sum / n_seq
        return out, rates

    hist, start_step, spent = [], 0, 0.0
    a.out.mkdir(parents=True, exist_ok=True)
    state_file = a.out / "resume.pt"
    if state_file.exists():
        z = torch.load(state_file, map_location="cpu")
        mv = lambda d: {n: p.to(DEV) for n, p in d.items()}
        T_.P, T_.ema, T_.m, T_.v = mv(z["P"]), mv(z["ema"]), mv(z["m"]), mv(z["v"])
        T_.step_no, hist, start_step, spent = z["step_no"], z["hist"], z["step"], z["spent"]
        T_.gen.set_state(z["gen"])
    t0 = time.time() - spent
    cs = [int(v) for v in a.chunks_s.split(",")] if a.chunks_s else [a.chunks] * len(S)
    for step in range(start_step, a.steps):
        T_.grid = a.grid8 > 0 and step >= a.grid8 * a.steps
        xs, ys, idx = [], [], []
        for i, s in enumerate(S):
            lo, hi = s["fit"]
            u = torch.rand(K, cs[i], generator=T_.gen)
            if a.recency > 0:
                n_ = float(hi - lo - a.L); h_ = a.recency / math.log(2.0)
                u = (h_ * torch.log1p(u.double() * math.expm1(n_ / h_)) / n_).clamp(0, 1).to(u.dtype)
            starts = lo + (u * (hi - lo - a.L)).long()
            index = starts[:, :, None] + torch.arange(a.L)[None, None]
            xs.append(s["Xd"][index])
            ys.append(s["Yd"][index])
            idx.append(torch.full((cs[i],), i, dtype=torch.long))
        x, y, sess = torch.cat(xs, 1).to(DEV), torch.cat(ys, 1).to(DEV), torch.cat(idx).to(DEV)
        loss, rate, G = T_.grads(x, y, sess)
        lr = a.lr * (a.lr_end + (1 - a.lr_end) * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        T_.adam(G, lr)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            rec = {"step": step + 1, "loss": loss.tolist(), "rate": rate.tolist(), "t": time.time() - t0}
            rec["val_r2_members"] = evaluate(T_.ema)[0].tolist()
            if step + 1 >= 1000:
                torch.save({"params": {n: p.cpu().clone() for n, p in T_.ema.items()}, "k1": T_.k1.cpu()}, a.out / f"snap_{step + 1}.pt")
            hist.append(rec)
            print(f"step {step + 1:5d} loss " + " ".join(f"{v:.3f}" for v in rec["loss"])
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % a.ckpt_every == 0:
            cp = lambda d: {n: p.cpu() for n, p in d.items()}
            torch.save({"P": cp(T_.P), "ema": cp(T_.ema), "m": cp(T_.m), "v": cp(T_.v), "step_no": T_.step_no,
                        "hist": hist, "step": step + 1, "spent": time.time() - t0, "gen": T_.gen.get_state()}, state_file)
    P = T_.ema
    args = {k: v for k, v in vars(a).items() if k != "out"}
    args["data"] = a.data.name
    res = {"args": args, "K": K, "hist": hist, "final": {}, "train_seconds": time.time() - t0}
    a.out.mkdir(parents=True, exist_ok=True)
    r, rates = evaluate(P)
    res["final"]["val"] = {"r2": r.tolist(), "mean": r.mean(1).tolist(), "spikes_per_bin": rates.tolist()}
    print("R² on the validation block (part of the training data): " + " ".join(f"{v:.4f}" for v in r.mean(1))
          + " | spikes per bin " + " ".join(f"{v:.2f}" for v in rates.mean(1)), flush=True)
    r, rates = evaluate(P, "tr")
    res["final"]["train"] = {"r2": r.tolist(), "mean": r.mean(1).tolist(), "spikes_per_bin": rates.tolist()}
    W1, Wr, W2, Bi = T_.quant(P)
    res["density"] = {"w1": [float((W1[k] != 0).float().mean()) for k in range(K)],
                      "wr": [float((Wr[k] != 0).float().mean()) for k in range(K)]}
    torch.save({"params": {n: p.cpu() for n, p in P.items()}, "k1": T_.k1.cpu(), "k2": T_.k2.cpu(),
                "norm": [{"mu": torch.from_numpy(s["mu"]), "sd": torch.from_numpy(s["sd"])} for s in S]},
               a.out / "model.pt")
    with open(a.out / "result.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
