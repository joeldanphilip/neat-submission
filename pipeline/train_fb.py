"""Quantisation-aware training of the filter-bank network of the hybrid (integer model: intfb.py, circuit: rtl/hyb_fb.v).
The input layer (96 -> 20, 6-bit) feeds a cascade of leaky filters; 80 rounded features feed two power-of-two layers
(80 -> 96 -> 48, weights 0, +-1, +-2, +-4, ReLU). The idea of a filter bank before a small power-of-two network comes
from J.d'Arc's GamAM-MLP entry (Apache-2.0); this code is our own. Runs on the CPU in the pipeline (FB_DEVICE=cpu).
Environment: FB_DATA (data dir), FIT=trainval (training + validation blocks), OUT (out dir). Never reads the test block.
Usage: train_fb.py seed -> $OUT/fbB_s{seed}.npz (integer weights Win, W1, W2)."""
import sys, time, math, numpy as np, torch, torch.nn.functional as F
import os; torch.set_num_threads(1); seed = int(sys.argv[1]); STEPS = 2400; dev = os.environ.get("FB_DEVICE", "cuda"); FIT = os.environ.get("FIT", "train"); OUT = os.environ.get("OUT", ".")
D = os.environ["FB_DATA"] + "/"; N = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
def lp(x, k):
    y = np.empty_like(x); s = np.zeros(x.shape[1], x.dtype); g = x.dtype.type(2. ** -k); d = np.empty_like(s)
    for t in range(len(x)): np.subtract(x[t], s, out=d); d *= g; s += d; y[t] = s
    return y
QS = (8, 7, 7, 6)   # feature f_j = lp_j(drive) * 2^(8-q_j): x1, x2, x2, x4
def basis(x):
    x = x.astype(np.float32); c = []; cur = x
    for k in (3, 4, 5, 6): cur = lp(cur, k).astype(np.float32); c.append(cur)
    r = [c[0], c[1], c[3], lp(x, 8).astype(np.float32)]
    return [torch.from_numpy(a * 2. ** (8 - q)) for a, q in zip(r, QS)]
dat = []
for s in N:
    d = np.load(D + s + ".npz"); a, b = int(d["ind_train"][0]), int(d["ind_train"][-1]) + 1; e = int(d["ind_val"][-1]) + 1
    x = d["spikes"][a:b] > 0; y = d["vel"][a:b].astype(np.float64); xv = d["spikes"][b:e] > 0; yv = d["vel"][b:e].astype(np.float64)
    if FIT == "trainval": x = d["spikes"][a:e] > 0; y = d["vel"][a:e].astype(np.float64)   # Recipe B: train on both blocks (val score below is then in-sample)
    dat.append(dict(B=basis(x), y=y, Y=torch.from_numpy((y / y.std(0)).astype(np.float32)), xv=xv, yv=yv))
class Q(torch.autograd.Function):
    @staticmethod
    def forward(c, x, m, u): return torch.round((x / u).clamp(-m, m)) * u
    @staticmethod
    def backward(c, g): return g, None, None
class QF(torch.autograd.Function):   # feature -> int8 in 1/16 steps; gradient passes inside the range
    @staticmethod
    def forward(c, x): c.save_for_backward(x); return torch.round((x * 16).clamp(-128, 127)) / 16
    @staticmethod
    def backward(c, g): x, = c.saved_tensors; return g * ((x > -8) & (x < 127 / 16)).float()
class P3(torch.autograd.Function):
    @staticmethod
    def forward(c, x, u):
        a = (x / u).abs(); q = torch.where(a >= 3, 4., torch.where(a >= 1.5, 2., torch.where(a >= .5, 1., 0.))); return torch.sign(x) * q * u
    @staticmethod
    def backward(c, g): return g, None
class R(torch.autograd.Function):
    @staticmethod
    def forward(c, x): c.save_for_backward(x); return torch.floor(x.clamp(0, 127 / 16) * 16 + .5) / 16
    @staticmethod
    def backward(c, g):
        x, = c.saved_tensors; m = ((x > 0) & (x < 127 / 16)).float(); return g * (m + .02 * (1 - m))
P, H1, H2 = 20, 96, 48; nS = 3; drop = .12
torch.use_deterministic_algorithms(True, warn_only=True); torch.manual_seed(seed); gen = torch.Generator().manual_seed(1000 + seed)
pr = lambda t: torch.nn.Parameter(t.to(dev))
W = dict(Win=pr(torch.randn(1, 96, P) * 1.2 / math.sqrt(96)), W1=pr(torch.randn(4 * P, H1) * math.sqrt(2 / (4 * P)) * .45),
         W2=pr(torch.randn(H1, H2) * math.sqrt(2 / H1) * .45), Wd=pr(torch.randn(nS, 3, H2, 2) * .15))
L = 256; diff = torch.arange(L)[:, None] - torch.arange(L)[None, :]
M = [torch.where(diff >= 0, ((1 - 2. ** -k) ** diff.clamp(min=0).float()) * 2. ** -k, torch.zeros(L, L)).to(dev) for k in (3, 5)]
def feats(B, W):
    Wi = Q.apply(W["Win"][0], 31., 1 / 16); return QF.apply(torch.cat([b @ Wi for b in B], -1))
def hid(f, W, train):
    g = lambda h, p: F.dropout(h, p, True) if train else h
    q = lambda w: P3.apply(w, 1 / 16)
    h1 = R.apply(g(f, drop * .4) @ q(W["W1"])); h2 = R.apply(g(h1, drop) @ q(W["W2"])); return g(h2, drop)
def out(B, si, W):
    h = hid(feats(B, W), W, True); wd = Q.apply(W["Wd"][si], 127., 1 / 64)
    return h @ wd[0] + M[0] @ (h @ wd[1]) + M[1] @ (h @ wd[2])
opt = torch.optim.AdamW(list(W.values()), lr=3e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, 1.5e-4)
ema = {k: v.detach().clone() for k, v in W.items()}; t0 = time.time()
for st in range(STEPS):
    opt.zero_grad(); tot = 0
    for i, s in enumerate(dat):
        n = len(s["Y"]); ss = torch.randint(0, n - L, (16,), generator=gen); ix = ss[:, None] + torch.arange(L)[None]
        B = [b[ix].to(dev) for b in s["B"]]
        tot = tot + ((out(B, i, W)[:, 48:] - s["Y"][ix].to(dev)[:, 48:]) ** 2).mean()
    tot.backward(); torch.nn.utils.clip_grad_norm_(list(W.values()), 1.); opt.step(); sch.step()
    with torch.no_grad():
        for k in W: ema[k].mul_(.99).add_(W[k], alpha=.01)
    if st % 600 == 599: print(seed, st + 1, round(float(tot), 4), round(time.time() - t0), flush=True)
E = {k: v.cpu() for k, v in ema.items()}
Win = torch.round((E["Win"][0] * 16).clamp(-31, 31)).numpy().astype(np.int64)
p3 = lambda w: (P3.apply(w, 1 / 16) * 16).round().numpy().astype(np.int64)
W1, W2 = p3(E["W1"]), p3(E["W2"])
# float reference score (float ridge on high-passed taps; features rounded as in training)
def phi(Bl):
    with torch.no_grad():
        f = feats(Bl, E); h = hid(f, E, False).numpy().astype(np.float64)
    M_ = np.concatenate([h, lp(h, 3), lp(h, 5)], 1); return M_ - lp(M_, 11)
v = []
for i, s in enumerate(dat):
    T = phi(s["B"]); rms = np.sqrt((T ** 2).mean(0)); rms[rms < 1e-8] = 1; Z = T / rms; G = Z.T @ Z / len(Z); b = Z.T @ s["y"] / len(Z)
    Wv = np.linalg.solve(G + .03 * np.eye(len(G)), b) / rms[:, None]; pt = T @ Wv; c = (pt * s["y"]).sum(0) / (pt ** 2).sum(0)
    pv = phi(basis(s["xv"])) @ Wv * c; y = s["yv"]; v.append((1 - ((y - pv) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())
np.savez(f"{OUT}/fb{'B' if FIT == 'trainval' else ''}_s{seed}.npz", Win=Win, W1=W1, W2=W2, val_floatfilter=np.array(v), **{"ema_" + k: v_.numpy() for k, v_ in E.items()})
print("DONE", seed, "float-filter val", [round(float(a), 4) for a in v], round(float(np.mean(v)), 4), round(time.time() - t0), flush=True)
