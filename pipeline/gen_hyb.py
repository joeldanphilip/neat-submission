#!/usr/bin/env python3
"""Write the RTL files of one session of the hybrid (spiking network + filter-bank network, joint read-out).

Usage: gen_hyb.py <hybrid model .npz> <out dir>
The model file holds the spiking network (W1, Wr, B, k1), the filter network (fWin, fW1, fW2), the joint read-out
(q0..q5: int8 weights of the taps S k=4,6,8 and h2 k=0,3,5; sh: their output shifts) and the affine read-out ab.
Writes <out dir>/ neat_config.vh (+ the filter network's tap shifts NEAT_FB_S0/S3/S5), neat_weights.vh, fb_weights.vh,
neat_weights.hex (the spiking network's words, then 72 words of the filter network's read-out bytes: byte 6k + t of
neuron k, t = w0x, w0y, w3x, w3y, w5x, w5y, little-endian in the words) and affine.json."""
import sys, subprocess, tempfile, os
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
m = np.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
sh = [int(v) for v in m["sh"]]; q = [m[f"q{j}"].astype(np.int64) for j in range(6)]
for v in q: assert np.abs(v).max() <= 127
with tempfile.TemporaryDirectory() as td:
    snn = Path(td) / "snn.npz"
    np.savez(snn, W1=m["W1"], Wr=m["Wr"], B=m["B"], W2=np.stack(q[:3]), k1=m["k1"], k2=np.array([4, 6, 8]), s2=np.array(sh[:3]),
             hp=np.array(11), v_bits=np.array(14), a=m["ab"][:, 0], b=m["ab"][:, 1])
    subprocess.run([sys.executable, str(here / "gen_rtl.py"), str(snn), str(out), "--rom", "cells"], check=True, stdout=subprocess.DEVNULL)
    fb = Path(td) / "fb.npz"; np.savez(fb, Win=m["fWin"], W1=m["fW1"], W2=m["fW2"])
    subprocess.run([sys.executable, str(here / "gen_fb.py"), str(fb), td], check=True, stdout=subprocess.DEVNULL)
    (out / "fb_weights.vh").write_bytes((Path(td) / "fb_weights.vh").read_bytes())
with open(out / "neat_config.vh", "a") as f:
    f.write(f"`define NEAT_FB_S0 {sh[3]}\n`define NEAT_FB_S3 {sh[4]}\n`define NEAT_FB_S5 {sh[5]}\n")
H = m["W1"].shape[1]; ncw = 7 * H // 4
by = np.stack([q[3 + t // 2][:, t % 2] for t in range(6)], 1).reshape(-1) & 0xFF     # byte 6k + t
assert len(by) == 288
hexl = (out / "neat_weights.hex").read_text().rstrip("\n").split("\n")
for j in range(72):
    w = int(by[4 * j]) | int(by[4 * j + 1]) << 8 | int(by[4 * j + 2]) << 16 | int(by[4 * j + 3]) << 24
    hexl.append(f"@{ncw + j:04x} {w:08x}")
(out / "neat_weights.hex").write_text("\n".join(hexl) + "\n")
