#!/usr/bin/env python3
"""Compare the testbench output (out.txt) with the integer model of the hybrid (hyb_model.py), bin by bin.
Usage: check_hyb.py <models/<session>/hybrid.npz> <session .npz> <out.txt> [--block test]. Exit 1 at a mismatch."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hyb_model
ap = argparse.ArgumentParser(); ap.add_argument("model", type=Path); ap.add_argument("npz", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--block", default="test", choices=("train", "val", "test")); a = ap.parse_args()
m = np.load(a.model); d = np.load(a.npz); first = int(d["ind_" + a.block][0])
rows = np.loadtxt(a.out, dtype=np.int64, ndmin=2, usecols=(0, 1, 2)); n = len(rows)
Y, P = hyb_model.run(m, d["spikes"][first:first + n] > 0, True)
bad = np.flatnonzero((Y != rows[:, 1:3]).any(axis=1))
print(f"bins {n}, mismatching bins {len(bad)}, max |y| {int(np.abs(P['y']).max())}, max |y_fb| {int(np.abs(P['y_fb']).max())}")
if len(bad): i = int(bad[0]); print(f"first mismatch at bin {i}: testbench {rows[i, 1:3].tolist()}, model {Y[i].tolist()}"); sys.exit(1)
print("BIT-EXACT")
