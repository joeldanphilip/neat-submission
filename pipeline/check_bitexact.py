#!/usr/bin/env python3
"""Compare the output file of an RTL simulation with the integer reference model (snn_m2.py), bin by bin.

Usage: check_bitexact.py <models/<session>/model.npz> <session .npz> <out.txt> [--block test] [--start 0]
out.txt has one line per bin (bin x y ...), from bin --start of the block on. Exits with status 1 at a mismatch.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_m2 import M2  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model", type=Path, help="the integer model of the session, models/<session>/model.npz")
ap.add_argument("npz", type=Path, help="the prepared session, data/prepared/<session>.npz")
ap.add_argument("out", type=Path, help="the output file of the testbench (out.txt)")
ap.add_argument("--block", default="test", choices=("train", "val", "test"), help="the block of the stream")
ap.add_argument("--start", type=int, default=0, help="the first bin of the stream within the block (default 0)")
a = ap.parse_args()
m = np.load(a.model)
d = np.load(a.npz)
first = int(d["ind_" + a.block][0]) + a.start
rows = np.loadtxt(a.out, dtype=np.int64, ndmin=2, usecols=(0, 1, 2))
n = rows.shape[0]
ref = M2(m["W1"], m["Wr"], m["B"], m["W2"], m["k1"], np.atleast_1d(m["k2"]), np.atleast_1d(m["s2"]), 256,
         int(m["v_bits"]), int(m["hp"]))
Y, S = ref.run(d["spikes"][first:first + n] > 0)
bad = np.flatnonzero((Y != rows[:, 1:3]).any(axis=1))
print(f"bins {n}, mismatching bins {len(bad)}, hidden spikes per bin {S.mean():.3f}")
if len(bad):
    i = int(bad[0])
    print(f"first mismatch at bin {i}: testbench {rows[i, 1:3].tolist()}, reference {Y[i].tolist()}")
    sys.exit(1)
print("BIT-EXACT")
