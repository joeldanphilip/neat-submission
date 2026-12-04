"""Integer model of the hybrid chip, bin by bin as the circuit computes it (rtl/neat_decoder.v + rtl/hyb_fb.v).

y_snn = the spiking network's read-out before the high-pass (snn_m2.M2 with hp = 0);
u_j   = h2 . q_j (the filter network's hidden layer 2 times the read-out bytes of tap j = 3, 4, 5);
Z3 += u4 - (Z3 >> 3), Z5 += u5 - (Z5 >> 5);  y_fb = (u3 >> s3) + (Z3 >> s4) + (Z5 >> s5);
y = y_snn + y_fb, then the common high-pass u = y - (L >> 11), L += u."""
import numpy as np
from snn_m2 import M2
import intfb
HP = 11
def run(m, x, return_parts=False):
    """m: the hybrid model (dict or npz); x: (T, 96) bool spikes from reset. Returns Y (T, 2) int64."""
    sh = [int(v) for v in m["sh"]]
    snn = M2(m["W1"], m["Wr"], m["B"], np.stack([m[f"q{j}"] for j in range(3)]), m["k1"], np.array([4, 6, 8]), np.array(sh[:3]), 256, 14, 0)
    ys = snn.run(x)[0].astype(np.int64)
    h2 = intfb.run(x, dict(Win=m["fWin"], W1=m["fW1"], W2=m["fW2"]))[0]
    u = [intfb.imm(h2, m[f"q{j}"]) for j in (3, 4, 5)]
    T = len(x); yf = np.zeros((T, 2), np.int64); z3 = np.zeros(2, np.int64); z5 = np.zeros(2, np.int64)
    for t in range(T):
        z3 = z3 - (z3 >> 3) + u[1][t]; z5 = z5 - (z5 >> 5) + u[2][t]
        yf[t] = (u[0][t] >> sh[3]) + (z3 >> sh[4]) + (z5 >> sh[5])
    y = ys + yf; Y = np.zeros_like(y); L = np.zeros(2, np.int64)
    for t in range(T):
        Y[t] = y[t] - (L >> HP); L += Y[t]
    return (Y, dict(y_snn=ys, y_fb=yf, y=y)) if return_parts else Y
