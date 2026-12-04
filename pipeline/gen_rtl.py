#!/usr/bin/env python3
"""Write the RTL files of one session from its integer model (the pipeline's generate step).

Usage: gen_rtl.py <model .npz written by export.py> <out dir> [--rom logic|cells]
The model file holds W1 int8 [96][H], Wr int8 [H][H] (shared by the sessions), B int8 [H], W2 int8 [R][H][2] (the
session's), k1 (per neuron, [H]), k2 and s2 (per read-out integrator, [R]), hp, v_bits, and the affine read-out a, b
per axis.
Written to <out dir>:
  neat_config.vh    macros of the architecture (identical for all sessions)
  neat_weights.vh   module neat_rom: the shared weights, one ROM column module per neuron (identical for all sessions);
                    with --rom cells, each column is built from sky130 drive-1 cells under NEAT_SYNTH
  neat_weights.hex  the session's configuration image: word a holds bias bytes 4a..4a+3 (a < H/4), then for every
                    read-out integrator the W2 bytes of x (H/4 words) and the W2 bytes of y (H/4 words)
  affine.json       the session's affine read-out, and a summary of the network
"""
import argparse
import json
from pathlib import Path

import numpy as np

WIDTH = 120          # longest line of the generated Verilog
ROM_COMMENT = """\
// Each group selects its local row l (0..95 an input channel, 96 + k the recurrent row of its neuron k) with
// the one-hot codes ra = l / 16 and rb = l % 16. Each neuron has a ROM column module: its row lines (ra & rb,
// only for rows with a non-zero weight) ORed into the bits of its weight (two's complement)."""


def words(values):
    """Bytes packed into 32-bit words, the first byte in the low bits."""
    packed = 0
    for j, value in enumerate(values):
        packed |= (int(value) & 0xFF) << (8 * j)
    return [(packed >> (32 * w)) & 0xFFFFFFFF for w in range((len(values) + 3) // 4)]


def as_expr(values, var):
    """A constant expression of an index: the value of a list, written as runs of equal values."""
    runs, start = [], 0
    for j in range(1, len(values) + 1):
        if j == len(values) or values[j] != values[start]:
            runs.append((start, j, int(values[start])))
            start = j
    expr = str(runs[-1][2])
    for lo, hi, value in reversed(runs[:-1]):
        expr = f"(({var}) < {hi} ? {value} : {expr})"
    return expr


def wrap(atoms, indent):
    """The atoms joined by single spaces, in lines of at most WIDTH characters; the lines after the first start with
    `indent` spaces. An atom is never split."""
    lines = [atoms[0]]
    for atom in atoms[1:]:
        if len(lines[-1]) + 1 + len(atom) <= WIDTH:
            lines[-1] += " " + atom
        else:
            lines.append(" " * indent + atom)
    return lines


def group_size(Wr):
    """Neurons per group: the groups are the largest number of equal groups (a multiple of 4 neurons each) whose
    recurrent rows are zero outside the group (independently trained members side by side); one group when Wr is not
    block-diagonal."""
    H = len(Wr)

    def block_diagonal(size):
        return all(not Wr[np.r_[0:g * size, (g + 1) * size:H]][:, g * size:(g + 1) * size].any()
                   for g in range(H // size))
    for k in range(H // 4, 1, -1):
        if H % k == 0 and (H // k) % 4 == 0 and block_diagonal(H // k):
            return H // k
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the integer model of the session, models/<session>/model.npz")
    ap.add_argument("out_dir", type=Path, help="the session's folder rtl/gen/<session>")
    ap.add_argument("--rom", default="logic", choices=("logic", "cells"),
                    help="logic: OR planes, mapped by synthesis; cells: sky130 drive-1 cells under NEAT_SYNTH")
    a = ap.parse_args()
    m = np.load(a.model)
    W1, Wr = m["W1"].astype(np.int64), m["Wr"].astype(np.int64)
    B, W2 = m["B"].astype(np.int64), m["W2"].astype(np.int64)
    H = W1.shape[1]
    R = W2.shape[0]
    assert W1.shape == (96, H) and Wr.shape == (H, H) and B.shape == (H,) and W2.shape == (R, H, 2) and H % 4 == 0
    k1 = np.broadcast_to(np.asarray(m["k1"], dtype=np.int64), (H,))
    k2 = [int(x) for x in np.atleast_1d(m["k2"])]
    s2 = [int(x) for x in np.atleast_1d(m["s2"])]
    assert len(k2) == R and len(s2) == R and max(k2) <= 10
    # the RTL adds the shifted integrators in 24 bits (YB in rtl/neat_decoder.v): their range must fit
    assert sum(2 ** (11 + k - s) for k, s in zip(k2, s2)) <= 2 ** 23, "the integrators' sum overflows 24 bits"
    v_bits, hp = int(m["v_bits"]), int(m["hp"])
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)

    G = group_size(Wr)
    NG = H // G
    n_rows = 96 + G                                       # local rows of a group: inputs, then its recurrent rows
    na = (n_rows + 15) // 16
    if a.rom == "cells":
        lines, nnz = rom_cells(W1, Wr, H, G, NG, n_rows, na)
    else:
        lines, nnz = rom_columns(W1, Wr, H, G, NG, n_rows, na)
    write_rest(a, m, out, lines, nnz, H, R, G, NG, n_rows, k1, k2, s2, v_bits, hp, B, W2)


def or_tree(inputs, prefix, out):
    """Cell instances that OR the active-high nets `inputs` (two or more) into the net `out` with drive-1 NOR and
    NAND gates of up to four inputs, levels alternating; the last gate drives `out` itself."""
    lines, nodes, true_pol, level = [], list(inputs), True, 0
    while len(nodes) > 1:
        k = (len(nodes) + 3) // 4                         # gates of this level, inputs spread evenly over them
        sizes = [len(nodes) // k + (1 if i < len(nodes) % k else 0) for i in range(k)]
        gate = "nor" if true_pol else "nand"              # NOR of true nets and NAND of inverted ones both OR
        last = k == 1 and gate == "nand"                  # the root, with the right polarity
        nxt, pos = [], 0
        for i, s in enumerate(sizes):
            net = out if last else f"{prefix}_{level}_{i}"
            pins = ", ".join(f".{p}({n})" for p, n in zip("ABCD", nodes[pos:pos + s]))
            decl = "" if last else f"wire {net}; "
            lines.append(f"  {decl}sky130_fd_sc_hd__{gate}{s}_1 c{prefix}_{level}_{i} ({pins}, .Y({net}));")
            nxt.append(net)
            pos += s
        nodes, true_pol, level = nxt, not true_pol, level + 1
    if not true_pol:                                      # an inverted root: one inverter drives the output
        lines.append(f"  sky130_fd_sc_hd__inv_1 c{prefix}_inv (.A({nodes[0]}), .Y({out}));")
    return lines


def rom_cells(W1, Wr, H, G, NG, n_rows, na):
    """The ROM as sky130 drive-1 cells under NEAT_SYNTH, and as behavioural OR planes in simulation: each neuron's
    column decodes its own row lines, l = NOR2(ra_n, rb_n) of the one-cold codes, and ORs them into each bit of its
    weight with trees of NOR4 and NAND4 gates. A row-code bit drives one NOR2 per row of its block in each column."""
    lines = [f"// GENERATED by pipeline/gen_rtl.py: the shared int8 weights, {NG} group(s) of {G} neurons.",
             *ROM_COMMENT.splitlines(),
             "// Under NEAT_SYNTH each column is built from sky130 drive-1 cells: its row lines are NOR2 gates of the",
             "// inverted codes (one-cold), and each weight bit is a tree of NOR4 and NAND4 gates over the row lines",
             "// whose weight has that bit set. Simulation uses the behavioural OR planes, which compute the same."]
    nnz = 0
    for j in range(H):
        g = j // G
        col = np.concatenate([W1[:, j], Wr[g * G:(g + 1) * G, j]]) & 0xFF
        used = [int(r) for r in np.flatnonzero(col)]
        nnz += len(used)
        lines += ["(* keep_hierarchy *)",
                  f"module neat_rom_col_{j} (input wire [{na - 1}:0] ca, input wire [15:0] cb, output wire [7:0] w);",
                  "`ifdef NEAT_SYNTH                    // ca, cb one-cold (inverted codes)"]
        for r in used:
            lines.append(f"  wire l{r}; sky130_fd_sc_hd__nor2_1 cl{r} (.A(ca[{r // 16}]), .B(cb[{r % 16}]), .Y(l{r}));")
        for b in range(8):
            rows = [r for r in used if (col[r] >> b) & 1]
            if not rows:
                lines.append(f"  assign w[{b}] = 1'b0;")
            elif len(rows) == 1:                          # a second row gate drives the output itself
                r = rows[0]
                lines.append(f"  sky130_fd_sc_hd__nor2_1 cw{b} (.A(ca[{r // 16}]), .B(cb[{r % 16}]), .Y(w[{b}]));")
            else:
                lines += or_tree([f"l{r}" for r in rows], f"t{b}", f"w[{b}]")
        lines.append("`else                                // ca, cb one-hot")
        if used:
            used_mask = sum(1 << r for r in used)
            head = f"  wire [{16 * na - 1}:0] l = {{"
            codes = [f"{{16{{ca[{q}]}}}} & cb" for q in reversed(range(na))]
            atoms = [c + "," for c in codes[:-1]] + [codes[-1] + "}", f"& {16 * na}'h{used_mask:0{4 * na}x};"]
            atoms[0] = head + atoms[0]
            lines += wrap(atoms, len(head))
        for b in range(8):
            mask = sum(1 << r for r in used if (col[r] >> b) & 1)
            rhs = f"|(l & {16 * na}'h{mask:0{4 * na}x})" if mask else "1'b0"
            lines.append(f"  assign w[{b}] = {rhs};")
        lines += ["`endif", "endmodule"]
    lines += [f"module neat_rom (input wire [{NG * na - 1}:0] ra, input wire [{NG * 16 - 1}:0] rb, "
              f"output wire [{8 * H - 1}:0] w);",
              "`ifdef NEAT_SYNTH",
              f"  wire [{NG * na - 1}:0] ca = ~ra;           // inverted once for all columns",
              f"  wire [{NG * 16 - 1}:0] cb = ~rb;",
              "`else",
              f"  wire [{NG * na - 1}:0] ca = ra;",
              f"  wire [{NG * 16 - 1}:0] cb = rb;",
              "`endif"]
    lines += [f"  neat_rom_col_{j} u_col_{j} (ca[{(j // G) * na + na - 1}:{(j // G) * na}], "
              f"cb[{(j // G) * 16 + 15}:{(j // G) * 16}], w[{8 * j + 7}:{8 * j}]);" for j in range(H)]
    lines.append("endmodule")
    return lines, nnz


def rom_columns(W1, Wr, H, G, NG, n_rows, na):
    """The ROM as logic for synthesis to map: one column module per neuron that forms the row lines it needs from ra
    and rb and ORs them into the bits of its weight."""
    lines = [f"// GENERATED by pipeline/gen_rtl.py: the shared int8 weights, {NG} group(s) of {G} neurons.",
             *ROM_COMMENT.splitlines()]
    nnz = 0
    for j in range(H):
        g = j // G
        col = np.concatenate([W1[:, j], Wr[g * G:(g + 1) * G, j]]) & 0xFF
        used = np.flatnonzero(col)
        nnz += len(used)
        lines += ["(* keep_hierarchy *)",
                  f"module neat_rom_col_{j} (input wire [{na - 1}:0] ra, input wire [15:0] rb, output wire [7:0] w);"]
        if len(used):
            used_mask = 0
            for r in used:
                used_mask |= 1 << int(r)
            # l = {{16{ra[na-1]}} & rb, ..., {16{ra[0]}} & rb} & used_mask: the row lines, in lines of WIDTH
            head = f"  wire [{16 * na - 1}:0] l = {{"
            codes = [f"{{16{{ra[{q}]}}}} & rb" for q in reversed(range(na))]
            atoms = [c + "," for c in codes[:-1]] + [codes[-1] + "}", f"& {16 * na}'h{used_mask:0{4 * na}x};"]
            atoms[0] = head + atoms[0]
            lines += wrap(atoms, len(head))
        for b in range(8):
            mask = 0
            for r in used:
                if (col[r] >> b) & 1:
                    mask |= 1 << int(r)
            rhs = f"|(l & {16 * na}'h{mask:0{4 * na}x})" if mask else "1'b0"
            lines.append(f"  assign w[{b}] = {rhs};")
        lines.append("endmodule")
    lines += [f"module neat_rom (input wire [{NG * na - 1}:0] ra, input wire [{NG * 16 - 1}:0] rb, "
              f"output wire [{8 * H - 1}:0] w);"]
    lines += [f"  neat_rom_col_{j} u_col_{j} (.ra(ra[{(j // G) * na + na - 1}:{(j // G) * na}]), "
              f".rb(rb[{(j // G) * 16 + 15}:{(j // G) * 16}]), .w(w[{8 * j + 7}:{8 * j}]));" for j in range(H)]
    lines.append("endmodule")
    return lines, nnz


def write_rest(a, m, out, lines, nnz, H, R, G, NG, n_rows, k1, k2, s2, v_bits, hp, B, W2):
    config = [f"// GENERATED by pipeline/gen_rtl.py: H={H}, membranes {v_bits} bits, threshold 256, {R} read-out "
              f"integrators with",
              f"// leak shifts {k2} and output shifts {s2}, output high-pass shift {hp}, {NG} group(s) of {G} neurons",
              f"`define NEAT_H {H}", f"`define NEAT_V_BITS {v_bits}", f"`define NEAT_R {R}",
              f"`define NEAT_HP {hp}", f"`define NEAT_GROUP {G}", f"`define NEAT_K1(j) {as_expr(list(k1), 'j')}",
              f"`define NEAT_K2(r) {as_expr(k2, 'r')}", f"`define NEAT_S2(r) {as_expr(s2, 'r')}"]
    (out / "neat_config.vh").write_text("\n".join(config) + "\n")
    (out / "neat_weights.vh").write_text("\n".join(lines) + "\n")

    image = ["// configuration image: @address data (32-bit words): bias row, then W2 of x and of y per integrator"]
    rows_cfg = [B] + [W2[r][:, i] for r in range(R) for i in range(2)]
    for n, values in enumerate(rows_cfg):
        for w, word in enumerate(words(values)):
            image.append(f"@{n * (H // 4) + w:04x} {word:08x}")
    (out / "neat_weights.hex").write_text("\n".join(image) + "\n")

    affine = {"x": [float(m["a"][0]), float(m["b"][0])], "y": [float(m["a"][1]), float(m["b"][1])]}
    with open(out / "affine.json", "w") as f:
        json.dump({"affine": affine, "H": H, "k2": k2, "s2": s2, "hp": hp, "v_bits": v_bits, "nonzero_weights": nnz,
                   "density": nnz / (n_rows * H)}, f, indent=1)
    print(f"wrote {out}: H={H}, {n_rows} rows, density {nnz / (n_rows * H):.3f}, {NG} group(s) of {G}, "
          f"image {len(image) - 1} words")


if __name__ == "__main__":
    main()
