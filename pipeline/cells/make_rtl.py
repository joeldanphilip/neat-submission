#!/usr/bin/env python3
"""Write rtl/neat_neuron.v from the netlists that make_netlists.sh mapped: the neuron datapath as code, and under
NEAT_SYNTH the netlist of drive-1 cells for each leak shift, 4, 5 and 6.

Usage: make_rtl.py <out.v> <mapped_k4.v> <mapped_k5.v> <mapped_k6.v>
"""
import re
import sys

HEAD = """\
// The neuron datapath as one combinational module: one adder for the row add (v + w, the weight sign-extended) and
// for the leak (v - (v >>> K1)), saturation at V_BITS bits, the fire bit of the leak cycle and the reset of a neuron
// that fired; d is the next membrane, zero in reset.
// In simulation it is the code at the end of this file. Under NEAT_SYNTH, for the shipped neurons (14-bit membranes,
// threshold 256, leak shifts 4, 5 and 6), it is the same logic as a netlist of sky130 drive-1 cells: the ABC script of
// LibreLane's default synthesis strategy (AREA 0) mapped the code onto a library of the drive-1 logic cells alone.
// pipeline/cells/ holds the scripts that made these netlists and the SAT proof that each one computes the code below
// for every input. Any other geometry falls back to the code.
module neat_nrn #(
  parameter integer K1     = 4,      // leak shift
  parameter integer V_BITS = 14,     // membrane width
  parameter integer TH_LOG = 8       // firing threshold 2^TH_LOG
)(
  input  wire [V_BITS-1:0] v,        // the membrane
  input  wire [7:0]        wr,       // the weight of the selected row (ROM column)
  input  wire [7:0]        wb,       // the session's bias byte
  input  wire              bias_q,   // this cycle adds the bias row
  input  wire              leak,     // this cycle is the leak / fire / reset cycle
  input  wire              reset,
  output wire [V_BITS-1:0] d,        // the next membrane
  output wire              fire
);
  generate
`ifdef NEAT_SYNTH
"""
CODE = """\
      wire [7:0]               w8   = bias_q ? wb : wr;
      wire signed [V_BITS-1:0] vs   = v;
      wire signed [V_BITS-1:0] dec  = vs >>> K1;
      // one adder: v + w8 in a row cycle, v - (v >>> K1) in the leak cycle
      wire [V_BITS:0]          opnd = leak ? ~{dec[V_BITS-1], dec} : {{(V_BITS-7){w8[7]}}, w8};
      wire [V_BITS:0]          sum  = {v[V_BITS-1], v} + opnd + {{V_BITS{1'b0}}, leak};
      wire ovf_pos = ~sum[V_BITS] &  sum[V_BITS-1];
      wire ovf_neg =  sum[V_BITS] & ~sum[V_BITS-1];
      assign fire = leak & ~sum[V_BITS-1] & (|sum[V_BITS-2:TH_LOG]);                       // vl >= 2^TH_LOG
      wire [V_BITS-1:0] nxt = fire ? {V_BITS{1'b0}} : ovf_pos ? {1'b0, {(V_BITS-1){1'b1}}} :
                              ovf_neg ? {1'b1, {(V_BITS-1){1'b0}}} : sum[V_BITS-1:0];
      assign d = reset ? {V_BITS{1'b0}} : nxt;
"""


def body(path):
    """The cell instances of a mapped netlist, its internal nets renamed n0, n1, ... (the ports keep their names),
    after the declaration of those nets in lines of at most 118 characters; and the number of cells."""
    text = open(path).read()
    names = {}

    def net(name):
        name = name.strip()
        if re.fullmatch(r"_\d+_", name):
            names.setdefault(name, f"n{len(names)}")
            return names[name]
        assert re.fullmatch(r"(v|wr|wb|d)\[\d+\]|bias_q|leak|reset|fire", name), name
        return name

    cells = []
    for i, m in enumerate(re.finditer(r"(sky130_fd_sc_hd__\w+)\s+\S+\s*\((.*?)\);", text, flags=re.S)):
        pins = ", ".join(f".{p}({net(n)})" for p, n in re.findall(r"\.(\w+)\(([^)]*)\)", m.group(2)))
        cells.append(f"      {m.group(1)} c{i} ({pins});")
    decl, line = [], "      wire"
    for k in range(len(names)):
        item = f" n{k}" + ("," if k < len(names) - 1 else ";")
        if len(line) + len(item) > 118:
            decl.append(line)
            line = "          "
        line += item
    decl.append(line)
    return decl + cells, len(cells)


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    out = [HEAD]
    for i, (k, path) in enumerate(zip((4, 5, 6), sys.argv[2:5])):
        lines, n = body(path)
        out.append(f"    {'' if i == 0 else 'end else '}if (V_BITS == 14 && TH_LOG == 8 && K1 == {k}) begin : g_k{k}"
                   f"   // {n} cells\n")
        out.append("\n".join(lines) + "\n")
    out.append("    end else begin : g_rtl\n`else\n    if (1) begin : g_rtl\n`endif\n")
    out.append(CODE)
    out.append("    end\n  endgenerate\nendmodule\n")
    with open(sys.argv[1], "w") as f:
        f.write("".join(out))


if __name__ == "__main__":
    main()
