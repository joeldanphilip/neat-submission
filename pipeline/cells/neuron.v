// The reference neuron datapath of make_netlists.sh and prove.sh: the code of rtl/neat_neuron.v for 14-bit membranes
// and the threshold 256, as one combinational module. The next membrane d (zero in reset) and the fire bit, from the
// membrane v, the ROM weight wr, the bias byte wb and the cycle flags; K1 is the neuron's leak shift.
module neat_nrn #(parameter integer K1 = 4) (
  input  wire [13:0] v,
  input  wire [7:0]  wr,
  input  wire [7:0]  wb,
  input  wire        bias_q,
  input  wire        leak,
  input  wire        reset,
  output wire [13:0] d,
  output wire        fire
);
  wire [7:0]         w8   = bias_q ? wb : wr;
  wire signed [13:0] vs   = v;
  wire signed [13:0] dec  = vs >>> K1;
  wire [14:0]        opnd = leak ? ~{dec[13], dec} : {{7{w8[7]}}, w8};
  wire [14:0]        sum  = {v[13], v} + opnd + {14'd0, leak};
  wire ovf_pos = ~sum[14] &  sum[13];
  wire ovf_neg =  sum[14] & ~sum[13];
  assign fire = leak & ~sum[13] & (|sum[12:8]);
  wire [13:0] nxt = fire ? 14'd0 : ovf_pos ? 14'h1fff : ovf_neg ? 14'h2000 : sum[13:0];
  assign d = reset ? 14'd0 : nxt;
endmodule
