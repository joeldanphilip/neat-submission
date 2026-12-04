`timescale 1ns/1ps
`include "neat_config.vh"       // generated: NEAT_H, NEAT_V_BITS, NEAT_R, NEAT_HP, NEAT_GROUP;
                                //            NEAT_K1(j), NEAT_K2(r), NEAT_S2(r)
`include "neat_weights.vh"      // generated: module neat_rom, the shared weights, one ROM column per neuron
`include "fb_weights.vh"        // generated: the fixed weights of the filter-bank network (rtl/hyb_fb.v)
// NEAT Open Hardware Challenge: event-driven recurrent integer SNN, 96 inputs -> H LIF neurons -> R leaky integrators
// per axis. Bit-exact with pipeline/snn_m2.py. Per bin, all adds saturating, in this order:
//   v[j] += W1[c][j]                 for every event c of the bin, as it arrives
//   v[j] += B[j]                     the bias row of the session (after the tick)
//   vl = v - (v >>> K1[j]);  s[j] = (vl >= THETA);  v[j] = s[j] ? 0 : vl
//   o[r][i] = o[r][i] - (o[r][i] >>> K2[r])                          for every read-out integrator r
//   for every firing neuron k, ascending:  o[r][i] += W2[r][k][i]  and  v[j] += Wr[k][j]
//   y[i] = sum over r of (o[r][i] >>> S2[r])
//   out[i] = y[i] - (lp[i] >>> HP);  lp[i] += out[i]                 (output high-pass, when HP > 0; else out = y)
//   out_x = out[0], out_y = out[1], sign-extended
//
// Storage. W1 (96 x H) and Wr (H x H) are shared by the sessions and hardwired in neat_rom. A weight row r (0..95 an
// input channel, 96 + k the recurrent row of neuron k) is selected by two one-hot codes, ra = r / 16 and rb = r % 16,
// which reach every neuron; each neuron has its own small ROM column (one module per neuron in neat_weights.vh) that
// forms the row lines it needs locally and ORs them into the bits of its weight. Only the selected row's lines switch,
// and everything behind the two codes is local to a neuron. Under NEAT_SYNTH a column is built from sky130 drive-1
// cells (pipeline/gen_rtl.py --rom cells): a NOR2 of the inverted codes per row line and a tree of NOR4 and NAND4 gates
// per weight bit; simulation reads the same columns as OR planes. With NEAT_GROUP < H the neurons form groups whose
// recurrent rows are zero outside the group (independently trained members): each group has its own codes and
// membrane clock gate, and a spike updates only its own group. The bias row B and the read-out weights W2 are per
// session: (1 + 2 R) H bytes in flip-flops, written through the configuration port as 32-bit words at the addresses
// 0 .. (1 + 2 R) H / 4 - 1. Word a holds bias bytes 4a..4a+3 for a < H/4, then for every integrator r the W2 bytes of
// x and the W2 bytes of y.
//
// Datapath. One adder per neuron does all three kinds of update: a weight row (the ROM's or the bias row's byte), and
// the leak (minus v >>> K1) with threshold and reset. It is the module neat_nrn of rtl/neat_neuron.v: the code in
// simulation, and under NEAT_SYNTH the same logic as a netlist of sky130 drive-1 cells, which each membrane bit reaches
// through one delay cell (hold, see the neurons below). There is no row register: the two row codes are registered
// (one-hot, so the ROM sees no decoding glitches, and zero between rows), the ROM is combinational behind them, and
// the membranes add in the cycle after the row was selected. After the leak cycle the spikes are served one per
// cycle, lowest neuron first: the cycle that selects a spike adds its W2 bytes to the outputs and registers its
// recurrent row line, the next cycle adds that row to the membranes. Cycles per bin: about 7 + 2 x events (the
// testbench offers an event every second cycle) + spikes.
//
// Clocking. An always-on enable register drives the core clock gate; the core is unclocked while idle and clk_req is
// low. Behind it: one gate per group of NEAT_GROUP neurons (pulses only in cycles that change those membranes), one
// for the row codes of each group, one per 16 neurons for the spike register (a spike cycle clocks only the block of
// the granted spike), one for the outputs and one for the high-pass. Each configuration word has its own gate, opened
// by its address, behind a gate that runs only while configuration words arrive. Under synthesis (NEAT_SYNTH) the
// gates are the sky130 cell, in simulation neat_clkgate.
`ifdef NEAT_SYNTH
  `define NEAT_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
module neat_decoder #(
  parameter integer H      = `NEAT_H,       // hidden neurons (a multiple of 16)
  parameter integer V_BITS = `NEAT_V_BITS,  // membrane width
  parameter integer TH_LOG = 8,             // firing threshold 2^TH_LOG = 256
  parameter integer R      = `NEAT_R,       // read-out integrators per axis
  parameter integer HP     = `NEAT_HP,      // output high-pass shift (0: none)
  parameter integer G      = `NEAT_GROUP    // neurons per group (one recurrent network)
)(
  input  wire        clk,
  input  wire        reset,       // synchronous, active high
  input  wire        cfg_valid,
  output wire        cfg_ready,
  input  wire [15:0] cfg_addr,
  input  wire [31:0] cfg_data,
  input  wire        ev_valid,
  output wire        ev_ready,
  input  wire [6:0]  ev_ch,       // 0..95
  input  wire        tick,        // one-cycle pulse after the last event of the bin
  output wire        out_valid,   // one cycle per bin
  output wire [31:0] out_x,
  output wire [31:0] out_y,
  output wire        clk_req      // 0: the clock may be stopped
);
  localparam integer NW  = H / 4;                                 // configuration words per byte row
  localparam integer NCW = (1 + 2 * R) * NW;                      // configuration words of the spiking network
  localparam integer NFW = 72;                                    // words of the filter network's read-out (48 x 6 bytes)
  localparam integer NTW = NCW + NFW;                             // configuration words in all
  localparam integer NG = (H + G - 1) / G;                        // groups
  localparam [2:0] S_IDLE = 3'd0, S_BIAS = 3'd1, S_LEAK = 3'd2, S_SPK = 3'd3, S_DONE = 3'd4;

  // ------------------------------------------------------------------ always-on domain (clk)
  reg  [2:0] state;                 // written on core_clk
  reg        row_q;                 // a weight row is selected in this cycle (written on core_clk)
  reg        en_q, tick_q;
  wire       tick_now  = tick | tick_q;
  wire       tick_take = (state == S_IDLE) & en_q & tick_now;     // the core takes the tick at this clock edge
  wire       en_d = reset | ev_valid | tick | tick_q | (state != S_IDLE) | row_q;
  always @(posedge clk) begin
    en_q <= en_d;
    if (reset) tick_q <= 1'b0;
    else if (tick_take) tick_q <= 1'b0;
    else if (tick) tick_q <= 1'b1;                                // the tick is latched until the core is clocked
  end
  assign clk_req = en_d | en_q;
  wire core_clk;
  `NEAT_ICG(u_icg_core, clk, en_q, core_clk)

  // ------------------------------------------------------------------ configuration: bias row and W2, per session
  // NCW addressed words of 32 bits; word a holds bias bytes 4a..4a+3 for a < H/4, then for every integrator r the
  // W2 bytes of x and the W2 bytes of y. Each word has its own clock gate, opened when a valid word carries its
  // address; all of them sit behind one gate that runs only while configuration words arrive. A word is taken in one
  // cycle (cfg_ready is always 1); other addresses are ignored.
  assign cfg_ready = 1'b1;
  wire wr_clk;
  `NEAT_ICG(u_icg_wr, clk, cfg_valid, wr_clk)
  wire [32*NTW-1:0] cfg;
  wire              cfg_hi0 = (cfg_addr[15:10] == 6'd0);
  genvar ga;
  generate for (ga = 0; ga < NTW; ga = ga + 1) begin : g_cw
    wire wclk;
    `NEAT_ICG(u_icg_w, wr_clk, cfg_hi0 & (cfg_addr[9:0] == ga), wclk)
    reg [31:0] wq;
    always @(posedge wclk) wq <= cfg_data;
    assign cfg[32*ga +: 32] = wq;
  end endgenerate
  wire [8*H-1:0] cfg_b = cfg[8*H-1:0];

  // ------------------------------------------------------------------ control (core_clk)
  reg           bias_q;             // this cycle adds the bias row (every group)
  reg           leak;               // this cycle is the leak / fire / reset cycle (every group)
  reg  [NG-1:0] rq;                 // group g adds its selected row in this cycle
  reg  [H-1:0]  spk;                // spikes of this bin that are still to be served
  wire          fb_busy;            // the filter network still works on this bin
  wire [H-1:0]  grant   = spk & (~spk + 1'b1);                    // the lowest pending spike, one-hot
  wire          any_spk = |spk;
  assign ev_ready = (state == S_IDLE) & en_q & ~tick_q;
  wire   ev_take  = ev_valid & ev_ready;
  wire   spk_take = (state == S_SPK) & any_spk;
  wire [NG-1:0] grant_g;            // the granted spike belongs to group g
  genvar gq;
  generate for (gq = 0; gq < NG; gq = gq + 1) begin : g_gq
    assign grant_g[gq] = |grant[gq*G +: G];
  end endgenerate
  // the groups whose row changes now: every group for an event (an input row), only the spike's own group for a
  // recurrent row (Wr is block-diagonal with blocks of G neurons: the row is zero outside the group)
  wire [NG-1:0] upd = {NG{ev_take}} | ({NG{spk_take}} & grant_g);
  always @(posedge core_clk) begin
    if (reset) begin
      state <= S_IDLE; row_q <= 1'b0; bias_q <= 1'b0; leak <= 1'b0; rq <= {NG{1'b0}};
    end else begin
      bias_q <= 1'b0; leak <= 1'b0;
      rq <= upd; row_q <= |upd;                                   // the selected rows are added in the next cycle
      case (state)
        S_IDLE: if (tick_now) begin state <= S_BIAS; bias_q <= 1'b1; end
        S_BIAS: begin state <= S_LEAK; leak <= 1'b1; end          // the bias row is added at this edge
        S_LEAK: state <= S_SPK;                                   // leak, fire and reset at this edge
        S_SPK:  if (!any_spk && !fb_busy) state <= S_DONE;        // one spike per cycle (spk_take); waits for the filter network
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end
  assign out_valid = (state == S_DONE);

  // the selected weight row of each group as two one-hot codes of its local row number l (0..95 an input channel,
  // 96 + k the recurrent row of the group's neuron k): ra = l / 16, rb = l % 16. A group's codes are registered and
  // change only when the group gets a new row, so its ROM output changes once per row and stays put otherwise.
  localparam integer NL = 96 + G;                                  // local rows of a group
  localparam integer NA = (NL + 15) / 16;
  reg  [NA-1:0] ra_ev;
  reg  [15:0]   rb_ev;
  integer ia, ib;
  always @* begin                                                  // an event on channel c selects row c
    for (ia = 0; ia < NA; ia = ia + 1) ra_ev[ia] = ({1'b0, ev_ch[6:4]} == ia);
    for (ib = 0; ib < 16; ib = ib + 1) rb_ev[ib] = (ev_ch[3:0] == ib);
  end
  wire [NG*NA-1:0] ra_all;
  wire [NG*16-1:0] rb_all;
  genvar gc;
  generate for (gc = 0; gc < NG; gc = gc + 1) begin : g_codes
    reg  [NA-1:0] ra, ra_spk;
    reg  [15:0]   rb, rb_spk;
    integer k;
    always @* begin                                                // the granted spike k of this group: row 96 + k
      ra_spk = {NA{1'b0}}; rb_spk = 16'd0;
      for (k = 0; k < G; k = k + 1) begin
        if (grant[gc*G + k]) begin
          ra_spk[(96 + k) / 16] = 1'b1;
          rb_spk[(96 + k) % 16] = 1'b1;
        end
      end
    end
    wire r_clk;
    `NEAT_ICG(u_icg_r, core_clk, reset | upd[gc], r_clk)
    always @(posedge r_clk) begin
      if (reset)        begin ra <= {NA{1'b0}}; rb <= 16'd0; end
      else if (ev_take) begin ra <= ra_ev;      rb <= rb_ev;  end
      else              begin ra <= ra_spk;     rb <= rb_spk; end
    end
    assign ra_all[gc*NA +: NA] = ra;
    assign rb_all[gc*16 +: 16] = rb;
  end endgenerate

  // ------------------------------------------------------------------ the neurons
  wire [8*H-1:0] w_rom;
  neat_rom u_rom (.ra(ra_all), .rb(rb_all), .w(w_rom));
  wire [H-1:0]  fire;
  wire [NG-1:0] v_clk;
  genvar gg, gj, gb;
  generate
    for (gg = 0; gg < NG; gg = gg + 1) begin : g_grp           // a group's membranes are clocked only when they change
      `NEAT_ICG(u_icg, core_clk, reset | leak | bias_q | rq[gg], v_clk[gg])
    end
    for (gj = 0; gj < H; gj = gj + 1) begin : g_n
      reg  [V_BITS-1:0] v;
      wire [V_BITS-1:0] d;                                        // the next membrane (rtl/neat_neuron.v)
      wire [V_BITS-1:0] vd;                                       // the membrane as the neuron's logic sees it
      // Hold: at the fast corner the flow's repair wants every flip-flop-to-flip-flop path at least 0.3 ns longer than
      // the clock uncertainty of 0.25 ns. A membrane's loop through its own neuron is shorter, and the repair would put
      // delay cells inside the neuron's logic, where they switch with every glitch of an update. One delay cell per
      // membrane bit, at the flip-flop's output, makes the loop long enough and switches only when the bit changes.
`ifdef NEAT_SYNTH
      for (gb = 0; gb < V_BITS; gb = gb + 1) begin : g_dq
        sky130_fd_sc_hd__dlygate4sd3_1 u_dq (.A(v[gb]), .X(vd[gb]));
      end
`else
      assign vd = v;
`endif
      neat_nrn #(.K1(`NEAT_K1(gj)), .V_BITS(V_BITS), .TH_LOG(TH_LOG)) u_n (.v(vd), .wr(w_rom[8*gj +: 8]),
        .wb(cfg_b[8*gj +: 8]), .bias_q(bias_q), .leak(leak), .reset(reset), .d(d), .fire(fire[gj]));
      always @(posedge v_clk[gj / G]) v <= d;
    end
  endgenerate

  // ------------------------------------------------------------------ spikes and read-out
  // the spike register: one clock gate per block of 16 neurons; the leak cycle writes every block, a spike cycle only
  // the block of the granted spike
  genvar gs;
  generate for (gs = 0; gs < H / 16; gs = gs + 1) begin : g_spk
    wire s_clk;
    `NEAT_ICG(u_icg_s, core_clk, reset | leak | (spk_take & (|grant[16*gs +: 16])), s_clk)
    always @(posedge s_clk) spk[16*gs +: 16] <= reset ? 16'd0 : leak ? fire[16*gs +: 16] :
                                                (spk[16*gs +: 16] & ~grant[16*gs +: 16]);
  end endgenerate

  // read-out: R leaky integrators per axis, integrator r with leak shift K2(r) and 12 + K2(r) bits; the W2 bytes of
  // the granted neuron come from the configuration flops through a one-hot AND-OR; y = sum of o[r] >>> S2(r)
  localparam integer YB = 24;                                       // width of the combined output y (K2 <= 10)
  wire o_clk;
  `NEAT_ICG(u_icg_o, core_clk, reset | leak | ((state == S_SPK) & any_spk), o_clk)
  wire [YB*R-1:0] yx_r, yy_r;
  genvar gr;
  generate for (gr = 0; gr < R; gr = gr + 1) begin : g_ro
    localparam integer KR = `NEAT_K2(gr);
    localparam integer OB = 12 + KR;
    wire [8*H-1:0] cx = cfg[8*H*(1 + 2*gr) +: 8*H];
    wire [8*H-1:0] cy = cfg[8*H*(2 + 2*gr) +: 8*H];
    reg  [7:0] wx, wy;
    integer k;
    always @* begin
      wx = 8'd0; wy = 8'd0;
      for (k = 0; k < H; k = k + 1) begin
        wx = wx | (cx[8*k +: 8] & {8{grant[k]}});
        wy = wy | (cy[8*k +: 8] & {8{grant[k]}});
      end
    end
    reg  signed [OB-1:0] ox, oy;
    wire signed [OB:0] sx = {ox[OB-1], ox} + {{(OB-7){wx[7]}}, wx};
    wire signed [OB:0] sy = {oy[OB-1], oy} + {{(OB-7){wy[7]}}, wy};
    wire [OB-1:0] nx = (~sx[OB] & sx[OB-1]) ? {1'b0, {(OB-1){1'b1}}} :
                       (sx[OB] & ~sx[OB-1]) ? {1'b1, {(OB-1){1'b0}}} : sx[OB-1:0];
    wire [OB-1:0] ny = (~sy[OB] & sy[OB-1]) ? {1'b0, {(OB-1){1'b1}}} :
                       (sy[OB] & ~sy[OB-1]) ? {1'b1, {(OB-1){1'b0}}} : sy[OB-1:0];
    always @(posedge o_clk) begin
      if (reset) begin ox <= {OB{1'b0}}; oy <= {OB{1'b0}}; end
      else if (leak) begin ox <= ox - (ox >>> KR); oy <= oy - (oy >>> KR); end
      else begin ox <= nx; oy <= ny; end
    end
    wire signed [OB-1:0] shx = ox >>> `NEAT_S2(gr);
    wire signed [OB-1:0] shy = oy >>> `NEAT_S2(gr);
    assign yx_r[YB*gr +: YB] = {{(YB-OB){shx[OB-1]}}, shx};
    assign yy_r[YB*gr +: YB] = {{(YB-OB){shy[OB-1]}}, shy};
  end endgenerate
  // ------------------------------------------------------------------ the filter-bank network (rtl/hyb_fb.v)
  // It sees the same events, starts on the same tick, and adds its read-out (u0 >>> S0) + (Z3 >>> S3) + (Z5 >>> S5)
  // to the spiking read-out before the common high-pass. Its read-out bytes are configuration words NCW .. NTW - 1.
  wire signed [28:0] fbx, fby;
  hyb_fb #(.S0(`NEAT_FB_S0), .S3(`NEAT_FB_S3), .S5(`NEAT_FB_S5)) u_fb (.clk(core_clk), .reset(reset),
    .ev_take(ev_take), .ev_ch(ev_ch), .start(tick_take), .ro_w(cfg[32*NCW +: 48*48]), .busy(fb_busy), .yx(fbx), .yy(fby));
  reg signed [YB-1:0] yx, yy;
  integer ir;
  always @* begin
    yx = fbx[YB-1:0]; yy = fby[YB-1:0];
    for (ir = 0; ir < R; ir = ir + 1) begin
      yx = yx + $signed(yx_r[YB*ir +: YB]);
      yy = yy + $signed(yy_r[YB*ir +: YB]);
    end
  end
  // ------------------------------------------------------------------ output: optional high-pass
  // out = y - mean(y), the mean a leaky running average with time constant 2^HP bins: removes the slow drift of the
  // decoded velocity (the mean of a velocity over many seconds is zero). lp holds the mean scaled by 2^HP and is
  // updated once per bin, at the end of the out_valid cycle.
  generate if (HP > 0) begin : g_hp
    reg  signed [YB+HP-1:0] lpx, lpy;
    wire signed [YB+HP-1:0] mx = lpx >>> HP;
    wire signed [YB+HP-1:0] my = lpy >>> HP;
    wire signed [YB:0] hx = {yx[YB-1], yx} - mx[YB:0];
    wire signed [YB:0] hy = {yy[YB-1], yy} - my[YB:0];
    wire hp_clk;
    `NEAT_ICG(u_icg_hp, core_clk, reset | (state == S_DONE), hp_clk)
    always @(posedge hp_clk) begin
      if (reset) begin lpx <= {(YB+HP){1'b0}}; lpy <= {(YB+HP){1'b0}}; end
      else begin
        lpx <= lpx + {{(HP-1){hx[YB]}}, hx};
        lpy <= lpy + {{(HP-1){hy[YB]}}, hy};
      end
    end
    assign out_x = {{(31-YB){hx[YB]}}, hx};
    assign out_y = {{(31-YB){hy[YB]}}, hy};
  end else begin : g_nohp
    assign out_x = {{(32-YB){yx[YB-1]}}, yx};
    assign out_y = {{(32-YB){yy[YB-1]}}, yy};
  end endgenerate
endmodule
