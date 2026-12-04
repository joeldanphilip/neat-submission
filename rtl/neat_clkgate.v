`timescale 1ns/1ps
// Integrated clock gate for RTL simulation: the behaviour of the sky130 cell sky130_fd_sc_hd__dlclkp (the enable is
// latched while the clock is low, so the gated clock has no glitches). Under synthesis (NEAT_SYNTH, defined by the
// flow) neat_decoder.v instantiates the sky130 cell directly through its macro NEAT_ICG and this file is empty.
`ifndef NEAT_SYNTH
module neat_clkgate (input wire clk, input wire en, output wire gclk);
  reg en_l;
  always @* if (!clk) en_l = en;
  assign gclk = clk & en_l;
endmodule
`endif
