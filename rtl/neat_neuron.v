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
    if (V_BITS == 14 && TH_LOG == 8 && K1 == 4) begin : g_k4   // 135 cells
      wire n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15, n16, n17, n18, n19, n20, n21, n22,
           n23, n24, n25, n26, n27, n28, n29, n30, n31, n32, n33, n34, n35, n36, n37, n38, n39, n40, n41, n42, n43,
           n44, n45, n46, n47, n48, n49, n50, n51, n52, n53, n54, n55, n56, n57, n58, n59, n60, n61, n62, n63, n64,
           n65, n66, n67, n68, n69, n70, n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85,
           n86, n87, n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100, n101, n102, n103, n104, n105,
           n106, n107, n108, n109, n110, n111, n112, n113, n114, n115, n116, n117, n118, n119;
      sky130_fd_sc_hd__inv_1 c0 (.A(v[12]), .Y(n0));
      sky130_fd_sc_hd__mux2i_1 c1 (.A0(wr[7]), .A1(wb[7]), .S(bias_q), .Y(n1));
      sky130_fd_sc_hd__nor2_1 c2 (.A(leak), .B(n1), .Y(n2));
      sky130_fd_sc_hd__mux2i_1 c3 (.A0(n1), .A1(v[13]), .S(leak), .Y(n3));
      sky130_fd_sc_hd__and2_1 c4 (.A(v[12]), .B(n3), .X(n4));
      sky130_fd_sc_hd__nor2_1 c5 (.A(v[12]), .B(n3), .Y(n5));
      sky130_fd_sc_hd__nor2_1 c6 (.A(n4), .B(n5), .Y(n6));
      sky130_fd_sc_hd__nor2b_1 c7 (.A(v[11]), .B_N(leak), .Y(n7));
      sky130_fd_sc_hd__nor3_1 c8 (.A(v[7]), .B(n2), .C(n7), .Y(n8));
      sky130_fd_sc_hd__o21a_1 c9 (.A1(n2), .A2(n7), .B1(v[7]), .X(n9));
      sky130_fd_sc_hd__o21ai_1 c10 (.A1(n2), .A2(n7), .B1(v[7]), .Y(n10));
      sky130_fd_sc_hd__nor2_1 c11 (.A(n8), .B(n9), .Y(n11));
      sky130_fd_sc_hd__nand2_1 c12 (.A(leak), .B(v[10]), .Y(n12));
      sky130_fd_sc_hd__mux2_1 c13 (.A0(wr[6]), .A1(wb[6]), .S(bias_q), .X(n13));
      sky130_fd_sc_hd__o21ai_1 c14 (.A1(leak), .A2(n13), .B1(n12), .Y(n14));
      sky130_fd_sc_hd__nand2b_1 c15 (.A_N(n14), .B(v[6]), .Y(n15));
      sky130_fd_sc_hd__xnor2_1 c16 (.A(v[6]), .B(n14), .Y(n16));
      sky130_fd_sc_hd__nor3b_1 c17 (.A(n8), .B(n9), .C_N(n16), .Y(n17));
      sky130_fd_sc_hd__inv_1 c18 (.A(n17), .Y(n18));
      sky130_fd_sc_hd__nand2_1 c19 (.A(leak), .B(v[9]), .Y(n19));
      sky130_fd_sc_hd__nor2b_1 c20 (.A(bias_q), .B_N(wr[5]), .Y(n20));
      sky130_fd_sc_hd__a211o_1 c21 (.A1(bias_q), .A2(wb[5]), .B1(n20), .C1(leak), .X(n21));
      sky130_fd_sc_hd__nand3_1 c22 (.A(v[5]), .B(n19), .C(n21), .Y(n22));
      sky130_fd_sc_hd__a21oi_1 c23 (.A1(n19), .A2(n21), .B1(v[5]), .Y(n23));
      sky130_fd_sc_hd__inv_1 c24 (.A(n23), .Y(n24));
      sky130_fd_sc_hd__nor2b_1 c25 (.A(bias_q), .B_N(wr[4]), .Y(n25));
      sky130_fd_sc_hd__a211oi_1 c26 (.A1(bias_q), .A2(wb[4]), .B1(n25), .C1(leak), .Y(n26));
      sky130_fd_sc_hd__a21oi_1 c27 (.A1(leak), .A2(v[8]), .B1(n26), .Y(n27));
      sky130_fd_sc_hd__nand2_1 c28 (.A(v[4]), .B(n27), .Y(n28));
      sky130_fd_sc_hd__o21a_1 c29 (.A1(n23), .A2(n28), .B1(n22), .X(n29));
      sky130_fd_sc_hd__nand2_1 c30 (.A(leak), .B(v[7]), .Y(n30));
      sky130_fd_sc_hd__nor2b_1 c31 (.A(bias_q), .B_N(wr[3]), .Y(n31));
      sky130_fd_sc_hd__a211o_1 c32 (.A1(bias_q), .A2(wb[3]), .B1(n31), .C1(leak), .X(n32));
      sky130_fd_sc_hd__a21oi_1 c33 (.A1(n30), .A2(n32), .B1(v[3]), .Y(n33));
      sky130_fd_sc_hd__nand2_1 c34 (.A(leak), .B(v[6]), .Y(n34));
      sky130_fd_sc_hd__mux2_1 c35 (.A0(wr[2]), .A1(wb[2]), .S(bias_q), .X(n35));
      sky130_fd_sc_hd__o21ai_1 c36 (.A1(leak), .A2(n35), .B1(n34), .Y(n36));
      sky130_fd_sc_hd__nand2b_1 c37 (.A_N(n36), .B(v[2]), .Y(n37));
      sky130_fd_sc_hd__xnor2_1 c38 (.A(v[2]), .B(n36), .Y(n38));
      sky130_fd_sc_hd__nor2b_1 c39 (.A(bias_q), .B_N(wr[1]), .Y(n39));
      sky130_fd_sc_hd__a211oi_1 c40 (.A1(bias_q), .A2(wb[1]), .B1(n39), .C1(leak), .Y(n40));
      sky130_fd_sc_hd__a21oi_1 c41 (.A1(leak), .A2(v[5]), .B1(n40), .Y(n41));
      sky130_fd_sc_hd__mux2i_1 c42 (.A0(wr[0]), .A1(wb[0]), .S(bias_q), .Y(n42));
      sky130_fd_sc_hd__mux2i_1 c43 (.A0(n42), .A1(v[4]), .S(leak), .Y(n43));
      sky130_fd_sc_hd__xnor2_1 c44 (.A(v[0]), .B(n43), .Y(n44));
      sky130_fd_sc_hd__maj3_1 c45 (.A(leak), .B(v[0]), .C(n43), .X(n45));
      sky130_fd_sc_hd__xnor2_1 c46 (.A(v[1]), .B(n41), .Y(n46));
      sky130_fd_sc_hd__maj3_1 c47 (.A(v[1]), .B(n41), .C(n45), .X(n47));
      sky130_fd_sc_hd__nand2_1 c48 (.A(n38), .B(n47), .Y(n48));
      sky130_fd_sc_hd__nand3_1 c49 (.A(v[3]), .B(n30), .C(n32), .Y(n49));
      sky130_fd_sc_hd__nand2_1 c50 (.A(n37), .B(n49), .Y(n50));
      sky130_fd_sc_hd__a21oi_1 c51 (.A1(n38), .A2(n47), .B1(n50), .Y(n51));
      sky130_fd_sc_hd__nand2b_1 c52 (.A_N(n33), .B(n49), .Y(n52));
      sky130_fd_sc_hd__nor2_1 c53 (.A(n33), .B(n51), .Y(n53));
      sky130_fd_sc_hd__nand2_1 c54 (.A(n22), .B(n24), .Y(n54));
      sky130_fd_sc_hd__xor2_1 c55 (.A(v[4]), .B(n27), .X(n55));
      sky130_fd_sc_hd__nand3_1 c56 (.A(n22), .B(n24), .C(n55), .Y(n56));
      sky130_fd_sc_hd__o31ai_1 c57 (.A1(n33), .A2(n51), .A3(n56), .B1(n29), .Y(n57));
      sky130_fd_sc_hd__nor2_1 c58 (.A(n8), .B(n15), .Y(n58));
      sky130_fd_sc_hd__nor2_1 c59 (.A(n18), .B(n29), .Y(n59));
      sky130_fd_sc_hd__o41ai_1 c60 (.A1(n18), .A2(n33), .A3(n51), .A4(n56), .B1(n10), .Y(n60));
      sky130_fd_sc_hd__nor3_1 c61 (.A(n58), .B(n59), .C(n60), .Y(n61));
      sky130_fd_sc_hd__a21oi_1 c62 (.A1(leak), .A2(n0), .B1(n2), .Y(n62));
      sky130_fd_sc_hd__nand2b_1 c63 (.A_N(n62), .B(v[8]), .Y(n63));
      sky130_fd_sc_hd__xnor2_1 c64 (.A(v[8]), .B(n62), .Y(n64));
      sky130_fd_sc_hd__o31ai_1 c65 (.A1(n58), .A2(n59), .A3(n60), .B1(n64), .Y(n65));
      sky130_fd_sc_hd__xor2_1 c66 (.A(v[11]), .B(n3), .X(n66));
      sky130_fd_sc_hd__and2_1 c67 (.A(v[10]), .B(n3), .X(n67));
      sky130_fd_sc_hd__nor2_1 c68 (.A(v[10]), .B(n3), .Y(n68));
      sky130_fd_sc_hd__nor2_1 c69 (.A(n67), .B(n68), .Y(n69));
      sky130_fd_sc_hd__inv_1 c70 (.A(n69), .Y(n70));
      sky130_fd_sc_hd__and2_1 c71 (.A(n66), .B(n69), .X(n71));
      sky130_fd_sc_hd__nor2_1 c72 (.A(v[9]), .B(n3), .Y(n72));
      sky130_fd_sc_hd__xor2_1 c73 (.A(v[9]), .B(n3), .X(n73));
      sky130_fd_sc_hd__nand2_1 c74 (.A(n71), .B(n73), .Y(n74));
      sky130_fd_sc_hd__o21ai_1 c75 (.A1(v[11]), .A2(v[10]), .B1(n3), .Y(n75));
      sky130_fd_sc_hd__a21boi_1 c76 (.A1(v[9]), .A2(n3), .B1_N(n63), .Y(n76));
      sky130_fd_sc_hd__nor2_1 c77 (.A(n72), .B(n76), .Y(n77));
      sky130_fd_sc_hd__nand2_1 c78 (.A(n71), .B(n77), .Y(n78));
      sky130_fd_sc_hd__o211ai_1 c79 (.A1(n65), .A2(n74), .B1(n75), .C1(n78), .Y(n79));
      sky130_fd_sc_hd__xor2_1 c80 (.A(n6), .B(n79), .X(n80));
      sky130_fd_sc_hd__xor2_1 c81 (.A(n61), .B(n64), .X(n81));
      sky130_fd_sc_hd__nand2_1 c82 (.A(n71), .B(n81), .Y(n82));
      sky130_fd_sc_hd__nand2_1 c83 (.A(n63), .B(n65), .Y(n83));
      sky130_fd_sc_hd__xor2_1 c84 (.A(n73), .B(n83), .X(n84));
      sky130_fd_sc_hd__a21o_1 c85 (.A1(n6), .A2(n79), .B1(n4), .X(n85));
      sky130_fd_sc_hd__nand2_1 c86 (.A(v[13]), .B(n2), .Y(n86));
      sky130_fd_sc_hd__a211o_1 c87 (.A1(n6), .A2(n79), .B1(n86), .C1(n4), .X(n87));
      sky130_fd_sc_hd__o311a_1 c88 (.A1(n80), .A2(n82), .A3(n84), .B1(n85), .C1(leak), .X(fire));
      sky130_fd_sc_hd__xnor2_1 c89 (.A(leak), .B(n44), .Y(n88));
      sky130_fd_sc_hd__nand2_1 c90 (.A(n87), .B(n88), .Y(n89));
      sky130_fd_sc_hd__nor2_1 c91 (.A(v[13]), .B(n3), .Y(n90));
      sky130_fd_sc_hd__nand2_1 c92 (.A(n85), .B(n90), .Y(n91));
      sky130_fd_sc_hd__a211oi_1 c93 (.A1(n89), .A2(n91), .B1(reset), .C1(fire), .Y(d[0]));
      sky130_fd_sc_hd__xnor2_1 c94 (.A(n45), .B(n46), .Y(n92));
      sky130_fd_sc_hd__nand2_1 c95 (.A(n87), .B(n92), .Y(n93));
      sky130_fd_sc_hd__a211oi_1 c96 (.A1(n91), .A2(n93), .B1(reset), .C1(fire), .Y(d[1]));
      sky130_fd_sc_hd__or2_1 c97 (.A(n38), .B(n47), .X(n94));
      sky130_fd_sc_hd__nand3_1 c98 (.A(n48), .B(n87), .C(n94), .Y(n95));
      sky130_fd_sc_hd__a211oi_1 c99 (.A1(n91), .A2(n95), .B1(reset), .C1(fire), .Y(d[2]));
      sky130_fd_sc_hd__nand2_1 c100 (.A(n37), .B(n48), .Y(n96));
      sky130_fd_sc_hd__xnor2_1 c101 (.A(n52), .B(n96), .Y(n97));
      sky130_fd_sc_hd__nand2_1 c102 (.A(n87), .B(n97), .Y(n98));
      sky130_fd_sc_hd__a211oi_1 c103 (.A1(n91), .A2(n98), .B1(reset), .C1(fire), .Y(d[3]));
      sky130_fd_sc_hd__nand2_1 c104 (.A(n53), .B(n55), .Y(n99));
      sky130_fd_sc_hd__xor2_1 c105 (.A(n53), .B(n55), .X(n100));
      sky130_fd_sc_hd__nand2_1 c106 (.A(n87), .B(n100), .Y(n101));
      sky130_fd_sc_hd__a211oi_1 c107 (.A1(n91), .A2(n101), .B1(reset), .C1(fire), .Y(d[4]));
      sky130_fd_sc_hd__nand2_1 c108 (.A(n28), .B(n99), .Y(n102));
      sky130_fd_sc_hd__xnor2_1 c109 (.A(n54), .B(n102), .Y(n103));
      sky130_fd_sc_hd__nand2_1 c110 (.A(n87), .B(n103), .Y(n104));
      sky130_fd_sc_hd__a211oi_1 c111 (.A1(n91), .A2(n104), .B1(reset), .C1(fire), .Y(d[5]));
      sky130_fd_sc_hd__nand2_1 c112 (.A(n16), .B(n57), .Y(n105));
      sky130_fd_sc_hd__xor2_1 c113 (.A(n16), .B(n57), .X(n106));
      sky130_fd_sc_hd__nand2_1 c114 (.A(n87), .B(n106), .Y(n107));
      sky130_fd_sc_hd__a211oi_1 c115 (.A1(n91), .A2(n107), .B1(reset), .C1(fire), .Y(d[6]));
      sky130_fd_sc_hd__nand2_1 c116 (.A(n15), .B(n105), .Y(n108));
      sky130_fd_sc_hd__xor2_1 c117 (.A(n11), .B(n108), .X(n109));
      sky130_fd_sc_hd__nand2_1 c118 (.A(n87), .B(n109), .Y(n110));
      sky130_fd_sc_hd__a211oi_1 c119 (.A1(n91), .A2(n110), .B1(reset), .C1(fire), .Y(d[7]));
      sky130_fd_sc_hd__nand2b_1 c120 (.A_N(n81), .B(n87), .Y(n111));
      sky130_fd_sc_hd__a211oi_1 c121 (.A1(n91), .A2(n111), .B1(reset), .C1(fire), .Y(d[8]));
      sky130_fd_sc_hd__nand2_1 c122 (.A(n84), .B(n87), .Y(n112));
      sky130_fd_sc_hd__a211oi_1 c123 (.A1(n91), .A2(n112), .B1(reset), .C1(fire), .Y(d[9]));
      sky130_fd_sc_hd__a21oi_1 c124 (.A1(n65), .A2(n76), .B1(n72), .Y(n113));
      sky130_fd_sc_hd__a211oi_1 c125 (.A1(n65), .A2(n76), .B1(n72), .C1(n70), .Y(n114));
      sky130_fd_sc_hd__xnor2_1 c126 (.A(n70), .B(n113), .Y(n115));
      sky130_fd_sc_hd__nand2_1 c127 (.A(n87), .B(n115), .Y(n116));
      sky130_fd_sc_hd__a211oi_1 c128 (.A1(n91), .A2(n116), .B1(reset), .C1(fire), .Y(d[10]));
      sky130_fd_sc_hd__o21ai_1 c129 (.A1(n67), .A2(n114), .B1(n66), .Y(n117));
      sky130_fd_sc_hd__o311ai_1 c130 (.A1(n66), .A2(n67), .A3(n114), .B1(n117), .C1(n87), .Y(n118));
      sky130_fd_sc_hd__a211oi_1 c131 (.A1(n91), .A2(n118), .B1(reset), .C1(fire), .Y(d[11]));
      sky130_fd_sc_hd__nand2_1 c132 (.A(n80), .B(n87), .Y(n119));
      sky130_fd_sc_hd__a211oi_1 c133 (.A1(n91), .A2(n119), .B1(reset), .C1(fire), .Y(d[12]));
      sky130_fd_sc_hd__a211oi_1 c134 (.A1(n85), .A2(n86), .B1(n90), .C1(reset), .Y(d[13]));
    end else if (V_BITS == 14 && TH_LOG == 8 && K1 == 5) begin : g_k5   // 128 cells
      wire n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15, n16, n17, n18, n19, n20, n21, n22,
           n23, n24, n25, n26, n27, n28, n29, n30, n31, n32, n33, n34, n35, n36, n37, n38, n39, n40, n41, n42, n43,
           n44, n45, n46, n47, n48, n49, n50, n51, n52, n53, n54, n55, n56, n57, n58, n59, n60, n61, n62, n63, n64,
           n65, n66, n67, n68, n69, n70, n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85,
           n86, n87, n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100, n101, n102, n103, n104, n105,
           n106, n107, n108, n109, n110, n111, n112;
      sky130_fd_sc_hd__mux2i_1 c0 (.A0(wr[7]), .A1(wb[7]), .S(bias_q), .Y(n0));
      sky130_fd_sc_hd__nor2_1 c1 (.A(leak), .B(n0), .Y(n1));
      sky130_fd_sc_hd__mux2i_1 c2 (.A0(n0), .A1(v[13]), .S(leak), .Y(n2));
      sky130_fd_sc_hd__nand2_1 c3 (.A(v[12]), .B(n2), .Y(n3));
      sky130_fd_sc_hd__nor2_1 c4 (.A(v[12]), .B(n2), .Y(n4));
      sky130_fd_sc_hd__xor2_1 c5 (.A(v[12]), .B(n2), .X(n5));
      sky130_fd_sc_hd__nor2b_1 c6 (.A(v[12]), .B_N(leak), .Y(n6));
      sky130_fd_sc_hd__nor3_1 c7 (.A(v[7]), .B(n1), .C(n6), .Y(n7));
      sky130_fd_sc_hd__o21ai_1 c8 (.A1(n1), .A2(n6), .B1(v[7]), .Y(n8));
      sky130_fd_sc_hd__nor2b_1 c9 (.A(n7), .B_N(n8), .Y(n9));
      sky130_fd_sc_hd__nand2_1 c10 (.A(leak), .B(v[11]), .Y(n10));
      sky130_fd_sc_hd__mux2_1 c11 (.A0(wr[6]), .A1(wb[6]), .S(bias_q), .X(n11));
      sky130_fd_sc_hd__o21ai_1 c12 (.A1(leak), .A2(n11), .B1(n10), .Y(n12));
      sky130_fd_sc_hd__nand2b_1 c13 (.A_N(n12), .B(v[6]), .Y(n13));
      sky130_fd_sc_hd__xnor2_1 c14 (.A(v[6]), .B(n12), .Y(n14));
      sky130_fd_sc_hd__nand2_1 c15 (.A(n9), .B(n14), .Y(n15));
      sky130_fd_sc_hd__nand2_1 c16 (.A(leak), .B(v[10]), .Y(n16));
      sky130_fd_sc_hd__nor2b_1 c17 (.A(bias_q), .B_N(wr[5]), .Y(n17));
      sky130_fd_sc_hd__a211o_1 c18 (.A1(bias_q), .A2(wb[5]), .B1(n17), .C1(leak), .X(n18));
      sky130_fd_sc_hd__nand3_1 c19 (.A(v[5]), .B(n16), .C(n18), .Y(n19));
      sky130_fd_sc_hd__a21oi_1 c20 (.A1(n16), .A2(n18), .B1(v[5]), .Y(n20));
      sky130_fd_sc_hd__inv_1 c21 (.A(n20), .Y(n21));
      sky130_fd_sc_hd__nor2b_1 c22 (.A(bias_q), .B_N(wr[4]), .Y(n22));
      sky130_fd_sc_hd__a211oi_1 c23 (.A1(bias_q), .A2(wb[4]), .B1(n22), .C1(leak), .Y(n23));
      sky130_fd_sc_hd__a21oi_1 c24 (.A1(leak), .A2(v[9]), .B1(n23), .Y(n24));
      sky130_fd_sc_hd__nand2_1 c25 (.A(v[4]), .B(n24), .Y(n25));
      sky130_fd_sc_hd__o21a_1 c26 (.A1(n20), .A2(n25), .B1(n19), .X(n26));
      sky130_fd_sc_hd__nand2_1 c27 (.A(leak), .B(v[8]), .Y(n27));
      sky130_fd_sc_hd__nor2b_1 c28 (.A(bias_q), .B_N(wr[3]), .Y(n28));
      sky130_fd_sc_hd__a211o_1 c29 (.A1(bias_q), .A2(wb[3]), .B1(n28), .C1(leak), .X(n29));
      sky130_fd_sc_hd__a21oi_1 c30 (.A1(n27), .A2(n29), .B1(v[3]), .Y(n30));
      sky130_fd_sc_hd__nand2_1 c31 (.A(leak), .B(v[7]), .Y(n31));
      sky130_fd_sc_hd__mux2_1 c32 (.A0(wr[2]), .A1(wb[2]), .S(bias_q), .X(n32));
      sky130_fd_sc_hd__o21ai_1 c33 (.A1(leak), .A2(n32), .B1(n31), .Y(n33));
      sky130_fd_sc_hd__nand2b_1 c34 (.A_N(n33), .B(v[2]), .Y(n34));
      sky130_fd_sc_hd__xnor2_1 c35 (.A(v[2]), .B(n33), .Y(n35));
      sky130_fd_sc_hd__nor2b_1 c36 (.A(bias_q), .B_N(wr[1]), .Y(n36));
      sky130_fd_sc_hd__a211oi_1 c37 (.A1(bias_q), .A2(wb[1]), .B1(n36), .C1(leak), .Y(n37));
      sky130_fd_sc_hd__a21oi_1 c38 (.A1(leak), .A2(v[6]), .B1(n37), .Y(n38));
      sky130_fd_sc_hd__mux2i_1 c39 (.A0(wr[0]), .A1(wb[0]), .S(bias_q), .Y(n39));
      sky130_fd_sc_hd__mux2i_1 c40 (.A0(n39), .A1(v[5]), .S(leak), .Y(n40));
      sky130_fd_sc_hd__xnor2_1 c41 (.A(v[0]), .B(n40), .Y(n41));
      sky130_fd_sc_hd__maj3_1 c42 (.A(leak), .B(v[0]), .C(n40), .X(n42));
      sky130_fd_sc_hd__xnor2_1 c43 (.A(v[1]), .B(n38), .Y(n43));
      sky130_fd_sc_hd__maj3_1 c44 (.A(v[1]), .B(n38), .C(n42), .X(n44));
      sky130_fd_sc_hd__nand2_1 c45 (.A(n35), .B(n44), .Y(n45));
      sky130_fd_sc_hd__nand3_1 c46 (.A(v[3]), .B(n27), .C(n29), .Y(n46));
      sky130_fd_sc_hd__nand2_1 c47 (.A(n34), .B(n46), .Y(n47));
      sky130_fd_sc_hd__a21oi_1 c48 (.A1(n35), .A2(n44), .B1(n47), .Y(n48));
      sky130_fd_sc_hd__nand2b_1 c49 (.A_N(n30), .B(n46), .Y(n49));
      sky130_fd_sc_hd__nor2_1 c50 (.A(n30), .B(n48), .Y(n50));
      sky130_fd_sc_hd__nand2_1 c51 (.A(n19), .B(n21), .Y(n51));
      sky130_fd_sc_hd__xor2_1 c52 (.A(v[4]), .B(n24), .X(n52));
      sky130_fd_sc_hd__nand3_1 c53 (.A(n19), .B(n21), .C(n52), .Y(n53));
      sky130_fd_sc_hd__o31ai_1 c54 (.A1(n30), .A2(n48), .A3(n53), .B1(n26), .Y(n54));
      sky130_fd_sc_hd__nor2_1 c55 (.A(n7), .B(n13), .Y(n55));
      sky130_fd_sc_hd__nor2_1 c56 (.A(n15), .B(n26), .Y(n56));
      sky130_fd_sc_hd__o41ai_1 c57 (.A1(n15), .A2(n30), .A3(n48), .A4(n53), .B1(n8), .Y(n57));
      sky130_fd_sc_hd__nor3_1 c58 (.A(n55), .B(n56), .C(n57), .Y(n58));
      sky130_fd_sc_hd__nand2_1 c59 (.A(v[8]), .B(n2), .Y(n59));
      sky130_fd_sc_hd__nor2_1 c60 (.A(v[8]), .B(n2), .Y(n60));
      sky130_fd_sc_hd__xor2_1 c61 (.A(v[8]), .B(n2), .X(n61));
      sky130_fd_sc_hd__xor2_1 c62 (.A(v[11]), .B(n2), .X(n62));
      sky130_fd_sc_hd__and2_1 c63 (.A(v[10]), .B(n2), .X(n63));
      sky130_fd_sc_hd__xnor2_1 c64 (.A(v[10]), .B(n2), .Y(n64));
      sky130_fd_sc_hd__inv_1 c65 (.A(n64), .Y(n65));
      sky130_fd_sc_hd__nand2_1 c66 (.A(n62), .B(n65), .Y(n66));
      sky130_fd_sc_hd__xor2_1 c67 (.A(v[9]), .B(n2), .X(n67));
      sky130_fd_sc_hd__and2_1 c68 (.A(n61), .B(n67), .X(n68));
      sky130_fd_sc_hd__o31ai_1 c69 (.A1(n55), .A2(n56), .A3(n57), .B1(n68), .Y(n69));
      sky130_fd_sc_hd__o21ai_1 c70 (.A1(v[9]), .A2(v[8]), .B1(n2), .Y(n70));
      sky130_fd_sc_hd__o21ai_1 c71 (.A1(v[11]), .A2(v[10]), .B1(n2), .Y(n71));
      sky130_fd_sc_hd__o211a_1 c72 (.A1(n66), .A2(n69), .B1(n70), .C1(n71), .X(n72));
      sky130_fd_sc_hd__xnor2_1 c73 (.A(n5), .B(n72), .Y(n73));
      sky130_fd_sc_hd__xor2_1 c74 (.A(n58), .B(n61), .X(n74));
      sky130_fd_sc_hd__nand3_1 c75 (.A(n62), .B(n65), .C(n74), .Y(n75));
      sky130_fd_sc_hd__o21ai_1 c76 (.A1(n58), .A2(n60), .B1(n59), .Y(n76));
      sky130_fd_sc_hd__xor2_1 c77 (.A(n67), .B(n76), .X(n77));
      sky130_fd_sc_hd__o21ai_1 c78 (.A1(n4), .A2(n72), .B1(n3), .Y(n78));
      sky130_fd_sc_hd__nand2_1 c79 (.A(v[13]), .B(n1), .Y(n79));
      sky130_fd_sc_hd__o2111ai_1 c80 (.A1(n4), .A2(n72), .B1(v[13]), .C1(n1), .D1(n3), .Y(n80));
      sky130_fd_sc_hd__o311a_1 c81 (.A1(n73), .A2(n75), .A3(n77), .B1(n78), .C1(leak), .X(fire));
      sky130_fd_sc_hd__xnor2_1 c82 (.A(leak), .B(n41), .Y(n81));
      sky130_fd_sc_hd__nand2_1 c83 (.A(n80), .B(n81), .Y(n82));
      sky130_fd_sc_hd__nor2_1 c84 (.A(v[13]), .B(n2), .Y(n83));
      sky130_fd_sc_hd__nand2_1 c85 (.A(n78), .B(n83), .Y(n84));
      sky130_fd_sc_hd__a211oi_1 c86 (.A1(n82), .A2(n84), .B1(reset), .C1(fire), .Y(d[0]));
      sky130_fd_sc_hd__xnor2_1 c87 (.A(n42), .B(n43), .Y(n85));
      sky130_fd_sc_hd__nand2_1 c88 (.A(n80), .B(n85), .Y(n86));
      sky130_fd_sc_hd__a211oi_1 c89 (.A1(n84), .A2(n86), .B1(reset), .C1(fire), .Y(d[1]));
      sky130_fd_sc_hd__or2_1 c90 (.A(n35), .B(n44), .X(n87));
      sky130_fd_sc_hd__nand3_1 c91 (.A(n45), .B(n80), .C(n87), .Y(n88));
      sky130_fd_sc_hd__a211oi_1 c92 (.A1(n84), .A2(n88), .B1(reset), .C1(fire), .Y(d[2]));
      sky130_fd_sc_hd__nand2_1 c93 (.A(n34), .B(n45), .Y(n89));
      sky130_fd_sc_hd__xnor2_1 c94 (.A(n49), .B(n89), .Y(n90));
      sky130_fd_sc_hd__nand2_1 c95 (.A(n80), .B(n90), .Y(n91));
      sky130_fd_sc_hd__a211oi_1 c96 (.A1(n84), .A2(n91), .B1(reset), .C1(fire), .Y(d[3]));
      sky130_fd_sc_hd__nand2_1 c97 (.A(n50), .B(n52), .Y(n92));
      sky130_fd_sc_hd__xor2_1 c98 (.A(n50), .B(n52), .X(n93));
      sky130_fd_sc_hd__nand2_1 c99 (.A(n80), .B(n93), .Y(n94));
      sky130_fd_sc_hd__a211oi_1 c100 (.A1(n84), .A2(n94), .B1(reset), .C1(fire), .Y(d[4]));
      sky130_fd_sc_hd__nand2_1 c101 (.A(n25), .B(n92), .Y(n95));
      sky130_fd_sc_hd__xnor2_1 c102 (.A(n51), .B(n95), .Y(n96));
      sky130_fd_sc_hd__nand2_1 c103 (.A(n80), .B(n96), .Y(n97));
      sky130_fd_sc_hd__a211oi_1 c104 (.A1(n84), .A2(n97), .B1(reset), .C1(fire), .Y(d[5]));
      sky130_fd_sc_hd__nand2_1 c105 (.A(n14), .B(n54), .Y(n98));
      sky130_fd_sc_hd__xor2_1 c106 (.A(n14), .B(n54), .X(n99));
      sky130_fd_sc_hd__nand2_1 c107 (.A(n80), .B(n99), .Y(n100));
      sky130_fd_sc_hd__a211oi_1 c108 (.A1(n84), .A2(n100), .B1(reset), .C1(fire), .Y(d[6]));
      sky130_fd_sc_hd__nand2_1 c109 (.A(n13), .B(n98), .Y(n101));
      sky130_fd_sc_hd__xor2_1 c110 (.A(n9), .B(n101), .X(n102));
      sky130_fd_sc_hd__nand2_1 c111 (.A(n80), .B(n102), .Y(n103));
      sky130_fd_sc_hd__a211oi_1 c112 (.A1(n84), .A2(n103), .B1(reset), .C1(fire), .Y(d[7]));
      sky130_fd_sc_hd__nand2b_1 c113 (.A_N(n74), .B(n80), .Y(n104));
      sky130_fd_sc_hd__a211oi_1 c114 (.A1(n84), .A2(n104), .B1(reset), .C1(fire), .Y(d[8]));
      sky130_fd_sc_hd__nand2_1 c115 (.A(n77), .B(n80), .Y(n105));
      sky130_fd_sc_hd__a211oi_1 c116 (.A1(n84), .A2(n105), .B1(reset), .C1(fire), .Y(d[9]));
      sky130_fd_sc_hd__a21oi_1 c117 (.A1(n69), .A2(n70), .B1(n64), .Y(n106));
      sky130_fd_sc_hd__and3_1 c118 (.A(n64), .B(n69), .C(n70), .X(n107));
      sky130_fd_sc_hd__nor2_1 c119 (.A(n106), .B(n107), .Y(n108));
      sky130_fd_sc_hd__nand2_1 c120 (.A(n80), .B(n108), .Y(n109));
      sky130_fd_sc_hd__a211oi_1 c121 (.A1(n84), .A2(n109), .B1(reset), .C1(fire), .Y(d[10]));
      sky130_fd_sc_hd__o21ai_1 c122 (.A1(n63), .A2(n106), .B1(n62), .Y(n110));
      sky130_fd_sc_hd__o311ai_1 c123 (.A1(n62), .A2(n63), .A3(n106), .B1(n110), .C1(n80), .Y(n111));
      sky130_fd_sc_hd__a211oi_1 c124 (.A1(n84), .A2(n111), .B1(reset), .C1(fire), .Y(d[11]));
      sky130_fd_sc_hd__nand2_1 c125 (.A(n73), .B(n80), .Y(n112));
      sky130_fd_sc_hd__a211oi_1 c126 (.A1(n84), .A2(n112), .B1(reset), .C1(fire), .Y(d[12]));
      sky130_fd_sc_hd__a211oi_1 c127 (.A1(n78), .A2(n79), .B1(n83), .C1(reset), .Y(d[13]));
    end else if (V_BITS == 14 && TH_LOG == 8 && K1 == 6) begin : g_k6   // 124 cells
      wire n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15, n16, n17, n18, n19, n20, n21, n22,
           n23, n24, n25, n26, n27, n28, n29, n30, n31, n32, n33, n34, n35, n36, n37, n38, n39, n40, n41, n42, n43,
           n44, n45, n46, n47, n48, n49, n50, n51, n52, n53, n54, n55, n56, n57, n58, n59, n60, n61, n62, n63, n64,
           n65, n66, n67, n68, n69, n70, n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85,
           n86, n87, n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100, n101, n102, n103, n104, n105,
           n106, n107, n108;
      sky130_fd_sc_hd__inv_1 c0 (.A(v[6]), .Y(n0));
      sky130_fd_sc_hd__mux2i_1 c1 (.A0(wr[7]), .A1(wb[7]), .S(bias_q), .Y(n1));
      sky130_fd_sc_hd__mux2i_1 c2 (.A0(n1), .A1(v[13]), .S(leak), .Y(n2));
      sky130_fd_sc_hd__and2_1 c3 (.A(v[12]), .B(n2), .X(n3));
      sky130_fd_sc_hd__nor2_1 c4 (.A(v[12]), .B(n2), .Y(n4));
      sky130_fd_sc_hd__nor2_1 c5 (.A(n3), .B(n4), .Y(n5));
      sky130_fd_sc_hd__nand2_1 c6 (.A(leak), .B(v[9]), .Y(n6));
      sky130_fd_sc_hd__nor2b_1 c7 (.A(bias_q), .B_N(wr[3]), .Y(n7));
      sky130_fd_sc_hd__a211o_1 c8 (.A1(bias_q), .A2(wb[3]), .B1(n7), .C1(leak), .X(n8));
      sky130_fd_sc_hd__a21oi_1 c9 (.A1(n6), .A2(n8), .B1(v[3]), .Y(n9));
      sky130_fd_sc_hd__nand2_1 c10 (.A(leak), .B(v[8]), .Y(n10));
      sky130_fd_sc_hd__mux2_1 c11 (.A0(wr[2]), .A1(wb[2]), .S(bias_q), .X(n11));
      sky130_fd_sc_hd__o21ai_1 c12 (.A1(leak), .A2(n11), .B1(n10), .Y(n12));
      sky130_fd_sc_hd__nand2b_1 c13 (.A_N(n12), .B(v[2]), .Y(n13));
      sky130_fd_sc_hd__xnor2_1 c14 (.A(v[2]), .B(n12), .Y(n14));
      sky130_fd_sc_hd__nor2b_1 c15 (.A(bias_q), .B_N(wr[1]), .Y(n15));
      sky130_fd_sc_hd__a211oi_1 c16 (.A1(bias_q), .A2(wb[1]), .B1(n15), .C1(leak), .Y(n16));
      sky130_fd_sc_hd__a21oi_1 c17 (.A1(leak), .A2(v[7]), .B1(n16), .Y(n17));
      sky130_fd_sc_hd__mux2i_1 c18 (.A0(wr[0]), .A1(wb[0]), .S(bias_q), .Y(n18));
      sky130_fd_sc_hd__mux2i_1 c19 (.A0(n18), .A1(v[6]), .S(leak), .Y(n19));
      sky130_fd_sc_hd__xnor2_1 c20 (.A(v[0]), .B(n19), .Y(n20));
      sky130_fd_sc_hd__maj3_1 c21 (.A(leak), .B(v[0]), .C(n19), .X(n21));
      sky130_fd_sc_hd__xnor2_1 c22 (.A(v[1]), .B(n17), .Y(n22));
      sky130_fd_sc_hd__maj3_1 c23 (.A(v[1]), .B(n17), .C(n21), .X(n23));
      sky130_fd_sc_hd__nand2_1 c24 (.A(n14), .B(n23), .Y(n24));
      sky130_fd_sc_hd__nand3_1 c25 (.A(v[3]), .B(n6), .C(n8), .Y(n25));
      sky130_fd_sc_hd__nand2_1 c26 (.A(n13), .B(n25), .Y(n26));
      sky130_fd_sc_hd__a21oi_1 c27 (.A1(n14), .A2(n23), .B1(n26), .Y(n27));
      sky130_fd_sc_hd__nand2b_1 c28 (.A_N(n9), .B(n25), .Y(n28));
      sky130_fd_sc_hd__nor2_1 c29 (.A(n9), .B(n27), .Y(n29));
      sky130_fd_sc_hd__nor2_1 c30 (.A(v[7]), .B(n2), .Y(n30));
      sky130_fd_sc_hd__xor2_1 c31 (.A(v[7]), .B(n2), .X(n31));
      sky130_fd_sc_hd__nand2_1 c32 (.A(leak), .B(v[12]), .Y(n32));
      sky130_fd_sc_hd__mux2_1 c33 (.A0(wr[6]), .A1(wb[6]), .S(bias_q), .X(n33));
      sky130_fd_sc_hd__o21ai_1 c34 (.A1(leak), .A2(n33), .B1(n32), .Y(n34));
      sky130_fd_sc_hd__xnor2_1 c35 (.A(v[6]), .B(n34), .Y(n35));
      sky130_fd_sc_hd__and2_1 c36 (.A(n31), .B(n35), .X(n36));
      sky130_fd_sc_hd__nand2_1 c37 (.A(leak), .B(v[11]), .Y(n37));
      sky130_fd_sc_hd__nor2b_1 c38 (.A(bias_q), .B_N(wr[5]), .Y(n38));
      sky130_fd_sc_hd__a211o_1 c39 (.A1(bias_q), .A2(wb[5]), .B1(n38), .C1(leak), .X(n39));
      sky130_fd_sc_hd__a21oi_1 c40 (.A1(n37), .A2(n39), .B1(v[5]), .Y(n40));
      sky130_fd_sc_hd__nand3_1 c41 (.A(v[5]), .B(n37), .C(n39), .Y(n41));
      sky130_fd_sc_hd__nor2b_1 c42 (.A(n40), .B_N(n41), .Y(n42));
      sky130_fd_sc_hd__mux2i_1 c43 (.A0(wr[4]), .A1(wb[4]), .S(bias_q), .Y(n43));
      sky130_fd_sc_hd__mux2i_1 c44 (.A0(n43), .A1(v[10]), .S(leak), .Y(n44));
      sky130_fd_sc_hd__nand2_1 c45 (.A(v[4]), .B(n44), .Y(n45));
      sky130_fd_sc_hd__xor2_1 c46 (.A(v[4]), .B(n44), .X(n46));
      sky130_fd_sc_hd__nand3_1 c47 (.A(n36), .B(n42), .C(n46), .Y(n47));
      sky130_fd_sc_hd__o21ai_1 c48 (.A1(n40), .A2(n45), .B1(n41), .Y(n48));
      sky130_fd_sc_hd__nor3_1 c49 (.A(n0), .B(n30), .C(n34), .Y(n49));
      sky130_fd_sc_hd__a221oi_1 c50 (.A1(v[7]), .A2(n2), .B1(n36), .B2(n48), .C1(n49), .Y(n50));
      sky130_fd_sc_hd__o31a_1 c51 (.A1(n9), .A2(n27), .A3(n47), .B1(n50), .X(n51));
      sky130_fd_sc_hd__nand2_1 c52 (.A(v[8]), .B(n2), .Y(n52));
      sky130_fd_sc_hd__xor2_1 c53 (.A(v[8]), .B(n2), .X(n53));
      sky130_fd_sc_hd__inv_1 c54 (.A(n53), .Y(n54));
      sky130_fd_sc_hd__xnor2_1 c55 (.A(v[9]), .B(n2), .Y(n55));
      sky130_fd_sc_hd__xor2_1 c56 (.A(v[11]), .B(n2), .X(n56));
      sky130_fd_sc_hd__and2_1 c57 (.A(v[10]), .B(n2), .X(n57));
      sky130_fd_sc_hd__nor2_1 c58 (.A(v[10]), .B(n2), .Y(n58));
      sky130_fd_sc_hd__nor2_1 c59 (.A(n57), .B(n58), .Y(n59));
      sky130_fd_sc_hd__nand2_1 c60 (.A(n56), .B(n59), .Y(n60));
      sky130_fd_sc_hd__or4_1 c61 (.A(n51), .B(n54), .C(n55), .D(n60), .X(n61));
      sky130_fd_sc_hd__o21ai_1 c62 (.A1(v[9]), .A2(v[8]), .B1(n2), .Y(n62));
      sky130_fd_sc_hd__o41ai_1 c63 (.A1(v[11]), .A2(v[10]), .A3(v[9]), .A4(v[8]), .B1(n2), .Y(n63));
      sky130_fd_sc_hd__a21boi_1 c64 (.A1(n61), .A2(n63), .B1_N(n5), .Y(n64));
      sky130_fd_sc_hd__nor2_1 c65 (.A(v[13]), .B(n2), .Y(n65));
      sky130_fd_sc_hd__nor3b_1 c66 (.A(leak), .B(n1), .C_N(v[13]), .Y(n66));
      sky130_fd_sc_hd__nor2_1 c67 (.A(n65), .B(n66), .Y(n67));
      sky130_fd_sc_hd__o21a_1 c68 (.A1(n3), .A2(n64), .B1(n67), .X(n68));
      sky130_fd_sc_hd__and3b_1 c69 (.A_N(n5), .B(n61), .C(n63), .X(n69));
      sky130_fd_sc_hd__nor2_1 c70 (.A(n64), .B(n69), .Y(n70));
      sky130_fd_sc_hd__o21ai_1 c71 (.A1(n51), .A2(n54), .B1(n52), .Y(n71));
      sky130_fd_sc_hd__xor2_1 c72 (.A(n55), .B(n71), .X(n72));
      sky130_fd_sc_hd__xnor2_1 c73 (.A(n51), .B(n54), .Y(n73));
      sky130_fd_sc_hd__nor2b_1 c74 (.A(n60), .B_N(n73), .Y(n74));
      sky130_fd_sc_hd__o211ai_1 c75 (.A1(n64), .A2(n69), .B1(n72), .C1(n74), .Y(n75));
      sky130_fd_sc_hd__and3_1 c76 (.A(leak), .B(n68), .C(n75), .X(fire));
      sky130_fd_sc_hd__a31o_1 c77 (.A1(leak), .A2(n68), .A3(n75), .B1(reset), .X(n76));
      sky130_fd_sc_hd__or3b_1 c78 (.A(n3), .B(n64), .C_N(n66), .X(n77));
      sky130_fd_sc_hd__xnor2_1 c79 (.A(leak), .B(n20), .Y(n78));
      sky130_fd_sc_hd__nand2_1 c80 (.A(n77), .B(n78), .Y(n79));
      sky130_fd_sc_hd__o21ai_1 c81 (.A1(n3), .A2(n64), .B1(n65), .Y(n80));
      sky130_fd_sc_hd__a21oi_1 c82 (.A1(n79), .A2(n80), .B1(n76), .Y(d[0]));
      sky130_fd_sc_hd__xnor2_1 c83 (.A(n21), .B(n22), .Y(n81));
      sky130_fd_sc_hd__nand2_1 c84 (.A(n77), .B(n81), .Y(n82));
      sky130_fd_sc_hd__a21oi_1 c85 (.A1(n80), .A2(n82), .B1(n76), .Y(d[1]));
      sky130_fd_sc_hd__or2_1 c86 (.A(n14), .B(n23), .X(n83));
      sky130_fd_sc_hd__nand3_1 c87 (.A(n24), .B(n77), .C(n83), .Y(n84));
      sky130_fd_sc_hd__a21oi_1 c88 (.A1(n80), .A2(n84), .B1(n76), .Y(d[2]));
      sky130_fd_sc_hd__nand2_1 c89 (.A(n13), .B(n24), .Y(n85));
      sky130_fd_sc_hd__xnor2_1 c90 (.A(n28), .B(n85), .Y(n86));
      sky130_fd_sc_hd__nand2_1 c91 (.A(n77), .B(n86), .Y(n87));
      sky130_fd_sc_hd__a21oi_1 c92 (.A1(n80), .A2(n87), .B1(n76), .Y(d[3]));
      sky130_fd_sc_hd__xor2_1 c93 (.A(n29), .B(n46), .X(n88));
      sky130_fd_sc_hd__nand2_1 c94 (.A(n77), .B(n88), .Y(n89));
      sky130_fd_sc_hd__a21oi_1 c95 (.A1(n80), .A2(n89), .B1(n76), .Y(d[4]));
      sky130_fd_sc_hd__a21boi_1 c96 (.A1(n29), .A2(n46), .B1_N(n45), .Y(n90));
      sky130_fd_sc_hd__xnor2_1 c97 (.A(n42), .B(n90), .Y(n91));
      sky130_fd_sc_hd__nand2_1 c98 (.A(n77), .B(n91), .Y(n92));
      sky130_fd_sc_hd__a21oi_1 c99 (.A1(n80), .A2(n92), .B1(n76), .Y(d[5]));
      sky130_fd_sc_hd__a31oi_1 c100 (.A1(n29), .A2(n42), .A3(n46), .B1(n48), .Y(n93));
      sky130_fd_sc_hd__xnor2_1 c101 (.A(n35), .B(n93), .Y(n94));
      sky130_fd_sc_hd__nand2_1 c102 (.A(n77), .B(n94), .Y(n95));
      sky130_fd_sc_hd__a21oi_1 c103 (.A1(n80), .A2(n95), .B1(n76), .Y(d[6]));
      sky130_fd_sc_hd__maj3_1 c104 (.A(n0), .B(n34), .C(n93), .X(n96));
      sky130_fd_sc_hd__xnor2_1 c105 (.A(n31), .B(n96), .Y(n97));
      sky130_fd_sc_hd__nand2_1 c106 (.A(n77), .B(n97), .Y(n98));
      sky130_fd_sc_hd__a21oi_1 c107 (.A1(n80), .A2(n98), .B1(n76), .Y(d[7]));
      sky130_fd_sc_hd__nand2b_1 c108 (.A_N(n73), .B(n77), .Y(n99));
      sky130_fd_sc_hd__a21oi_1 c109 (.A1(n80), .A2(n99), .B1(n76), .Y(d[8]));
      sky130_fd_sc_hd__nand2b_1 c110 (.A_N(n72), .B(n77), .Y(n100));
      sky130_fd_sc_hd__a21oi_1 c111 (.A1(n80), .A2(n100), .B1(n76), .Y(d[9]));
      sky130_fd_sc_hd__or3_1 c112 (.A(n51), .B(n54), .C(n55), .X(n101));
      sky130_fd_sc_hd__nand2_1 c113 (.A(n62), .B(n101), .Y(n102));
      sky130_fd_sc_hd__a21boi_1 c114 (.A1(n62), .A2(n101), .B1_N(n59), .Y(n103));
      sky130_fd_sc_hd__xor2_1 c115 (.A(n59), .B(n102), .X(n104));
      sky130_fd_sc_hd__nand2_1 c116 (.A(n77), .B(n104), .Y(n105));
      sky130_fd_sc_hd__a21oi_1 c117 (.A1(n80), .A2(n105), .B1(n76), .Y(d[10]));
      sky130_fd_sc_hd__o21ai_1 c118 (.A1(n57), .A2(n103), .B1(n56), .Y(n106));
      sky130_fd_sc_hd__o311ai_1 c119 (.A1(n56), .A2(n57), .A3(n103), .B1(n106), .C1(n77), .Y(n107));
      sky130_fd_sc_hd__a21oi_1 c120 (.A1(n80), .A2(n107), .B1(n76), .Y(d[11]));
      sky130_fd_sc_hd__a21boi_1 c121 (.A1(n70), .A2(n77), .B1_N(n80), .Y(n108));
      sky130_fd_sc_hd__nor2_1 c122 (.A(n76), .B(n108), .Y(d[12]));
      sky130_fd_sc_hd__nor3_1 c123 (.A(reset), .B(n65), .C(n68), .Y(d[13]));
    end else begin : g_rtl
`else
    if (1) begin : g_rtl
`endif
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
    end
  endgenerate
endmodule
