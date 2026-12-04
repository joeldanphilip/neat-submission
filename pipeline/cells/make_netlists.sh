#!/usr/bin/env bash
# Map the neuron datapath (neuron.v) onto the drive-1 logic cells of sky130_fd_sc_hd, once per leak shift K1 = 4, 5
# and 6, with LibreLane's Yosys and the ABC script of LibreLane's default synthesis strategy, and write the module
# rtl/neat_neuron.v from the netlists (make_rtl.py). AREA_0.abc is that script as LibreLane 3.0.16 writes it into the
# synthesis step of a run of the challenge's flow (strategy AREA 0), copied verbatim; drive1_lib.py writes the
# library of the drive-1 cells.
# Usage (from the challenge repository, after `source env/env.sh`):
#   <submission>/pipeline/cells/make_netlists.sh <work dir>
# Result: <work dir>/mapped_k<K1>.v, <work dir>/stat_k<K1>.txt and <work dir>/neat_neuron.v, which the script compares
# with rtl/neat_neuron.v (the mapping is deterministic).
set -euo pipefail
C="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"; W="$(cd "$1" && pwd)"
LIB="$PDK_ROOT/$PDK/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
"${NEAT_PYTHON:-python3}" "$C/drive1_lib.py" "$LIB" "$W/drive1.lib" > "$W/drive1_cells.txt"
# the outputs drive a flip-flop input and a short wire
printf 'set_driving_cell sky130_fd_sc_hd__inv_1\nset_load 5.0\n' > "$W/drive1.sdc"
for K in 4 5 6; do
  cat > "$W/map_k$K.ys" <<YS
read_verilog -sv $C/neuron.v
chparam -set K1 $K neat_nrn
hierarchy -top neat_nrn
synth -flatten -top neat_nrn
abc -script $C/AREA_0.abc -D 200000 -constr $W/drive1.sdc -liberty $W/drive1.lib
opt_clean -purge
tee -o $W/stat_k$K.txt stat -liberty $W/drive1.lib
write_verilog -noattr -noexpr -nohex -nodec $W/mapped_k$K.v
YS
  nix --extra-experimental-features "nix-command flakes" develop --accept-flake-config "$LIBRELANE_ROOT" -c \
    yosys -q -l "$W/map_k$K.log" "$W/map_k$K.ys" > /dev/null 2>&1 || { tail -n 5 "$W/map_k$K.log"; exit 1; }
  echo "K1=$K: $(grep -E 'cells$' "$W/stat_k$K.txt" | head -1 | awk '{print $1}') cells"
done
"${NEAT_PYTHON:-python3}" "$C/make_rtl.py" "$W/neat_neuron.v" "$W/mapped_k4.v" "$W/mapped_k5.v" "$W/mapped_k6.v"
if cmp -s "$W/neat_neuron.v" "$C/../../rtl/neat_neuron.v"; then
  echo "rtl/neat_neuron.v: identical"
else
  echo "rtl/neat_neuron.v: differs from $W/neat_neuron.v"; exit 1
fi
