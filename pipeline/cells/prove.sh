#!/usr/bin/env bash
# SAT proof with LibreLane's Yosys: both branches of rtl/neat_neuron.v, the drive-1 netlist under NEAT_SYNTH and the
# code that simulation reads, compute the same function as the reference datapath neuron.v for every input (v, wr, wb,
# bias_q, leak, reset), for the leak shifts 4, 5 and 6.
# Usage (from the challenge repository, after `source env/env.sh`): <submission>/pipeline/cells/prove.sh <work dir>
set -euo pipefail
C="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"; W="$(cd "$1" && pwd)"
LIB="$PDK_ROOT/$PDK/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
[[ -s "$W/drive1.lib" ]] || "${NEAT_PYTHON:-python3}" "$C/drive1_lib.py" "$LIB" "$W/drive1.lib" > /dev/null
for K in 4 5 6; do
  for DEF in -DNEAT_SYNTH ""; do
    cat > "$W/prove_k$K$DEF.ys" <<YS
read_liberty $W/drive1.lib
read_verilog -sv $C/neuron.v
chparam -set K1 $K neat_nrn
rename neat_nrn reference
read_verilog -sv $DEF $C/../../rtl/neat_neuron.v
chparam -set K1 $K neat_nrn
rename neat_nrn design
proc
flatten
opt_clean
miter -equiv -flatten -make_assert reference design miter
hierarchy -top miter
sat -verify -prove-asserts miter
YS
    if nix --extra-experimental-features "nix-command flakes" develop --accept-flake-config "$LIBRELANE_ROOT" -c \
         yosys -q -l "$W/prove_k$K$DEF.log" "$W/prove_k$K$DEF.ys" > /dev/null 2>&1; then
      echo "K1=$K ${DEF:-(simulation)}: equivalent"
    else
      echo "K1=$K ${DEF:-(simulation)}: NOT EQUIVALENT (see $W/prove_k$K$DEF.log)"; exit 1
    fi
  done
done
