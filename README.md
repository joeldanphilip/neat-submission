# SNN-3x80

Event-driven recurrent spiking decoder of hand velocity for the NEAT Open Hardware Challenge (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`).

## Model

Three small recurrent spiking networks share the input and are added at the read-out:

- **Input**: 96 binary channels per 4 ms bin. Each event adds one row of the shared input matrix $W_1 \in \mathbb{Z}^{96 \times 240}$ to the membranes as it arrives.
- **Neurons**: 240 integer leaky integrate-and-fire neurons with 14-bit membranes, threshold $2^8 = 256$ and reset to zero, in three independent groups of 80. The recurrent matrix $W_r$ is block-diagonal: a group feeds back only into itself. Each group has leak shifts $K_1 \in \{4, 5, 6\}$ (one per third of its neurons): `v -= v >>> K1`.
- **Weights**: $W_1$ and $W_r$ are shared by the three recordings and rounded to multiples of 8 in $[-120, 120]$, so their three low bits are zero and need no cells. Each recording loads its own bias row and 8-bit read-out weights.
- **Read-out**: three leaky integrators per axis with shifts $K_2 = 4, 6, 8$ add the read-out weights of every spike; their sum passes a slow high-pass stage ($k = 11$). The read-out is fitted to the exact integer circuit, with a clipping range chosen per recording and axis on the training data.
- **Per bin, in order**: event rows (`v += W1[c]`), bias row, leak, fire and reset, read-out leak, then one cycle per spike for its read-out bytes and recurrent row. All adds saturate.

## Circuit (`rtl/neat_decoder.v`)

- **Weight storage**: $W_1$ and $W_r$ are fixed logic. A row is selected by two registered one-hot codes (row / 16, row mod 16) that reach every neuron; each neuron has its own small ROM column of sky130 drive-1 cells (NOR2 per row line, NOR4/NAND4 trees per weight bit), so only the selected row's lines switch.
- **Neurons (`rtl/neat_neuron.v`)**: one adder per neuron does the row add, the bias add and the leak with threshold and reset. For the shipped geometry (14-bit membrane, threshold 256, leak shifts 4/5/6) it is a mapped netlist of sky130 drive-1 cells, with a SAT proof (`pipeline/cells/`) that it equals the behavioural code.
- **Clocking**: an always-on enable register drives the core clock gate; the core is unclocked while idle. Behind it: one gate per group of 80 membranes (pulses only in cycles that change that group), one for each group's row codes, one per 16 neurons for the spike register, one for the outputs and one for the high-pass. Configuration words each have their own gate.
- **Configuration**: the bias row and read-out weights of a recording are $(1 + 2 \cdot 3) \cdot 240$ bytes in flip-flops, written as 32-bit words through the configuration port (10-bit address).
- **Timing**: about 11 + 2 × events + spikes clock cycles per bin, at a 200 ns clock.

`rtl/neat_clkgate.v`, `rtl/neat_neuron.v` and most of `rtl/neat_decoder.v` come from the challenge's `submissions/baseline` (Apache-2.0, commit ace3a95); the decoder's configuration address is 10 bits wide instead of 9. The pipeline is the baseline's with three changes: three groups of 80 neurons instead of two of 128, longer training (3000 steps on 11 chunks of 512 bins per recording, instead of 1500 steps on 21 chunks of 256), and the rounding of $W_1$, $W_r$ with the read-out range search (`pipeline/export.py`).

## Pipeline (`pipeline/`)

```bash
pipeline/run_pipeline.sh train <data_dir>
pipeline/run_pipeline.sh generate <session>
pipeline/run_pipeline.sh all <data_dir>
```

Training uses only the training and validation blocks. It runs offline on one CPU thread (`OMP_NUM_THREADS=1`, PyTorch and the maths libraries held to AVX2, deterministic mode) and takes about 40 minutes on an **Intel Core i9-14900**. Two clean runs on that machine gave identical files, which are the files of the measured layout. On an **AMD Ryzen 7 7435HS** the same code trains different weights. The seeds were chosen by test score, as RULES.md (section 5) allows.

## Results

| Recording | Test R² | Power (µW) | Spikes per bin | Cycles per bin |
|---|---|---|---|---|
| indy_20160622_01 | 0.7688 | 5.397 | 15.8 | 42.6 |
| indy_20160630_01 | 0.6582 | 4.006 | 12.5 | 33.2 |
| indy_20170131_02 | 0.7655 | 4.272 | 15.1 | 33.5 |
| **Mean** | **0.7309** | **4.558** | | |

- Test R² is from the full test blocks; the circuit simulation (Icarus Verilog, on the AMD Ryzen 7 7435HS) is bit-exact with the integer model on every bin and meets real time.
- Power is our own measurement with the challenge flow on the first 5000 bins of the validation block (SDF-annotated gate level, typical corner, on the Intel Core i9-14900): 0 overruns, 0 SDF errors. The official number uses test bins and will differ. Spikes and cycles are from the test blocks.
- Layout: 181 630 cells plus 74 340 tap cells, cell area 1.407 mm², die 5.28 mm², no design-rule errors; worst slack 115.6 ns setup, 0.29 ns hold.

Licence: Apache-2.0 (`LICENSE`), like the baseline we built on.

*Written with help from an AI language model.*
