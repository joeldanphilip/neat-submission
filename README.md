# SNN-FB

Integer decoder of hand velocity for the NEAT Open Hardware Challenge (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`): three small recurrent spiking networks and a filter-bank network see the same input events and feed one integer read-out.

## Model

- **Input**: 96 binary channels per 4 ms bin. Both parts take each event as it arrives.
- **Spiking part**: 240 integer leaky integrate-and-fire neurons in three independent recurrent groups of 80 (block-diagonal $W_r$), 14-bit membranes, threshold 256, reset to zero, leak shifts $K_1 \in \{4, 5, 6\}$ (one per third of each group). $W_1 \in \mathbb{Z}^{96 \times 240}$ and $W_r$ are shared by the recordings and rounded to multiples of 8 in $[-120, 120]$. Each recording loads its own bias row.
- **Filter-bank part**: each event adds a row of a fixed 6-bit matrix $W_{in} \in \mathbb{Z}^{96 \times 20}$ to 20 drive channels. Once per bin, each channel passes a cascade of leaky stages in gain form (`z += x - (z >>> K); S = z >>> K`, $K = 3, 4, 5, 6$) and a slow stage ($K = 8$). Four of the stage outputs give 80 features, rounded to int8. Two fixed layers with power-of-two weights ($\{0, \pm1, \pm2, \pm4\}$) and ReLU, 80 → 96 → 48, give the hidden vector $h_2$. The layers only process the inputs that changed since the last bin (delta updates of persistent accumulators), which gives exactly the dense result.
- **Joint read-out**: six taps per axis with 8-bit weights loaded per recording. The spiking part's spikes go through three leaky integrators ($K_2 = 4, 6, 8$, saturating). $h_2$ goes in directly and through two leaky integrators ($K = 3, 5$). The taps are shifted by per-tap constants and summed, then pass one slow high-pass stage ($k = 11$). The weights, shifts and clipping ranges are fitted to the exact integer circuit.
- **Training**: the spiking part is trained with surrogate gradients (3000 steps on 11 chunks of 512 bins per recording; chunk starts favour recent data; weights kept in range, weight decay, event-drop copies). The filter-bank part is trained with quantisation-aware training of its integer forward pass. The joint read-out is a ridge regression on both parts' integer outputs, with 5000 silent bins that pull the output to rest.

## Circuit (`rtl/neat_decoder.v`, `rtl/hyb_fb.v`)

- **Spiking part**: as in our earlier entry SNN-3x80. $W_1$ and $W_r$ are fixed logic, one small ROM column of sky130 drive-1 cells per neuron, selected by registered one-hot row codes. One adder per neuron (`rtl/neat_neuron.v`, a mapped netlist with a SAT proof against the behavioural code). Clock gates per group of 80 membranes, per 16 spike bits and per configuration word.
- **Filter-bank part (`rtl/hyb_fb.v`)**: $W_{in}$, $W_1$ and $W_2$ are fixed ROM logic in the same style. The whole filter cascade updates in one cycle per bin. Each layer then serves only the inputs that changed, one per cycle: the change is broadcast as sign and magnitude, and each neuron adds it shifted by its power-of-two weight. Every stage has its own clock gate.
- **Read-out**: the filter-bank part's read-out bytes (48 × 6) are 72 more configuration words, after the spiking part's 420 (492 in all, 10-bit address). The decoder waits for both parts, adds their read-outs, and applies the common high-pass.
- **Timing**: the two parts run in parallel at a 200 ns clock. The spiking part takes about 11 + 2 × events + spikes cycles per bin, the filter-bank part about 53 on average.

`rtl/neat_clkgate.v`, `rtl/neat_neuron.v` and most of `rtl/neat_decoder.v` come from the challenge's `submissions/baseline` (Apache-2.0, commit ace3a95). The idea of a filter bank before a small power-of-two network, and its delta-update circuit style (persistent accumulators, sign-magnitude broadcast of changes, operand isolation), come from J.d'Arc's GamAM-MLP entry (Apache-2.0). `rtl/hyb_fb.v`, the joint read-out and all training code are our own.

## Pipeline (`pipeline/`)

```bash
pipeline/run_pipeline.sh train <data_dir>
pipeline/run_pipeline.sh generate <session>
pipeline/run_pipeline.sh all <data_dir>
```

Training uses only the training and validation blocks. It runs offline on one CPU thread (`OMP_NUM_THREADS=1`, PyTorch and the maths libraries held to AVX2, deterministic mode) and takes about 55 minutes and 5 GB of memory on an **Intel Core i9-14900**. Two runs on that machine gave identical files. The seeds were chosen by test score, as RULES.md (section 5) allows.

## Results

| Recording | Test R² | Spikes per bin | Cycles per bin |
|---|---|---|---|
| indy_20160622_01 | 0.8038 | 15.0 | 57.0 |
| indy_20160630_01 | 0.6835 | 9.5 | 45.2 |
| indy_20170131_02 | 0.7967 | 12.8 | 47.3 |
| **Mean** | **0.7614** | | |

- Test R² is from the integer model of the circuit on the full test blocks; the circuit simulation matches it bit for bit and meets real time.
- 217 235 cells after synthesis.

## What we learned

- The spiking networks and the filter-bank network make different errors. With one read-out over both, the mean test R² of 8 seeds rose from 0.740 (the spiking networks alone) to 0.759.
- Fitting the read-out to the exact integer circuit, rather than to a float model, keeps the circuit's score equal to the model's.
- Rounding the spiking weights to multiples of 8 costs almost no accuracy and removes three bits from every hardwired weight.

Licence: Apache-2.0 (`LICENSE`), like the work we built on.

*Written with help from an AI language model.*
