# The fast residual

Status 1 January 2027. Local measurements on two cores, two replicas per configuration, so figures of merit carry about a factor of 2. Round 31 (`campaign/hpc/round31_slurm.sh`) measures single pins against analog with 96 replicas on four problems, round 32 (`round32_slurm.sh`) lattices of different pins.

## Method

The iteration is the one of the production code: a frozen emission $Q = Q_s + Q_f$, the injected residual $r_s = a_s K_s T Q_s + a_f K_s T Q_f - b_s Q_s$, and a signed bank that flies one collision per generation with exact cancellation, balancing and comb. Four parts are new.

1. **The field** is a converged solution on 15 000 energy bins (`snapfield/march.py`). Targets are at rest, so one pass from high to low energy solves the pin. The emission is stored with its first and second angular moments and goes as $1/E$ inside a bin. Thin rings at the fuel surface hold the flux that falls within microns at resonances.
2. **The residual** is evaluated in full at every sampled state (`fastres.c`), by 24 backward continuous-energy lines against a flat-source control whose mean takes 768 directions. Directions are aligned with the outgoing one, which stratifies the incident energy. A line ends after four optical depths with the stored flux, and one in twenty continues, so the estimate is unbiased. Cost: 0.13 ms per state. The states come from an adaptive partition of energy, position and direction (`proposal.py`).
3. **The constants** (`constants.py`) are every integral that is linear in the field: regional first-flight rates, births, losses and the net of the residual per band. Backward lines that start in the fuel give the flux, partial cross sections are integrated exactly against a flux linear in each bin, and the moderator follows from conservation.
4. **Rebalancing.** With the integrals resolved by source band, one linear solve gives the factors $x_{m,b}$ of the scattering emission for which the net residual vanishes in every band $b'$ and material $m'$:
$$\sum_{m,b} x_{m,b}\, T_{m m', b b'} + T^f_{m' b'} = \sum_b x_{m',b}\, S_{m', b b'} .$$
   The iteration then has no start-up transient.

The estimator is $R = \big[\sum_n (a_{s,n} L_s + a_{f,n} L_f + B_n)\big] / \sum_n f_n$, with $L$ the constants, $B$ the bank's path tally and $f$ the production. There are no long rays, lanes, difference term or cone.

Nothing but cross sections enters: `geometry.py` writes the region keys and volumes of any pin of `problems.py`.

### Lattices

`RMC_LATTICE=file.json` replaces the pin by a reflective box of pins with any fuel in each:

```
{"pins": [[0, 1, 0], [1, -1, 1], [0, 1, 0]], "fuels": ["fresh", "node.json", 4.5]}      rows from the lowest y up, -1 a pin without fuel
```

There is one march for the whole lattice and nothing per type of pin. The steps and the files are the same.

- **Geometry.** The box is the quarter $x, y > 0$ of a periodic cell twice as large, which is its own mirror image in both axes. Every other region takes its emission and flux from its image in the quarter through a symmetry (`snap_field.Lattice`), as the octants of the single pin already did, so that no sweep or line needs reflections. A lattice that is symmetric about its diagonal needs half the regions.
- **Balance per pin.** The classes of the rebalancing and of the injection's law are the fuel and the moderator of every pin. The moderator's flux in pin $p$ follows from the conservation of its cell,
$$\Sigma_{t,0}\,\phi_{0,p} V_{0,p} = q_p - \Sigma_{t,f}\,\phi_{f,p} V_{f,p} - \sum_{p'} A\,J_{p\to p'} ,$$
  with the net currents $J$ from pairs of lines through the interfaces whose directions are mirror images of each other. Their noise is that of the difference between two neighbouring pins, and every interface enters two pins with opposite signs, so the whole stays conserved.
- **Residual.** Lines see the true lattice. The control is the lattice of pins with one flat emission per material.
- **Flights.** The tracer, the cancellation's paths, the responses and the children's expectations take any number of materials and pins (`fast_lattice_setup`, `set_child_regions`).
- **Checks.** `test_lattice.py`: the tracer against OpenMC's geometry, and the kernel on a lattice of identical pins against the single pin, state by state.

## Use

```
export RMC_PITCH=3.0 RMC_MESH_N=28                 # also RMC_MODERATOR, RMC_FUEL_COMP, RMC_RESPONSES, RMC_XS
bash campaign/hpc/fast_field.sh DIR                # geometry, march, tables, constants, proposal; about 400 process-seconds
bash campaign/hpc/fast_reps.sh DIR OUT base 1 12 12 --inactive 3 --active 100
python3 fastres/pool.py 'OUT/fr_base_s*.npz' --analog 'AN/an_*.json' --precompute 400
```

Every run ends with a gate that compares the sampled residual with its law per band and material (chi-squared per cell near 1). Balancing would hide a difference, so look at it after any change of the kernel or the constants. A single run resolves the net to about 2e-4 only, which would have missed the bias of 0.02% that the former law had in round 29. `pool.py` therefore pools the gate over all replicas (about 2e-5 for 96 replicas of 100 generations). Runs with `--balance comb,child` do without the law, at a larger variance, and are the direct check.

## Results

Round 31: 96 replicas of 3 + 100 generations against 240 analog replicas, 12 per node. Variance times time of analog over the same here, without the preparation:

| problem | pin totals, all responses | median region, all responses | U-238 capture, pin / region | s per generation | k here | k analog |
|---|---|---|---|---|---|---|
| graphite, fresh | 46 to 246 | 41 to 193 | 123 / 41 | 5.8 | 1.126626(5) | 1.126578(46) |
| graphite, burned | 65 to 344 | 45 to 241 | 141 / 52 | 6.4 | 0.916843(4) | 0.916793(44) |
| water, fresh | 19 to 68 | 18 to 44 | 64 / 22 | 8.3 | 1.319434(5) | 1.319494(45) |
| water, burned | 15 to 78 | 15 to 56 | 52 / 22 | 9.5 | 1.172705(4) | 1.172706(41) |

Every rate agrees with analog (relative errors 4e-6 to 1e-4). A whole statepoint, with the preparation (1300 to 1800 process-seconds on 16 threads, about 400 on two) and three inactive generations, for the slowest response:

| gain over analog | graphite, fresh | graphite, burned | water, fresh | water, burned |
|---|---|---|---|---|
| pin total to 0.01% | 23 | 71 | 10 | 33 |
| pin total to 0.03% | 4 | 12 | 2 | 7 |
| median region to 0.03% | 18 | 91 | 10 | 35 |
| median region to 0.1% | 2.6 | 13 | 1.5 | 7 |

At 0.1% per region the run takes 90 to 270 s, so there the preparation decides, except in fresh water, where the run alone gains 22. The gate of the fresh graphite pin is not clean (chi2 2.5 per cell, single cells 5 to 6 sd): the rates agree with analog, but the constants of that preparation are measurably off.
With today's constants a full replica of the same problem passes (chi2 0.99).

Times of the preparation today, on two threads (one seed each):

| | march | tables | constants | proposal | core-seconds |
|---|---|---|---|---|---|
| graphite pin, 28 x 28 mesh | 73 s | 7 s | 82 s | 59 s | 440 |
| graphite 2 x 2 checkerboard, 12 x 12 mesh | 124 s | 12 s | 329 s | 46 s | 1020 |

## Limits

- **Size.** One march solves a whole lattice, at a cost and a memory (0.15 to 0.2 GB at 12 x 12 mesh cells) proportional to the number of pins. An assembly fits on a node, a core does not without a smaller table. Lattices have been run up to 3 x 3 pins.
- **The preparation** costs more than a run of ordinary accuracy.
- The laws are the evaluable ones: elastic scattering with targets at rest, no inelastic scattering, no (n,xn), no S(α,β), no probability tables. Analog runs use the same physics.
- The constants' error (2e-5 to 5e-5 for one randomization) is common to all runs on a preparation.
- The fission residual is flat inside a region. Its variation inside a region is neglected (second order in the region's size over the mean free path, estimated below 1e-5).
- The eigenvalue of the iteration acts on the rates in first order (slopes -1.0 for U-238 fission, -0.6 for the flux, -0.25 for U-238 absorption). It is the balance of the second half of the generations, which leaves about 1e-5 to 5e-5 in runs of 80.
