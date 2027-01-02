# The fast residual

Status 2 January 2027. Round 31 (`campaign/hpc/round31_slurm.sh`) measured single pins against analog with 96 replicas on four problems. Since then the run has become 2 to 7 times (fissions and absorptions; the flux 1 to 2 times) and the preparation 5 to 6 times more efficient (local measurements on two cores, two replicas per configuration, so figures of merit carry about a factor of 2). Round 33 (`round33_slurm.sh`) measures this version, whole calculations included, and round 32 (`round32_slurm.sh`) lattices of different pins with round 31's version.

## Method

The iteration is the one of the production code: a frozen emission $Q = Q_s + Q_f$, the injected residual $r_s = a_s K_s T Q_s + a_f K_s T Q_f - b_s Q_s$, and a signed bank that flies one collision per generation with exact cancellation, balancing and comb. Four parts are new.

1. **The field** is a converged solution on 15 000 energy bins (`snapfield/march.py`). Targets are at rest, so one pass from high to low energy solves the pin. The emission is stored with its first and second angular moments and goes as $1/E$ inside a bin. Thin rings at the fuel surface hold the flux that falls within microns at resonances.
2. **The residual** is evaluated in full at every sampled state (`fastres.c`), by backward continuous-energy lines against a flat-source control whose mean takes many directions. How many of both is chosen per material and energy band from the noise that they leave (`proposal.tune`: 2 to 48 lines, 48 to 3072 directions). Directions are aligned with the outgoing one, which stratifies the incident energy. A line ends after four optical depths with the stored flux, and one in twenty continues, so the estimate is unbiased. Cost: 0.03 to 0.07 ms per state. The states come from an adaptive partition of energy, position and direction (`proposal.py`).
3. **The constants** (`constants.py`) are every integral that is linear in the field: regional first-flight rates, births, losses and the net of the residual per band. Backward lines that start in the fuel give the flux, partial cross sections are integrated exactly against a flux linear in each bin, and the moderator follows from conservation.
4. **Rebalancing.** With the integrals resolved by source band, one linear solve gives the factors $x_{m,b}$ of the scattering emission for which the net residual vanishes in every band $b'$ and material $m'$:
$$\sum_{m,b} x_{m,b}\, T_{m m', b b'} + T^f_{m' b'} = \sum_b x_{m',b}\, S_{m', b b'} .$$
   The iteration then has no start-up transient.

The estimator is $R = \big[\sum_n (a_{s,n} L_s + a_{f,n} L_f + B_n)\big] / \sum_n f_n$, with $L$ the constants, $B$ the bank's path tally and $f$ the production. There are no long rays, lanes, difference term or cone.

Four parts of the run are new since round 31.

- **The height is forgotten.** Nothing depends on $z$, so the two-collision cancellation compares particles without the axial length of their first flight (`pairs` in `fastres.c`): the density is the sum over the roots of a polynomial on the plane's geometry. More pairs cancel, and a candidate costs 20 µs instead of 105.
- **Groups along a Hilbert curve**, which makes them compact in the plane.
- **Importance.** The bank is chosen with a density $g$ that minimizes the product of the variances of all responses in all regions, learned from the squared scores of the first 20 generations, plus the variance that a particle's next collision adds to its future value (from the constants' transfer between bands). States follow the same $g$. The choice keeps the net weight of every band and class, without which the gain is lost.
- **Expected tallies in C** (`tally`), with the children's net per band and the net loss.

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
bash campaign/hpc/fast_field.sh DIR                # geometry, march, tables, constants, proposal in one process; about 80 core-seconds
bash campaign/hpc/fast_reps.sh DIR OUT base 1 12 12 --inactive 3 --active 100
python3 fastres/pool.py 'OUT/fr_base_s*.npz' --analog 'AN/an_*.json' --precompute 80
bash campaign/hpc/fast_whole.sh OUT base 1 12 12 --inactive 3 --active 40       # every replica with its own preparation, on one core
python3 fastres/whole.py 'OUT/fw_base_s*.npz' --analog 'AN/an_*.json'           # errors and gains with every cost counted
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

At 0.1% per region the run takes 90 to 270 s, so there the preparation decides, except in fresh water, where the run alone gains 22. The gate of the fresh graphite pin is not clean (chi2 2.5 per cell, single cells 5 to 6 sd): the rates agree with analog, but the constants of that preparation are measurably off. A likely cause was found on 2 January (see the constants below).

### Since round 31 (local, two seeds)

Gain of the run alone over round 31's analog, median region, 200 000 particles and 24 000 states per pin:

| | U-235 fission | U-235 absorption | U-238 fission | U-238 absorption | flux | s per generation |
|---|---|---|---|---|---|---|
| water, fresh, round 31's version | 22 | 22 | 24 | 19 | 37 | 9.4 |
| water, fresh, now | 120 to 165 | 125 to 165 | 50 to 110 | 80 to 130 | 45 to 75 | 4.2 |
| graphite, fresh, round 31's version | 102 | 108 | 39 | 44 | 277 | 5.8 |
| graphite, fresh, now | 340 to 380 | 330 to 350 | 80 to 110 | 170 to 300 | 140 to 330 | 2.5 |

Rates agree with round 31 within two standard deviations (1e-5 to 2e-4), k within 5 pcm in water and 12 pcm in graphite.

Time of the preparation on one core, seconds:

| | geometry and imports | march | tables | constants | proposal | all |
|---|---|---|---|---|---|---|
| water pin, 12 x 12 mesh | 2 | 12 to 17 | 4 to 6 | 30 to 35 | 18 to 20 | 65 to 80 |
| graphite pin, 28 x 28 mesh | 2 | 12 | 4 to 6 | 35 to 45 | 9 to 12 | 65 to 75 |
| water 3 x 3 lattice, 12 x 12 mesh (core-seconds on two threads) | 2 | 195 | 50 | 710 | 45 | 1000, 110 per pin |
| graphite 2 x 2 checkerboard, 28 x 28 mesh (same) | 3 | 185 | 65 | 430 | 23 | 700, 175 per pin |

What made it cheap, and what it cost:

- **March**: single precision (the field is frozen, so its rounding cannot bias anything), 256 rays per pin instead of 1024, a tolerance of 1e-2 inside a block (the constants balance every band exactly afterwards), the emission inside a block as small matrices, hydrogen's emission from one running sum. The residual's second moment rises by 12%. The energy grid cannot be coarser: with bins twice as wide the second moment grows a thousandfold, because single states at resonances become huge.
- **Constants**: four lines per region at every energy instead of 16, and no line longer than 60 cm, since one batch of fast energies took most of the time. The error of one set is 1e-5 to 5e-5 in pin totals (1e-4 for U-238 fission), 1e-4 to 4e-4 per region and 1 to 3 pcm in k.
- **A flaw of the constants, corrected.** The length of a backward line depended on the other energies of its batch. The flux at every energy is a combination of the fluxes at the snapshot energies, which are computed in other batches, and the large coefficients amplified the difference of the ends (4e-5) to 2e-3 of the flux: with burned fuel in water this put up to 5e-4 into U-238 fission and 1.5e-4 into the law above 1 MeV. A line's end now depends on the line and the energy alone, and what the snapshots miss fell fifteenfold in water. Graphite still needs 192 snapshots: 96 leave twice and 64 three times the error in the law. In the checkerboard of two fuels one set is good to 6e-5 in the totals of a pin and 2e-4 to 9e-4 per region.
- **Proposal**: lines and directions are chosen after the first pilot, two pilots of 20 000 and 80 000 states.

Forward rays (random ray's track-length estimate) in place of the backward lines at the snapshot energies were tried and are worse: at equal cost the error of a region is several times larger, since quasi-random backward lines converge almost as $1/n$.

U-238 fission has the slowest statistics. Its rate per unit production is correlated over about five generations, so batches shorter than 20 generations underestimate its variance two to four times. Finer bands of the balance do not change that; more states do.

## Limits

- **Size.** One march solves a whole lattice, at a cost and a memory (0.15 to 0.2 GB at 12 x 12 mesh cells) proportional to the number of pins. An assembly fits on a node, a core does not without a smaller table. Lattices have been run up to 3 x 3 pins.
- **The preparation** still costs more than a run of ordinary accuracy (0.1% per region takes 2 to 8 generations). Expected for a whole calculation from the local numbers: 10 to 30 times analog at 0.1% in the median region and 30 to 90 times at 0.05%, for fissions and absorptions in the two fresh pins. So short a run has hardly learned its importance, which these numbers do not contain. Round 33 measures both.
- The laws are the evaluable ones: elastic scattering with targets at rest, no inelastic scattering, no (n,xn), no S(α,β), no probability tables. Analog runs use the same physics.
- The constants' error (2e-5 to 5e-5 for one randomization) is common to all runs on a preparation.
- The fission residual is flat inside a region. Its variation inside a region is neglected (second order in the region's size over the mean free path, estimated below 1e-5).
- The eigenvalue of the iteration acts on the rates in first order (slopes -1.0 for U-238 fission, -0.6 for the flux, -0.25 for U-238 absorption). It is the balance of the second half of the generations, which leaves about 1e-5 to 5e-5 in runs of 80.
