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

Variance per generation times time, from differences between two replicas (batches of 20 generations):

| quantity | analog | graphite pin | ratio |
|---|---|---|---|
| U-238 absorption, pin total (analog: capture) | 4.07e-4 | 1e-6 to 3e-6 | 150 to 200 |
| U-238 absorption, median region (analog: capture) | 3.72e-3 | 6e-5 to 8e-5 | about 50 |

A generation takes 7.3 s (residual 3.3, flights 2.1, cancellation 1.9). Preparation: march 81 s, tables 6 s, constants 90 s, proposal 47 s on two cores.

| a statepoint, preparation and three inactive generations counted | analog | here | gain |
|---|---|---|---|
| pin total to 0.01% | 40 700 s | about 700 s | about 50 |
| pin total to 0.1% | 407 s | about 430 s | 1 |
| median region to 0.03% | 41 000 s | about 1 200 s | about 30 |

Agreement: graphite k 1.12665 (analog 1.12660 ± 0.00002). Water k 1.31951 (analog 1.31939 ± 0.0003), five responses within analog's errors of 0.02 to 0.2%.

## Limits

- **The march solves one pin cell.** A core needs one low-order solve of this kind for the whole geometry, or a field from another solver in the same form (region, energy bin, moments). Any emission is exact. What matters is the injected weight, and the rebalancing repairs the net per band of a poor field. Preparations per pin type are not acceptable for a core and are not solved here.
- The laws are the evaluable ones: elastic scattering with targets at rest, no inelastic scattering, no (n,xn), no S(α,β), no probability tables. Analog runs use the same physics.
- The constants' error (2e-5 to 5e-5 for one randomization) is common to all runs on a preparation.
- The fission residual is flat inside a region. Its variation inside a region is neglected (second order in the region's size over the mean free path, estimated below 1e-5).
- The eigenvalue of the iteration acts on the rates in first order (slopes -1.0 for U-238 fission, -0.6 for the flux, -0.25 for U-238 absorption). It is the balance of the second half of the generations, which leaves about 1e-5 to 5e-5 in runs of 80.
