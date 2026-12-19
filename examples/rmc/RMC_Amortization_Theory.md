# Amortization, the lane estimator and the injection: theory after round 13

19 December 2026. Grounded in rounds 11–13 and two cloud labs (`theory_lab/lane_lab`). Tags as in the living synthesis: [M] measured, [D] derived, [I] interpretation, [P] prediction.

## 1. Where the variance is after round 13

Per fuel region $j$, production's estimate is $R_j=\sum_n F_n(B+L+D)_{n,j}/\sum_n F_n$. Round 13 measured, per region and per generation (median relvar, $\times10^{-4}$), with the current-carrying field and designed rays [M]:

| | 250 rays, own lane flux | 250 rays, frozen file | 90 rays, frozen file |
|---|---|---|---|
| $L$ (lane) | 1.64 | 0.002 | 0.003 |
| $B$ (bank) | 1.16 | 1.15–1.67 | 1.70–2.02 |
| $D$ (add-back) | 0.30 | 0.23 | 0.28–0.38 |

Two facts about $B$ fix what can reduce it:

1. **$B$ has no run-level part** [M, 19 Dec, file-A/B packs]. Batch means over 40 batches recover 0.92–1.32 of $B$'s replica variance, and its lag autocorrelation is 0.20, 0.08, 0.06, 0.02 at lags 1, 2, 5, 20, so its integrated autocorrelation time is about 2 generations. $L$ was the only shared term.
2. **$B$ is set by the injection's sample, not by the bank's transport** [M, rounds 4–5]. Four times the bank leaves $B$ unchanged, four times the add-back states removes 19%, and $B$ rises as the rays fall (rounds 12–13: about $B_0+c/R$ with $c\approx 80\times10^{-4}$ ray·relvar). The residual is sampled at collision sites along the long rays (`--lr-K` energies × `--lr-sites` sites per ray) and at the add-back states, so these are the sampling stages of the injection.

The field also matters, through the injected weight. With the current-carrying field the mean injected absolute weight per generation fell from 3.97 to 3.46 (×0.87) and $B$ fell from 1.333 to 1.161 (×0.87) [M]. A linear rather than quadratic response is what §3's law predicts when the removed weight carries little of the response's importance.

## 2. The injection as nested sampling (round 14)

Treat one generation's injection as a three-stage sample: $R$ rays, $K$ incident energies per ray, $s$ collision sites per energy, plus $N_Z$ add-back states. Cochran's multistage-sampling variance and a linear cost give

$$V \;=\; v_0+\frac{a}{R}+\frac{b}{RK}+\frac{c}{RKs}+\frac{z}{N_Z},\qquad T \;=\; t_0+t_rR+t_eRK+t_sRKs+t_zN_Z .$$

The optimum is the classical two-stage result at each level, for example
$$s^*=\sqrt{\frac{c\,t_e}{b\,t_s}},\qquad K^*=\sqrt{\frac{b\,t_r}{a\,t_e}},$$
and $R^*$, $N_Z^*$ follow from $\partial(VT)=0$ [D]. Production fixes $K=4$, $s=8$ without this calculation. Round 14 is the $2^4$ factorial ($R$ 120/250, $s$ 8/32, $K$ 4/16, $N_Z$ 6000/24 000, lane frozen with file A, 12 replicas per cell) that identifies $a,b,c,z,v_0$ and the $t$'s. `gates/factorial.py` fits both models and gives the allocation.

Predictions [P]:
- $c/(RKs)$ and $b/(RK)$ together are at least a third of $B$ at production's allocation, so the optimal $s$ and $K$ differ from 8 and 4 and gain at least ×1.3 in regional FOM;
- the floor $v_0$ is at most half of $B$.

If $v_0$ dominates instead, the injection is not the limit. The next suspects are then the add-back lines' evaluator floor (lattice-control directions) and the bank's within-generation correlations.

## 3. The strong norm sets $B$

Let the injection density be the residual $r$, with $W=\int|r|$. Sample $N$ points with probability $|r|/W$ and weights $W\,\mathrm{sgn}\,r$, and let a history started at $x$ score $h$ with $m_2(x)=E[h^2\mid x]$. The response's variance is
$$\mathrm{Var}=\frac1N\Big(W\!\int|r|\,m_2-\big(\textstyle\int r\,\bar h\big)^2\Big)\;\approx\;\frac{W\,\widehat W}{N},\qquad \widehat W=\int|r|\,m_2,$$
because $\int r\bar h$ is the correction itself, small next to $W\widehat W$ for a zero-sum residual [D].

- **Weak-norm consistency does not reduce $B$.** Consistency zeroes the region-group means of $r$, but round 9 showed the residual's power is the region-mean shape in energy and direction (0.57 thermal, 0.93 epithermal, 0.95 fuel), not a mean [M].
- **The field objective for $B$ is the product of two strong norms.** It is $J(f)=\|r\|_1\,\|r\|_{1,m_2}$, minimized subject to consistency. For all pinwise captures at once, $m_2$ is the sum of the regions' second moments, each normalized by that region's analog variance (an FW-CADIS-like weight) [D].
- **Removing a fraction $\phi$ of $|r|$ uniformly cuts $B$ by $1-(1-\phi)^2$.** Removing it only where $m_2$ is small cuts $B$ by $\phi$.
- **Round 9's stored basis is therefore worth more than earlier estimated.** It removes about 0.28 of the remaining injected weight, worth ×0.72 on $B$ in the worst case and ×0.52 at best. The P1 field sat at the worst case [M]; which case the stored basis falls in is an open question.

**Residual iteration in the inactive phase.** With the field frozen during active generations, update it between outer iterations:
$$f_{i+1}=f_i+\Pi\,\widehat{\delta\phi}_i,\qquad r_{i+1}=(I-H\Pi H^{-1})\,r_i-H\Pi\,\varepsilon_i ,$$
with $\Pi$ the projection onto the field's degrees of freedom and $\varepsilon_i$ the MC error of the correction [D]. The contraction on each class is one minus the share of that class's residual the field can represent. Round 9 measured that share for a region-level stored basis on the design measure: 0.06 thermal moderator, 0.31–0.51 epithermal, 0.54–0.66 fuel. So iteration pays where a stored basis would, and nowhere else.

Unbiasedness holds if the field is fixed through the active generations, or more generally if each generation's field is measurable with respect to the past and its lane flux is estimated independently of that choice (a martingale argument).

## 4. The lane estimator: what the labs say

**Lab A** (`tl.c`): one-group lanes in the g30 pincell with production geometry, ray length (75 cm dead + 200 cm scored) and ratio estimator. Median regional relvar of the lane flux [M, toy]:

- **The variance is directional.** With jittered stratification in azimuth and polar cosine (Latin hypercube pairing), the gain at 250 rays is ×1.6 in fuel and ×2.5 in moderator at an unchanged exponent −1.0. This is what production's designed rays already do.
- **A Fibonacci lattice of starts per direction steepens the exponent but loses at production counts.** The exponent goes to −1.4/−1.8 (34 starts) and −1.4/−2.0 (89), but at 250 rays it is ×0.2 and ×0.07 worse, because it spends rays on starts instead of directions. Each long ray already crosses the cell about 90 times, so the start is nearly averaged out.
- **Volume III's L0 prediction fails in this reading of a track lattice.** It predicted at least 3× below d12 at 250 rays.
- **Longer rays beat more, shorter rays at equal cost** (scored 200 > 100 > 50 cm). A shorter dead zone (25 cm, about 10 optical depths in graphite) gains ×1.2–1.25, at a start-up bias of order $e^{-10}$ times the ray's initial error.
- **Sharing a 2-D track across stratified polar angles loses.** It reduces the number of independent azimuths.

**Lab B** (`cv.c`): **geometric control lanes.** Sweep a few cheap one-group "proxy" channels on the same segments as the target lanes. Their region fluxes depend only on the geometry and on fixed proxy cross sections and sources, so their exact means come from a geometry file built once per lattice. A one-group sweep costs one exponential per segment against $N_L$ for the lanes, so that file can hold about $10^3$ times a run's rays at the same cost. Regress each region's lane estimate on its proxies, with leave-one-out coefficients across 40 replicas [M, toy]:

| target lane | material-flat target source | radially varying target source |
|---|---|---|
| thermal-like, fuel / moderator | ×0.005 / ×0.010 | ×0.05 / ×0.12 |
| resonance-like (fuel $\Sigma_t=30$), fuel / moderator | ×0.19 / ×0.009 | ×0.20 / ×0.09 |
| fast-like, fuel / moderator | ×0.003 / ×0.006 | ×0.52 / ×0.74 |

The proxies all have material-flat sources and cross sections unlike the targets' (moderator 0.33–0.45, fuel 0.3–8 cm⁻¹).

- **The lane's sampling error is mostly geometry,** shared by every lane: which windings cross which region in which direction.
- **The fast lanes need proxies with spatially varying sources.** Their long free paths integrate the field's source shape. A small basis (radial rings per material × three cross-section levels, about 12 channels) spans that shape.
- **Black fuel lanes need a black proxy.**

**Exactness.** The controlled lane flux is $\tilde\Phi_j=\hat\Phi_j-\beta_j^{\top}(\hat C_j-\bar C_j)$.
- It is unbiased for any fixed $\beta_j$ if $\bar C_j$ is exact.
- With $\beta_j$ estimated in-run from the 510 generations' batches, the bias is $O(1/n)$.
- $\bar C_j$ from a geometry file carries an error common to every run on that lattice. Its share of the run's variance is about $\beta^2\,\mathrm{Var}(\bar C)/\mathrm{Var}(\hat\Phi)\approx(\text{one run's proxy rays})/(\text{file's rays})$, so about $10^{-3}$ at equal cost [D].

**Prediction for the production test** [P]. With about 12 proxy channels, the run-level lane variance falls ×5–20. The regional FOM of a single run on its own lane flux then reaches 1.3–1.5 at 250 rays, against 1.58 with a free frozen file and 0.85 today. The extra cost is under 10% of a generation. This needs a C++ change in `long_ray_residual` (proxy channels on the lane segments, per-generation logging) and a geometry-file build.

## 5. Amortization across depletion steps

Take steps $t=1..T$ with per-step non-lane variance $V_s$, and let one run's rays give the lane flux a variance $V_L$. Round 13 measured $V_L/V_s\approx1.1$ per region, and a lane-only ray costs about 1.2 in-generation rays [M]. Then [D]:

| lane flux used at step $t$ | per-step lane variance (mean over steps) | lane variance of a step average (inventory proxy) | extra cost |
|---|---|---|---|
| own rays (today) | $V_L$ | $V_L/T$ | 0 |
| shared file of $N_f$ runs | $V_L/N_f$ | $V_L/N_f$ (fully correlated) | $\approx0.52\,N_f$ runs |
| rolling, causal: $\hat\Phi_t=\frac1t\sum_{s\le t}X_s$ | $V_L\,H_T/T$ (0.29 at $T=10$) | $V_L(2T-H_T)/T^2$ (1.71/$T$ at $T=10$) | 0 |
| pooled over the trajectory: $\hat\Phi=\frac1T\sum_sX_s$ | $V_L/T$ | $V_L/T$ | 0 |

Here $H_T$ is the harmonic number.

- **Fixing the base field across the trajectory makes the lane flux one quantity for every step.** That is the precondition for rolling and pooled accumulation, which then cost nothing extra. It also divides the field's build cost (RESOLVE, consistency, tables) by $T$; the ledger's FOMs do not yet include that cost.
- **A shared file is the worst choice for inventories.** Its error does not average over steps. The optimal file size for a step average is $N_f^*=T\sqrt{V_Lc_r/(V_sc_\ell)}\approx1.45T$, and even then the inventory FOM is 1/3 of the ideal, worse than independent steps (1/2.1).
- **Pooling is the best of both but is non-causal.** The step's composition was set by provisional rates, so pooled rates are exact for the simulated compositions. Re-solving the Bateman equations with them moves the trajectory by $O(\text{provisional lane error})$. That is the usual stochastic-depletion coupling, first order in noise with zero mean, not a bias in the rates.

**A fixed base field ages.** At step $t$ the residual against the base field gains $\Delta_t=(H_t-H_0)f_0\approx\sum_n\Delta N_n\,\partial_{N_n}H\,f_0$, a one-signed composition term, so $W$ and $B$ grow with burnup.

**Tangent (affine) field.** Use $f_t=f_0+\sum_n\Delta N_n\,\partial_{N_n}f_0$, where $\partial_{N_n}f_0$ is the low-order derivative field, built once by differentiating the RESOLVE fixed point. Then
$$\delta r=\big[\partial_NH-\partial_NH_{\mathrm{lo}}\big]\Delta N\,f_0+(H_0-H_{\mathrm{lo}})\,\delta f+O(\Delta N^2)$$
contains only the CE–low-order fidelity gap times $\Delta N$. So $W_t=W_0\big(1+O(\varepsilon\,\Delta N)\big)$ rather than $W_0+O(\Delta N)$ [D].

The lane flux of the tangent field is linear: $\delta\psi'=-\Sigma_t\,\delta\psi-\delta\Sigma_t\,\psi_0+\delta q$ along the same segments (forward-mode differentiation of the sweep). The run therefore sweeps the base field and its $K$ tangent fields on one set of rays, and pools all of them over the trajectory. Each step's lane term is $S_t\cdot(\hat\Phi_0+\sum_k c_k(t)\hat\Phi_k)$ with $c_k(t)=\Delta N_k(t)$ set by the composition.

## 6. A single statepoint

A single statepoint has nothing to amortize over. Its route is:
1. the geometric control lanes (§4: lane ×5–20, single-run regions to about 1.3–1.5);
2. the injection allocation from round 14 (§2);
3. a field built for the strong norm: the stored basis, worth ×0.5–0.7 on $B$ by §3;
4. honest accounting of the field build, measured and either reported or amortized over many statepoints of one lattice. The geometric control file, unlike the field, is shared by every composition.

Compounding these from round 13's free-file ceiling (1.58) gives a single-run regional FOM of about 2–3 [I]. Each factor has its own test above.

## 7. Tests

| test | what | where | prediction |
|---|---|---|---|
| A1 / round 14 | $2^4$ factorial of the injection with the lane frozen | `overnight12_slurm.sh`, `gates/factorial.py` | §2 |
| GCL-0 | geometric control lanes, toy | `theory_lab/lane_lab/cv.c` | done: ×0.005–0.2 flat, ×0.05–0.74 graded |
| GCL-1 | proxy channels in `long_ray_residual`, geometry file, in-run regression | C++ + round 15 | lane ×5–20, single-run regions 1.3–1.5 |
| AG-1 | fixed base field at a 10 MWd/kg composition (`RMC_FUEL_COMP`): $W$, $B$ against a rebuilt field | needs depleted g30 compositions | $B$ grows ∝ $W\widehat W$; tangent field removes most of it |
| D-pool | rolling and pooled lane over a 10-step trajectory against independent steps | after GCL-1 | the table in §5 |
