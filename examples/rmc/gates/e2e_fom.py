"""End-to-end speedup of one statepoint against analog, precompute included (round 19).

Time to reach a relative standard error eps on a quantity, for analog and for RMC:
    analog: t_a * (inactive_a + v_a / eps^2)
    RMC:    t_r * (inactive_r + v_r / eps^2) + precompute
with v the relative variance per active generation (batch) and t the seconds per generation. The precompute is
split into what one statepoint pays alone (the field: about 1.0 process-hour, round 17) and what a mesh pays once
(the proxies' geometry file, 2.7 h), which a statepoint carries as 1/M of it when M statepoints share the mesh. The
whole-fuel control's table is free when the campaign has several replicas (cross-fit, round 19) or costs about 2
runs. Defaults are the measured c16c numbers (round 17, 108 replicas) and round 10's analog.
    python gates/e2e_fom.py [--vr 1.128e-4 --tr 15.3 --va 1.597e-3 --ta 2.33 --field 1.0 --geom 2.7 --M 1 ...]
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--vr', type=float, default=1.128e-4, help='RMC relvar per active generation (median region)')
ap.add_argument('--tr', type=float, default=15.3)
ap.add_argument('--va', type=float, default=1.597e-3, help='analog relvar per active batch (median region)')
ap.add_argument('--ta', type=float, default=2.33)
ap.add_argument('--ina', type=int, default=30, help='analog inactive batches')
ap.add_argument('--inr', type=int, default=30, help='RMC inactive generations')
ap.add_argument('--field', type=float, default=1.0, help='field precompute, process-hours')
ap.add_argument('--geom', type=float, default=2.7, help='geometry file, process-hours per mesh')
ap.add_argument('--M', type=float, default=1, help='statepoints sharing the mesh (geometry file)')
ap.add_argument('--label', default='median region, c16c (round 17)')
a = ap.parse_args()
pre = 3600 * (a.field + a.geom / a.M)
print(f'{a.label}: run FOM ratio {a.va * a.ta / (a.vr * a.tr):.2f}; precompute {pre / 3600:.2f} h per statepoint '
      f'(field {a.field} h + geometry file {a.geom} h / {a.M:g})')
print(f'{"eps":>8s} {"analog h":>10s} {"RMC h":>10s} {"speedup":>8s} {"speedup, field shared":>22s}')
for eps in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    ta_ = a.ta * (a.ina + a.va / eps ** 2)
    tr_ = a.tr * (a.inr + a.vr / eps ** 2)
    print(f'{eps:8.0e} {ta_ / 3600:10.2f} {(tr_ + pre) / 3600:10.2f} {ta_ / (tr_ + pre):8.2f} {ta_ / tr_:22.2f}')
