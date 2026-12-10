"""Design ledger for the synthesis report.

Every lever is a pair (predecessor -> design) measured in one report, so that the
ratio of figures of merit is on one basis (same analog, same session, same error
estimator). For each pair the exact decomposition

    FOM_i / FOM_p = (W_p/W_i)^2 * (t_p/t_i) * R_i

defines the realization factor R_i, the change of (noise per unit bank weight)^2
times the autocorrelation time. The bank-weight prediction is FOM_p (W_p/W_i)^2 (t_p/t_i),
i.e. R = 1. The residual-magnitude ceiling of a design is FOM_i (W_i/||r||)^2.
"""

# true residual magnitude per generation (pointwise, angle-combined), same units as W
RNORM = {'g126': 0.33, 'g30': 0.35, 'water': 0.25, 'fast': 0.06}
RNORM_RANGE = {'g126': (0.30, 0.36), 'g30': (0.30, 0.37), 'water': (0.20, 0.27), 'fast': (0.04, 0.07)}

# fields: id, phase, patch, lattice, qty, name, Wp, Wi, tp, ti, Fp, Fi, abs (Fi is vs analog), sp, si, cls, verdict, source
L = []
def add(**k):
    L.append(k)

# ---------------- Phase I: estimator architecture (graphite 1.26, eigenvalue) ----------------
add(id='I1', phase='I', patch='0045', lat='g126', q='k', name='multigroup field (forward)', base='band field, forward',
    Wp=16.1, Wi=29.2, tp=4.5, ti=6.5, Fp=0.11, Fi=0.017, abs=True, sp='950', si='1779', cls='field',
    verdict='superseded', src='Diagnostics')
add(id='I2', phase='I', patch='0046', lat='g126', q='k', name='matched amplitudes, collision production', base='forward, k-ratio amplitudes',
    Wp=16.1, Wi=12.8, tp=4.5, ti=4.9, Fp=0.11, Fi=0.235, abs=True, sp='950', si='430-468', cls='estimator',
    verdict='adopted', src='Backward Tests')
add(id='I3', phase='I', patch='0046', lat='g126', q='k', name='backward estimator, full range', base='forward, matched',
    Wp=12.8, Wi=4.4, tp=4.9, ti=6.4, Fp=0.235, Fi=0.057, abs=True, sp='430-468', si='458-1109', cls='weight',
    verdict='rejected', src='Backward Tests')
add(id='I4', phase='I', patch='0047', lat='g126', q='k', name='hybrid $d=8$\\,cm, no carve-out', base='forward, matched',
    Wp=12.8, Wi=5.5, tp=4.95, ti=6.7, Fp=0.235, Fi=0.05, abs=True, sp='430-468', si='871-1060', cls='weight',
    verdict='rejected', src='Forward Controls')
add(id='I5', phase='I', patch='0047', lat='g126', q='k', name='hybrid $d=8$\\,cm, resonance carve-out', base='forward, matched',
    Wp=12.8, Wi=7.4, tp=4.95, ti=6.47, Fp=0.235, Fi=0.19, abs=True, sp='430-468', si='394-514', cls='weight',
    verdict='kept as variant', src='Forward Controls')
add(id='I6', phase='I', patch='0048', lat='g126', q='k', name='backward, carve-out', base='forward, matched',
    Wp=12.8, Wi=6.5, tp=4.95, ti=6.48, Fp=0.235, Fi=0.22, abs=True, sp='430-468', si='398-492', cls='weight',
    verdict='best common-state', src='Noise Floor and Carve-Outs')
add(id='I7', phase='I', patch='0050', lat='g126', q='k', name='systematic flight sampling', base='forward (one replica)',
    Wp=12.8, Wi=12.8, tp=6.94, ti=6.94, Fp=1.0, Fi=1.28, abs=False, sp='468', si='438', cls='sampling',
    verdict='adopted', src='Methods and Limits')
add(id='I8', phase='I', patch='0050', lat='g126', q='k', name='bank doubled ($N_B=80\\,000$)', base='forward (one replica)',
    Wp=12.8, Wi=12.9, tp=6.94, ti=10.6, Fp=1.0, Fi=1.00, abs=False, sp='468', si='388', cls='sampling',
    verdict='rejected', src='Methods and Limits')

# ---------------- Phase II: weight engineering (graphite 1.26) ----------------
add(id='II1', phase='II', patch='0051', lat='g126', q='k', name='tabulated hybrid $d=4$\\,cm (band field)', base='forward (band field)',
    Wp=12.8, Wi=9.0, tp=5.63, ti=6.15, Fp=0.27, Fi=0.46, abs=True, sp='438', si='369', cls='weight',
    verdict='adopted', src='Improvements')
add(id='II2', phase='II', patch='0052', lat='g126', q='k', name='swept band split of the MG control', base='MG field, flux-lift split',
    Wp=17.4, Wi=10.1, tp=6.55, ti=6.66, Fp=0.11, Fi=0.23, abs=True, sp='645', si='447', cls='weight',
    verdict='adopted', src='Control Split')
add(id='II3', phase='II', patch='0054', lat='g126', q='k', name='16 sites per lane record', base='8 sites per lane',
    Wp=10.0, Wi=9.9, tp=6.24, ti=6.15, Fp=0.32, Fi=0.48, abs=True, sp='418', si='349', cls='clustering',
    verdict='adopted', src='Pairing and Clustering')
add(id='II4', phase='II', patch='0054', lat='g126', q='k', name='paired rays (16 sites)', base='unpaired, 16 sites',
    Wp=10.06, Wi=9.98, tp=6.15, ti=7.34, Fp=1.0, Fi=0.84, abs=False, sp='274', si='276', cls='clustering',
    verdict='rejected', src='Pairing and Clustering')
add(id='II5', phase='II', patch='0055', lat='g126', q='k', name='residual sites, adaptive lanes, 4000 add-back states', base='16 sites, 1000 states',
    Wp=9.9, Wi=9.7, tp=5.06, ti=6.65, Fp=0.52, Fi=0.64, abs=True, sp='349', si='231', cls='clustering',
    verdict='adopted', src='Proposals and Theory')
add(id='II6', phase='II', patch='0055', lat='g126', q='k', name='incident-first near part', base='residual sites, adaptive lanes',
    Wp=9.8, Wi=11.8, tp=5.96, ti=6.39, Fp=0.58, Fi=0.41, abs=True, sp='259', si='276', cls='weight',
    verdict='rejected', src='Proposals and Theory')
add(id='II7', phase='II', patch='0056', lat='g126', q='k', name='cancellation reach, $T_3+T_4$ absorbed', base='baseline of the round',
    Wp=9.71, Wi=6.56, tp=7.98, ti=9.25, Fp=0.53, Fi=0.91, abs=True, sp='231', si='176', cls='weight',
    verdict='adopted', src='Bank Weight')
add(id='II8', phase='II', patch='0056', lat='g126', q='k', name='traced hybrid $d=8$\\,cm', base='reach, absorbed',
    Wp=6.56, Wi=5.36, tp=9.25, ti=12.52, Fp=0.91, Fi=0.85, abs=True, sp='176', si='161', cls='weight',
    verdict='lost narrowly', src='Bank Weight')
add(id='II9', phase='II', patch='0057', lat='g126', q='pin', name='expected-value bank tally', base='collision bank tally',
    Wp=6.56, Wi=6.55, tp=7.89, ti=8.67, Fp=0.044, Fi=1.30, abs=True, sp='2.30', si='0.35', cls='tally',
    verdict='adopted', src='Pins and RESOLVE')
add(id='II10', phase='II', patch='0057', lat='g126', q='pin', name='RESOLVE field and control', base='MG field, EV tally',
    Wp=6.55, Wi=6.33, tp=8.04, ti=8.10, Fp=1.59, Fi=0.77, abs=True, sp='0.35-0.38', si='0.36-0.40', cls='field',
    verdict='kept for accuracy', src='Pins and RESOLVE; Consistent Lane')
add(id='II11', phase='II', patch='0058', lat='g126', q='pin', name='consistent field', base='MG field, EV tally',
    Wp=6.55, Wi=5.50, tp=8.04, ti=8.35, Fp=1.59, Fi=1.34, abs=True, sp='0.35-0.38', si='0.34-0.37', cls='weight',
    verdict='adopted (exactness)', src='Consistent Lane')
add(id='II12', phase='II', patch='0058', lat='g126', q='pin', name='first-generation lane cancellation', base='consistent field',
    Wp=5.50, Wi=4.68, tp=8.35, ti=11.69, Fp=1.34, Fi=1.12, abs=True, sp='0.34-0.37', si='0.30-0.32', cls='weight',
    verdict='break-even', src='Consistent Lane')
add(id='II13', phase='II', patch='0059', lat='g126', q='pin', name='alternate-generation reweighting (exact)', base='every-generation reweighting (inexact)',
    Wp=6.55, Wi=10.29, tp=9.55, ti=8.02, Fp=1.34, Fi=0.66, abs=True, sp='0.35-0.38', si='0.59', cls='exactness',
    verdict='required', src='Chain Exactness')

# ---------------- Phase III: traced hybrid and the decoupling of weight and noise ----------------
add(id='III1', phase='III', patch='0060--0061', lat='g126', q='pin', name='traced hybrid $d=16$\\,cm, shadow proposal', base='tabulated $d=4$\\,cm, carved',
    Wp=8.57, Wi=3.85, tp=9.18, ti=13.93, Fp=1.0, Fi=0.90, abs=False, sp='0.578', si='0.494', cls='weight',
    verdict='adopted', src='Injected Weight; Fast Tracer')
add(id='III2', phase='III', patch='0062', lat='g126', q='pin', name='surface-shell batch, $4000\\times128$ lines', base='tabulated $d=4$\\,cm, carved',
    Wp=8.57, Wi=3.76, tp=8.7, ti=21.6, Fp=1.0, Fi=0.73, abs=False, sp='0.578', si='0.431', cls='clustering',
    verdict='adopted', src='Add-Back Clustering')
add(id='III3', phase='III', patch='0063', lat='g126', q='pin', name='fixed amplitude rule', base='traced, shell, matched rule',
    Wp=3.94, Wi=4.08, tp=14.83, ti=15.26, Fp=0.94, Fi=1.28, abs=False, sp='0.470', si='0.397', cls='correlation',
    verdict='adopted', src='Amplitude Split')
add(id='III4', phase='III', patch='0064', lat='g126', q='pin', name='bank of 160\\,000', base='reference, 40\\,000',
    Wp=4.04, Wi=4.22, tp=15.1, ti=24.6, Fp=1.0, Fi=(0.343/0.363)**2*15.1/24.6, abs=False, sp='0.343', si='0.363', cls='sampling',
    verdict='rejected', src='Noise Budget')
add(id='III5', phase='III', patch='0064', lat='g126', q='pin', name='per-lineage phase bit', base='reference (alternation)',
    Wp=4.04, Wi=4.51, tp=15.1, ti=15.0, Fp=1.0, Fi=(0.343/0.554)**2*15.1/15.0, abs=False, sp='0.343', si='0.554', cls='weight',
    verdict='rejected', src='Noise Budget')
add(id='III6', phase='III', patch='0065', lat='g126', q='pin', name='reweighting groups of 64', base='antithetic directions',
    Wp=4.22, Wi=3.63, tp=12.2, ti=13.6, Fp=0.80, Fi=0.96, abs=True, sp='0.389', si='0.348', cls='weight',
    verdict='neutral', src='Noise Sources')
add(id='III7', phase='III', patch='0065', lat='g126', q='pin', name='lagged importance of ray energies', base='groups of 64',
    Wp=3.63, Wi=3.67, tp=13.6, ti=13.7, Fp=0.96, Fi=1.29, abs=True, sp='0.348', si='0.299', cls='allocation',
    verdict='adopted', src='Noise Sources')

# ---------------- Phase IV: field defect and on-the-fly controls ----------------
add(id='IV1', phase='IV', patch='0068', lat='g126', q='pin', name='tally-only ray energies (32)', base='production of the round',
    Wp=4.19, Wi=4.18, tp=11.2, ti=13.6, Fp=1.64, Fi=2.02, abs=True, sp='0.262', si='0.223', cls='tally',
    verdict='adopted', src='Martingale Control')
add(id='IV2', phase='IV', patch='0069--0070', lat='g126', q='pin', name='cone correction and lattice CV', base='baseline, 110 generations',
    Wp=4.31, Wi=3.32, tp=16.1, ti=20.7, Fp=1.36, Fi=1.46, abs=True, sp='0.262', si='0.216', cls='weight',
    verdict='adopted', src='Path 1 Assessment')
add(id='IV3', phase='IV', patch='0069--0070', lat='g126', q='pin', name='cone correction alone', base='baseline, 110 generations',
    Wp=4.31, Wi=4.07, tp=16.1, ti=17.5, Fp=1.36, Fi=1.21, abs=True, sp='0.262', si='0.254', cls='weight',
    verdict='kept with CV', src='Path 1 Assessment')
add(id='IV4', phase='IV', patch='0069--0070', lat='g126', q='pin', name='lattice CV alone', base='baseline, 110 generations',
    Wp=4.31, Wi=3.76, tp=16.1, ti=18.2, Fp=1.36, Fi=1.39, abs=True, sp='0.262', si='0.240', cls='weight',
    verdict='adopted', src='Path 1 Assessment')

# ---------------- Phase V: flights, unit costs and the cancellation kernel ----------------
add(id='V1', phase='V', patch='0072', lat='g126', q='pin', name='cheaper states ($12\\,000\\times16$ lines)', base='$4000\\times64$ lines',
    Wp=3.32, Wi=3.82, tp=20.7, ti=22.6, Fp=1.76, Fi=1.91, abs=True, sp='0.192', si='0.182', cls='cost',
    verdict='adopted', src='Flight Count')
add(id='V2', phase='V', patch='0072', lat='g126', q='pin', name='300\\,000 flights per generation', base='cheaper states, 40\\,000 flights',
    Wp=3.82, Wi=3.84, tp=22.6, ti=35.3, Fp=1.91, Fi=3.79, abs=True, sp='0.182', si='0.099', cls='sampling',
    verdict='adopted', src='Flight Count')
add(id='V3', phase='V', patch='0072', lat='g126', q='pin', name='groups of 8 at 300\\,000 flights', base='groups of 32, 300\\,000 flights',
    Wp=3.84, Wi=5.68, tp=35.3, ti=26.5, Fp=3.79, Fi=4.01, abs=True, sp='0.099', si='0.115', cls='cost',
    verdict='adopted then', src='Flight Count')
add(id='V4', phase='V', patch='0072', lat='g126', q='pin', name='raw precomputed shape importance', base='groups of 32, 300\\,000 flights',
    Wp=3.84, Wi=4.02, tp=35.3, ti=36.4, Fp=3.79, Fi=1.06, abs=True, sp='0.099', si='0.193', cls='allocation',
    verdict='rejected then', src='Flight Count')
add(id='V5', phase='V', patch='0073', lat='g126', q='pin', name='profiled unit costs, 250 rays', base='best of the flight round',
    Wp=5.73, Wi=5.76, tp=30.9, ti=27.3, Fp=3.56, Fi=3.81, abs=True, sp='0.113', si='0.117', cls='cost',
    verdict='adopted', src='Unit Cost')
add(id='V6', phase='V', patch='0073', lat='g126', q='pin', name='split add-back line', base='best of the flight round',
    Wp=5.73, Wi=6.54, tp=30.9, ti=28.2, Fp=3.56, Fi=2.73, abs=True, sp='0.113', si='0.132', cls='cost',
    verdict='rejected', src='Unit Cost')
add(id='V7', phase='V', patch='0074', lat='g126', q='pin', name='rebuilt kernel, groups of 32', base='groups of 8',
    Wp=5.76, Wi=3.81, tp=27.3, ti=31.5, Fp=3.81, Fi=4.58, abs=True, sp='0.117', si='0.099', cls='weight',
    verdict='adopted', src='Cancellation Kernel')

# ---------------- Phase VI: spectra, allocation and completion ----------------
add(id='VI1', phase='VI', patch='0078--0079', lat='water', q='pin', name='analog completion region below 0.625\\,eV', base='production',
    Wp=3.2, Wi=9.8, tp=29.9, ti=28.7, Fp=0.062, Fi=0.092, abs=True, sp='1.85', si='1.58', cls='structure',
    verdict='rejected', src='Floor Completion; Convergence Completion')
add(id='VI2', phase='VI', patch='0079', lat='g30', q='pin', name='analog completion region', base='production',
    Wp=6.13, Wi=15.56, tp=28.0, ti=30.1, Fp=0.16, Fi=0.03, abs=True, sp='1.44', si='3.37', cls='structure',
    verdict='rejected', src='Birth Pairing')
add(id='VI3', phase='VI', patch='0080', lat='g30', q='pin', name='births paired as smooth parents', base='completion region',
    Wp=15.56, Wi=13.22, tp=30.1, ti=30.9, Fp=1.0, Fi=(3.37/3.16)**2*30.1/30.9, abs=False, sp='3.37', si='3.16', cls='weight',
    verdict='neutral', src='Birth Pairing')
add(id='VI4', phase='VI', patch='0081', lat='g30', q='pin', name='importance-weighted add-back', base='production (two seeds)',
    Wp=3.7, Wi=3.7, tp=33.0, ti=32.6, Fp=0.375, Fi=0.775, abs=True, sp='0.83-1.11', si='0.63-0.69', cls='allocation',
    verdict='adopted', src='Importance Add-Back')
add(id='VI5', phase='VI', patch='0081', lat='water', q='pin', name='importance-weighted add-back', base='production (two seeds)',
    Wp=3.2, Wi=3.2, tp=30.4, ti=30.9, Fp=0.06, Fi=0.38, abs=True, sp='1.85-2.19', si='0.78-0.80', cls='allocation',
    verdict='adopted', src='Importance Add-Back')
add(id='VI6', phase='VI', patch='0082', lat='g30', q='pin', name='1000 rays for the difference term', base='250 rays',
    Wp=3.7, Wi=3.7, tp=32.1, ti=39.1, Fp=0.71, Fi=1.46, abs=True, sp='0.685', si='0.435', cls='tally',
    verdict='adopted', src='Difference Term')
add(id='VI7', phase='VI', patch='0082', lat='g126', q='pin', name='smoothed importance table', base='production',
    Wp=3.9, Wi=3.9, tp=27.7, ti=31.5, Fp=4.76, Fi=5.10, abs=True, sp='0.099', si='0.087', cls='allocation',
    verdict='adopted', src='Difference Term')
add(id='VI8', phase='VI', patch='0084', lat='fast', q='pin', name='defensive proposals', base='production',
    Wp=0.87, Wi=0.88, tp=30.8, ti=30.0, Fp=0.275, Fi=1.44, abs=True, sp='0.18-0.21', si='0.080', cls='allocation',
    verdict='adopted', src='Tail Coverage')
add(id='VI9', phase='VI', patch='0084', lat='fast', q='pin', name='cheaper generation', base='defensive proposals',
    Wp=0.88, Wi=0.89, tp=30.0, ti=13.4, Fp=1.44, Fi=3.65, abs=True, sp='0.080', si='0.071-0.087', cls='cost',
    verdict='adopted', src='Tail Coverage')
add(id='VI10', phase='VI', patch='0084', lat='fast', q='pin', name='cheaper generation without defence', base='production',
    Wp=0.87, Wi=0.89, tp=30.8, ti=13.1, Fp=0.275, Fi=0.23, abs=True, sp='0.18-0.21', si='0.326', cls='cost',
    verdict='rejected', src='Tail Coverage')

# ---------------- Phase VII: the current-carrying field ----------------
add(id='VII1', phase='VII', patch='0088', lat='water', q='pin', name='fission-tag current control', base='production',
    Wp=3.18, Wi=2.66, tp=30.3, ti=30.3, Fp=1.0, Fi=(0.765/0.757)**2*1.26/1.37, abs=False, sp='0.765', si='0.757', cls='weight',
    verdict='kept, neutral', src='Current Controls and Scans')
add(id='VII2', phase='VII', patch='0088', lat='water', q='pin', name='add-back first-moment dipoles', base='fission-tag current',
    Wp=2.66, Wi=3.25, tp=27.7, ti=27.7, Fp=0.37, Fi=0.30, abs=True, sp='0.757', si='0.866', cls='weight',
    verdict='rejected', src='Current Controls and Scans')
add(id='VII3', phase='VII', patch='0089', lat='water', q='pin', name='current-carrying field (seed 70\\,000)', base='same-session baseline',
    Wp=2.67, Wi=2.47, tp=32.3, ti=36.0, Fp=0.31, Fi=0.47, abs=True, sp='0.757', si='0.629', cls='field',
    verdict='adopted', src='Current Field')
add(id='VII4', phase='VII', patch='0089', lat='water', q='pin', name='current-carrying field (seed 72\\,000)', base='same-session baseline',
    Wp=2.69, Wi=2.48, tp=35.2, ti=35.6, Fp=0.33, Fi=0.43, abs=True, sp='0.752', si='0.655', cls='field',
    verdict='adopted', src='Current Field')
add(id='VII5', phase='VII', patch='0089', lat='water', q='pin', name='first moment, scale 1.5', base='same-session baseline',
    Wp=2.67, Wi=2.51, tp=32.3, ti=35.8, Fp=0.31, Fi=0.36, abs=True, sp='0.757', si='0.702', cls='field',
    verdict='rejected', src='Current Field')

# ---------------- Phase VIII: single-statepoint levers of the last rounds ----------------
add(id='VIII1', phase='VIII', patch='0093', lat='water', q='pin', name='line allocation by lagged importance', base='16 lines per state',
    Wp=2.5, Wi=2.5, tp=40.6, ti=41.8, Fp=1.0, Fi=1.30, abs=False, sp='0.62-0.69', si='0.59-0.60', cls='allocation',
    verdict='adopted', src='RQMC and Lines')

PHASES = {
    'I': ('Estimator architecture', '0045--0050'),
    'II': ('Weight engineering', '0051--0059'),
    'III': ('Traced hybrid and clustering', '0060--0065'),
    'IV': ('Field defect and on-the-fly controls', '0066--0070'),
    'V': ('Efficiency identity and unit costs', '0071--0076'),
    'VI': ('Spectra, allocation and completion', '0077--0084'),
    'VII': ('Current-carrying field and audits', '0085--0090'),
    'VIII': ('Lines, statepoint differences and depletion', '0091--0095'),
}
LATNAME = {'g126': 'graphite 1.26\\,cm', 'g30': 'graphite 3.0\\,cm', 'water': 'water', 'fast': 'fast'}

def derived(e):
    FW = (e['Wp'] / e['Wi']) ** 2
    Ft = e['tp'] / e['ti']
    meas = e['Fi'] / e['Fp']
    pred = FW * Ft
    R = meas / pred
    out = dict(FW=FW, Ft=Ft, meas=meas, pred=pred, R=R)
    if e['abs']:
        out['Fpred'] = e['Fp'] * pred
        out['ceil'] = e['Fi'] * (e['Wi'] / RNORM[e['lat']]) ** 2
    return out

# production chains (absolute FOM vs analog, W, t) for the cumulative decomposition
CHAIN_G126 = [  # label, patch, W, t, pin FOM, k FOM
    ('band field, forward', '0050', 12.8, 6.94, 6e-4, 0.10),
    ('MG field, swept split', '0052', 10.1, 6.66, 0.019, 0.23),
    ('ray tallies, proposals', '0055', 9.7, 6.65, 0.023, 0.64),
    ('reach, absorbed $T_3+T_4$', '0056', 6.56, 7.89, 0.044, 1.07),
    ('expected-value bank tally', '0057', 6.55, 8.67, 1.30, 1.15),
    ('exact alternation', '0059', 10.29, 8.02, 0.66, 0.27),
    ('traced hybrid, shell, fixed rule', '0063--0065', 4.01, 12.1, 1.05, 0.87),
    ('tally-only energies', '0068', 4.18, 13.6, 2.02, None),
    ('cone and lattice CV', '0070', 3.32, 20.7, 1.46, 0.24),
    ('300\\,000 flights, cheap states', '0072', 5.73, 30.9, 3.56, None),
    ('kernel, groups of 32', '0074', 3.81, 31.5, 4.58, None),
    ('timed, seed spread', '0076', 3.81, 27.7, 3.3, 0.62),
    ('smoothed importance', '0082', 3.9, 31.5, 5.10, 2.9),
]
CHAIN_WATER = [
    ('first exact run (cutoff)', '0066', 3.61, 13.5, 0.016),
    ('production of the exactness round', '0076', 3.21, 29.9, 0.062),
    ('importance-weighted add-back', '0081', 3.2, 30.9, 0.38),
    ('defensive proposals, cheap generation', '0084', 3.2, 32.9, 0.47),
    ('fission-tag current (scan session)', '0088', 2.66, 27.7, 0.37),
    ('current-carrying field', '0089', 2.47, 36.0, 0.45),
]
CHAIN_G30 = [
    ('production (biased problem)', '0077', 6.2, 27.3, 0.14),
    ('data-floor cutoff', '0079', 3.8, 30.6, 0.35),
    ('importance-weighted add-back', '0081', 3.7, 32.6, 0.78),
    ('1000 rays, smoothed table', '0082', 3.7, 39.1, 1.46),
    ('defensive options', '0084', 3.7, 43.5, 1.92),
    ('current-carrying field', '0089', 3.8, 24.4, 1.49),
]
CHAIN_FAST = [
    ('production', '0083', 0.87, 30.8, 0.275),
    ('defensive proposals', '0084', 0.88, 30.0, 1.44),
    ('cheap generation, both floors', '0084', 0.89, 13.0, 4.8),
    ('scans, production', '0088', 0.89, 11.0, 4.92),
]

if __name__ == '__main__':
    for e in L:
        d = derived(e)
        print(f"{e['id']:6s} {e['lat']:5s} {e['name'][:45]:45s} W {e['Wp']:.2f}->{e['Wi']:.2f} t {e['tp']:.1f}->{e['ti']:.1f} "
              f"meas {d['meas']:.2f} pred {d['pred']:.2f} R {d['R']:.2f}" + (f" ceil {d['ceil']:.0f}" if 'ceil' in d else ''))
