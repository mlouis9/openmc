"""LaTeX table bodies of the depletion report from LAT/dana.json and LAT/wf.json:
python tables.py LAT [LAT...] > tables.tex"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {'water': 'water', 'g126': 'graphite', 'fast': 'fast', 'gd': 'Gd pin'}


def fmt(x, nd=2):
    if x is None or x != x:
        return '--'
    if x >= 100:
        return f'{x:.0f}'
    if x >= 10:
        return f'{x:.1f}'
    if x >= 0.1:
        return f'{x:.2f}'
    if x >= 0.01:
        return f'{x:.3f}'
    return f'{x:.1e}'


def fom_table(lats):
    rows = [('k', r'$k$'), ('pin_nf', r'pin $\nu\Sigma_f$ shape'), ('reg:U235:f', r'U-235 fission'),
            ('reg:Pu239:f', r'Pu-239 fission'), ('reg:U238:a', r'U-238 absorption'),
            ('reg:Xe135:a', r'Xe-135 absorption'), ('sig1g:U235:f', r'$\bar\sigma_f$ U-235'),
            ('sig1g:Pu239:f', r'$\bar\sigma_f$ Pu-239'), ('sig1g:U238:a', r'$\bar\sigma_a$ U-238'),
            ('sig1g:Xe135:a', r'$\bar\sigma_a$ Xe-135')]
    D = {l: json.load(open(f'{HERE}/{l}/dana.json')) for l in lats}
    out = []
    for nm, title in (('r', 'node statepoint'), ('d', 'step $-$ node')):
        out.append(r'\multicolumn{%d}{l}{\emph{%s}}\\' % (len(lats) + 1, title))
        for k, lab in rows:
            cells = []
            for l in lats:
                e = D[l]['qoi'].get(k, {}).get(nm, {})
                r = e.get('ratio_best')
                ci = e.get('ratio_best_ci')
                cells.append(fmt(r) if r is not None else '--')
            out.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(out)


def err_table(lats, nm='r'):
    """relative errors (%) of one run and of one analog replica pair at equal time"""
    D = {l: json.load(open(f'{HERE}/{l}/dana.json')) for l in lats}
    out = []
    for k, lab in (('k', r'$k$'), ('pin_nf', r'pin shape'), ('reg:U238:a', 'U-238 abs.')):
        cells = []
        for l in lats:
            e = D[l]['qoi'][k][nm]
            cells.append(f"{100 * np.sqrt(e['e2_best']):.3f} / {100 * np.sqrt(e['analog_e2']):.3f}")
        out.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(out)


def eos_table(lats, nucs=('U235', 'Pu239', 'Pu240', 'Pu241', 'Xe135', 'Sm149', 'Nd143', 'Gd155', 'Gd157')):
    D = {l: json.load(open(f'{HERE}/{l}/dana.json')) for l in lats}
    out = []
    for n in nucs:
        cells = []
        for l in lats:
            v = D[l].get('eos', {}).get(n)
            cells.append(fmt(v['fom_ratio']) if v and v.get('fom_ratio') else '--')
        if all(c == '--' for c in cells):
            continue
        out.append(n.replace('U', 'U-').replace('Pu', 'Pu-').replace('Xe', 'Xe-').replace('Sm', 'Sm-')
                   .replace('Nd', 'Nd-').replace('Gd', 'Gd-') + ' & ' + ' & '.join(cells) + r'\\')
    return '\n'.join(out)


def cost_table(lats):
    W = {l: json.load(open(f'{HERE}/{l}/wf.json')) for l in lats}
    rows = [('per_gen', 'flights', 'bank flights'), ('per_gen', 'long_rays', 'long rays (node and step)'),
            ('per_gen', 'addback', 'add-back lines (node and step)'), ('per_gen', 'x2', 'two-collision reweighting'),
            ('per_gen', 'other', 'tallies, pairing, comb, normalization'), ('per_gen', 'total', 'total per generation')]
    out = []
    for grp, k, lab in rows:
        out.append(lab + ' & ' + ' & '.join(f"{W[l][grp][k]:.1f}" for l in lats) + r'\\')
    out.append(r'\midrule')
    out.append('inactive / active generations & ' + ' & '.join(
        f"{W[l]['n_inactive']} / {W[l]['n_active']:.0f}" for l in lats) + r'\\')
    out.append('run, active part (s) & ' + ' & '.join(f"{W[l]['t_active']:.0f}" for l in lats) + r'\\')
    out.append('run, inactive part (s) & ' + ' & '.join(f"{W[l]['t_inactive']:.0f}" for l in lats) + r'\\')
    for k, lab in (('cone_table', 'cone table'), ('const_node', 'fixed constants, node'),
                   ('const_twin', 'fixed constants, step'), ('shape_importance', 'state importance table')):
        out.append(lab + ' (s) & ' + ' & '.join(f"{W[l]['setup'].get(k, 0):.0f}" for l in lats) + r'\\')
    out.append(r'\midrule')
    for k, lab in (('A', 'CE model, MG field, band tables, data term (A)'), ('B', 'collision-matched lifts (B)'),
                   ('C', 'region relift (C)'), ('D', 'RESOLVE low order (D)'), ('E', 'consistent field (E)'),
                   ('Ep', "current-carrying field (E')"), ('T', 'step tables and data term (T)')):
        out.append(lab + ' (s) & ' + ' & '.join(f"{W[l]['precompute'].get(k, 0):.0f}" for l in lats) + r'\\')
    out.append('analog replica, active (s) & ' + ' & '.join(f"{W[l]['analog']['t_active']:.0f}" for l in lats)
               + r'\\')
    return '\n'.join(out)


if __name__ == '__main__':
    lats = sys.argv[1:]
    print('% FOM table\n' + fom_table(lats))
    print('% errors\n' + err_table(lats))
    print('% EOS\n' + eos_table(lats))
    print('% costs\n' + cost_table(lats))
