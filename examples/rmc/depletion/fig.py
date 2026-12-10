"""Figures of the depletion campaign report: python fig.py LAT [LAT...] -> figs/*.pdf"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f'{HERE}/figs'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e4e4e4', 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'font.family': 'serif'})
C3 = ['#2a6f97', '#c8553d', '#6a994e', '#8d6a9f']        # node, step, difference, EOS
NAMES = {'water': 'water', 'g126': 'graphite 1.26 cm', 'fast': 'fast', 'gd': 'Gd pin (water)'}


def fom_bars(lats):
    keys = [('k', 'k'), ('pin_nf', r'pin $\nu f$'), ('reg:U235:f', r'U235 $f$'), ('reg:Pu239:f', r'Pu239 $f$'),
            ('reg:U238:a', r'U238 $a$'), ('reg:Xe135:a', r'Xe135 $a$'), ('sig1g:U235:f', r'$\bar\sigma_f$ U235'),
            ('sig1g:U238:a', r'$\bar\sigma_a$ U238'), ('sig1g:Xe135:a', r'$\bar\sigma_a$ Xe135')]
    fig, axes = plt.subplots(len(lats), 1, figsize=(6.6, 2.1 * len(lats)), squeeze=False)
    for ax, lat in zip(axes[:, 0], lats):
        d = json.load(open(f'{HERE}/{lat}/dana.json'))
        x = np.arange(len(keys))
        for j, (nm, lab) in enumerate((('r', 'node'), ('d', 'step $-$ node'))):
            v = []
            for k, _ in keys:
                e = d['qoi'].get(k, {}).get(nm, {})
                v.append(e.get('ratio_best', e.get('ratio', np.nan)))
            ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=C3[0 if nm == 'r' else 2], label=lab)
        ax.axhline(1.0, color='#444', lw=0.8)
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in keys], fontsize=8)
        ax.set_ylabel('FOM / analog')
        ax.set_title(NAMES.get(lat, lat), fontsize=9, loc='left')
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fom_bars.pdf')


def waterfall(lats, key='pin_nf|d', fname='wf_pin_d'):
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for i, lat in enumerate(lats):
        w = json.load(open(f'{HERE}/{lat}/wf.json'))['waterfall'].get(key)
        if w is None:
            continue
        v = [s[1] for s in w['steps']]
        ax.plot(range(len(v)), v, marker='o', ms=3.5, lw=1.4, color=C3[i % 4], label=NAMES.get(lat, lat))
    labels = ['ceiling', '+ residual', '+ reweighting', '+ tallies/other', '+ inactive', '+ setup', '+ precompute']
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5, rotation=15)
    ax.set_yscale('log')
    ax.axhline(1.0, color='#444', lw=0.8)
    ax.set_ylabel('FOM / analog')
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f'{OUT}/{fname}.pdf')


def cost_stack(lats):
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    comps = [('flights', 'flights'), ('long_rays', 'long rays'), ('addback', 'add-back'), ('x2', 'two-collision'),
             ('other', 'other')]
    cols = ['#2a6f97', '#6a994e', '#c8553d', '#8d6a9f', '#999999']
    y = np.arange(len(lats))
    left = np.zeros(len(lats))
    for (k, lab), c in zip(comps, cols):
        v = np.array([json.load(open(f'{HERE}/{lat}/wf.json'))['per_gen'][k] for lat in lats])
        ax.barh(y, v, left=left, color=c, label=lab, height=0.6, edgecolor='white', linewidth=1)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(l, l) for l in lats])
    ax.set_xlabel('seconds per generation (node and twin)')
    ax.legend(fontsize=7, frameon=False, ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(f'{OUT}/cost_stack.pdf')


if __name__ == '__main__':
    lats = sys.argv[1:]
    fom_bars(lats)
    waterfall(lats, 'pin_nf|d', 'wf_pin_d')
    waterfall(lats, 'pin_nf|r', 'wf_pin_r')
    cost_stack(lats)
    print('figures in', OUT)
